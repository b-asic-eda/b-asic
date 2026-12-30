"""
B-ASIC Core Operations Module.

Contains some of the most commonly used mathematical operations.
"""

import math
import numbers
from abc import abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING, Self, cast

import apytypes as apy
from numpy import abs as np_abs
from numpy import complexfloating as _complexfloating
from numpy import conjugate, sqrt

from b_asic.data_type import NumRepresentation
from b_asic.graph_component import Name, TypeName
from b_asic.operation import AbstractOperation, Operation, _ComplexPair
from b_asic.port import SignalSourceProvider
from b_asic.signal_type import SignalType, _literal_signal_types
from b_asic.types import Num, ShapeCoordinates
from b_asic.utils import _fixed_point_bits, float_to_csd

if TYPE_CHECKING:
    import sympy as sp

    from b_asic.sfg import SFG
    from b_asic.symbolic import SymbolicContext
    from b_asic.utility_operations import Sink


def _zero_inputs(operation: AbstractOperation) -> set[int]:
    """Find inputs connected directly to a zero constant."""
    return {
        index
        for index, port in enumerate(operation.inputs)
        if port.connected_source is not None
        and isinstance(port.connected_source.operation, Constant)
        and port.connected_source.operation.value == 0
    }


def _simplified_sfg(operation: AbstractOperation, build) -> "SFG":
    """Build an independent replacement with the original input port ordering."""
    return _single_output_sfg(operation.input_count, build)


def _single_output_sfg(input_count: int, build) -> "SFG":
    """Build an independent graph from a function of its ordered inputs."""
    from b_asic.sfg import SFG  # noqa: PLC0415
    from b_asic.special_operations import Input, Output  # noqa: PLC0415

    inputs = [Input() for _ in range(input_count)]
    return SFG(inputs, [Output(build(inputs))], _take_ownership=True)


def _simplify_add_sub(operation, is_add: bool) -> "SFG | None":
    """Share zero-input arithmetic rules between the adder operation types."""
    zeros = _zero_inputs(operation)
    if not zeros:
        return None
    if len(zeros) == 2:
        return _simplified_sfg(operation, lambda inputs: Constant(0))
    index = 1 if 0 in zeros else 0

    def build(inputs):
        result = inputs[index]
        scale = operation.in0_scale if index == 0 else operation.in1_scale
        if scale:
            shift = RightShift if scale > 0 else LeftShift
            result = shift(abs(scale), result)
        if index == 1 and operation.param("mul_j"):
            result = ImaginaryMultiplication(result)
        if index == 1 and not is_add:
            result = Negation(result, name=operation.name)
        if operation.out0_scale:
            shift = RightShift if operation.out0_scale > 0 else LeftShift
            result = shift(abs(operation.out0_scale), result)
        return result

    return _simplified_sfg(operation, build)


def _joined_additive(
    op: "Addition | Subtraction | AddSub",
    inputs: Sequence[SignalSourceProvider],
    *,
    scales: tuple[int, int, int],
    mul_j: bool,
    name: Name,
) -> "Addition | Subtraction | AddSub":
    """Rebuild the same arithmetic function with new operands and scales."""
    options = {"is_add": op.is_add} if isinstance(op, AddSub) else {}
    return type(op)(
        in0=inputs[0],
        in1=inputs[1],
        name=name,
        in0_scale=scales[0],
        in1_scale=scales[1],
        out0_scale=scales[2],
        mul_j=mul_j,
        signal_type=op.signal_type,
        **options,
    )


def _join_shift(
    op: "Addition | Subtraction | AddSub",
    shift: "LeftShift | RightShift | Shift",
    index: int,
) -> "SFG | None":
    """Fold a shift into one of the two input scales or the output scale."""
    scales = [op.in0_scale, op.in1_scale, op.out0_scale]
    scales[index] += -shift.value if isinstance(shift, LeftShift) else shift.value
    if scales[index] < 0:
        return None
    return _simplified_sfg(
        op,
        lambda inputs: _joined_additive(
            op, inputs, scales=tuple(scales), mul_j=op.mul_j, name=op.name or shift.name
        ),
    )


def _join_output_shift(
    self: "Addition | Subtraction | AddSub",
    other: Operation,
    *,
    output_index: int = 0,
    input_index: int = 0,
) -> "SFG | None":
    if (
        type(other) in (LeftShift, RightShift, Shift)
        and output_index == input_index == 0
    ):
        return _join_shift(self, other, 2)
    return None


def _join_input_shift(
    self: "LeftShift | RightShift | Shift",
    other: Operation,
    *,
    output_index: int = 0,
    input_index: int = 0,
) -> "SFG | None":
    if (
        type(other) in (Addition, Subtraction, AddSub)
        and output_index == 0
        and input_index in (0, 1)
    ):
        return _join_shift(other, self, input_index)
    return None


def _lean_literal(value: Num) -> str:
    """Render a finite real constant as an exact Lean real literal."""
    if not isinstance(value, numbers.Real):
        raise NotImplementedError(
            f"Lean export requires real constants, got {value!r}."
        )
    if isinstance(value, numbers.Rational):
        numerator, denominator = value.numerator, value.denominator
    else:
        if not math.isfinite(value):
            raise ValueError("Lean export requires finite constants.")
        numerator, denominator = value.as_integer_ratio()
    if denominator == 1:
        return f"({numerator} : Real)"
    return f"({numerator} / {denominator} : Real)"


def _lean_scaled_binary(
    inputs: Sequence[str],
    operator: str,
    in0_scale: int,
    in1_scale: int,
    out0_scale: int,
) -> str:
    """Render a binary operation with power-of-two scaling."""
    left, right = inputs
    if in0_scale:
        left = f"({left} / (2 : Real) ^ ({in0_scale} : Int))"
    if in1_scale:
        right = f"({right} / (2 : Real) ^ ({in1_scale} : Int))"
    if operator in ("min", "max"):
        result = f"({operator} {left} {right})"
    else:
        result = f"({left} {operator} {right})"
    if out0_scale:
        result = f"({result} / (2 : Real) ^ ({out0_scale} : Int))"
    return result


def _sympy_add_sub(
    operation: "Addition | Subtraction | AddSub",
    inputs: Sequence["sp.Expr"],
    is_add: bool,
    context: "SymbolicContext",
) -> "sp.Expr":
    """Apply ideal power-of-two scaling and optional imaginary multiplication."""
    two = context.sp.Integer(2)
    left = inputs[0] * two ** (-operation.in0_scale)
    right = inputs[1] * two ** (-operation.in1_scale)
    if operation.mul_j:
        right *= context.sp.I
    return (left + right if is_add else left - right) * two ** (-operation.out0_scale)


class _RealValuedOperation(AbstractOperation):
    """Store the real-arithmetic assumption separately from operation parameters."""

    __slots__ = ("_real_valued",)

    _real_valued: bool | None

    @property
    def real_valued(self) -> bool | None:
        """Whether only real input parts are used and the result is real."""
        if self.signal_type in (SignalType.BOOLEAN, SignalType.INTEGER):
            return True
        return self._real_valued

    @real_valued.setter
    def real_valued(self, value: bool | None) -> None:
        if value is not None and not isinstance(value, bool):
            raise TypeError("real_valued must be a bool or None")
        self._real_valued = value

    def _rewrite_input(self, source: SignalSourceProvider) -> SignalSourceProvider:
        """Preserve real-only evaluation when lowering to generic operations."""
        if not self.real_valued:
            return source
        from b_asic.utility_operations import ComplexToReal  # noqa: PLC0415

        return ComplexToReal(source).output(0)

    def copy(self, *args, **kwargs) -> Self:
        copied = cast(Self, super().copy(*args, **kwargs))
        copied.real_valued = self._real_valued
        return copied


def _evaluate_literal(op: AbstractOperation, value: Num, data_type) -> Num:
    """Preserve the literal's precision until the consuming operation casts it."""
    if isinstance(value, (apy.APyFixed, apy.APyFloat)):
        return value if data_type is not None else float(value)
    if isinstance(value, (apy.APyCFixed, apy.APyCFloat)):
        return value if data_type is not None else complex(value)
    if data_type is None:
        return value
    if data_type.num_repr == NumRepresentation.FLOATING_POINT:
        return op._cast_to_data_type(value, data_type)
    int_bits, frac_bits = _fixed_point_bits(value.real, True)
    if isinstance(value, complex):
        imag_int_bits, imag_frac_bits = _fixed_point_bits(value.imag, True)
        int_bits = max(int_bits, imag_int_bits)
        frac_bits = max(frac_bits, imag_frac_bits)
    return apy.fx(value, int_bits, frac_bits, force_complex=data_type.is_complex)


class Constant(AbstractOperation):
    r"""
    Constant value operation.

    Gives a specified value that remains constant for every iteration.

    .. math:: y = \text{value}

    Parameters
    ----------
    value : Number, default: 0
        The constant value. APyTypes scalars preserve their format in finite wordlength
        simulation and become Python numbers in ordinary simulation. For other values,
        the fixed-point wordlength is inferred independently of the simulation data type.
    name : :data:`~b_asic.types.Name`, optional
        Operation name.
    """

    # Constants infer their own fixed-point format or retain an explicit one.
    _quantize_outputs = False
    _polymorphic_signal_types = frozenset(SignalType)

    __slots__ = ("_name", "_value")
    _value: Num
    _name: Name

    is_linear = True
    is_constant = True

    def __init__(
        self, value: Num = 0, name: Name = "", signal_type: SignalType | None = None
    ) -> None:
        """
        Construct a Constant operation with the given value.
        """
        super().__init__(
            input_count=0,
            output_count=1,
            name=name,
            latency_offsets={"out0": 0},
            execution_time=1,
        )
        self.set_param("value", value)
        self.signal_type = signal_type

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("c")

    def _signal_type_constraints(self):
        choices = _literal_signal_types(self.value)
        return [
            (
                tuple(self.outputs),
                choices if self.signal_type is None else choices & {self.signal_type},
            )
        ]

    def _lean(self, inputs: Sequence[str], output_index: int = 0) -> str:
        return _lean_literal(self.value)

    def _sympy(self, inputs, output_index, context):
        return context.coefficient(self)

    def evaluate(self, data_type=None) -> Num:
        return _evaluate_literal(self, self.value, data_type)

    @property
    def value(self) -> Num:
        """
        Get the constant value of this operation.
        """
        return self.param("value")

    @value.setter
    def value(self, value: Num) -> None:
        """
        Set the constant value of this operation.
        """
        self.set_param("value", value)

    @property
    def latency(self) -> int:
        return 0

    def get_plot_coordinates(
        self,
    ) -> tuple[ShapeCoordinates, ShapeCoordinates]:
        # Doc-string inherited
        return (
            (
                (-0.5, 0),
                (-0.5, 1),
                (-0.25, 1),
                (0, 0.5),
                (-0.25, 0),
                (-0.5, 0),
            ),
            (
                (-0.5, 0),
                (-0.5, 1),
                (-0.25, 1),
                (0, 0.5),
                (-0.25, 0),
                (-0.5, 0),
            ),
        )

    def get_input_coordinates(self) -> ShapeCoordinates:
        # doc-string inherited
        return ()

    def get_output_coordinates(self) -> ShapeCoordinates:
        # doc-string inherited
        return ((0, 0.5),)

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        """Build real and imaginary output pairs for this operation."""
        return [_ComplexPair(Constant(self.value.real), Constant(self.value.imag))]


class Negation(AbstractOperation):
    """
    Negation operation.

    Gives the result of negating its input.

    .. math:: y = -x

    Parameters
    ----------
    in0 : :class:`~b_asic.port.SignalSourceProvider`, optional
        The signal to negate.
    name : :data:`~b_asic.types.Name`, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency (delay from input to output in time units).
    latency_offsets : dict[str, int], optional
        Used if input arrives later than when the operator starts, e.g.,
        ``{"in0": 1}`` which corresponds to *in0* arriving one time unit after the
        operator starts. If not provided and *latency* is provided, set to zero.
    execution_time : int or None, default: 1
        Operation execution time (time units before operator can be
        reused).
    """

    _polymorphic_signal_types = frozenset({SignalType.ALGORITHM, SignalType.INTEGER})

    __slots__ = ("_execution_time", "_in0", "_latency", "_latency_offsets", "_name")
    _in0: SignalSourceProvider | None
    _name: Name
    _latency: int | None
    _latency_offsets: dict[str, int] | None
    _execution_time: int | None

    is_linear = True
    is_swappable = True

    def __init__(
        self,
        in0: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
        signal_type: SignalType | None = None,
    ) -> None:
        """
        Construct a Negation operation.
        """
        super().__init__(
            input_count=1,
            output_count=1,
            name=Name(name),
            input_sources=[in0],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.signal_type = signal_type

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("neg")

    def _lean(self, inputs: Sequence[str], output_index: int = 0) -> str:
        return f"(-{inputs[0]})"

    def _sympy(self, inputs, output_index, context):
        return -inputs[0]

    def _expr(self, recursive: bool = False) -> str:
        inputs = self._get_input_representations(recursive)
        return f"-{inputs[0]}"

    def _join(
        self, other: Operation, *, output_index: int = 0, input_index: int = 0
    ) -> "SFG | None":
        if type(other) is Negation and output_index == input_index == 0:
            return _simplified_sfg(self, lambda inputs: inputs[0])
        return None

    def evaluate(self, a, data_type=None) -> Num:
        return -a

    def _constant_propagation(self) -> "SFG | None":
        folded = super()._constant_propagation()
        if folded is not None:
            return folded
        if _zero_inputs(self):
            return _simplified_sfg(self, lambda inputs: Constant(0))
        return None

    def _negation_propagation(
        self,
        *,
        direction: str = "forward",
        input_indices: set[int] | None = None,
        propagate: bool = False,
    ) -> bool:
        from b_asic._negation import cancel_pair  # noqa: PLC0415

        return type(self) is Negation and cancel_pair(self)

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        """Build real and imaginary output pairs for this operation."""
        from b_asic.complex_conversion import _componentwise  # noqa: PLC0415

        return _componentwise(self, inputs, sinks)


class Addition(AbstractOperation):
    """
    Binary addition operation.

    Gives the result of adding two inputs.

    .. math:: y = (2^{-s_0} x_0 + 2^{-s_1} x_1) 2^{-s_y}

    Parameters
    ----------
    in0, in1 : :class:`~b_asic.port.SignalSourceProvider`, optional
        The two signals to add.
    name : :data:`~b_asic.types.Name`, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency (delay from input to output in time units).
    latency_offsets : dict[str, int], optional
        Used if inputs have different arrival times, e.g.,
        ``{"in0": 0, "in1": 1}`` which corresponds to *in1* arriving one
        time unit later than *in0*. If not provided and *latency* is
        provided, set to zero if not explicitly provided. So the previous
        example can be written as ``{"in1": 1}`` only.
    execution_time : int or None, default: 1
        Operation execution time (time units before operator can be
        reused).
    mul_j : bool, default: False
        If True, *in1* is multiplied by j before the addition.
    out0_scale : int, default: 0
        Right-shift amount applied to the output result.
    in0_scale, in1_scale : int, default: 0
        Right-shift amounts applied independently to the inputs before addition.

    See Also
    --------
    AddSub
    """

    _polymorphic_signal_types = frozenset({SignalType.ALGORITHM, SignalType.INTEGER})

    __slots__ = (
        "_execution_time",
        "_in0",
        "_in0_scale",
        "_in1",
        "_in1_scale",
        "_latency",
        "_latency_offsets",
        "_mul_j",
        "_name",
        "_out0_scale",
    )
    _in0: SignalSourceProvider | None
    _in1: SignalSourceProvider | None
    _name: Name
    _latency: int | None
    _latency_offsets: dict[str, int] | None
    _execution_time: int | None
    _mul_j: bool
    _in0_scale: int
    _in1_scale: int
    _out0_scale: int

    is_linear = True

    def __init__(
        self,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
        mul_j: bool = False,
        out0_scale: int = 0,
        in0_scale: int = 0,
        in1_scale: int = 0,
        signal_type: SignalType | None = None,
    ) -> None:
        """
        Construct an Addition operation.
        """
        super().__init__(
            input_count=2,
            output_count=1,
            name=Name(name),
            input_sources=[in0, in1],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.set_param("mul_j", mul_j)
        self.in0_scale = in0_scale
        self.in1_scale = in1_scale
        self.out0_scale = out0_scale
        self.signal_type = signal_type

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("add")

    def _sympy(self, inputs, output_index, context):
        return _sympy_add_sub(self, inputs, True, context)

    def _lean(self, inputs: Sequence[str], output_index: int = 0) -> str:
        if self.mul_j:
            return super()._lean(inputs, output_index)
        return _lean_scaled_binary(
            inputs, "+", self.in0_scale, self.in1_scale, self.out0_scale
        )

    def _expr(self, recursive: bool = False) -> str:
        inputs = self._get_input_representations(recursive)
        in0 = inputs[0]
        in1 = inputs[1]
        if self.in0_scale:
            in0 = f"({in0} >> {self.in0_scale})"
        if self.in1_scale:
            in1 = f"({in1} >> {self.in1_scale})"
        if self.mul_j:
            in1 = f"j * {in1}"
        expr = f"{in0} + {in1}"
        if self.out0_scale != 0:
            return f"({expr}) >> {self.out0_scale}"
        return expr

    @property
    def mul_j(self) -> bool:
        """
        Get if *in1* is multiplied by j before the addition.
        """
        return self.param("mul_j")

    @mul_j.setter
    def mul_j(self, mul_j: bool) -> None:
        """
        Set if *in1* is multiplied by j before the addition.

        Parameters
        ----------
        mul_j : bool
            Whether *in1* is multiplied by j before the addition.
        """
        self.set_param("mul_j", mul_j)

    @property
    def in0_scale(self) -> int:
        """Get the right-shift amount applied to the first input."""
        return self.param("in0_scale")

    @in0_scale.setter
    def in0_scale(self, in0_scale: int) -> None:
        """Set the right-shift amount applied to the first input."""
        if not isinstance(in0_scale, int):
            raise TypeError("in0_scale must be an int")
        if in0_scale < 0:
            raise ValueError("in0_scale must be non-negative")
        self.set_param("in0_scale", in0_scale)

    @property
    def in1_scale(self) -> int:
        """Get the right-shift amount applied to the second input."""
        return self.param("in1_scale")

    @in1_scale.setter
    def in1_scale(self, in1_scale: int) -> None:
        """Set the right-shift amount applied to the second input."""
        if not isinstance(in1_scale, int):
            raise TypeError("in1_scale must be an int")
        if in1_scale < 0:
            raise ValueError("in1_scale must be non-negative")
        self.set_param("in1_scale", in1_scale)

    @property
    def out0_scale(self) -> int:
        """
        Get the right-shift amount applied to the output.
        """
        return self.param("out0_scale")

    @out0_scale.setter
    def out0_scale(self, out0_scale: int) -> None:
        """
        Set the right-shift amount applied to the output.

        Parameters
        ----------
        out0_scale : int
            Right-shift amount for the output result.
        """
        if not isinstance(out0_scale, int):
            raise TypeError("out0_scale must be an int")
        if out0_scale < 0:
            raise ValueError("out0_scale must be non-negative")
        self.set_param("out0_scale", out0_scale)

    @property
    def is_swappable(self) -> bool:
        return self.in0_scale == self.in1_scale and not self.mul_j

    _join = _join_output_shift

    def evaluate(self, a, b, data_type=None) -> Num:
        if self.in0_scale:
            if isinstance(a, (apy.APyFixed, apy.APyCFixed)):
                a = a >> self.in0_scale
            else:
                a = a / 2**self.in0_scale
        if self.in1_scale:
            if isinstance(b, (apy.APyFixed, apy.APyCFixed)):
                b = b >> self.in1_scale
            else:
                b = b / 2**self.in1_scale
        if self.mul_j:
            if isinstance(b, apy.APyCFixed):
                b *= apy.fx(1j, 2, 0)
            else:
                b *= 1j
        res = a + b
        if self.out0_scale != 0:
            if isinstance(res, (apy.APyFixed, apy.APyCFixed)):
                res = res >> self.out0_scale
            else:
                res = res / (2**self.out0_scale)
        return res

    def _rewrite_AddSub(self) -> "SFG":
        from b_asic.sfg import SFG  # noqa: PLC0415
        from b_asic.special_operations import Input, Output  # noqa: PLC0415

        in0 = Input()
        in1 = Input()
        out0 = Output()
        addsub = AddSub(
            is_add=True,
            in0=in0,
            in1=in1,
            name=self.name,
            latency_offsets=self.latency_offsets,
            execution_time=self.execution_time,
            mul_j=self.mul_j,
            out0_scale=self.out0_scale,
            in0_scale=self.in0_scale,
            in1_scale=self.in1_scale,
        )
        out0 <<= addsub
        return SFG([in0, in1], [out0])

    def _negation_propagation(
        self,
        *,
        direction: str = "forward",
        input_indices: set[int] | None = None,
        propagate: bool = False,
    ) -> bool:
        from b_asic._negation import propagate_add_sub  # noqa: PLC0415

        return type(self) is Addition and propagate_add_sub(
            self,
            is_add=True,
            direction=direction,
            input_indices=input_indices,
            propagate=propagate,
        )

    def _constant_propagation(self) -> "SFG | None":
        folded = super()._constant_propagation()
        if folded is not None:
            return folded
        return _simplify_add_sub(self, is_add=True)

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        """Build real and imaginary output pairs for this operation."""
        from typing import cast  # noqa: PLC0415

        from b_asic.operation import Operation  # noqa: PLC0415

        left, right = inputs
        if self.mul_j:
            right = _ComplexPair(Negation(right.im), right.re)
        results = []
        for left_part, right_part in ((left.re, right.re), (left.im, right.im)):
            replacement = cast(Operation, self.copy())
            replacement.set_param("mul_j", False)
            replacement.input(0).connect(left_part)
            replacement.input(1).connect(right_part)
            results.append(replacement)
        return [_ComplexPair(*results)]


class Subtraction(AbstractOperation):
    """
    Binary subtraction operation.

    Gives the result of subtracting the second input from the first one.

    .. math:: y = (2^{-s_0} x_0 - 2^{-s_1} x_1) 2^{-s_y}

    Parameters
    ----------
    in0, in1 : :class:`~b_asic.port.SignalSourceProvider`, optional
        The two signals to subtract.
    name : :data:`~b_asic.types.Name`, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency (delay from input to output in time units).
    latency_offsets : dict[str, int], optional
        Used if inputs have different arrival times, e.g.,
        ``{"in0": 0, "in1": 1}`` which corresponds to *in1* arriving one
        time unit later than *in0*. If not provided and *latency* is
        provided, set to zero if not explicitly provided. So the previous
        example can be written as ``{"in1": 1}`` only.
    execution_time : int or None, default: 1
        Operation execution time (time units before operator can be
        reused).
    mul_j : bool, default: False
        If True, *in1* is multiplied by j before the subtraction.
    out0_scale : int, default: 0
        Right-shift amount applied to the output result.
    in0_scale, in1_scale : int, default: 0
        Right-shift amounts applied independently to the inputs before subtraction.

    See Also
    --------
    AddSub
    """

    _polymorphic_signal_types = frozenset({SignalType.ALGORITHM, SignalType.INTEGER})

    is_linear = True

    __slots__ = (
        "_execution_time",
        "_in0",
        "_in0_scale",
        "_in1",
        "_in1_scale",
        "_latency",
        "_latency_offsets",
        "_mul_j",
        "_name",
        "_out0_scale",
    )
    _in0: SignalSourceProvider | None
    _in1: SignalSourceProvider | None
    _name: Name
    _latency: int | None
    _latency_offsets: dict[str, int] | None
    _execution_time: int | None
    _mul_j: bool
    _in0_scale: int
    _in1_scale: int
    _out0_scale: int

    def __init__(
        self,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
        mul_j: bool = False,
        out0_scale: int = 0,
        in0_scale: int = 0,
        in1_scale: int = 0,
        signal_type: SignalType | None = None,
    ) -> None:
        """
        Construct a Subtraction operation.
        """
        super().__init__(
            input_count=2,
            output_count=1,
            name=Name(name),
            input_sources=[in0, in1],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.set_param("mul_j", mul_j)
        self.in0_scale = in0_scale
        self.in1_scale = in1_scale
        self.out0_scale = out0_scale
        self.signal_type = signal_type

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("sub")

    def _sympy(self, inputs, output_index, context):
        return _sympy_add_sub(self, inputs, False, context)

    def _lean(self, inputs: Sequence[str], output_index: int = 0) -> str:
        if self.mul_j:
            return super()._lean(inputs, output_index)
        return _lean_scaled_binary(
            inputs, "-", self.in0_scale, self.in1_scale, self.out0_scale
        )

    def _expr(self, recursive: bool = False) -> str:
        inputs = self._get_input_representations(recursive)
        in0 = inputs[0]
        in1 = inputs[1]
        if self.in0_scale:
            in0 = f"({in0} >> {self.in0_scale})"
        if self.in1_scale:
            in1 = f"({in1} >> {self.in1_scale})"
        if self.mul_j:
            in1 = f"j * {in1}"
        expr = f"{in0} - {in1}"
        if self.out0_scale != 0:
            return f"({expr}) >> {self.out0_scale}"
        return expr

    @property
    def mul_j(self) -> bool:
        """
        Get if *in1* is multiplied by j before the subtraction.
        """
        return self.param("mul_j")

    @mul_j.setter
    def mul_j(self, mul_j: bool) -> None:
        """
        Set if *in1* is multiplied by j before the subtraction.

        Parameters
        ----------
        mul_j : bool
            Whether *in1* is multiplied by j before the subtraction.
        """
        self.set_param("mul_j", mul_j)

    @property
    def in0_scale(self) -> int:
        """Get the right-shift amount applied to the first input."""
        return self.param("in0_scale")

    @in0_scale.setter
    def in0_scale(self, in0_scale: int) -> None:
        """Set the right-shift amount applied to the first input."""
        if not isinstance(in0_scale, int):
            raise TypeError("in0_scale must be an int")
        if in0_scale < 0:
            raise ValueError("in0_scale must be non-negative")
        self.set_param("in0_scale", in0_scale)

    @property
    def in1_scale(self) -> int:
        """Get the right-shift amount applied to the second input."""
        return self.param("in1_scale")

    @in1_scale.setter
    def in1_scale(self, in1_scale: int) -> None:
        """Set the right-shift amount applied to the second input."""
        if not isinstance(in1_scale, int):
            raise TypeError("in1_scale must be an int")
        if in1_scale < 0:
            raise ValueError("in1_scale must be non-negative")
        self.set_param("in1_scale", in1_scale)

    @property
    def out0_scale(self) -> int:
        """
        Get the right-shift amount applied to the output.
        """
        return self.param("out0_scale")

    @out0_scale.setter
    def out0_scale(self, out0_scale: int) -> None:
        """
        Set the right-shift amount applied to the output.

        Parameters
        ----------
        out0_scale : int
            Right-shift amount for the output result.
        """
        if not isinstance(out0_scale, int):
            raise TypeError("out0_scale must be an int")
        if out0_scale < 0:
            raise ValueError("out0_scale must be non-negative")
        self.set_param("out0_scale", out0_scale)

    _join = _join_output_shift

    def evaluate(self, a, b, data_type=None) -> Num:
        if self.in0_scale:
            if isinstance(a, (apy.APyFixed, apy.APyCFixed)):
                a = a >> self.in0_scale
            else:
                a = a / 2**self.in0_scale
        if self.in1_scale:
            if isinstance(b, (apy.APyFixed, apy.APyCFixed)):
                b = b >> self.in1_scale
            else:
                b = b / 2**self.in1_scale
        if self.mul_j:
            if isinstance(b, apy.APyCFixed):
                b *= apy.fx(1j, 2, 0)
            else:
                b *= 1j
        res = a - b
        if self.out0_scale != 0:
            if isinstance(res, (apy.APyFixed, apy.APyCFixed)):
                res = res >> self.out0_scale
            else:
                res = res / (2**self.out0_scale)
        return res

    def _rewrite_AddSub(self) -> "SFG":
        from b_asic.sfg import SFG  # noqa: PLC0415
        from b_asic.special_operations import Input, Output  # noqa: PLC0415

        in0 = Input()
        in1 = Input()
        out0 = Output()
        addsub = AddSub(
            is_add=False,
            in0=in0,
            in1=in1,
            name=self.name,
            latency_offsets=self.latency_offsets,
            execution_time=self.execution_time,
            mul_j=self.mul_j,
            out0_scale=self.out0_scale,
            in0_scale=self.in0_scale,
            in1_scale=self.in1_scale,
        )
        out0 <<= addsub
        return SFG([in0, in1], [out0])

    def _negation_propagation(
        self,
        *,
        direction: str = "forward",
        input_indices: set[int] | None = None,
        propagate: bool = False,
    ) -> bool:
        from b_asic._negation import propagate_add_sub  # noqa: PLC0415

        return type(self) is Subtraction and propagate_add_sub(
            self,
            is_add=False,
            direction=direction,
            input_indices=input_indices,
            propagate=propagate,
        )

    def _constant_propagation(self) -> "SFG | None":
        folded = super()._constant_propagation()
        if folded is not None:
            return folded
        return _simplify_add_sub(self, is_add=False)

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        """Build real and imaginary output pairs for this operation."""
        from typing import cast  # noqa: PLC0415

        from b_asic.operation import Operation  # noqa: PLC0415

        left, right = inputs
        if self.mul_j:
            right = _ComplexPair(Negation(right.im), right.re)
        results = []
        for left_part, right_part in ((left.re, right.re), (left.im, right.im)):
            replacement = cast(Operation, self.copy())
            replacement.set_param("mul_j", False)
            replacement.input(0).connect(left_part)
            replacement.input(1).connect(right_part)
            results.append(replacement)
        return [_ComplexPair(*results)]


class _ScaledBinaryOperation(AbstractOperation):
    """Two-input operation with independent input and output right shifts."""

    _polymorphic_signal_types = frozenset({SignalType.ALGORITHM, SignalType.INTEGER})
    __slots__ = ()

    @staticmethod
    def _scale(value, shift: int):
        if not shift:
            return value
        if isinstance(value, (apy.APyFixed, apy.APyCFixed)):
            return value >> shift
        return value / 2**shift

    @property
    @abstractmethod
    def _operator(self) -> str:
        """Operator symbol or function name used in expressions."""

    def _lean(self, inputs: Sequence[str], output_index: int = 0) -> str:
        if self.param("mul_j"):
            return super()._lean(inputs, output_index)
        return _lean_scaled_binary(
            inputs, self._operator, self.in0_scale, self.in1_scale, self.out0_scale
        )

    def _expr(self, recursive: bool = False) -> str:
        left, right = self._get_input_representations(recursive)
        if self.in0_scale:
            left = f"({left} >> {self.in0_scale})"
        if self.in1_scale:
            right = f"({right} >> {self.in1_scale})"
        if self.param("mul_j"):
            right = f"j * {right}"
        op = self._operator
        expr = f"{left} {op} {right}" if op in ("+", "-") else f"{op}({left}, {right})"
        return f"({expr}) >> {self.out0_scale}" if self.out0_scale else expr

    def _specialize(self, operation: type[Addition | Subtraction]) -> "SFG":
        return _simplified_sfg(
            self,
            lambda inputs: operation(
                *inputs,
                name=self.name,
                mul_j=bool(self.param("mul_j")),
                in0_scale=self.in0_scale,
                in1_scale=self.in1_scale,
                out0_scale=self.out0_scale,
                signal_type=self.signal_type,
            ),
        )

    @property
    def in0_scale(self) -> int:
        """Get the right-shift amount applied to the first input."""
        return self.param("in0_scale")

    @in0_scale.setter
    def in0_scale(self, in0_scale: int) -> None:
        """Set the right-shift amount applied to the first input."""
        if not isinstance(in0_scale, int):
            raise TypeError("in0_scale must be an int")
        if in0_scale < 0:
            raise ValueError("in0_scale must be non-negative")
        self.set_param("in0_scale", in0_scale)

    @property
    def in1_scale(self) -> int:
        """Get the right-shift amount applied to the second input."""
        return self.param("in1_scale")

    @in1_scale.setter
    def in1_scale(self, in1_scale: int) -> None:
        """Set the right-shift amount applied to the second input."""
        if not isinstance(in1_scale, int):
            raise TypeError("in1_scale must be an int")
        if in1_scale < 0:
            raise ValueError("in1_scale must be non-negative")
        self.set_param("in1_scale", in1_scale)

    @property
    def out0_scale(self) -> int:
        """
        Get the right-shift amount applied to the output.
        """
        return self.param("out0_scale")

    @out0_scale.setter
    def out0_scale(self, out0_scale: int) -> None:
        """
        Set the right-shift amount applied to the output.

        Parameters
        ----------
        out0_scale : int
            Right-shift amount for the output result.
        """
        if not isinstance(out0_scale, int):
            raise TypeError("out0_scale must be an int")
        if out0_scale < 0:
            raise ValueError("out0_scale must be non-negative")
        self.set_param("out0_scale", out0_scale)


class AddSub(_ScaledBinaryOperation):
    r"""
    Two-input addition or subtraction operation.

    Gives the result of adding or subtracting two inputs.

    .. math::
        y = \begin{cases}
        (2^{-s_0} x_0 + 2^{-s_1} x_1) 2^{-s_y},& \text{is_add} = \text{True}\\
        (2^{-s_0} x_0 - 2^{-s_1} x_1) 2^{-s_y},& \text{is_add} = \text{False}
        \end{cases}

    This is used to later map additions and subtractions to the same
    operator.

    Parameters
    ----------
    is_add : bool, default: True
        If True, the operation is an addition, if False, a subtraction.
    in0, in1 : :class:`~b_asic.port.SignalSourceProvider`, optional
        The two signals to add or subtract.
    name : :data:`~b_asic.types.Name`, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency (delay from input to output in time units).
    latency_offsets : dict[str, int], optional
        Used if inputs have different arrival times, e.g.,
        ``{"in0": 0, "in1": 1}`` which corresponds to *in1* arriving one
        time unit later than *in0*. If not provided and *latency* is
        provided, set to zero if not explicitly provided. So the previous
        example can be written as ``{"in1": 1}`` only.
    execution_time : int or None, default: 1
        Operation execution time (time units before operator can be
        reused).
    mul_j : bool, default: False
        If True, *in1* is multiplied by j before the addition/subtraction.
    out0_scale : int, default: 0
        Right-shift amount applied to the output result.
    in0_scale, in1_scale : int, default: 0
        Right-shift amounts applied independently to the inputs before arithmetic.

    See Also
    --------
    Addition, Subtraction
    """

    __slots__ = (
        "_execution_time",
        "_in0",
        "_in0_scale",
        "_in1",
        "_in1_scale",
        "_is_add",
        "_latency",
        "_latency_offsets",
        "_mul_j",
        "_name",
        "_out0_scale",
    )
    _is_add: bool
    _in0: SignalSourceProvider | None
    _in1: SignalSourceProvider | None
    _name: Name
    _latency: int | None
    _latency_offsets: dict[str, int] | None
    _execution_time: int | None
    _mul_j: bool
    _in0_scale: int
    _in1_scale: int
    _out0_scale: int

    is_linear = True

    def __init__(
        self,
        is_add: bool = True,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
        mul_j: bool = False,
        out0_scale: int = 0,
        in0_scale: int = 0,
        in1_scale: int = 0,
        signal_type: SignalType | None = None,
    ) -> None:
        """
        Construct an Addition/Subtraction operation.
        """
        super().__init__(
            input_count=2,
            output_count=1,
            name=Name(name),
            input_sources=[in0, in1],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.set_param("is_add", is_add)
        self.set_param("mul_j", mul_j)
        self.in0_scale = in0_scale
        self.in1_scale = in1_scale
        self.out0_scale = out0_scale
        self.signal_type = signal_type

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("addsub")

    def _sympy(self, inputs, output_index, context):
        return _sympy_add_sub(self, inputs, self.is_add, context)

    @property
    def _operator(self) -> str:
        return "+" if self.is_add else "-"

    _join = _join_output_shift

    def evaluate(self, a, b, data_type=None) -> Num:
        a = self._scale(a, self.in0_scale)
        b = self._scale(b, self.in1_scale)
        if self.mul_j:
            if isinstance(b, apy.APyCFixed):
                b *= apy.fx(1j, 2, 0)
            else:
                b *= 1j
        res = a + b if self.is_add else a - b
        return self._scale(res, self.out0_scale)

    @property
    def is_add(self) -> bool:
        """
        Get if operation is an addition.
        """
        return self.param("is_add")

    @is_add.setter
    def is_add(self, is_add: bool) -> None:
        """
        Set if operation is an addition.

        Parameters
        ----------
        is_add : bool
            If True, operation is an addition. If False, operation is a subtraction.
        """
        self.set_param("is_add", is_add)

    @property
    def mul_j(self) -> bool:
        """
        Get if *in1* is multiplied by j before the addition/subtraction.
        """
        return self.param("mul_j")

    @mul_j.setter
    def mul_j(self, mul_j: bool) -> None:
        """
        Set if *in1* is multiplied by j before the addition/subtraction.

        Parameters
        ----------
        mul_j : bool
            Whether *in1* is multiplied by j before the addition/subtraction.
        """
        self.set_param("mul_j", mul_j)

    @property
    def is_swappable(self) -> bool:
        return self.is_add and self.in0_scale == self.in1_scale and not self.mul_j

    def _rewrite_Addition(self) -> "SFG | None":
        return self._specialize(Addition) if self.is_add else None

    def _rewrite_Subtraction(self) -> "SFG | None":
        return self._specialize(Subtraction) if not self.is_add else None

    def _negation_propagation(
        self,
        *,
        direction: str = "forward",
        input_indices: set[int] | None = None,
        propagate: bool = False,
    ) -> bool:
        from b_asic._negation import propagate_add_sub  # noqa: PLC0415

        return type(self) is AddSub and propagate_add_sub(
            self,
            is_add=self.is_add,
            direction=direction,
            input_indices=input_indices,
            propagate=propagate,
        )

    def _constant_propagation(self) -> "SFG | None":
        folded = super()._constant_propagation()
        if folded is not None:
            return folded
        return _simplify_add_sub(self, is_add=self.is_add)

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        """Build real and imaginary output pairs for this operation."""
        from typing import cast  # noqa: PLC0415

        from b_asic.operation import Operation  # noqa: PLC0415

        left, right = inputs
        if self.mul_j:
            right = _ComplexPair(Negation(right.im), right.re)
        results = []
        for left_part, right_part in ((left.re, right.re), (left.im, right.im)):
            replacement = cast(Operation, self.copy())
            replacement.set_param("mul_j", False)
            replacement.input(0).connect(left_part)
            replacement.input(1).connect(right_part)
            results.append(replacement)
        return [_ComplexPair(*results)]


class Multiplication(AbstractOperation):
    r"""
    Binary multiplication operation.

    Gives the result of multiplying two inputs.

    .. math:: y = x_0 \times x_1

    Parameters
    ----------
    in0, in1 : :class:`~b_asic.port.SignalSourceProvider`, optional
        The two signals to multiply.
    name : :data:`~b_asic.types.Name`, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency (delay from input to output in time units).
    latency_offsets : dict[str, int], optional
        Used if inputs have different arrival times or if the inputs should arrive
        after the operator has started. For example, ``{"in0": 0, "in1": 1}`` which
        corresponds to *in1* arriving one time unit later than *in0* and one time
        unit later than the operator starts. If not provided and *latency* is provided,
        set to zero. Hence, the previous example can be written as ``{"in1": 1}``
        only.
    execution_time : int or None, default: 1
        Operation execution time (time units before operator can be reused).

    See Also
    --------
    ConstantMultiplication
    """

    __slots__ = (
        "_execution_time",
        "_in0",
        "_in1",
        "_latency",
        "_latency_offsets",
        "_name",
    )
    _in0: SignalSourceProvider | None
    _in1: SignalSourceProvider | None
    _name: Name
    _latency: int | None
    _latency_offsets: dict[str, int] | None
    _execution_time: int | None

    is_swappable = True

    def __init__(
        self,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
    ) -> None:
        """Construct a Multiplication operation."""
        super().__init__(
            input_count=2,
            output_count=1,
            name=Name(name),
            input_sources=[in0, in1],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("mul")

    def _sympy(self, inputs, output_index, context):
        return inputs[0] * inputs[1]

    def _lean(self, inputs: Sequence[str], output_index: int = 0) -> str:
        return f"({inputs[0]} * {inputs[1]})"

    def _expr(self, recursive: bool = False) -> str:
        inputs = self._get_input_representations(recursive)
        return f"{inputs[0]} * {inputs[1]}"

    def _join(
        self, other: Operation, *, output_index: int = 0, input_index: int = 0
    ) -> "SFG | None":
        if (
            type(other) not in (Addition, Subtraction, AddSub)
            or output_index != 0
            or input_index not in (0, 1)
            or other.mul_j
            or other.in0_scale
            or other.in1_scale
            or other.out0_scale
        ):
            return None

        def build(inputs):
            if input_index == 0:
                a, b, c = inputs
            else:
                c, a, b = inputs
            name = other.name or self.name
            if isinstance(other, Addition):
                return MAD(a, b, c, name=name)
            is_add = isinstance(other, AddSub) and other.is_add
            # MADS computes c +/- a*b, not a*b - c.
            if not is_add and input_index == 0:
                return MADS(True, Negation(c), a, b, name=name)
            return MADS(is_add, c, a, b, name=name)

        return _single_output_sfg(3, build)

    def evaluate(self, a, b, data_type=None) -> Num:
        return a * b

    @property
    def is_linear(self) -> bool:
        return any(
            input_.connected_source.operation.is_constant for input_ in self.inputs
        )

    def _constant_propagation(self) -> "SFG | None":
        folded = super()._constant_propagation()
        if folded is not None:
            return folded
        if _zero_inputs(self):
            return _simplified_sfg(self, lambda inputs: Constant(0))
        return None

    def _negation_propagation(
        self,
        *,
        direction: str = "forward",
        input_indices: set[int] | None = None,
        propagate: bool = False,
    ) -> bool:
        from b_asic._negation import (  # noqa: PLC0415
            bypass_inputs,
            move_backward,
            move_forward,
            negated_inputs,
            output_negations,
        )

        if type(self) is not Multiplication:
            return False
        sources = negated_inputs(self)
        if not propagate:
            return len(sources) == 2 and bypass_inputs(self, sources)
        if direction == "forward":
            if input_indices is not None:
                sources = {
                    index: source
                    for index, source in sources.items()
                    if index in input_indices
                }
            return move_forward(self, sources)
        indices = {0} if input_indices is None else input_indices
        if output_negations(self) and len(indices) != 1:
            raise ValueError(
                "Multiplication requires exactly one input for backward negation propagation"
            )
        return move_backward(self, indices)

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        """Build real and imaginary output pairs for this operation."""
        from b_asic.complex_conversion import _product  # noqa: PLC0415

        return [
            _product(inputs[0], inputs[1], kwargs.get("multiplication_method", "four"))
        ]


class Division(_RealValuedOperation):
    r"""
    Binary division operation.

    Gives the result of dividing the first input by the second one.

    .. math:: y = \frac{x_0}{x_1}

    Parameters
    ----------
    in0, in1 : :class:`~b_asic.port.SignalSourceProvider`, optional
        The two signals to divide.
    name : :data:`~b_asic.types.Name`, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency (delay from input to output in time units).
    latency_offsets : dict[str, int], optional
        Used if inputs have different arrival times or if the inputs should arrive
        after the operator has started. For example, ``{"in0": 0, "in1": 1}`` which
        corresponds to *in1* arriving one time unit later than *in0* and one time
        unit later than the operator starts. If not provided and *latency* is provided,
        set to zero. Hence, the previous example can be written as ``{"in1": 1}``
        only.
    execution_time : int or None, default: 1
        Operation execution time (time units before operator can be reused).
    real_valued : bool or None, default: None
        Use only real input parts and assume a real result.

    See Also
    --------
    Reciprocal
    """

    __slots__ = (
        "_execution_time",
        "_in0",
        "_in1",
        "_latency",
        "_latency_offsets",
        "_name",
    )
    _in0: SignalSourceProvider | None
    _in1: SignalSourceProvider | None
    _name: Name
    _latency: int | None
    _latency_offsets: dict[str, int] | None
    _execution_time: int | None

    def __init__(
        self,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
        real_valued: bool | None = None,
    ) -> None:
        """Construct a Division operation."""
        super().__init__(
            input_count=2,
            output_count=1,
            name=Name(name),
            input_sources=[in0, in1],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.real_valued = real_valued

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("div")

    def _sympy(self, inputs, output_index, context):
        return inputs[0] / inputs[1]

    def _lean(self, inputs: Sequence[str], output_index: int = 0) -> str:
        return f"({inputs[0]} / {inputs[1]})"

    def _expr(self, recursive: bool = False) -> str:
        inputs = self._get_input_representations(recursive)
        return f"{inputs[0]} / {inputs[1]}"

    def evaluate(self, a, b, data_type=None) -> Num | Self:
        if isinstance(a, SignalSourceProvider):
            return self.copy(in0=a, in1=b)
        if self.real_valued:
            a, b = a.real, b.real
        return float("inf") if b == 0 else a / b

    @property
    def is_linear(self) -> bool:
        return self.input(1).connected_source.operation.is_constant

    def _negation_propagation(
        self,
        *,
        direction: str = "forward",
        input_indices: set[int] | None = None,
        propagate: bool = False,
    ) -> bool:
        from b_asic._negation import (  # noqa: PLC0415
            bypass_inputs,
            move_backward,
            move_forward,
            negated_inputs,
            nonzero_divisor,
            output_negations,
        )

        if type(self) is not Division:
            return False
        sources = negated_inputs(self)
        if not propagate:
            return len(sources) == 2 and bypass_inputs(self, sources)
        if direction == "forward":
            if input_indices is not None:
                sources = {
                    index: source
                    for index, source in sources.items()
                    if index in input_indices
                }
            if len(sources) == 2 or nonzero_divisor(self):
                return move_forward(self, sources)
            return False
        indices = {0} if input_indices is None else input_indices
        if output_negations(self) and len(indices) != 1:
            raise ValueError(
                "Division requires exactly one input for backward negation propagation"
            )
        return nonzero_divisor(self) and move_backward(self, indices)

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        """Build real and imaginary output pairs for this operation."""
        from b_asic.complex_conversion import (  # noqa: PLC0415
            _product,
            _real_valued,
            _safe_norm,
        )

        if self.real_valued:
            return _real_valued(self, inputs, sinks)
        a, b = inputs[0].re, inputs[0].im
        c, d = inputs[1].re, inputs[1].im
        norm = Addition(Multiplication(c, c), Multiplication(d, d))
        numerator = _product(
            _ComplexPair(a, b),
            _ComplexPair(c, Negation(d)),
            kwargs.get("multiplication_method", "four"),
        )
        return [
            _ComplexPair(
                Division(numerator.re, norm, real_valued=True),
                Division(numerator.im, _safe_norm(norm), real_valued=True),
            )
        ]


class Min(AbstractOperation):
    r"""
    Binary min operation.

    Gives the minimum value of two inputs.

    .. math:: y = \min\{x_0 , x_1\}

    .. note:: Only real-valued numbers are supported.

    Parameters
    ----------
    in0, in1 : :class:`~b_asic.port.SignalSourceProvider`, optional
        The two signals to determine the min of.
    name : :data:`~b_asic.types.Name`, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency (delay from input to output in time units).
    latency_offsets : dict[str, int], optional
        Used if inputs have different arrival times or if the inputs should arrive
        after the operator has started. For example, ``{"in0": 0, "in1": 1}`` which
        corresponds to *in1* arriving one time unit later than *in0* and one time
        unit later than the operator starts. If not provided and *latency* is provided,
        set to zero. Hence, the previous example can be written as ``{"in1": 1}``
        only.
    execution_time : int or None, default: 1
        Operation execution time (time units before operator can be reused).

    See Also
    --------
    Max
    """

    __slots__ = (
        "_execution_time",
        "_in0",
        "_in1",
        "_latency",
        "_latency_offsets",
        "_name",
    )
    _in0: SignalSourceProvider | None
    _in1: SignalSourceProvider | None
    _name: Name
    _latency: int | None
    _latency_offsets: dict[str, int] | None
    _execution_time: int | None

    is_swappable = True

    def __init__(
        self,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
    ) -> None:
        """Construct a Min operation."""
        super().__init__(
            input_count=2,
            output_count=1,
            name=Name(name),
            input_sources=[in0, in1],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("min")

    def _lean(self, inputs: Sequence[str], output_index: int = 0) -> str:
        return f"(min {inputs[0]} {inputs[1]})"

    def _sympy(self, inputs, output_index, context):
        return context.sp.Min(*inputs)

    def evaluate(self, a, b, data_type=None) -> Num:
        if isinstance(a, complex) or isinstance(b, complex):
            raise ValueError("core_operations.Min does not support complex numbers.")
        return min(a, b)

    def _rewrite_Select(self) -> "SFG":
        """Select the second input only when strictly better, as in min()."""
        from b_asic.comparison_operations import LessThan, Select  # noqa: PLC0415

        def build(inputs):
            a, b = inputs
            return Select(LessThan(b, a), b, a, name=self.name)

        return _simplified_sfg(self, build)

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        """Reject conversion because complex inputs cannot be ordered."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support complex-to-real conversion."
        )


class Max(AbstractOperation):
    r"""
    Binary max operation.

    Gives the maximum value of two inputs.

    .. math:: y = \max\{x_0 , x_1\}

    .. note:: Only real-valued numbers are supported.

    Parameters
    ----------
    in0, in1 : :class:`~b_asic.port.SignalSourceProvider`, optional
        The two signals to determine the min of.
    name : :data:`~b_asic.types.Name`, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency (delay from input to output in time units).
    latency_offsets : dict[str, int], optional
        Used if inputs have different arrival times or if the inputs should arrive
        after the operator has started. For example, ``{"in0": 0, "in1": 1}`` which
        corresponds to *in1* arriving one time unit later than *in0* and one time
        unit later than the operator starts. If not provided and *latency* is provided,
        set to zero. Hence, the previous example can be written as ``{"in1": 1}``
        only.
    execution_time : int or None, default: 1
        Operation execution time (time units before operator can be reused).

    See Also
    --------
    Min
    """

    __slots__ = (
        "_execution_time",
        "_in0",
        "_in1",
        "_latency",
        "_latency_offsets",
        "_name",
    )
    _in0: SignalSourceProvider | None
    _in1: SignalSourceProvider | None
    _name: Name
    _latency: int | None
    _latency_offsets: dict[str, int] | None
    _execution_time: int | None

    is_swappable = True

    def __init__(
        self,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
    ) -> None:
        """Construct a Max operation."""
        super().__init__(
            input_count=2,
            output_count=1,
            name=Name(name),
            input_sources=[in0, in1],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("max")

    def _lean(self, inputs: Sequence[str], output_index: int = 0) -> str:
        return f"(max {inputs[0]} {inputs[1]})"

    def _sympy(self, inputs, output_index, context):
        return context.sp.Max(*inputs)

    def evaluate(self, a, b, data_type=None) -> Num:
        if isinstance(a, complex) or isinstance(b, complex):
            raise ValueError("core_operations.Max does not support complex numbers.")
        return max(a, b)

    def _rewrite_Select(self) -> "SFG":
        """Select the second input only when strictly better, as in max()."""
        from b_asic.comparison_operations import GreaterThan, Select  # noqa: PLC0415

        def build(inputs):
            a, b = inputs
            return Select(GreaterThan(b, a), b, a, name=self.name)

        return _simplified_sfg(self, build)

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        """Reject conversion because complex inputs cannot be ordered."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support complex-to-real conversion."
        )


class Comparator(AbstractOperation):
    r"""
    Two-input compare-and-exchange operation.

    Outputs the smaller input at output 0 and the larger input at output 1.

    .. math::

        y_0 & = \min\{x_0 , x_1\}\\
        y_1 & = \max\{x_0 , x_1\}

    .. note:: Only real-valued numbers are supported.

    Parameters
    ----------
    in0, in1 : :class:`~b_asic.port.SignalSourceProvider`, optional
        The two signals to compare.
    name : :data:`~b_asic.types.Name`, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency (delay from input to output in time units).
    latency_offsets : dict[str, int], optional
        Used if inputs have different arrival times or if the inputs should arrive
        after the operator has started. For example, ``{"in0": 0, "in1": 1}`` which
        corresponds to *in1* arriving one time unit later than *in0* and one time
        unit later than the operator starts. If not provided and *latency* is provided,
        set to zero. Hence, the previous example can be written as ``{"in1": 1}``
        only.
    execution_time : int or None, default: 1
        Operation execution time (time units before operator can be reused).

    See Also
    --------
    Min, Max
    """

    __slots__ = (
        "_execution_time",
        "_in0",
        "_in1",
        "_latency",
        "_latency_offsets",
        "_name",
    )
    _in0: SignalSourceProvider | None
    _in1: SignalSourceProvider | None
    _name: Name
    _latency: int | None
    _latency_offsets: dict[str, int] | None
    _execution_time: int | None

    def __init__(
        self,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
    ) -> None:
        """Construct a Comparator operation."""
        super().__init__(
            input_count=2,
            output_count=2,
            name=Name(name),
            input_sources=[in0, in1],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("cmp")

    def _sympy(self, inputs, output_index, context):
        function = context.sp.Min if output_index == 0 else context.sp.Max
        return function(*inputs)

    def _lean(self, inputs: Sequence[str], output_index: int = 0) -> str:
        function = "min" if output_index == 0 else "max"
        return f"({function} {inputs[0]} {inputs[1]})"

    def evaluate(self, a, b, data_type=None) -> tuple[Num, Num]:
        if isinstance(a, complex) or isinstance(b, complex):
            raise ValueError(
                "core_operations.Comparator does not support complex numbers."
            )
        return (a, b) if a <= b else (b, a)

    def _rewrite_Min(self) -> "SFG":
        """Split into parallel Min and Max operations, preserving output order."""
        from b_asic.sfg import SFG  # noqa: PLC0415
        from b_asic.special_operations import Input, Output  # noqa: PLC0415

        inputs = [Input(), Input()]
        outputs = [Output(op(*inputs, name=self.name)) for op in (Min, Max)]
        return SFG(inputs, outputs)

    def _rewrite_Max(self) -> "SFG":
        """Split into the same Min/Max network as :meth:`_rewrite_Min`."""
        return self._rewrite_Min()

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        """Reject conversion because complex inputs cannot be ordered."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support complex-to-real conversion."
        )


class CopySign(AbstractOperation):
    """
    Copy the sign of the second real input to the magnitude of the first.

    Signed zeros follow :func:`math.copysign`. Complex inputs are unsupported.

    SymPy and Lean export model real arithmetic: the result is negative when
    the sign input is less than zero and positive otherwise. Both signed zeros
    select the positive magnitude in these representations. Numerical
    simulation retains the signed-zero behavior of ``math.copysign``.

    Parameters
    ----------
    in0, in1 : SignalSourceProvider, optional
        Magnitude and sign inputs, respectively.
    name : Name, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency.
    latency_offsets : dict[str, int], optional
        Input and output latency offsets.
    execution_time : int or None, default: 1
        Time before the operation can be reused.
    """

    def __init__(
        self,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
    ) -> None:
        """Construct a CopySign operation."""
        super().__init__(
            input_count=2,
            output_count=1,
            name=Name(name),
            input_sources=[in0, in1],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("copysign")

    def _sympy(self, inputs, output_index, context):
        magnitude = context.sp.Abs(inputs[0])
        return context.sp.Piecewise(
            (-magnitude, context.sp.Lt(inputs[1], 0)),
            (magnitude, True),
        )

    def _lean(self, inputs: Sequence[str], output_index: int = 0) -> str:
        magnitude = f"(abs {inputs[0]})"
        return f"(if {inputs[1]} < (0 : Real) then -{magnitude} else {magnitude})"

    def evaluate(self, a, b, data_type=None) -> Num:
        if isinstance(a, complex) or isinstance(b, complex):
            raise ValueError(
                "core_operations.CopySign does not support complex numbers."
            )
        return math.copysign(a, b)

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        """Apply this real operation to the real input components."""
        from b_asic.complex_conversion import _real_valued  # noqa: PLC0415

        return _real_valued(self, inputs, sinks)


class _EuclideanNorm(AbstractOperation):
    """Common ports and real-valued handling for two-input norms."""

    is_swappable = True

    def __init__(
        self,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
    ) -> None:
        """Construct a real two-input norm operation."""
        super().__init__(
            input_count=2,
            output_count=1,
            name=Name(name),
            input_sources=[in0, in1],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )

    def _norm(self, a, b) -> float:
        complex_types = (complex, _complexfloating, apy.APyCFixed, apy.APyCFloat)
        if isinstance(a, complex_types) or isinstance(b, complex_types):
            raise ValueError(
                f"core_operations.{type(self).__name__} does not support complex numbers."
            )
        return math.hypot(a, b)

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        """Apply this real operation to the real input components."""
        from b_asic.complex_conversion import _real_valued  # noqa: PLC0415

        return _real_valued(self, inputs, sinks)


class Hypot(_EuclideanNorm):
    r"""
    Compute the Euclidean norm of two real inputs.

    .. math:: y = \sqrt{x_0^2 + x_1^2}

    Evaluation uses :func:`math.hypot` to avoid intermediate overflow and
    underflow when squaring the inputs. Complex inputs are unsupported.
    Use ``sfg.expand(Hypot)`` to expand just these norms into
    two multiplications, an addition and a real square root. The expanded
    form does not retain the range protection of :func:`math.hypot`.

    Parameters
    ----------
    in0, in1 : SignalSourceProvider, optional
        The two components of the vector.
    name : Name, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency.
    latency_offsets : dict[str, int], optional
        Input and output latency offsets.
    execution_time : int or None, default: 1
        Time before the operation can be reused.
    """

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("hypot")

    def _join(
        self, other: Operation, *, output_index: int = 0, input_index: int = 0
    ) -> "SFG | None":
        if type(other) is Reciprocal and output_index == input_index == 0:
            return _simplified_sfg(
                self,
                lambda inputs: ReciprocalHypot(*inputs, name=other.name or self.name),
            )
        return None

    def evaluate(self, a, b, data_type=None) -> Num:
        if isinstance(a, SignalSourceProvider):
            return SquareRoot(a * a + b * b, real_valued=True, name=self.name)
        return self._norm(a, b)

    def _sympy(self, inputs, output_index, context):
        return context.sp.sqrt(inputs[0] ** 2 + inputs[1] ** 2)

    def _lean(self, inputs: Sequence[str], output_index: int = 0) -> str:
        return f"(Real.sqrt ({inputs[0]} ^ 2 + {inputs[1]} ^ 2))"


class ReciprocalHypot(_EuclideanNorm):
    r"""
    Compute the reciprocal Euclidean norm of two real inputs.

    .. math:: y = \frac{1}{\sqrt{x_0^2 + x_1^2}}

    Return positive infinity for two zeros, and positive zero if either
    input is infinite. Avoid overflowing the intermediate norm for finite
    inputs. Complex inputs are unsupported.

    Use ``sfg.expand(ReciprocalHypot)`` to recover :class:`Hypot` followed by
    :class:`Reciprocal`. Rounding the intermediate norm can change the result.

    Parameters
    ----------
    in0, in1 : SignalSourceProvider, optional
        The two components of the vector.
    name : Name, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency.
    latency_offsets : dict[str, int], optional
        Input and output latency offsets.
    execution_time : int or None, default: 1
        Time before the operation can be reused.
    """

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("rechypot")

    def evaluate(self, a, b, data_type=None) -> Num:
        if isinstance(a, SignalSourceProvider):
            return Reciprocal(Hypot(a, b), real_valued=True, name=self.name)
        norm = self._norm(a, b)
        if math.isinf(norm):
            # Halving both operands is sufficient even for two maximum floats.
            return 0.5 / math.hypot(0.5 * float(a), 0.5 * float(b))
        return math.inf if norm == 0 else 1.0 / norm

    def _sympy(self, inputs, output_index, context):
        return 1 / context.sp.sqrt(inputs[0] ** 2 + inputs[1] ** 2)

    def _lean(self, inputs: Sequence[str], output_index: int = 0) -> str:
        return f"(1 / (Real.sqrt ({inputs[0]} ^ 2 + {inputs[1]} ^ 2)))"


def _givens_rotation(x, y, c, s):
    """Apply the same rotation to numbers, symbolic expressions, or graph inputs."""
    return x * c + y * s, y * c - x * s


class _GivensRotation(AbstractOperation):
    """Share propagation using the operand order x, y, c, s for both rotations."""

    def _rotation_constants(self) -> dict[int, Num]:
        constants = {
            i: source.operation.value
            for i, port in enumerate(self.inputs)
            if (source := port.connected_source) is not None
            and isinstance(source.operation, Constant)
        }
        if isinstance(self, ConstantGivensRotation):
            constants[2], constants[3] = self.value
        return constants

    def _constant_propagation(self) -> "SFG | None":
        from b_asic.sfg import SFG  # noqa: PLC0415
        from b_asic.special_operations import Input, Output  # noqa: PLC0415

        constants = self._rotation_constants()
        if len(constants) == 4:
            return super()._constant_propagation()
        if 0 in constants.values():
            return self._rotation_arithmetic(constants)
        if isinstance(self, GivensRotation) and all(
            isinstance(constants.get(i), numbers.Real) for i in (2, 3)
        ):
            inputs = [Input() for _ in self.inputs]
            rotation = ConstantGivensRotation(
                (constants[2], constants[3]), *inputs[:2], name=self.name
            )
            return SFG(
                inputs,
                [Output(port) for port in rotation.outputs],
                _take_ownership=True,
            )
        return None

    def _sink_propagation(self) -> "SFG | None":
        from b_asic.utility_operations import Sink  # noqa: PLC0415

        unused = {
            i
            for i, port in enumerate(self.outputs)
            if all(
                signal.destination is not None
                and isinstance(signal.destination.operation, Sink)
                for signal in port.signals
            )
        }
        if not unused:
            return None
        if len(unused) == 2:
            return super()._sink_propagation()
        return self._rotation_arithmetic(self._rotation_constants(), unused.pop())

    def _rotation_arithmetic(
        self, constants: dict[int, Num], unused: int | None = None
    ) -> "SFG":
        """Build only the live rows and nonzero products of the rotation matrix."""
        from b_asic.sfg import SFG  # noqa: PLC0415
        from b_asic.special_operations import Input, Output  # noqa: PLC0415
        from b_asic.utility_operations import DontCare  # noqa: PLC0415

        inputs = [Input() for _ in self.inputs]
        zeros = {i for i, value in constants.items() if value == 0}

        def product(i, j, *, negate=False):
            if i in zeros or j in zeros:
                return Constant(0)
            if i in constants and j in constants:
                value = constants[i] * constants[j]
                return Constant(-value if negate else value)
            if i in constants:
                i, j = j, i
            if j not in constants:
                result = Multiplication(inputs[i], inputs[j])
                return Negation(result) if negate else result
            scale = -constants[j] if negate else constants[j]
            if scale == 1:
                return inputs[i]
            if scale == -1:
                return Negation(inputs[i])
            return ConstantMultiplication(scale, inputs[i])

        def row(i):
            if i == unused:
                return DontCare()
            if i in zeros or 2 in zeros:
                return product(1 - i, 3, negate=i == 1)
            if 1 - i in zeros or 3 in zeros:
                return product(i, 2)
            combine = Addition if i == 0 else Subtraction
            return combine(product(i, 2), product(1 - i, 3), name=self.name)

        return SFG(inputs, [Output(row(0)), Output(row(1))], _take_ownership=True)


class GivensRotation(_GivensRotation):
    r"""
    Apply a Givens rotation with two signal inputs and two coefficient inputs.

    Complex-to-real conversion uses one rotation for entirely real inputs.
    With real coefficients it rotates the real and imaginary data independently,
    and vice versa for real data. If both pairs may be complex, it combines
    three or four real rotations without conjugating either coefficient.

    .. math::

        \begin{bmatrix} y_0 \\ y_1 \end{bmatrix}
        =
        \begin{bmatrix} c & s \\ -s & c \end{bmatrix}
        \begin{bmatrix} x_0 \\ x_1 \end{bmatrix}

    Parameters
    ----------
    in0, in1 : SignalSourceProvider, optional
        Components of the vector to rotate.
    in2, in3 : SignalSourceProvider, optional
        Cosine and sine coefficients, respectively.
    name : Name, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency.
    latency_offsets : dict[str, int], optional
        Input and output latency offsets.
    execution_time : int or None, default: 1
        Time before the operation can be reused.

    See Also
    --------
    ConstantGivensRotation
    """

    def __init__(
        self,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        in2: SignalSourceProvider | None = None,
        in3: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
    ) -> None:
        """Construct a four-input Givens rotation."""
        super().__init__(
            input_count=4,
            output_count=2,
            name=Name(name),
            input_sources=[in0, in1, in2, in3],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("grot")

    @property
    def is_linear(self) -> bool:
        # Every product has a constant factor if either pair is constant.
        return any(
            all(
                port.connected_source is not None
                and port.connected_source.operation.is_constant
                for port in pair
            )
            for pair in (self.inputs[:2], self.inputs[2:])
        )

    def evaluate(self, x, y, c, s, data_type=None):
        return _givens_rotation(x, y, c, s)

    def _sympy(self, inputs, output_index, context):
        return _givens_rotation(*inputs)[output_index]

    def _complex_to_real(
        self,
        inputs: Sequence[_ComplexPair],
        sinks: list["Sink"],
        *,
        _real_data: bool = False,
        _real_coefficients: bool = False,
        **kwargs,
    ) -> Sequence[_ComplexPair]:
        """Apply the complex product identities to both rows of the rotation."""
        from b_asic.utility_operations import Sink  # noqa: PLC0415

        x, y, c, s = inputs

        def rotate(a, b, cosine, sine):
            return GivensRotation(a, b, cosine, sine, name=self.name).outputs

        if _real_coefficients or _real_data:
            real = rotate(x.re, y.re, c.re, s.re)
            if _real_coefficients:
                sinks.extend((Sink(c.im), Sink(s.im)))
                imag = rotate(x.im, y.im, c.re, s.re)
            else:
                sinks.extend((Sink(x.im), Sink(y.im)))
                imag = rotate(x.re, y.re, c.im, s.im)
            return [_ComplexPair(*pair) for pair in zip(real, imag, strict=True)]

        # The rotation is bilinear in the data and coefficient vectors.
        method = kwargs.get("multiplication_method", "four")
        if method == "threealt":
            k1 = rotate(x.re + x.im, y.re + y.im, c.im, s.im)
            k2 = rotate(x.re, y.re, c.re + c.im, s.re + s.im)
            k3 = rotate(x.im, y.im, c.re - c.im, s.re - s.im)
            return [
                _ComplexPair(b - a, a + c_) for a, b, c_ in zip(k1, k2, k3, strict=True)
            ]
        rr = rotate(x.re, y.re, c.re, s.re)
        ii = rotate(x.im, y.im, c.im, s.im)
        if method == "three":
            total = rotate(x.re + x.im, y.re + y.im, c.re + c.im, s.re + s.im)
            return [
                _ComplexPair(a - b, t - (a + b))
                for a, b, t in zip(rr, ii, total, strict=True)
            ]
        ri = rotate(x.re, y.re, c.im, s.im)
        ir = rotate(x.im, y.im, c.re, s.re)
        return [
            _ComplexPair(a - b, p + q)
            for a, b, p, q in zip(rr, ii, ri, ir, strict=True)
        ]


class ConstantGivensRotation(_GivensRotation):
    r"""
    Apply a :class:`GivensRotation` with fixed cosine and sine coefficients.

    .. math::

        \begin{bmatrix} y_0 \\ y_1 \end{bmatrix}
        =
        \begin{bmatrix} c & s \\ -s & c \end{bmatrix}
        \begin{bmatrix} x_0 \\ x_1 \end{bmatrix}

    For an angle :math:`\theta`, the coefficient matrix is

    .. math::

        \begin{bmatrix}
            \cos\theta & \sin\theta \\
            -\sin\theta & \cos\theta
        \end{bmatrix}.

    Parameters
    ----------
    value : float or tuple[float, float], optional
        Angle in radians or a pair ``(c, s)`` used without normalization.
        The default is the identity rotation.
    in0, in1 : SignalSourceProvider, optional
        Components of the vector to rotate.
    name : Name, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency.
    latency_offsets : dict[str, int], optional
        Input and output latency offsets.
    execution_time : int or None, default: 1
        Time before the operation can be reused.
    angle : float, optional
        Angle in radians, as an alternative to *value*.
    """

    is_linear = True

    def __init__(
        self,
        value: float | tuple[float, float] | None = None,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
        *,
        angle: float | None = None,
    ) -> None:
        """Construct a two-input Givens rotation."""
        if angle is not None:
            if value is not None:
                raise ValueError("Specify either value or angle, not both.")
            if not isinstance(angle, numbers.Real):
                raise TypeError("The rotation angle must be real.")
            value = angle
        coefficients = self._coefficients((1, 0) if value is None else value)
        super().__init__(
            input_count=2,
            output_count=2,
            name=Name(name),
            input_sources=[in0, in1],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.set_param("value", coefficients)

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("cgrot")

    @staticmethod
    def _coefficients(value: float | tuple[float, float]) -> tuple[float, float]:
        if isinstance(value, numbers.Real):
            return math.cos(value), math.sin(value)
        if not isinstance(value, tuple) or len(value) != 2:
            raise ValueError("Expected an angle in radians or a (c, s) pair.")
        if not all(isinstance(v, numbers.Real) for v in value):
            raise TypeError("The rotation coefficients must be real.")
        return value

    @property
    def value(self) -> tuple[float, float]:
        """Cosine and sine coefficients, in that order."""
        return self.param("value")

    @value.setter
    def value(self, value: float | tuple[float, float]) -> None:
        self.set_param("value", self._coefficients(value))

    def evaluate(self, x, y, data_type=None):
        return _givens_rotation(x, y, *self.value)

    def _sympy(self, inputs, output_index, context):
        c, s = context.coefficient(self, 0), context.coefficient(self, 1)
        return _givens_rotation(*inputs, c, s)[output_index]

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        """Use the same fixed real coefficients for both data components."""
        x, y = inputs
        real = ConstantGivensRotation(self.value, x.re, y.re, name=self.name)
        imag = ConstantGivensRotation(self.value, x.im, y.im, name=self.name)
        return [_ComplexPair(real.output(i), imag.output(i)) for i in range(2)]


class SquareRoot(_RealValuedOperation):
    r"""
    Square root operation.

    Gives the square root of its input.

    .. math:: y = \sqrt{x}

    Parameters
    ----------
    in0 : :class:`~b_asic.port.SignalSourceProvider`, optional
        The signal to compute the square root of.
    name : :data:`~b_asic.types.Name`, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency (delay from input to output in time units).
    latency_offsets : dict[str, int], optional
        Used if input arrives later than when the operator starts, e.g.,
        ``{"in0": 1}`` which corresponds to *in0* arriving one time unit after the
        operator starts. If not provided and *latency* is provided, set to zero.
    execution_time : int or None, default: 1
        Operation execution time (time units before operator can be reused).
    real_valued : bool or None, default: None
        Use only the real input part, which must be nonnegative.

    See Also
    --------
    ReciprocalSquareRoot
    """

    __slots__ = ("_execution_time", "_in0", "_latency", "_latency_offsets", "_name")
    _in0: SignalSourceProvider | None
    _name: Name
    _latency: int | None
    _latency_offsets: dict[str, int] | None
    _execution_time: int | None

    def __init__(
        self,
        in0: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
        real_valued: bool | None = None,
    ) -> None:
        """Construct a SquareRoot operation."""
        super().__init__(
            input_count=1,
            output_count=1,
            name=Name(name),
            input_sources=[in0],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.real_valued = real_valued

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("sqrt")

    def _lean(self, inputs: Sequence[str], output_index: int = 0) -> str:
        return f"(Real.sqrt {inputs[0]})"

    def _sympy(self, inputs, output_index, context):
        return context.sp.sqrt(inputs[0])

    def _join(
        self, other: Operation, *, output_index: int = 0, input_index: int = 0
    ) -> "SFG | None":
        if type(other) is not Reciprocal or output_index != 0 or input_index != 0:
            return None
        if other.real_valued and not self.real_valued:
            # Taking the real part before the reciprocal is not equivalent.
            return None
        return _simplified_sfg(
            self,
            lambda inputs: ReciprocalSquareRoot(
                inputs[0], real_valued=self.real_valued, name=other.name or self.name
            ),
        )

    def evaluate(self, a, data_type=None) -> Num:
        if isinstance(a, SignalSourceProvider):
            return self.copy(in0=a)
        return sqrt(float(a.real)) if self.real_valued else sqrt(complex(a))

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        """Build real and imaginary output pairs for this operation."""
        from b_asic.complex_conversion import (  # noqa: PLC0415
            _real_valued,
            _square_root,
        )

        if self.real_valued:
            return _real_valued(self, inputs, sinks)
        return [_square_root(inputs[0])]


class ComplexConjugate(AbstractOperation):
    """
    Complex conjugate operation.

    Gives the complex conjugate of its input.

    .. math:: y = x^*

    Parameters
    ----------
    in0 : :class:`~b_asic.port.SignalSourceProvider`, optional
        The signal to compute the complex conjugate of.
    name : :data:`~b_asic.types.Name`, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency (delay from input to output in time units).
    latency_offsets : dict[str, int], optional
        Used if input arrives later than when the operator starts, e.g.,
        ``{"in0": 1}`` which corresponds to *in0* arriving one time unit after the
        operator starts. If not provided and *latency* is provided, set to zero.
    execution_time : int or None, default: 1
        Operation execution time (time units before operator can be reused).
    """

    __slots__ = ("_execution_time", "_in0", "_latency", "_latency_offsets", "_name")
    _in0: SignalSourceProvider | None
    _name: Name
    _latency: int | None
    _latency_offsets: dict[str, int] | None
    _execution_time: int | None

    def __init__(
        self,
        in0: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
    ) -> None:
        """Construct a ComplexConjugate operation."""
        super().__init__(
            input_count=1,
            output_count=1,
            name=Name(name),
            input_sources=[in0],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("conj")

    def _sympy(self, inputs, output_index, context):
        return context.sp.conjugate(inputs[0])

    def evaluate(self, a, data_type=None) -> Num:
        return conjugate(a)

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        """Build real and imaginary output pairs for this operation."""
        return [_ComplexPair(inputs[0].re, Negation(inputs[0].im))]


class Absolute(_RealValuedOperation):
    """
    Absolute value operation.

    Gives the absolute value of its input. For complex inputs, conversion
    to real arithmetic uses :class:`Hypot` on the real and imaginary parts.

    .. math:: y = |x|

    Parameters
    ----------
    in0 : :class:`~b_asic.port.SignalSourceProvider`, optional
        The signal to compute the absolute value of.
    name : :data:`~b_asic.types.Name`, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency (delay from input to output in time units).
    latency_offsets : dict[str, int], optional
        Used if input arrives later than when the operator starts, e.g.,
        ``{"in0": 1}`` which corresponds to *in0* arriving one time unit after the
        operator starts. If not provided and *latency* is provided, set to zero.
    execution_time : int or None, default: 1
        Operation execution time (time units before operator can be reused).
    real_valued : bool or None, default: None
        Use only real input parts and assume a real result.
    """

    __slots__ = ("_execution_time", "_in0", "_latency", "_latency_offsets", "_name")
    _in0: SignalSourceProvider | None
    _name: Name
    _latency: int | None
    _latency_offsets: dict[str, int] | None
    _execution_time: int | None

    def __init__(
        self,
        in0: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
        real_valued: bool | None = None,
    ) -> None:
        """Construct an Absolute operation."""
        super().__init__(
            input_count=1,
            output_count=1,
            name=Name(name),
            input_sources=[in0],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.real_valued = real_valued

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("abs")

    def _lean(self, inputs: Sequence[str], output_index: int = 0) -> str:
        return f"(abs {inputs[0]})"

    def _sympy(self, inputs, output_index, context):
        return context.sp.Abs(inputs[0])

    def _join(
        self, other: Operation, *, output_index: int = 0, input_index: int = 0
    ) -> "SFG | None":
        if type(other) is not Negation or output_index != 0 or input_index != 0:
            return None
        from b_asic.special_arithmetic_operations import AbsNeg, AbsNegMode  # noqa: PLC0415

        return _simplified_sfg(
            self,
            lambda inputs: AbsNeg(
                AbsNegMode.NEGABS,
                inputs[0],
                real_valued=self.real_valued,
                signal_type=self.signal_type,
                name=other.name or self.name,
            ),
        )

    def evaluate(self, a, data_type=None) -> Num | Self:
        if isinstance(a, SignalSourceProvider):
            return self.copy(in0=a)
        if self.real_valued:
            a = a.real
        return np_abs(a)

    def _rewrite_Select(self) -> "SFG":
        """Implement real absolute value by selecting the sign of the input."""
        from b_asic.comparison_operations import LessThan, Select  # noqa: PLC0415

        def build(inputs):
            x = self._rewrite_input(inputs[0])
            return Select(
                LessThan(x, Constant(0)),
                Negation(x),
                x,
                name=self.name,
            )

        return _simplified_sfg(self, build)

    def _rewrite_Max(self) -> "SFG":
        """Implement real absolute value as max(x, -x)."""

        def build(inputs):
            x = self._rewrite_input(inputs[0])
            return Max(x, Negation(x), name=self.name)

        return _simplified_sfg(self, build)

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        """Build real and imaginary output pairs for this operation."""
        from b_asic.complex_conversion import _real_valued  # noqa: PLC0415

        if self.real_valued:
            return _real_valued(self, inputs, sinks)
        return [_ComplexPair(Hypot(*inputs[0], name=self.name), Constant(0))]


class ImaginaryMultiplication(AbstractOperation):
    r"""
    Imaginary multiplication operation.

    Gives the result of multiplying its input by the imaginary unit.

    .. math:: y = x_0 \times j

    Parameters
    ----------
    in0 : :class:`~b_asic.port.SignalSourceProvider`, optional
        The signal to multiply with the imaginary unit.
    name : :data:`~b_asic.types.Name`, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency (delay from input to output in time units).
    latency_offsets : dict[str, int], optional
        Used if input arrives later than when the operator starts, e.g.,
        ``{"in0": 1}`` which corresponds to *in0* arriving one time unit after the
        operator starts. If not provided and *latency* is provided, set to zero.
    execution_time : int or None, default: 1
        Operation execution time (time units before operator can be reused).
    """

    __slots__ = (
        "_execution_time",
        "_in0",
        "_latency",
        "_latency_offsets",
        "_name",
    )
    _in0: SignalSourceProvider | None
    _name: Name
    _latency: int | None
    _latency_offsets: dict[str, int] | None
    _execution_time: int | None

    is_linear = True

    def __init__(
        self,
        in0: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
    ) -> None:
        """Construct an ImaginaryMultiplication operation."""
        super().__init__(
            input_count=1,
            output_count=1,
            name=Name(name),
            input_sources=[in0],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("imul")

    def _sympy(self, inputs, output_index, context):
        return context.sp.I * inputs[0]

    def _expr(self, recursive: bool = False) -> str:
        inputs = self._get_input_representations(recursive)
        return f"{inputs[0]} * j"

    def evaluate(self, a, data_type=None) -> Num:
        return a * 1j

    def _join(
        self, other: Operation, *, output_index: int = 0, input_index: int = 0
    ) -> "SFG | None":
        if (
            type(other) not in (Addition, Subtraction, AddSub)
            or output_index != 0
            or input_index not in (0, 1)
            or (input_index == 0 and other.mul_j)
        ):
            return None

        def build(inputs):
            a, b = inputs
            first, second = other.in0_scale, other.in1_scale
            if input_index == 0:
                # The adder can only multiply its second operand by j.
                a, b = b, a
                first, second = second, first
            elif other.mul_j:
                b = Negation(b)  # j * j = -1
            result = _joined_additive(
                other,
                (a, b),
                scales=(first, second, other.out0_scale),
                mul_j=not other.mul_j,
                name=other.name or self.name,
            )
            if input_index == 0 and (
                isinstance(other, Subtraction)
                or (isinstance(other, AddSub) and not other.is_add)
            ):
                return Negation(result)
            return result

        return _simplified_sfg(other, build)

    def _constant_propagation(self) -> "SFG | None":
        folded = super()._constant_propagation()
        if folded is not None:
            return folded
        if _zero_inputs(self):
            return _simplified_sfg(self, lambda inputs: Constant(0))
        return None

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        """Build real and imaginary output pairs for this operation."""
        return [_ComplexPair(Negation(inputs[0].im), inputs[0].re)]


class ConstantMultiplication(AbstractOperation):
    r"""
    Constant multiplication operation.

    Gives the result of multiplying its input by a specified value.

    .. math:: y = x_0 \times \text{value}

    Parameters
    ----------
    value : int
        Value to multiply with.
    in0 : :class:`~b_asic.port.SignalSourceProvider`, optional
        The signal to multiply.
    name : :data:`~b_asic.types.Name`, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency (delay from input to output in time units).
    latency_offsets : dict[str, int], optional
        Used if input arrives later than when the operator starts, e.g.,
        ``{"in0": 1}`` which corresponds to *in0* arriving one time unit after the
        operator starts. If not provided and *latency* is provided, set to zero.
    execution_time : int or None, default: 1
        Operation execution time (time units before operator can be reused).

    See Also
    --------
    Multiplication
    """

    _polymorphic_signal_types = frozenset({SignalType.ALGORITHM, SignalType.INTEGER})

    __slots__ = (
        "_execution_time",
        "_in0",
        "_latency",
        "_latency_offsets",
        "_name",
        "_value",
    )
    _value: Num
    _in0: SignalSourceProvider | None
    _name: Name
    _latency: int | None
    _latency_offsets: dict[str, int] | None
    _execution_time: int | None

    is_linear = True

    def __init__(
        self,
        value: Num = 0,
        in0: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
        signal_type: SignalType | None = None,
    ) -> None:
        """Construct a ConstantMultiplication operation with the given value."""
        super().__init__(
            input_count=1,
            output_count=1,
            name=Name(name),
            input_sources=[in0],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.set_param("value", value)
        self.signal_type = signal_type

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("cmul")

    def _lean(self, inputs: Sequence[str], output_index: int = 0) -> str:
        return f"({_lean_literal(self.value)} * {inputs[0]})"

    def _sympy(self, inputs, output_index, context):
        return context.coefficient(self) * inputs[0]

    def _expr(self, recursive: bool = False) -> str:
        inputs = self._get_input_representations(recursive)
        return f"{inputs[0]} * {self.value}"

    def _join(
        self, other: Operation, *, output_index: int = 0, input_index: int = 0
    ) -> "SFG | None":
        if (
            type(other) is not ConstantMultiplication
            or output_index != 0
            or input_index != 0
        ):
            return None
        return _simplified_sfg(
            self,
            lambda inputs: ConstantMultiplication(
                self.value * other.value,
                inputs[0],
                name=other.name or self.name,
                signal_type=other.signal_type,
            ),
        )

    def evaluate(self, a, data_type=None) -> Num:
        return a * self.param("value")

    @property
    def value(self) -> Num:
        """Get the constant value of this operation."""
        return self.param("value")

    @value.setter
    def value(self, value: Num) -> None:
        """Set the constant value of this operation."""
        self.set_param("value", value)

    def _rewrite_Multiplication(self) -> "SFG":
        """Expose the coefficient as a constant multiplier input."""
        return _simplified_sfg(
            self,
            lambda inputs: Multiplication(
                inputs[0], Constant(self.value), name=self.name
            ),
        )

    def _rewrite_AddSub(self) -> "SFG":
        from b_asic.sfg import SFG  # noqa: PLC0415
        from b_asic.special_operations import Input, Output  # noqa: PLC0415

        csd = float_to_csd(self.value)

        in0 = Input()
        out0 = Output()
        prev_op = in0

        bits = len(csd[0])
        frac_bits = csd[1]
        max_exp = bits - 1 - frac_bits

        if len(csd[0]) == 1:
            prev_op = Shift(frac_bits, prev_op)
        else:
            first_nonzero = True
            for i, digit in enumerate(csd[0]):
                if digit not in (-1, 0, 1):
                    raise ValueError("CSD representation can only contain -1, 0, and 1")
                if digit == 0:
                    continue

                exp = max_exp - i

                if first_nonzero:
                    # First non-zero digit initializes prev_op
                    first_nonzero = False
                    if exp == 0:
                        # No shift needed, just use in0 or negated in0
                        prev_op = in0 if digit == 1 else Negation(in0)
                    else:
                        # Need to shift (and possibly negate) in0
                        prev_op = Shift(-exp, in0)
                        if digit == -1:
                            prev_op = Negation(prev_op)
                else:
                    # Subsequent digits: add or subtract from accumulated result
                    prev_op = AddSub(
                        is_add=digit == 1,
                        in1_scale=max(0, -exp),
                        in0=prev_op,
                        in1=Shift(-exp, in0) if exp > 0 else in0,
                    )

        out0 <<= prev_op

        return SFG([in0], [out0])

    def _rewrite_Shift(self) -> "SFG":
        """Return a Shift and Add/Sub chain that implements the multiplication."""
        from b_asic.sfg import SFG  # noqa: PLC0415
        from b_asic.special_operations import Input, Output  # noqa: PLC0415

        csd = float_to_csd(self.value)

        in0 = Input()
        out0 = Output()
        prev_op = in0

        if self.value < 0:
            prev_op = Negation(prev_op)

        bits = len(csd[0])
        frac_bits = csd[1]
        max_exp = bits - 1 - frac_bits

        if len(csd[0]) == 1:
            prev_op = Shift(frac_bits, prev_op)
        else:
            for i, digit in enumerate(csd[0]):
                if digit not in (-1, 0, 1):
                    raise ValueError("CSD representation can only contain -1, 0, and 1")
                if digit == 0:
                    continue

                exp = max_exp - i
                if exp == 0:
                    continue

                shift = Shift(-exp, in0)
                if digit == 1:
                    prev_op = Addition(prev_op, shift)
                elif digit == -1:
                    prev_op = Subtraction(prev_op, shift)
        out0 <<= prev_op

        return SFG([in0], [out0])

    def _constant_propagation(self) -> "SFG | None":
        folded = super()._constant_propagation()
        if folded is not None:
            return folded
        if self.value == 0 or _zero_inputs(self):
            return _simplified_sfg(self, lambda inputs: Constant(0))
        if self.value == 1:
            return _simplified_sfg(self, lambda inputs: inputs[0])
        return None

    def _negation_propagation(
        self,
        *,
        direction: str = "forward",
        input_indices: set[int] | None = None,
        propagate: bool = False,
    ) -> bool:
        from b_asic._negation import move_backward, move_forward, negated_inputs  # noqa: PLC0415

        if type(self) is not ConstantMultiplication or not propagate:
            return False
        if direction == "forward":
            return move_forward(self, negated_inputs(self))
        return move_backward(self, {0})

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        """Build real and imaginary output pairs for this operation."""
        a, b = inputs[0].re, inputs[0].im
        c, d = self.value.real, self.value.imag
        if d == 0:
            return [
                _ComplexPair(ConstantMultiplication(c, a), ConstantMultiplication(c, b))
            ]
        if c == 0:
            return [
                _ComplexPair(
                    ConstantMultiplication(-d, b), ConstantMultiplication(d, a)
                )
            ]
        return [
            _ComplexPair(
                Subtraction(ConstantMultiplication(c, a), ConstantMultiplication(d, b)),
                Addition(ConstantMultiplication(d, a), ConstantMultiplication(c, b)),
            )
        ]


class MAD(AbstractOperation):
    r"""
    Multiply-add operation.

    Gives the result of multiplying the first input by the second input and
    then adding the third input.

    .. math:: y = x_0 \times x_1 + x_2

    Parameters
    ----------
    in0, in1, in2 : :class:`~b_asic.port.SignalSourceProvider`, optional
        The three signals to determine the multiply-add operation of.
    name : :data:`~b_asic.types.Name`, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency (delay from input to output in time units).
    latency_offsets : dict[str, int], optional
        Used if inputs have different arrival times or if the inputs should arrive
        after the operator has started. For example, ``{"in0": 0, "in1": 0, "in2": 2}``
        which corresponds to *in2*, i.e., the term to be added, arriving two time
        units later than *in0* and *in1*. If not provided and *latency* is provided,
        set to zero. Hence, the previous example can be written as ``{"in2": 2}``
        only.
    execution_time : int or None, default: 1
        Operation execution time (time units before operator can be reused).
    do_add : bool, default: True
        Whether to add *in2* to the product of *in0* and *in1*.
        If False, *in2* is ignored.

    See Also
    --------
    Multiplication
    Addition
    """

    __slots__ = (
        "_do_add",
        "_execution_time",
        "_in0",
        "_in1",
        "_in2",
        "_latency",
        "_latency_offsets",
        "_name",
    )
    _in0: SignalSourceProvider | None
    _in1: SignalSourceProvider | None
    _in2: SignalSourceProvider | None
    _name: Name
    _latency: int | None
    _latency_offsets: dict[str, int] | None
    _execution_time: int | None
    _do_add: bool

    is_swappable = True

    def __init__(
        self,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        in2: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
        do_add: bool = True,
    ) -> None:
        """Construct a MAD operation."""
        super().__init__(
            input_count=3,
            output_count=1,
            name=Name(name),
            input_sources=[in0, in1, in2],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.set_param("do_add", do_add)

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("mad")

    def _sympy(self, inputs, output_index, context):
        product = inputs[0] * inputs[1]
        return product + inputs[2] if self.do_add else product

    def _expr(self, recursive: bool = False) -> str:
        inputs = self._get_input_representations(recursive)
        if self.do_add:
            return f"{inputs[0]} * {inputs[1]} + {inputs[2]}"
        return f"{inputs[0]} * {inputs[1]}"

    def evaluate(self, a, b, c, data_type=None) -> Num:
        return a * b + c if self.do_add else a * b

    def _rewrite_MADS(self) -> "SFG":
        return _simplified_sfg(
            self,
            lambda inputs: MADS(
                is_add=True,
                in0=inputs[2],
                in1=inputs[0],
                in2=inputs[1],
                name=self.name,
                do_addsub=self.do_add,
            ),
        )

    @property
    def is_linear(self) -> bool:
        return (
            self.input(0).connected_source.operation.is_constant
            or self.input(1).connected_source.operation.is_constant
        )

    @property
    def do_add(self) -> bool:
        """Get whether the input to in2 is used when computing."""
        return self.param("do_add")

    @do_add.setter
    def do_add(self, do_add: bool) -> None:
        """Set whether the input to in2 is used when computing."""
        self.set_param("do_add", do_add)

    def swap_io(self, force: bool = False) -> None:
        self._input_ports = [
            self._input_ports[1],
            self._input_ports[0],
            self._input_ports[2],
        ]
        for i, p in enumerate(self._input_ports):
            p._index = i

    def _constant_propagation(self) -> "SFG | None":
        folded = super()._constant_propagation()
        if folded is not None:
            return folded
        zeros = _zero_inputs(self)
        if zeros & {0, 1}:
            if self.do_add:
                return _simplified_sfg(self, lambda inputs: inputs[2])
            return _simplified_sfg(self, lambda inputs: Constant(0))
        if 2 in zeros or not self.do_add:
            return _simplified_sfg(
                self,
                lambda inputs: Multiplication(inputs[0], inputs[1], name=self.name),
            )
        return None

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        """Build real and imaginary output pairs for this operation."""
        from b_asic.complex_conversion import _product  # noqa: PLC0415

        product = _product(
            inputs[0], inputs[1], kwargs.get("multiplication_method", "four")
        )
        if self.do_add:
            product = _ComplexPair(
                Addition(product.re, inputs[2].re),
                Addition(product.im, inputs[2].im),
            )
        return [product]


class MADS(AbstractOperation):
    __slots__ = (
        "_do_addsub",
        "_execution_time",
        "_in0",
        "_in1",
        "_in2",
        "_is_add",
        "_latency",
        "_latency_offsets",
        "_name",
    )
    _is_add: bool | None
    _in0: SignalSourceProvider | None
    _in1: SignalSourceProvider | None
    _in2: SignalSourceProvider | None
    _name: Name
    _latency: int | None
    _latency_offsets: dict[str, int] | None
    _execution_time: int | None
    _do_addsub: bool

    is_swappable = True

    def __init__(
        self,
        is_add: bool | None = True,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        in2: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
        do_addsub: bool = True,
    ) -> None:
        """Construct a MADS operation."""
        super().__init__(
            input_count=3,
            output_count=1,
            name=Name(name),
            input_sources=[in0, in1, in2],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.set_param("is_add", is_add)
        self.set_param("do_addsub", do_addsub)

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("mads")

    def _sympy(self, inputs, output_index, context):
        product = inputs[1] * inputs[2]
        if not self.is_add:
            product = -product
        return inputs[0] + product if self.do_addsub else product

    def _expr(self, recursive: bool = False) -> str:
        inputs = self._get_input_representations(recursive)
        op = "+" if self.is_add else "-"
        if self.do_addsub:
            return f"{inputs[0]} {op} {inputs[1]} * {inputs[2]}"
        return f"{inputs[0]} * {inputs[1]}"

    def evaluate(self, a, b, c, data_type=None) -> Num:
        if self.is_add:
            res = a + b * c if self.do_addsub else b * c
        else:
            res = a - b * c if self.do_addsub else -b * c
        return res

    @property
    def is_add(self) -> bool:
        """Get whether to add or subtract with the product."""
        return self.param("is_add")

    @is_add.setter
    def is_add(self, is_add: bool) -> None:
        """Set whether to add or subtract with the product."""
        self.set_param("is_add", is_add)

    @property
    def do_addsub(self) -> bool:
        """Get whether the input to in0 is used when computing."""
        return self.param("do_addsub")

    @do_addsub.setter
    def do_addsub(self, do_addsub: bool) -> None:
        """Set whether the input to in0 is used when computing."""
        self.set_param("do_addsub", do_addsub)

    @property
    def is_linear(self) -> bool:
        return (
            self.input(1).connected_source.operation.is_constant
            or self.input(2).connected_source.operation.is_constant
        )

    def swap_io(self, force: bool = False) -> None:
        self._input_ports = [
            self._input_ports[0],
            self._input_ports[2],
            self._input_ports[1],
        ]
        for i, p in enumerate(self._input_ports):
            p._index = i

    def _constant_propagation(self) -> "SFG | None":
        folded = super()._constant_propagation()
        if folded is not None:
            return folded
        zeros = _zero_inputs(self)
        if zeros & {1, 2}:
            if self.do_addsub:
                return _simplified_sfg(self, lambda inputs: inputs[0])
            return _simplified_sfg(self, lambda inputs: Constant(0))
        if 0 not in zeros and self.do_addsub:
            return None

        def build(inputs):
            product = Multiplication(inputs[1], inputs[2], name=self.name)
            return product if self.is_add else Negation(product)

        return _simplified_sfg(self, build)

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        """Build real and imaginary output pairs for this operation."""
        from b_asic.complex_conversion import _product  # noqa: PLC0415

        product = _product(
            inputs[1], inputs[2], kwargs.get("multiplication_method", "four")
        )
        if self.do_addsub:
            combine = Addition if self.is_add else Subtraction
            product = _ComplexPair(
                combine(inputs[0].re, product.re),
                combine(inputs[0].im, product.im),
            )
        elif not self.is_add:
            product = _ComplexPair(Negation(product.re), Negation(product.im))
        return [product]


class Reciprocal(_RealValuedOperation):
    r"""
    Reciprocal operation.

    Gives the reciprocal of its input.

    .. math:: y = \frac{1}{x}

    Parameters
    ----------
    in0 : :class:`~b_asic.port.SignalSourceProvider`, optional
        The signal to compute the reciprocal of.
    name : :data:`~b_asic.types.Name`, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency (delay from input to output in time units).
    latency_offsets : dict[str, int], optional
        Used if input arrives later than when the operator starts, e.g.,
        ``{"in0": 1}`` which corresponds to *in0* arriving one time unit after the
        operator starts. If not provided and *latency* is provided, set to zero.
    execution_time : int or None, default: 1
        Operation execution time (time units before operator can be reused).
    real_valued : bool or None, default: None
        Use only real input parts and assume a real result.

    See Also
    --------
    Division
    """

    __slots__ = ("_execution_time", "_in0", "_latency", "_latency_offsets", "_name")
    _in0: SignalSourceProvider | None
    _name: Name
    _latency: int | None
    _latency_offsets: dict[str, int] | None
    _execution_time: int | None

    def __init__(
        self,
        in0: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
        real_valued: bool | None = None,
    ) -> None:
        """Construct a Reciprocal operation."""
        super().__init__(
            input_count=1,
            output_count=1,
            name=Name(name),
            input_sources=[in0],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.real_valued = real_valued

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("rec")

    def _lean(self, inputs: Sequence[str], output_index: int = 0) -> str:
        return f"(1 / {inputs[0]})"

    def _sympy(self, inputs, output_index, context):
        return 1 / inputs[0]

    def _operation_str(self, input_ids: list[str]) -> str:
        return f"{self.graph_id} = 1 / {input_ids[0]}"

    def evaluate(self, a, data_type=None) -> Num | Self:
        if isinstance(a, SignalSourceProvider):
            return self.copy(in0=a)
        if self.real_valued:
            a = a.real
        return float("inf") if a == 0 else 1 / a

    def _rewrite_Division(self) -> "SFG":
        """Divide one by the input using the original real-valued mode."""
        return _simplified_sfg(
            self,
            lambda inputs: Division(
                Constant(1),
                inputs[0],
                real_valued=self.real_valued,
                name=self.name,
            ),
        )

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        """Build real and imaginary output pairs for this operation."""
        from b_asic.complex_conversion import _real_valued, _reciprocal  # noqa: PLC0415

        if self.real_valued:
            return _real_valued(self, inputs, sinks)
        return [_reciprocal(inputs[0])]


class ReciprocalSquareRoot(_RealValuedOperation):
    r"""
    Reciprocal square root operation.

    Gives the reciprocal of the square root of its input.

    .. math:: y = \frac{1}{\sqrt{x}}

    Parameters
    ----------
    in0 : :class:`~b_asic.port.SignalSourceProvider`, optional
        The signal to compute the reciprocal square root of.
    name : :data:`~b_asic.types.Name`, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency (delay from input to output in time units).
    latency_offsets : dict[str, int], optional
        Used if input arrives later than when the operator starts, e.g.,
        ``{"in0": 1}`` which corresponds to *in0* arriving one time unit after the
        operator starts. If not provided and *latency* is provided, set to zero.
    execution_time : int or None, default: 1
        Operation execution time (time units before operator can be reused).
    real_valued : bool or None, default: None
        Whether to use only the real part of a complex input. If False or None,
        use the full complex value. Real inputs are evaluated directly.
        When True, the real input part must be nonnegative.

    See Also
    --------
    SquareRoot
    Reciprocal
    """

    __slots__ = (
        "_execution_time",
        "_in0",
        "_latency",
        "_latency_offsets",
        "_name",
    )
    _in0: SignalSourceProvider | None
    _name: Name
    _latency: int | None
    _latency_offsets: dict[str, int] | None
    _execution_time: int | None

    def __init__(
        self,
        in0: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
        real_valued: bool | None = None,
    ) -> None:
        """Construct a ReciprocalSquareRoot operation."""
        super().__init__(
            input_count=1,
            output_count=1,
            name=Name(name),
            input_sources=[in0],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.real_valued = real_valued

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("recsqrt")

    def _sympy(self, inputs, output_index, context):
        return 1 / context.sp.sqrt(inputs[0])

    def _lean(self, inputs: Sequence[str], output_index: int = 0) -> str:
        return f"(1 / (Real.sqrt {inputs[0]}))"

    def evaluate(self, a, data_type=None) -> Num:
        if isinstance(a, numbers.Real):
            res = float("inf") if a == 0 else float(a) ** (-0.5)
        else:
            operand = complex(a).real if self.real_valued else complex(a)
            res = float("inf") if operand == 0 else operand ** (-0.5)
        return res

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        """Build real and imaginary output pairs for this operation."""
        from b_asic.complex_conversion import (  # noqa: PLC0415
            _real_valued,
            _reciprocal,
            _square_root,
        )

        if self.real_valued:
            return _real_valued(self, inputs, sinks)
        return [_reciprocal(_square_root(inputs[0]))]


class RightShift(AbstractOperation):
    r"""
    Arithmetic right-shift operation.

    Shifts the input to the right assuming a fixed-point representation, so
    a multiplication by a power of two.

    .. math:: y = x \gg \text{value} = 2^{-\text{value}}x \text{ where value} \geq 0

    Parameters
    ----------
    value : int
        Number of bits to shift right.
    in0 : :class:`~b_asic.port.SignalSourceProvider`, optional
        The signal to shift right.
    name : :data:`~b_asic.types.Name`, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency (delay from input to output in time units).
    latency_offsets : dict[str, int], optional
        Used if input arrives later than when the operator starts, e.g.,
        ``{"in0": 1}`` which corresponds to *in0* arriving one time unit after the
        operator starts. If not provided and *latency* is provided, set to zero.
    execution_time : int or None, default: 1
        Operation execution time (time units before operator can be reused).

    See Also
    --------
    LeftShift
    Shift
    """

    __slots__ = (
        "_execution_time",
        "_in0",
        "_latency",
        "_latency_offsets",
        "_name",
        "_value",
    )
    _value: Num
    _in0: SignalSourceProvider | None
    _name: Name
    _latency: int | None
    _latency_offsets: dict[str, int] | None
    _execution_time: int | None

    is_linear = True

    def __init__(
        self,
        value: int = 0,
        in0: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
    ) -> None:
        """Construct a RightShift operation with the given value."""
        super().__init__(
            input_count=1,
            output_count=1,
            name=Name(name),
            input_sources=[in0],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.value = value

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("rshift")

    def _sympy(self, inputs, output_index, context):
        return inputs[0] * context.sp.Integer(2) ** (-self.value)

    def _expr(self, recursive: bool = False) -> str:
        inputs = self._get_input_representations(recursive)
        return f"{inputs[0]} >> {self.value}"

    _join = _join_input_shift

    def evaluate(self, a, data_type=None) -> Num:
        if isinstance(a, (apy.APyFixed, apy.APyCFixed)):
            return a >> self.param("value")
        return a * 2 ** (-self.param("value"))

    @property
    def value(self) -> int:
        """Get the constant value of this operation."""
        return self.param("value")

    @value.setter
    def value(self, value: int) -> None:
        """Set the constant value of this operation."""
        if not isinstance(value, int):
            raise TypeError("value must be an int")
        if value < 0:
            raise ValueError("value must be non-negative")
        self.set_param("value", value)

    def _rewrite_Shift(self) -> "SFG":
        """Represent the right shift with a signed shift count."""
        return _simplified_sfg(
            self,
            lambda inputs: Shift(self.value, inputs[0], name=self.name),
        )

    def _constant_propagation(self) -> "SFG | None":
        folded = super()._constant_propagation()
        if folded is not None:
            return folded
        if _zero_inputs(self):
            return _simplified_sfg(self, lambda inputs: Constant(0))
        return None

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        """Build real and imaginary output pairs for this operation."""
        from b_asic.complex_conversion import _componentwise  # noqa: PLC0415

        return _componentwise(self, inputs, sinks)


class LeftShift(AbstractOperation):
    r"""
    Arithmetic left-shift operation.

    Shifts the input to the left assuming a fixed-point representation, so
    a multiplication by a power of two.

    .. math:: y = x \ll \text{value} = 2^{\text{value}}x \text{ where value} \geq 0

    Parameters
    ----------
    value : int
        Number of bits to shift left.
    in0 : :class:`~b_asic.port.SignalSourceProvider`, optional
        The signal to shift left.
    name : :data:`~b_asic.types.Name`, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency (delay from input to output in time units).
    latency_offsets : dict[str, int], optional
        Used if input arrives later than when the operator starts, e.g.,
        ``{"in0": 1}`` which corresponds to *in0* arriving one time unit after the
        operator starts. If not provided and *latency* is provided, set to zero.
    execution_time : int or None, default: 1
        Operation execution time (time units before operator can be reused).

    See Also
    --------
    RightShift
    Shift
    """

    __slots__ = (
        "_execution_time",
        "_in0",
        "_latency",
        "_latency_offsets",
        "_name",
        "_value",
    )
    _value: Num
    _in0: SignalSourceProvider | None
    _name: Name
    _latency: int | None
    _latency_offsets: dict[str, int] | None
    _execution_time: int | None

    is_linear = True

    def __init__(
        self,
        value: int = 0,
        in0: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
    ) -> None:
        """Construct a RightShift operation with the given value."""
        super().__init__(
            input_count=1,
            output_count=1,
            name=Name(name),
            input_sources=[in0],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.value = value

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("lshift")

    def _sympy(self, inputs, output_index, context):
        return inputs[0] * context.sp.Integer(2) ** self.value

    def _expr(self, recursive: bool = False) -> str:
        inputs = self._get_input_representations(recursive)
        return f"{inputs[0]} << {self.value}"

    _join = _join_input_shift

    def evaluate(self, a, data_type=None) -> Num:
        if isinstance(a, (apy.APyFixed, apy.APyCFixed)):
            res = a << self.param("value")
        else:
            res = a * 2 ** (self.param("value"))
        return res

    @property
    def value(self) -> int:
        """Get the constant value of this operation."""
        return self.param("value")

    @value.setter
    def value(self, value: int) -> None:
        """Set the constant value of this operation."""
        if not isinstance(value, int):
            raise TypeError("value must be an int")
        if value < 0:
            raise ValueError("value must be non-negative")
        self.set_param("value", value)

    def _rewrite_Shift(self) -> "SFG":
        """Represent the left shift with a signed shift count."""
        return _simplified_sfg(
            self,
            lambda inputs: Shift(-self.value, inputs[0], name=self.name),
        )

    def _constant_propagation(self) -> "SFG | None":
        folded = super()._constant_propagation()
        if folded is not None:
            return folded
        if _zero_inputs(self):
            return _simplified_sfg(self, lambda inputs: Constant(0))
        return None

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        """Build real and imaginary output pairs for this operation."""
        from b_asic.complex_conversion import _componentwise  # noqa: PLC0415

        return _componentwise(self, inputs, sinks)


class Shift(AbstractOperation):
    r"""
    Arithmetic shift operation.

    Shifts the input to the left or right assuming a fixed-point representation, so
    a multiplication by a power of two. A positive value shifts to the right.

    .. math:: y = x \gg \text{value} = 2^{-\text{value}}x

    Parameters
    ----------
    value : int
        Number of bits to shift. Positive *value* shifts to the right.
    in0 : :class:`~b_asic.port.SignalSourceProvider`, optional
        The signal to shift.
    name : :data:`~b_asic.types.Name`, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency (delay from input to output in time units).
    latency_offsets : dict[str, int], optional
        Used if input arrives later than when the operator starts, e.g.,
        ``{"in0": 1}`` which corresponds to *in0* arriving one time unit after the
        operator starts. If not provided and *latency* is provided, set to zero.
    execution_time : int or None, default: 1
        Operation execution time (time units before operator can be reused).

    See Also
    --------
    LeftShift
    RightShift
    """

    __slots__ = (
        "_execution_time",
        "_in0",
        "_latency",
        "_latency_offsets",
        "_name",
        "_value",
    )
    _value: Num
    _in0: SignalSourceProvider | None
    _name: Name
    _latency: int | None
    _latency_offsets: dict[str, int] | None
    _execution_time: int | None

    is_linear = True

    def __init__(
        self,
        value: int = 0,
        in0: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
    ) -> None:
        """Construct a Shift operation with the given value."""
        super().__init__(
            input_count=1,
            output_count=1,
            name=Name(name),
            input_sources=[in0],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.value = value

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("shift")

    def _sympy(self, inputs, output_index, context):
        return inputs[0] * context.sp.Integer(2) ** (-self.value)

    def _operation_str(self, input_ids: list[str]) -> str:
        if self.value >= 0:
            return f"{self.graph_id} = {input_ids[0]} << {self.value}"
        return f"{self.graph_id} = {input_ids[0]} >> {-self.value}"

    _join = _join_input_shift

    def evaluate(self, a, data_type=None) -> Num:
        if isinstance(a, (apy.APyFixed, apy.APyCFixed)):
            return a >> self.param("value")
        return a / 2 ** (self.param("value"))

    @property
    def value(self) -> int:
        """Get the constant value of this operation."""
        return self.param("value")

    @value.setter
    def value(self, value: int) -> None:
        """Set the constant value of this operation."""
        if not isinstance(value, int):
            raise TypeError("value must be an int")
        self.set_param("value", value)

    def _combine_Addition(self) -> "AddSub":
        return self._combine_addsub(Addition)

    def _combine_Subtraction(self) -> "AddSub":
        return self._combine_addsub(Subtraction)

    def _combine_AddSub(self) -> "AddSub":
        return self._combine_addsub(AddSub)

    def _combine_addsub(
        self, operation_type: type[Addition | Subtraction | AddSub]
    ) -> "AddSub":
        if len(self.output(0).signals) != 1:
            raise ValueError("Output of Shift must only connect to one operation")
        dest_port = self.output(0).signals[0].destination
        arithmetic = dest_port.operation
        if not isinstance(arithmetic, operation_type):
            raise TypeError(
                f"Output of Shift must connect to an {operation_type.__name__} operation"
            )
        if self.value < 0:
            raise ValueError("Left shifts must remain separate operations")
        scales = [arithmetic.in0_scale, arithmetic.in1_scale]
        scales[dest_port.index] += self.value
        sources = [port.connected_source for port in arithmetic.inputs]
        sources[dest_port.index] = self.input(0).connected_source
        return AddSub(
            is_add=arithmetic.is_add
            if isinstance(arithmetic, AddSub)
            else isinstance(arithmetic, Addition),
            in0=sources[0],
            in1=sources[1],
            name=arithmetic.name,
            latency_offsets=arithmetic.latency_offsets,
            execution_time=arithmetic.execution_time,
            mul_j=arithmetic.mul_j,
            in0_scale=scales[0],
            in1_scale=scales[1],
            out0_scale=arithmetic.out0_scale,
        )

    def _constant_propagation(self) -> "SFG | None":
        folded = super()._constant_propagation()
        if folded is not None:
            return folded
        if _zero_inputs(self):
            return _simplified_sfg(self, lambda inputs: Constant(0))
        return None

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        """Build real and imaginary output pairs for this operation."""
        from b_asic.complex_conversion import _componentwise  # noqa: PLC0415

        return _componentwise(self, inputs, sinks)
