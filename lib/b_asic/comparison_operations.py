"""Comparison and conditional replacement operations for signal flow graphs."""

import math
import operator
from collections.abc import Sequence
from enum import StrEnum
from typing import TYPE_CHECKING, Self, cast

from b_asic.boolean_operations import And, Or
from b_asic.core_operations import (
    Addition,
    Constant,
    Multiplication,
    _evaluate_literal,
    _lean_literal,
    _RealValuedOperation,
    _simplified_sfg,
)
from b_asic.operation import AbstractOperation, _ComplexPair
from b_asic.port import SignalSourceProvider
from b_asic.signal_type import SignalType, _literal_signal_types
from b_asic.types import Name, Num, TypeName

if TYPE_CHECKING:
    from b_asic.sfg import SFG
    from b_asic.utility_operations import Sink

__all__ = [
    "Comparison",
    "ComparisonType",
    "ConditionalSwap",
    "ConstantSelect",
    "ConstantSemiSelect",
    "Equal",
    "GreaterThan",
    "GreaterThanOrEqual",
    "LessThan",
    "LessThanOrEqual",
    "NotEqual",
    "ReplaceZero",
    "Select",
]


class ComparisonType(StrEnum):
    """The six comparison predicates accepted by :class:`Comparison`."""

    LESS_THAN = "<"
    LESS_THAN_OR_EQUAL = "<="
    GREATER_THAN = ">"
    GREATER_THAN_OR_EQUAL = ">="
    EQUAL = "=="
    NOT_EQUAL = "!="


_PREDICATES = {
    ComparisonType.LESS_THAN: operator.lt,
    ComparisonType.LESS_THAN_OR_EQUAL: operator.le,
    ComparisonType.GREATER_THAN: operator.gt,
    ComparisonType.GREATER_THAN_OR_EQUAL: operator.ge,
    ComparisonType.EQUAL: operator.eq,
    ComparisonType.NOT_EQUAL: operator.ne,
}


class Comparison(AbstractOperation):
    """
    Compare two values of the same logical type and produce a boolean.

    ``comparison_type`` accepts a :class:`ComparisonType` or its operator string
    (``"<"``, ``"<="``, ``">"``, ``">="``, ``"=="``, ``"!="``). Ordered comparisons
    require real algorithm data or integers. Equality also accepts booleans and
    complex algorithm data. NaNs follow the underlying numeric comparison rules.

    The optional input sources, name, latency, latency_offsets and execution_time
    follow the conventions of the other binary operations. Numeric representation
    settings never quantize the boolean output. The output uses boolean storage
    by default, or integer storage when required by its consumers (false is zero
    and true is one).

    Symbolic and Lean export retain the predicate for Select conditions and use
    0/1 indicators when the comparison is exposed as numerical data.
    """

    _polymorphic_signal_types = frozenset()

    def __init__(
        self,
        comparison_type: ComparisonType | str,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        name: Name = "",
        latency: int | None = None,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = None,
    ) -> None:
        super().__init__(
            2,
            1,
            name=name,
            input_sources=[in0, in1],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.comparison_type = comparison_type

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("cmp")

    def _sympy(self, inputs, output_index, context):
        predicate = {
            ComparisonType.LESS_THAN: context.sp.Lt,
            ComparisonType.LESS_THAN_OR_EQUAL: context.sp.Le,
            ComparisonType.GREATER_THAN: context.sp.Gt,
            ComparisonType.GREATER_THAN_OR_EQUAL: context.sp.Ge,
            ComparisonType.EQUAL: context.sp.Eq,
            ComparisonType.NOT_EQUAL: context.sp.Ne,
        }[self.comparison_type]
        return predicate(*inputs)

    def _lean(self, inputs: Sequence[str], output_index: int = 0) -> str:
        predicate = {
            ComparisonType.LESS_THAN: "<",
            ComparisonType.LESS_THAN_OR_EQUAL: "≤",
            ComparisonType.GREATER_THAN: ">",
            ComparisonType.GREATER_THAN_OR_EQUAL: "≥",
            ComparisonType.EQUAL: "=",
            ComparisonType.NOT_EQUAL: "≠",
        }[self.comparison_type]
        return f"({inputs[0]} {predicate} {inputs[1]})"

    @property
    def comparison_type(self) -> ComparisonType:
        """The comparison predicate."""
        return self.param("comparison_type")

    @comparison_type.setter
    def comparison_type(self, value: ComparisonType | str) -> None:
        self.set_param("comparison_type", ComparisonType(value))

    @property
    def is_swappable(self) -> bool:
        return self.comparison_type in (ComparisonType.EQUAL, ComparisonType.NOT_EQUAL)

    def _signal_type_constraints(self):
        choices = set(SignalType)
        if not self.is_swappable:
            choices.remove(SignalType.BOOLEAN)
        return [
            (tuple(self.inputs), choices),
            (tuple(self.outputs), {SignalType.BOOLEAN, SignalType.INTEGER}),
        ]

    def evaluate(self, a, b, data_type=None) -> bool | Self:
        if isinstance(a, SignalSourceProvider):
            return cast(Self, self.copy(in0=a, in1=b))
        if not self.is_swappable:
            # Native simulation represents even real inputs as complex doubles.
            if a.imag != 0 or b.imag != 0:
                raise ValueError("Ordered comparisons do not support complex values")
            a, b = a.real, b.real
        return bool(_PREDICATES[self.comparison_type](a, b))

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        """Compare both components for equality, producing a single predicate."""
        from b_asic.complex_conversion import _real_valued  # noqa: PLC0415

        if not self.is_swappable:
            # Ordered comparisons are defined only on real operands.
            return _real_valued(self, inputs, sinks)
        a, b = inputs
        real = cast(Comparison, self.copy(in0=a.re, in1=b.re))
        imag = cast(Comparison, self.copy(in0=a.im, in1=b.im))
        combine = And if self.comparison_type == ComparisonType.EQUAL else Or
        result = combine(real, imag)
        return [_ComplexPair(result, Constant(0))]


class _FixedComparison(Comparison):
    """Base for named comparisons with an immutable predicate."""

    _predicate: ComparisonType

    def __init__(
        self,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        name: Name = "",
        latency: int | None = None,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = None,
    ) -> None:
        super().__init__(
            self._predicate, in0, in1, name, latency, latency_offsets, execution_time
        )

    @Comparison.comparison_type.setter
    def comparison_type(self, value: ComparisonType | str) -> None:
        if ComparisonType(value) != self._predicate:
            raise ValueError(f"{type(self).__name__} has a fixed comparison predicate")
        self.set_param("comparison_type", self._predicate)

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName(
            {
                "<": "lt",
                "<=": "le",
                ">": "gt",
                ">=": "ge",
                "==": "eq",
                "!=": "ne",
            }[cls._predicate]
        )


class LessThan(_FixedComparison):
    """Return whether the first input is less than the second."""

    _predicate = ComparisonType.LESS_THAN


class LessThanOrEqual(_FixedComparison):
    """Return whether the first input is less than or equal to the second."""

    _predicate = ComparisonType.LESS_THAN_OR_EQUAL


class GreaterThan(_FixedComparison):
    """Return whether the first input is greater than the second."""

    _predicate = ComparisonType.GREATER_THAN


class GreaterThanOrEqual(_FixedComparison):
    """Return whether the first input is greater than or equal to the second."""

    _predicate = ComparisonType.GREATER_THAN_OR_EQUAL


class Equal(_FixedComparison):
    """Return whether the inputs are equal, including complex values."""

    _predicate = ComparisonType.EQUAL


class NotEqual(_FixedComparison):
    """Return whether the inputs differ, including complex values."""

    _predicate = ComparisonType.NOT_EQUAL


class _Selector(AbstractOperation):
    """Keep scalar control separate from the common data path."""

    _polymorphic_signal_types = frozenset()
    _constant_parameters: tuple[str, ...] = ()

    def _signal_type_constraints(self):
        choices = set(SignalType) if self.signal_type is None else {self.signal_type}
        for name in self._constant_parameters:
            choices &= _literal_signal_types(self.param(name))
        return [
            ((self.input(0),), {SignalType.BOOLEAN}),
            ((*self.inputs[1:], *self.outputs), choices),
        ]

    def _branches(self, inputs, output_index, literal):
        """Return the true and false alternatives for one output."""
        return inputs[1], inputs[2]

    def _as_select(self, inputs, output_index=0) -> "Select":
        """Materialize one output with its literals on ordinary data ports."""

        def literal(value):
            return Constant(value, signal_type=self.signal_type)

        yes, no = self._branches(inputs, output_index, literal)
        return Select(inputs[0], yes, no, name=self.name)

    def _constant_propagation(self) -> "SFG | None":
        folded = super()._constant_propagation()
        if folded is not None or self.output_count != 1:
            return folded
        constants = {
            port.index: source.operation
            for port in self.inputs[1:]
            if (source := port.connected_source) is not None
            and isinstance(source.operation, Constant)
        }
        if not constants:
            return None

        # A removed constant may be the only constraint on the data type.
        _, (kind,) = self._folding_port_types()

        def build(inputs):
            branches = [constants.get(i, port) for i, port in enumerate(inputs)]
            yes, no = self._branches(branches, 0, Constant)
            return _select_data(inputs[0], yes, no, name=self.name, signal_type=kind)

        return _simplified_sfg(self, build)

    def _sympy(self, inputs, output_index, context):
        yes, no = self._branches(inputs, output_index, context.number)
        return context.sp.Piecewise((yes, inputs[0]), (no, True))

    def _lean(self, inputs: Sequence[str], output_index: int = 0) -> str:
        yes, no = self._branches(inputs, output_index, _lean_literal)
        return f"(if {inputs[0]} then {yes} else {no})"

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        """Route both components with the same scalar condition."""
        parts = []
        for index, component in enumerate(("real", "imag")):
            op = cast(Self, self.copy(condition=inputs[0].re))
            for name in self._constant_parameters:
                op.set_param(name, getattr(self.param(name), component))
            for port, pair in zip(op.inputs[1:], inputs[1:], strict=True):
                port.connect(pair[index])
            parts.append(op.outputs)
        return [_ComplexPair(re, im) for re, im in zip(*parts, strict=True)]


class Select(_Selector):
    """
    Select ``in0`` when condition is true, otherwise ``in1``.

    The condition is boolean. The two data inputs and output share one
    inferred logical type. Both data branches are evaluated and statically
    scheduled.

    SymPy and Lean export accept comparisons and Boolean gates as conditions,
    using Piecewise and an if expression, respectively.
    """

    def __init__(
        self,
        condition: SignalSourceProvider | None = None,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        name: Name = "",
        latency: int | None = None,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = None,
    ) -> None:
        super().__init__(
            3,
            1,
            name=name,
            input_sources=[condition, in0, in1],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("select")

    def evaluate(self, condition, a, b, data_type=None) -> Num | Self:
        if isinstance(condition, SignalSourceProvider):
            return cast(Self, self.copy(condition=condition, in0=a, in1=b))
        return a if condition != 0 else b

    def _rewrite_ConditionalSwap(self) -> "SFG":
        """Use the second swap output, which carries in0 when true."""
        from b_asic.utility_operations import Sink  # noqa: PLC0415

        def build(inputs):
            unused, selected = ConditionalSwap(*inputs, name=self.name).outputs
            Sink(unused)
            return selected

        return _simplified_sfg(self, build)


class ConstantSelect(_Selector):
    """
    Return ``value0`` for true and ``value1`` for false.

    The only input is the boolean condition. The constants are
    parameters, not scheduled inputs. The output type is inferred from the
    literals and consumers unless constrained by ``signal_type``.
    """

    _constant_parameters = ("value0", "value1")
    _polymorphic_signal_types = frozenset(SignalType)

    def __init__(
        self,
        value0: Num = 1,
        value1: Num = 0,
        condition: SignalSourceProvider | None = None,
        name: Name = "",
        latency: int | None = None,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = None,
        signal_type: SignalType | None = None,
    ) -> None:
        super().__init__(
            1,
            1,
            name=name,
            input_sources=[condition],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.set_param("value0", value0)
        self.set_param("value1", value1)
        self.signal_type = signal_type

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("cselect")

    @property
    def value0(self) -> Num:
        """Value selected when the condition is nonzero."""
        return self.param("value0")

    @property
    def value1(self) -> Num:
        """Value selected when the condition is zero."""
        return self.param("value1")

    def _branches(self, inputs, output_index, literal):
        return literal(self.value0), literal(self.value1)

    def evaluate(self, condition, data_type=None) -> Num | Select:
        if isinstance(condition, SignalSourceProvider):
            return self._as_select((condition,))
        value = self.value0 if condition != 0 else self.value1
        return _evaluate_literal(self, value, data_type)


class ConstantSemiSelect(_Selector):
    """
    Select between the parameter ``value`` and the input ``in0``.

    Input port 0 is the boolean condition; port 1 carries data.
    By default true selects the constant. Set ``constant_on_true=False``
    to select the constant on false instead.
    """

    _constant_parameters = ("value",)
    _polymorphic_signal_types = frozenset(SignalType)

    def __init__(
        self,
        value: Num = 0,
        condition: SignalSourceProvider | None = None,
        in0: SignalSourceProvider | None = None,
        *,
        constant_on_true: bool = True,
        name: Name = "",
        latency: int | None = None,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = None,
        signal_type: SignalType | None = None,
    ) -> None:
        super().__init__(
            2,
            1,
            name=name,
            input_sources=[condition, in0],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        if not isinstance(constant_on_true, bool):
            raise TypeError("constant_on_true must be a bool")
        self.set_param("value", value)
        self.set_param("constant_on_true", constant_on_true)
        self.signal_type = signal_type

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("csemiselect")

    @property
    def value(self) -> Num:
        """Constant data branch."""
        return self.param("value")

    @property
    def constant_on_true(self) -> bool:
        """Whether a nonzero condition selects the constant."""
        return self.param("constant_on_true")

    def _branches(self, inputs, output_index, literal):
        value = literal(self.value)
        return (value, inputs[1]) if self.constant_on_true else (inputs[1], value)

    def evaluate(self, condition, a, data_type=None) -> Num | Select:
        if isinstance(condition, SignalSourceProvider):
            return self._as_select((condition, a))
        if (condition != 0) == self.constant_on_true:
            return _evaluate_literal(self, self.value, data_type)
        return a


class ConditionalSwap(_Selector):
    """
    Exchange ``in0`` and ``in1`` when the boolean condition is true.

    Output ports 0 and 1 retain the input order when the condition is false.
    Both data inputs and both outputs share one inferred logical type.
    """

    def __init__(
        self,
        condition: SignalSourceProvider | None = None,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        name: Name = "",
        latency: int | None = None,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = None,
    ) -> None:
        super().__init__(
            3,
            2,
            name=name,
            input_sources=[condition, in0, in1],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("cswap")

    def _branches(self, inputs, output_index, literal):
        return inputs[2 - output_index], inputs[1 + output_index]

    def evaluate(self, condition, a, b, data_type=None):
        if isinstance(condition, SignalSourceProvider):
            inputs = (condition, a, b)
            return self._as_select(inputs, 0), self._as_select(inputs, 1)
        return (b, a) if condition != 0 else (a, b)

    def _rewrite_Select(self) -> "SFG":
        """Expand both outputs into selectors with opposite data ordering."""
        return self.to_sfg()


def _select_data(active, yes, no, *, name="", signal_type=None):
    """Keep literal branches in the selector rather than on scheduled ports."""
    if isinstance(yes, Constant) and isinstance(no, Constant):
        return ConstantSelect(
            yes.value,
            no.value,
            active,
            name=name,
            signal_type=signal_type or yes.signal_type,
        )
    if isinstance(yes, Constant) or isinstance(no, Constant):
        on_true = isinstance(yes, Constant)
        literal, data = (yes, no) if on_true else (no, yes)
        return ConstantSemiSelect(
            literal.value,
            active,
            data,
            constant_on_true=on_true,
            name=name,
            signal_type=signal_type,
        )
    return Select(active, yes, no, name=name)


class ReplaceZero(_RealValuedOperation):
    r"""
    Replace an exactly zero input with a constant.

    .. math::

        y = \begin{cases} \text{value}, & x_0 = 0, \\ x_0, & x_0 \ne 0. \end{cases}

    Both signed zeros compare equal to zero. No tolerance is used. Complex
    inputs are zero only when both their real and imaginary parts are zero.
    Complex-to-real conversion requires a finite replacement unless
    ``real_valued=True``.

    Parameters
    ----------
    value : Number, default: 1
        Replacement constant, following the constant-first convention of
        :class:`~b_asic.core_operations.ConstantMultiplication`.
    in0 : SignalSourceProvider, optional
        Input signal.
    name : Name, optional
        Operation name.
    latency : int, optional
        Operation latency.
    latency_offsets : dict[str, int], optional
        Input and output latency offsets.
    execution_time : int, optional
        Time before the operation can be reused.
    real_valued : bool or None, default: None
        Use only the real input part. The replacement must then be real.
    """

    def __init__(
        self,
        value: Num = 1,
        in0: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = None,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = None,
        real_valued: bool | None = None,
    ) -> None:
        """Construct a ReplaceZero operation."""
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
        self.value = value

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("replacezero")

    def _sympy(self, inputs, output_index, context):
        value = self.value.real if self.real_valued else self.value
        return context.sp.Piecewise(
            (context.number(value), context.sp.Eq(inputs[0], 0)),
            (inputs[0], True),
        )

    def _lean(self, inputs: Sequence[str], output_index: int = 0) -> str:
        value = self.value.real if self.real_valued else self.value
        return f"(if {inputs[0]} = (0 : Real) then {_lean_literal(value)} else {inputs[0]})"

    @property
    def value(self) -> Num:
        """Get the replacement constant."""
        return self.param("value")

    @value.setter
    def value(self, value: Num) -> None:
        """Set the replacement constant."""
        if self.real_valued and value.imag != 0:
            raise ValueError("real_valued ReplaceZero requires a real replacement")
        self.set_param("value", value)

    def evaluate(self, a, data_type=None) -> Num | Self:
        if isinstance(a, SignalSourceProvider):
            return self.copy(in0=a)
        if self.real_valued:
            a = a.real
        value = self.value.real if self.real_valued else self.value
        return value if a == 0 else a

    def _rewrite_Select(self) -> "SFG":
        """Select the replacement constant exactly when the input is zero."""

        def build(inputs):
            x = self._rewrite_input(inputs[0])
            value = self.value.real if self.real_valued else self.value
            return Select(
                Equal(x, Constant(0)),
                Constant(value),
                x,
                name=self.name,
            )

        return _simplified_sfg(self, build)

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        """Preserve the joint zero test when splitting a complex input."""
        from b_asic.complex_conversion import _real_valued  # noqa: PLC0415
        from b_asic.special_arithmetic_operations import (  # noqa: PLC0415
            ReplaceZeroWithIndicator,
        )

        if self.real_valued:
            return _real_valued(self, inputs, sinks)
        if not (math.isfinite(self.value.real) and math.isfinite(self.value.imag)):
            raise NotImplementedError(
                "Complex ReplaceZero conversion requires a finite replacement"
            )
        a, b = inputs[0].re, inputs[0].im

        def zero_indicator(component):
            return ReplaceZeroWithIndicator(component, real_valued=True).output(1)

        is_zero = Multiplication(zero_indicator(a), zero_indicator(b))
        return [
            _ComplexPair(
                Addition(a, Multiplication(Constant(self.value.real), is_zero)),
                Addition(b, Multiplication(Constant(self.value.imag), is_zero)),
            )
        ]
