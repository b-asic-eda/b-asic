"""Comparison and conditional replacement operations for signal flow graphs."""

import math
import operator
from collections.abc import Sequence
from enum import StrEnum
from typing import TYPE_CHECKING, Self, cast

from b_asic.core_operations import (
    Absolute,
    Addition,
    Constant,
    Min,
    Multiplication,
    Subtraction,
    _lean_literal,
    _RealValuedOperation,
    _simplified_sfg,
)
from b_asic.operation import AbstractOperation, _ComplexPair
from b_asic.port import SignalSourceProvider
from b_asic.signal_type import SignalType
from b_asic.types import Name, Num, TypeName

if TYPE_CHECKING:
    from b_asic.sfg import SFG
    from b_asic.utility_operations import Sink

__all__ = [
    "Comparison",
    "ComparisonType",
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
        # Equality is AND; inequality is OR. Reuse the known branch value.
        if self.comparison_type == ComparisonType.EQUAL:
            result = Select(real, imag, real)
        else:
            result = Select(real, real, imag)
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


class Select(AbstractOperation):
    """
    Select ``in0`` when condition is true, otherwise ``in1``.

    The condition uses boolean or integer storage; zero is false and nonzero is
    true. The two data inputs and output share one inferred logical type. Both
    data branches are evaluated and statically scheduled.

    SymPy and Lean export assume the condition comes from a Comparison or
    subclass, using Piecewise and an if expression, respectively.
    """

    _polymorphic_signal_types = frozenset()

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

    def _sympy(self, inputs, output_index, context):
        condition, when_true, when_false = inputs
        return context.sp.Piecewise((when_true, condition), (when_false, True))

    def _lean(self, inputs: Sequence[str], output_index: int = 0) -> str:
        condition, when_true, when_false = inputs
        return f"(if {condition} then {when_true} else {when_false})"

    def _signal_type_constraints(self):
        return [
            ((self.input(0),), {SignalType.BOOLEAN, SignalType.INTEGER}),
            ((self.input(1), self.input(2), self.output(0)), set(SignalType)),
        ]

    def evaluate(self, condition, a, b, data_type=None) -> Num | Self:
        if isinstance(condition, SignalSourceProvider):
            return cast(Self, self.copy(condition=condition, in0=a, in1=b))
        return a if condition else b

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        """Use the same scalar condition for both components of the data."""
        condition, a, b = inputs
        return [
            _ComplexPair(
                Select(condition.re, a.re, b.re, name=self.name),
                Select(condition.re, a.im, b.im, name=self.name),
            )
        ]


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

        if self.real_valued:
            return _real_valued(self, inputs, sinks)
        if not (math.isfinite(self.value.real) and math.isfinite(self.value.imag)):
            raise NotImplementedError(
                "Complex ReplaceZero conversion requires a finite replacement"
            )
        a, b = inputs[0].re, inputs[0].im

        def zero_indicator(component):
            # Bounding each component avoids underflow and infinity subtraction.
            # The numeric first operand also makes a NaN component nonzero.
            magnitude = Min(Constant(1), Absolute(component, real_valued=True))
            return Subtraction(ReplaceZero(1, magnitude, real_valued=True), magnitude)

        is_zero = Multiplication(zero_indicator(a), zero_indicator(b))
        return [
            _ComplexPair(
                Addition(a, Multiplication(Constant(self.value.real), is_zero)),
                Addition(b, Multiplication(Constant(self.value.imag), is_zero)),
            )
        ]
