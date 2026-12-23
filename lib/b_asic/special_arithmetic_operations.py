"""Arithmetic operations that combine several functions on one processing element."""

from collections.abc import Sequence
from enum import StrEnum
from typing import TYPE_CHECKING

from numpy import abs as np_abs

from b_asic.core_operations import Absolute, _RealValuedOperation
from b_asic.operation import _ComplexPair
from b_asic.port import SignalSourceProvider
from b_asic.signal_type import SignalType
from b_asic.types import Name, Num, TypeName

if TYPE_CHECKING:
    from b_asic.utility_operations import Sink

__all__ = ["AbsNeg", "AbsNegMode"]


class AbsNegMode(StrEnum):
    """AbsNeg functions in processing-element control encoding order."""

    NEG = "neg"
    ABS = "abs"
    NEGABS = "negabs"


class AbsNeg(_RealValuedOperation):
    """
    Negation, absolute value, or negated absolute value on a shared PE.

    The mode is an operation parameter, not a signal input. Use
    ``graph.rewrite(AbsNeg, [Negation, Absolute])`` to make both operations
    eligible for assignment to the same processing element.

    Parameters
    ----------
    mode : {"neg", "abs", "negabs"}, default: "abs"
        Compute ``-x``, ``abs(x)``, or ``-abs(x)``, respectively.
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
        Use only the real part of the input if True.
    signal_type : SignalType, optional
        Constrain the input and output to algorithm or integer signals.
    """

    _polymorphic_signal_types = frozenset({SignalType.ALGORITHM, SignalType.INTEGER})

    def __init__(
        self,
        mode: AbsNegMode | str = AbsNegMode.ABS,
        in0: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = None,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = None,
        real_valued: bool | None = None,
        signal_type: SignalType | None = None,
    ) -> None:
        """Construct an AbsNeg operation."""
        super().__init__(
            input_count=1,
            output_count=1,
            name=name,
            input_sources=[in0],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.mode = mode
        self.real_valued = real_valued
        self.signal_type = signal_type

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("absneg")

    @property
    def mode(self) -> AbsNegMode:
        """The unary function performed by this operation."""
        return self.param("mode")

    @mode.setter
    def mode(self, value: AbsNegMode | str) -> None:
        self.set_param("mode", AbsNegMode(value))

    @property
    def is_linear(self) -> bool:
        return self.mode == "neg"

    def evaluate(self, a, data_type=None) -> Num:
        if self.real_valued:
            a = a.real
        if self.mode == "neg":
            return -a
        magnitude = np_abs(a)
        return magnitude if self.mode == "abs" else -magnitude

    def _expr(self, recursive: bool = False) -> str:
        (x,) = self._get_input_representations(recursive)
        if self.mode != "neg":
            x = f"abs({x})"
        return x if self.mode == "abs" else f"-{x}"

    def _lean(self, inputs: Sequence[str], output_index: int = 0) -> str:
        x = inputs[0] if self.mode == "neg" else f"(abs {inputs[0]})"
        return x if self.mode == "abs" else f"(-{x})"

    def _sympy(self, inputs, output_index, context):
        x = inputs[0] if self.mode == "neg" else context.sp.Abs(inputs[0])
        return x if self.mode == "abs" else -x

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        from b_asic.complex_conversion import _componentwise, _real_valued  # noqa: PLC0415

        if self.real_valued:
            return _real_valued(self, inputs, sinks)
        if self.mode == "neg":
            return _componentwise(self, inputs, sinks)
        (magnitude,) = Absolute()._complex_to_real(inputs, sinks, **kwargs)
        if self.mode == "negabs":
            return [_ComplexPair(AbsNeg("neg", magnitude.re), magnitude.im)]
        return [magnitude]
