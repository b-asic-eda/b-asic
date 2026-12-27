"""Single-bit logic gates and a configurable two-input Boolean operation."""

from enum import StrEnum
from typing import TYPE_CHECKING

from b_asic.core_operations import _simplified_sfg
from b_asic.operation import AbstractOperation
from b_asic.port import SignalSourceProvider
from b_asic.signal_type import SignalType
from b_asic.types import Name, TypeName
from b_asic.utility_operations import DontCare

if TYPE_CHECKING:
    from b_asic.sfg import SFG

__all__ = [
    "And",
    "AndNot",
    "Nand",
    "Nor",
    "Not",
    "NotAnd",
    "NotOr",
    "Or",
    "OrNot",
    "TwoInputBoolean",
    "TwoInputBooleanMode",
    "Xnor",
    "Xor",
]


class TwoInputBooleanMode(StrEnum):
    """
    All two-input Boolean functions in four-bit truth table order.

    Bit ``2*a + b`` gives the output for inputs ``a`` and ``b``.
    ``NOT`` inverts the first input; ``NOT_B`` inverts the second.
    """

    FALSE = "false"
    NOR = "nor"
    NOT_AND = "not_and"
    NOT = "not"
    AND_NOT = "and_not"
    NOT_B = "not_b"
    XOR = "xor"
    NAND = "nand"
    AND = "and"
    XNOR = "xnor"
    B = "b"
    NOT_OR = "not_or"
    A = "a"
    OR_NOT = "or_not"
    OR = "or"
    TRUE = "true"


_TABLES = {mode: i for i, mode in enumerate(TwoInputBooleanMode)}


class _BooleanOperation(AbstractOperation):
    """Boolean inputs and output never use the algorithm word length."""

    _polymorphic_signal_types = frozenset({SignalType.BOOLEAN})
    _quantize_outputs = False
    is_linear = False
    _mode: TwoInputBooleanMode

    @property
    def mode(self) -> TwoInputBooleanMode:
        """Boolean function implemented by this gate."""
        return self._mode

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName(cls.__name__.lower())

    @property
    def _boolean_truth_table(self) -> int:
        return _TABLES[self.mode]

    @property
    def is_swappable(self) -> bool:
        # Swapping operands exchanges only the 01 and 10 truth table entries.
        return (self._boolean_truth_table & 0b0110) in (0, 0b0110)

    def evaluate(self, a, b, data_type=None):
        if isinstance(a, SignalSourceProvider):
            return self.copy(in0=a, in1=b)
        index = 2 * int(a != 0) + int(b != 0)
        return bool(self._boolean_truth_table & (1 << index))

    def _sympy(self, inputs, output_index, context):
        sp = context.sp

        def predicate(value):
            return sp.Ne(value, 0) if isinstance(value, sp.Expr) else value

        a = predicate(inputs[0])
        b = predicate(inputs[1]) if len(inputs) == 2 else sp.false
        # Each pair of bits describes a unary function of b.
        choices = (sp.false, sp.Not(b), b, sp.true)
        table = self._boolean_truth_table
        return sp.ITE(a, choices[table >> 2], choices[table & 3])

    def _lean(self, inputs, output_index=0):
        a = inputs[0]
        b = inputs[1] if len(inputs) == 2 else "False"
        choices = ("False", f"(¬ {b})", b, "True")
        table = self._boolean_truth_table
        return f"(if {a} then {choices[table >> 2]} else {choices[table & 3]})"

    def _rewrite_TwoInputBoolean(self) -> "TwoInputBoolean | SFG":
        offsets = {
            key: value
            for key, value in self.latency_offsets.items()
            if value is not None
        }
        if self.input_count == 1 and "in0" in offsets:
            offsets["in1"] = offsets["in0"]

        def build(*inputs):
            return TwoInputBoolean(
                self.mode,
                *inputs,
                name=self.name,
                execution_time=self.execution_time,
                latency_offsets=offsets,
            )

        if self.input_count == 1:
            return _simplified_sfg(self, lambda inputs: build(inputs[0], DontCare()))
        return build()


class Not(_BooleanOperation):
    """Invert one Boolean input."""

    _mode = TwoInputBooleanMode.NOT

    def __init__(
        self,
        in0: SignalSourceProvider | None = None,
        name: Name = "",
        latency: int | None = None,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = None,
    ) -> None:
        super().__init__(
            1,
            1,
            name=name,
            input_sources=[in0],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )

    def evaluate(self, a, data_type=None):
        if isinstance(a, SignalSourceProvider):
            return self.copy(in0=a)
        return bool(a == 0)


class _BinaryGate(_BooleanOperation):
    """Two Boolean operands and one Boolean result."""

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
            2,
            1,
            name=name,
            input_sources=[in0, in1],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )


class And(_BinaryGate):
    """True when both inputs are true."""

    _mode = TwoInputBooleanMode.AND


class Or(_BinaryGate):
    """True when either input is true."""

    _mode = TwoInputBooleanMode.OR


class Xor(_BinaryGate):
    """True when the inputs differ."""

    _mode = TwoInputBooleanMode.XOR


class Nand(_BinaryGate):
    """False only when both inputs are true."""

    _mode = TwoInputBooleanMode.NAND


class Nor(_BinaryGate):
    """True only when both inputs are false."""

    _mode = TwoInputBooleanMode.NOR


class Xnor(_BinaryGate):
    """True when both inputs are equal."""

    _mode = TwoInputBooleanMode.XNOR


class AndNot(_BinaryGate):
    """Compute ``a and not b``."""

    _mode = TwoInputBooleanMode.AND_NOT


class NotAnd(_BinaryGate):
    """Compute ``(not a) and b``."""

    _mode = TwoInputBooleanMode.NOT_AND


class OrNot(_BinaryGate):
    """Compute ``a or not b``."""

    _mode = TwoInputBooleanMode.OR_NOT


class NotOr(_BinaryGate):
    """Compute ``(not a) or b``."""

    _mode = TwoInputBooleanMode.NOT_OR


class TwoInputBoolean(_BinaryGate):
    """
    Configurable Boolean gate with two physical inputs.

    ``mode`` accepts a :class:`TwoInputBooleanMode` or its string value.
    For example, ``TwoInputBoolean("and_not", a, b)`` computes ``a and not b``.
    ``TwoInputBoolean("not", a)`` attaches a DontCare to the unused input.
    Use ``graph.rewrite(TwoInputBoolean, [And, Or, Not])`` to share a PE.
    """

    def __init__(
        self,
        mode: TwoInputBooleanMode | str = TwoInputBooleanMode.AND,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        name: Name = "",
        latency: int | None = None,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = None,
    ) -> None:
        mode = TwoInputBooleanMode(mode)
        if (
            mode in (TwoInputBooleanMode.NOT, TwoInputBooleanMode.A)
            and in0 is not None
            and in1 is None
        ):
            in1 = DontCare()
        elif (
            mode in (TwoInputBooleanMode.NOT_B, TwoInputBooleanMode.B)
            and in1 is not None
            and in0 is None
        ):
            in0 = DontCare()
        super().__init__(in0, in1, name, latency, latency_offsets, execution_time)
        self.mode = mode

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("bool2")

    @property
    def mode(self) -> TwoInputBooleanMode:
        """Function implemented in this scheduled invocation."""
        return self.param("mode")

    @mode.setter
    def mode(self, mode: TwoInputBooleanMode | str) -> None:
        self.set_param("mode", TwoInputBooleanMode(mode))

    def inputs_required_for_output(self, output_index: int):
        indices = super().inputs_required_for_output(output_index)
        if self.mode in (TwoInputBooleanMode.FALSE, TwoInputBooleanMode.TRUE):
            return ()
        if self.mode in (TwoInputBooleanMode.NOT, TwoInputBooleanMode.A):
            return (0,)
        if self.mode in (TwoInputBooleanMode.NOT_B, TwoInputBooleanMode.B):
            return (1,)
        return indices
