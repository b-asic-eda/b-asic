"""Word-level sign and magnitude selection without floating-point IP."""

import io
from typing import TYPE_CHECKING

from b_asic.code_printer.util import bin_str
from b_asic.code_printer.vhdl import common, control
from b_asic.comparison_operations import ReplaceZero
from b_asic.data_type import NumRepresentation
from b_asic.quantization import OverflowMode
from b_asic.special_arithmetic_operations import (
    ConditionalNegation,
    JacobiPivot,
    ReplaceZeroWithIndicator,
)

if TYPE_CHECKING:
    from b_asic.architecture import ProcessingElement
    from b_asic.data_type import _VhdlDataType


OPERATIONS = (ConditionalNegation, JacobiPivot, ReplaceZero, ReplaceZeroWithIndicator)


def register_split(pe: "ProcessingElement") -> tuple[int, int]:
    """Place selection after all inputs and, if possible, before an output register."""
    op = pe.processes[0].operation
    first = min(op.input_latency_offsets)
    cycle = max(*op.input_latency_offsets, min(op.output_latency_offsets) - 1)
    return cycle - first, max(op.output_latency_offsets) - cycle


class GuardedWords:
    """Build scalar words, retaining the original bits on pass-through paths."""

    def __init__(self, dt: "_VhdlDataType") -> None:
        self.dt = dt
        self.floating = dt.num_repr == NumRepresentation.FLOATING_POINT
        self.msb = dt.bits - 1
        self.declarations = io.StringIO()
        self.code = io.StringIO()

    def word(self, name: str, expr: str) -> str:
        common.signal_declaration(self.declarations, name, self.dt.slv_type_str)
        common.write(self.code, 1, f"{name} <= {expr};")
        return name

    def delay(self, word: str, cycles: int) -> str:
        """Align staggered ports using only the non-shared pipeline stages."""
        if not cycles:
            return word
        common.synchronous_process_prologue(self.code)
        common.write(self.code, 3, "if en = '1' then")
        source = word
        for i in range(cycles):
            name = f"{word}_reg_{i}"
            common.signal_declaration(
                self.declarations, name, self.dt.slv_type_str, "(others => '0')"
            )
            common.write(self.code, 4, f"{name} <= {source};")
            source = name
        common.write(self.code, 3, "end if;")
        common.synchronous_process_epilogue(self.code)
        return source

    def zero(self, word: str) -> str:
        if self.floating:
            word = f"{word}({self.msb - 1} downto 0)"
        return f"unsigned({word}) = 0"

    def nan(self, word: str) -> str:
        m = self.dt.man_bits
        if not m:
            return "false"
        return (
            f'({word}({self.msb - 1} downto {m}) = b"{"1" * self.dt.exp_bits}" '
            f"and unsigned({word}({m - 1} downto 0)) /= 0)"
        )

    def saturate(self, expr: str, source: str) -> str:
        """Only negating the most negative signed word can overflow."""
        if self.dt.overflow_mode != OverflowMode.SATURATION:
            return expr
        high = 1 << self.msb
        return (
            f'b"{bin_str(high - 1, self.dt.bits)}" when '
            f'{source} = b"{bin_str(high, self.dt.bits)}" else {expr}'
        )

    def conditional_negation(self, value: str, sign: str) -> list[list[str]]:
        expr = value
        invalid = self.zero(sign)
        if self.floating:
            invalid = f"({invalid} or {self.nan(sign)})"
            expr = (
                f"({value}({self.msb}) xor {sign}({self.msb})) & "
                f"{value}({self.msb - 1} downto 0)"
            )
        elif self.dt.is_signed:
            negated = self.saturate(f"std_logic_vector(-signed({value}))", value)
            # Test the sign first so a positive control always passes the minimum.
            expr = f"{value} when {sign}({self.msb}) = '0' else {negated}"
        result = self.word(
            "selected_word",
            f"(others => '0') when zero_at_zero = '1' and {invalid} else {expr}",
        )
        return [[result]]

    def replace_zero(self, value: str, *, indicator_output: bool) -> list[list[str]]:
        condition = self.zero(value)
        if self.dt.is_complex:
            imag = self.word(
                "imag_word",
                f"(others => '0') when real_only = '1' else {self.dt.scalar_to_bits('op_0.im')}",
            )
            condition += f" and {self.zero(imag)}"
        common.signal_declaration(self.declarations, "is_zero", "std_logic")
        common.write(self.code, 1, f"is_zero <= '1' when {condition} else '0';")
        if not indicator_output:
            name = "value_real" if self.dt.is_complex else "value"
            result = [
                self.word(
                    "guarded_word",
                    f"std_logic_vector({name}) when is_zero = '1' else {value}",
                )
            ]
            if self.dt.is_complex:
                result.append(
                    self.word(
                        "guarded_imag",
                        "std_logic_vector(value_imag) when is_zero = '1' else imag_word",
                    )
                )
            return [result]
        one = f'b"{bin_str(control.constant_bits(1, self.dt), self.dt.bits)}"'
        result = [self.word("guarded_word", f"{one} when is_zero = '1' else {value}")]
        indicator = [
            self.word(
                "indicator_word",
                f"{one} when is_zero = '1' else (others => '0')",
            )
        ]
        if self.dt.is_complex:
            result.append(
                self.word(
                    "guarded_imag", "(others => '0') when is_zero = '1' else imag_word"
                )
            )
            indicator.append(self.word("indicator_imag", "(others => '0')"))
        return [result, indicator]

    def jacobi_pivot(self, value: str, pe: "ProcessingElement") -> list[list[str]]:
        magnitude = value
        if self.floating:
            magnitude = self.word(
                "magnitude", f"'0' & {value}({self.msb - 1} downto 0)"
            )
        elif self.dt.is_signed:
            # Interpret abs(minimum) as unsigned until after the comparison.
            magnitude = self.word(
                "magnitude", f"std_logic_vector(abs(signed({value})))"
            )
        active = magnitude
        if not self.floating and self.dt.is_signed:
            active = self.saturate(magnitude, value)
        retained = "(others => '0')"
        if any(p.operation.threshold != 0 for p in pe.processes):
            condition = f"unsigned({magnitude}) >= threshold"
            if self.floating:
                # The zero-threshold operation is unconditional, even for NaNs.
                condition = f"threshold = 0 or ({condition} and not {self.nan(value)})"
            common.signal_declaration(self.declarations, "pivot_active", "std_logic")
            common.write(
                self.code, 1, f"pivot_active <= '1' when {condition} else '0';"
            )
            retained = f"{value} when pivot_active = '0' and retain_small_pivots = '1' else {retained}"
            active = f"(others => '0') when pivot_active = '0' else {active}"
        return [
            [self.word("retained_word", retained)],
            [self.word("active_word", active)],
        ]

    def generate(
        self, pe: "ProcessingElement", split: tuple[int, int]
    ) -> tuple[list[list[str]], tuple[int, int]]:
        """Return the two-dimensional port/component words and remaining registers."""
        op = pe.processes[0].operation
        if self.dt.is_complex and not isinstance(
            op, (ReplaceZero, ReplaceZeroWithIndicator)
        ):
            raise ValueError(f"{type(op).__name__} does not support complex inputs")
        if any(p.operation.latency_offsets != op.latency_offsets for p in pe.processes):
            raise ValueError("Shared operations require matching latency offsets")
        if pe.output_count != op.output_count:
            raise ValueError("Guarded operations require distinct output ports")
        inputs, outputs = op.input_latency_offsets, op.output_latency_offsets
        pre = split[0] - (max(inputs) - min(inputs))
        post = split[1] - (max(outputs) - min(outputs))
        if min(pre, post) < 0:
            raise ValueError("Register split cannot align the specified port offsets")

        def operand(i: int, name: str) -> str:
            source = f"op_{op.input_port_mapping[i]}"
            if self.dt.is_complex:
                source += ".re"
            word = self.word(name, self.dt.scalar_to_bits(source))
            return self.delay(word, max(inputs) - inputs[i])

        value = operand(0, "value_word")
        if isinstance(op, ConditionalNegation):
            results = self.conditional_negation(value, operand(1, "control_word"))
        elif isinstance(op, JacobiPivot):
            results = self.jacobi_pivot(value, pe)
        else:
            results = self.replace_zero(
                value, indicator_output=isinstance(op, ReplaceZeroWithIndicator)
            )
        return [
            [self.delay(word, cycle - min(outputs)) for word in port]
            for port, cycle in zip(results, outputs, strict=True)
        ], (pre, post)
