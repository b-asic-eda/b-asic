"""Synthesizable real fixed-point reciprocal and reciprocal-square-root cores."""

from dataclasses import dataclass
from itertools import pairwise
from math import isqrt
from typing import TYPE_CHECKING, Literal

from b_asic.code_printer.vhdl.generators import GeneratedCore
from b_asic.core_operations import Reciprocal, ReciprocalSquareRoot
from b_asic.data_type import NumRepresentation, _VhdlDataType
from b_asic.quantization import OverflowMode, QuantizationMode

if TYPE_CHECKING:
    from b_asic.architecture import ProcessingElement


@dataclass(frozen=True)
class ReciprocalGenerator:
    """
    Generate either reciprocal operation in the PE's computation format.

    ``auto`` uses a full ROM up to ``lut_bits`` address bits (default 8),
    otherwise binary digit recurrence. ``lut`` enforces the same size limit;
    ``digit_recurrence`` never emits a ROM. At unit initiation interval the
    recurrence pipelines groups of digits. For longer execution times it
    reuses one group over multiple enabled clocks, within the PE's input
    register budget. Both implementations give the same quantized result.

    A zero operand, or a negative real reciprocal-square-root operand, maps
    to zero. Floating-point and complex formats require a different generator.
    """

    method: Literal["auto", "lut", "digit_recurrence"] = "auto"
    lut_bits: int = 8

    def __post_init__(self):
        if self.method not in ("auto", "lut", "digit_recurrence"):
            raise ValueError(f"Unknown reciprocal generator method: {self.method!r}")
        if type(self.lut_bits) is not int or self.lut_bits < 0:
            raise ValueError("lut_bits must be a non-negative integer")

    def __call__(
        self, pe: "ProcessingElement", dt: _VhdlDataType, input_registers: int
    ) -> GeneratedCore:
        if not issubclass(pe.operation_type, (Reciprocal, ReciprocalSquareRoot)):
            raise ValueError(
                "ReciprocalGenerator requires Reciprocal or ReciprocalSquareRoot"
            )
        if dt.num_repr != NumRepresentation.FIXED_POINT or dt.is_complex:
            raise ValueError("ReciprocalGenerator requires a real fixed-point format")
        root = issubclass(pe.operation_type, ReciprocalSquareRoot)
        if self.method == "lut" and dt.bits > self.lut_bits:
            raise ValueError(
                f"{dt.bits}-bit reciprocal LUT exceeds lut_bits={self.lut_bits}"
            )
        if self.method != "digit_recurrence" and dt.bits <= self.lut_bits:
            return _lookup(dt, root)
        return _digit_recurrence(pe, dt, root, input_registers)


def _half_lsb_exponent(frac: int, root: bool) -> int:
    # For encoded operand d, the result magnitude in half output LSBs is
    # 2**(2F+1)/|d|, or sqrt(2**(3F+2)/d) for reciprocal square root.
    return 3 * frac + 2 if root else 2 * frac + 1


def _lookup_word(dt: _VhdlDataType, raw: int, root: bool) -> int:
    if not raw or (root and raw < 0):
        return 0
    exp = _half_lsb_exponent(dt.frac_bits, root)
    numerator = 1 << max(0, exp)
    denominator = abs(raw) << max(0, -exp)
    h = numerator // denominator
    if root:
        h = isqrt(h)
    sticky = (h * h if root else h) * denominator != numerator
    half = h & 1
    magnitude = h >> 1
    value = -magnitude if raw < 0 else magnitude
    mode = dt.quantization_mode
    if mode in (QuantizationMode.ROUNDING, QuantizationMode.UNBIASED_ROUNDING):
        tie_up = raw > 0 if mode == QuantizationMode.ROUNDING else magnitude & 1
        if half and (sticky or tie_up):
            value += -1 if raw < 0 else 1
    elif mode not in (
        QuantizationMode.MAGNITUDE_TRUNCATION,
        QuantizationMode.UNBIASED_MAGNITUDE_TRUNCATION,
    ):
        discarded = half or sticky
        if raw < 0 and discarded:
            value -= 1
        if mode == QuantizationMode.JAMMING or (
            mode == QuantizationMode.UNBIASED_JAMMING and discarded
        ):
            value |= 1
    limit = 1 << (dt.bits - int(dt.is_signed))
    if dt.overflow_mode == OverflowMode.SATURATION:
        value = max(-limit if dt.is_signed else 0, min(limit - 1, value))
    return value % (1 << dt.bits)


def _lookup(dt: _VhdlDataType, root: bool) -> GeneratedCore:
    size = 1 << dt.bits
    words = []
    for address in range(size):
        raw = address - size if dt.is_signed and address >= size // 2 else address
        words.append(
            f'        {address} => "{_lookup_word(dt, raw, root):0{dt.bits}b}"'
        )
    decl = f"""    type reciprocal_rom_t is array (0 to {size - 1}) of {dt.slv_type_str};
    constant reciprocal_rom : reciprocal_rom_t := (
{",\n".join(words)}
    );
    signal res_overflow_0 : {dt.type_str};
"""
    word = f"reciprocal_rom(to_integer(unsigned({dt.scalar_to_bits('op_0')})))"
    return GeneratedCore(decl, f"    res_overflow_0 <= {dt.scalar_from_bits(word)};\n")


def _round_result(dt: _VhdlDataType) -> str:
    """Round a signed magnitude using guard and sticky, before overflow."""
    mode = dt.quantization_mode
    discarded = "(s.digits(0) = '1' or s.residue /= 0)"
    if mode in (QuantizationMode.ROUNDING, QuantizationMode.UNBIASED_ROUNDING):
        tie = "s.negative = '0'" if mode == QuantizationMode.ROUNDING else "v(0) = '1'"
        return f"""        if s.digits(0) = '1' and (s.residue /= 0 or {tie}) then
            if s.negative = '1' then v := v - 1; else v := v + 1; end if;
        end if;
"""
    if mode in (
        QuantizationMode.MAGNITUDE_TRUNCATION,
        QuantizationMode.UNBIASED_MAGNITUDE_TRUNCATION,
    ):
        return ""
    result = f"        if s.negative = '1' and {discarded} then v := v - 1; end if;\n"
    if mode == QuantizationMode.JAMMING:
        result += "        v(0) := '1';\n"
    elif mode == QuantizationMode.UNBIASED_JAMMING:
        result += f"        if {discarded} then v(0) := '1'; end if;\n"
    return result


def _fold_schedule(
    pe: "ProcessingElement", digits: int, input_registers: int
) -> tuple[int, int, list[int]]:
    """Return digits per pass, feedback cycles and scheduled launch cycles."""
    processes = pe.processes
    interval = min(p.execution_time for p in processes)
    if interval <= 1 or not input_registers or digits == 1:
        return digits, 0, []

    # Also respect the closest input arrivals on a shared PE, including
    # the gap across the schedule boundary.
    period = pe.schedule_time
    arrivals = sorted(
        (p.start_time + p.operation.input_latency_offsets[0]) % period
        for p in processes
    )
    gap = min(b - a for a, b in pairwise([*arrivals, arrivals[0] + period]))
    passes = min(interval, input_registers + 1, gap)
    if passes <= 1:
        return digits, 0, []

    # Round up the group size, then leave any unused registers in the wrapper.
    steps = (digits + passes - 1) // passes
    stages = (digits - 1) // steps
    delay = input_registers - stages
    return steps, stages, sorted((t + delay) % period for t in arrivals)


def _digit_recurrence(
    pe: "ProcessingElement", dt: _VhdlDataType, root: bool, input_registers: int
) -> GeneratedCore:
    exp = _half_lsb_exponent(dt.frac_bits, root)
    denominator_shift = max(0, -exp)
    numerator_bit = max(0, exp)
    stride = 2 if root else 1
    digits = numerator_bit // stride + 1
    first_digit = 1 << (numerator_bit % stride)
    steps, stages, launches = _fold_schedule(pe, digits, input_registers)
    if launches:
        # Pad the first pass with leading zeros so every pass uses exactly
        # the same static chain of digit steps. Only the launch injects unity.
        parameters = "launch : boolean"
        loop_range = f"{steps - 1} downto 0"
        inject = f"launch and i = {(digits - 1) % steps}"
    else:
        parameters = "hi, lo : natural"
        loop_range = "hi downto lo"
        inject = f"i = {digits - 1}"
    den_bits = dt.bits + denominator_shift
    # The residue never exceeds the numerator prefix. For square root the
    # trial also contains 4*d*q + d, with q the accepted root prefix.
    width = max(numerator_bit + 1, den_bits + (digits + 3 if root else 0))
    trial = "shift_left(s.product, 2) + s.den" if root else "s.den"
    product_field = "        product : work_word;\n" if root else ""
    product_zero = "product => (others => '0'), " if root else ""
    update_product = (
        "            s.product := shift_left(s.product, 1);\n" if root else ""
    )
    accept_product = "                s.product := s.product + s.den;\n" if root else ""
    result_width = max(digits + 1, dt.bits + 1)
    clip = ""
    if dt.overflow_mode == OverflowMode.SATURATION:
        limit = 1 << (dt.bits - int(dt.is_signed))
        low = -limit if dt.is_signed else 0
        mask = (1 << result_width) - 1
        clip = f"""        if v > signed'("{limit - 1:0{result_width}b}") then v := "{limit - 1:0{result_width}b}"; end if;
        if v < signed'("{low & mask:0{result_width}b}") then v := "{low & mask:0{result_width}b}"; end if;
"""
    decl = f"""    subtype work_word is unsigned({width - 1} downto 0);
    type reciprocal_state is record
        den, residue : work_word;
{product_field}        digits : unsigned({digits - 1} downto 0);
        negative : std_logic;
    end record;
    constant empty_state : reciprocal_state := ({product_zero}negative => '0', others => (others => '0'));
    function advance(arg : reciprocal_state; {parameters}) return reciprocal_state is
        variable s : reciprocal_state := arg;
        variable trial : work_word;
    begin
        for i in {loop_range} loop
            s.residue := shift_left(s.residue, {stride});
            if {inject} then s.residue := to_unsigned({first_digit}, {width}); end if;
            trial := {trial};
            s.digits := shift_left(s.digits, 1);
{update_product}            if s.residue >= trial then
                s.residue := s.residue - trial;
                s.digits(0) := '1';
{accept_product}            end if;
        end loop;
        return s;
    end function;
    function finish(s : reciprocal_state) return std_logic_vector is
        variable v : signed({result_width - 1} downto 0);
    begin
        if s.den = 0 then return std_logic_vector(to_unsigned(0, {dt.bits})); end if;
        v := signed(resize(shift_right(s.digits, 1), v'length));
        if s.negative = '1' then v := -v; end if;
{_round_result(dt)}{clip}        return std_logic_vector(v({dt.bits - 1} downto 0));
    end function;
    signal raw_operand : {dt.slv_type_str};
    signal initial_state : reciprocal_state := empty_state;
    signal res_overflow_0 : {dt.type_str};
"""
    body = f"    raw_operand <= {dt.scalar_to_bits('op_0')};\n"
    magnitude = "unsigned(raw_operand)"
    if dt.is_signed and not root:
        magnitude = "unsigned(abs(signed(raw_operand)))"
        body += f"    initial_state.negative <= raw_operand({dt.bits - 1});\n"
    den = f"shift_left(resize({magnitude}, {width}), {denominator_shift})"
    if dt.is_signed and root:
        den = f"(others => '0') when raw_operand({dt.bits - 1}) = '1' else {den}"
    body += f"    initial_state.den <= {den};\n"
    if launches:
        launch = " or ".join(f"schedule_cnt = {t}" for t in launches)
        decl += """    signal reciprocal_start : boolean;
    signal fold_input, fold_result : reciprocal_state;
    signal feedback : reciprocal_state := empty_state;
"""
        body += f"""    reciprocal_start <= {launch};
    fold_input <= initial_state when reciprocal_start else feedback;
    fold_result <= advance(fold_input, reciprocal_start);
    process(clk) begin
        if rising_edge(clk) then
            if en = '1' then feedback <= fold_result; end if;
        end if;
    end process;
    res_overflow_0 <= {dt.scalar_from_bits("finish(fold_result)")};
"""
        return GeneratedCore(decl, body, stages)

    stages = min(input_registers, digits - 1)
    source = "initial_state"
    for group in range(stages + 1):
        hi = digits - 1 - group * digits // (stages + 1)
        lo = digits - (group + 1) * digits // (stages + 1)
        expr = f"advance({source}, {hi}, {lo})"
        if group == stages:
            body += f"    res_overflow_0 <= {dt.scalar_from_bits(f'finish({expr})')};\n"
        else:
            source = f"reciprocal_stage_{group}"
            decl += f"    signal {source} : reciprocal_state := empty_state;\n"
            body += f"""    process(clk) begin
        if rising_edge(clk) then
            if en = '1' then {source} <= {expr}; end if;
        end if;
    end process;
"""
    return GeneratedCore(decl, body, stages)
