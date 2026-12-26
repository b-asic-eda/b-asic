"""Full-precision fixed-point Givens rotations."""

import io
from typing import TYPE_CHECKING

from b_asic.code_printer.vhdl import common
from b_asic.code_printer.vhdl.util import signed_type
from b_asic.core_operations import ConstantGivensRotation
from b_asic.quantization import OverflowMode

if TYPE_CHECKING:
    from b_asic.architecture import ProcessingElement
    from b_asic.data_type import _VhdlDataType


def multiplier_cycle(pe: "ProcessingElement", pre: int, is_complex: bool) -> int:
    """Locate the multipliers for both the control ROM and the datapath."""
    op = pe.processes[0].operation
    offsets = op.input_latency_offsets
    if any(p.operation.latency_offsets != op.latency_offsets for p in pe.processes):
        raise ValueError("Shared Givens rotations require matching latency offsets")
    if len(set(op.output_latency_offsets)) != 1:
        raise ValueError("Givens rotations require simultaneous outputs")
    end = min(offsets) + pre
    last_input = max(offsets)
    if last_input > end:
        raise ValueError("Givens inputs must arrive before the output pipeline")
    # First split products from sums. Complex coefficients add a second
    # level of adders to combine the real rotations.
    stages = 2 if is_complex and not isinstance(op, ConstantGivensRotation) else 1
    return max(last_input, end - stages)


def rotation(
    declarations: io.StringIO,
    code: io.StringIO,
    pe: "ProcessingElement",
    dt: "_VhdlDataType",
    pre: int,
) -> tuple[tuple[int, int], int]:
    """Emit signed intermediate words and return their format and stages used."""
    op = pe.processes[0].operation
    fixed = isinstance(op, ConstantGivensRotation)
    cycle = multiplier_cycle(pe, pre, dt.is_complex)
    offsets = op.input_latency_offsets
    stages = min(offsets) + pre - cycle
    last_input = max(offsets)
    wrapper_inputs = cycle - last_input
    # Differences are signed, even when both input words are unsigned.
    bits = dt.bits + int(not dt.is_signed)
    if fixed:
        coeff = pe.control_table["cosine"]
        coeff_bits, coeff_frac = coeff.bits, coeff.frac_bits
    else:
        coeff_bits, coeff_frac = bits, dt.frac_bits
    product_bits = bits + coeff_bits
    row_bits = product_bits + 1
    complex_coeff = dt.is_complex and not fixed
    shift = max(0, -coeff_frac)
    frac = dt.frac_bits + coeff_frac + shift
    # Negative fractional widths need a left shift. For a binary point
    # above the MSB, sign-extend enough to leave a full word after the cast.
    width = max(row_bits + int(complex_coeff) + shift, bits + frac - dt.frac_bits)
    registers = []

    def word(name: str, size: int, expr: str, clocked: bool = False) -> str:
        common.signal_declaration(
            declarations,
            name,
            signed_type(size),
            "(others => '0')" if clocked else None,
        )
        if clocked:
            registers.append(f"{name} <= {expr};")
        else:
            common.write(code, 1, f"{name} <= {expr};")
        return name

    def operand(index: int, part: str) -> str:
        source = f"op_{op.input_port_mapping[index]}"
        if part:
            source += f".{part}"
        value = dt.scalar_to_bits(source)
        if not dt.is_signed:
            value = f"'0' & {value}"
        value = f"signed({value})"
        for k in range(last_input - offsets[index]):
            value = word(f"operand_{index}{part}_reg_{k}", bits, value, True)
        return value

    parts = ("re", "im") if dt.is_complex else ("",)
    data = {part: (operand(0, part), operand(1, part)) for part in parts}
    coefficients = (
        {"": ("cosine", "sine")}
        if fixed
        else {part: (operand(2, part), operand(3, part)) for part in parts}
    )

    def rotate(data_part: str, coeff_part: str) -> tuple[str, str]:
        x, y = data[data_part]
        c, s = coefficients[coeff_part]
        prefix = f"rot_{data_part}{coeff_part}_" if data_part else "rot_"

        def product(name: str, a: str, b: str) -> str:
            return word(prefix + name, product_bits, f"{a} * {b}", stages >= 1)

        xc, ys = product("xc", x, c), product("ys", y, s)
        yc, xs = product("yc", y, c), product("xs", x, s)
        return (
            word(
                prefix + "sum",
                row_bits,
                f"resize({xc}, {row_bits}) + {ys}",
                stages >= 2,
            ),
            word(
                prefix + "diff",
                row_bits,
                f"resize({yc}, {row_bits}) - {xs}",
                stages >= 2,
            ),
        )

    if complex_coeff:
        rr, ii = rotate("re", "re"), rotate("im", "im")
        ri, ir = rotate("re", "im"), rotate("im", "re")
        rows = {
            "_re": [f"resize({rr[i]}, {width}) - {ii[i]}" for i in range(2)],
            "_im": [f"resize({ri[i]}, {width}) + {ir[i]}" for i in range(2)],
        }
    elif dt.is_complex:
        rows = {"_re": rotate("re", ""), "_im": rotate("im", "")}
    else:
        rows = {"": rotate("", "")}

    for part, pair in rows.items():
        for port, expr in zip(op.output_port_mapping, pair, strict=True):
            value = f"resize({expr}, {width})"
            if shift:
                value = f"shift_left({value}, {shift})"
            if not dt.is_signed and dt.overflow_mode == OverflowMode.SATURATION:
                raw = word(f"raw_{port}{part}", width, value)
                value = f"(others => '0') when {raw}({width - 1}) = '1' else {raw}"
            word(f"res_arith_rotation_{port}{part}", width, value)

    if registers:
        common.synchronous_process_prologue(code)
        common.write(code, 3, "if en = '1' then")
        for assignment in registers:
            common.write(code, 4, assignment)
        common.write(code, 3, "end if;")
        common.synchronous_process_epilogue(code)
    return (width - frac, frac), pre - wrapper_inputs
