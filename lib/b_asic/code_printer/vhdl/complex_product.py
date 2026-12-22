"""Pipelined complex products for fixed-point arithmetic and AMD floating-point IP."""

import io
from dataclasses import dataclass
from typing import TYPE_CHECKING

from b_asic.code_printer.vhdl import common
from b_asic.code_printer.vhdl.util import signed_type
from b_asic.core_operations import MAD, MADS
from b_asic.data_type import NumRepresentation
from b_asic.quantization import OverflowMode

if TYPE_CHECKING:
    from b_asic.architecture import ProcessingElement
    from b_asic.data_type import _VhdlDataType


@dataclass(frozen=True)
class ProductPipeline:
    """Physical cuts shared by the datapath and the accumulation control decoder."""

    method: str
    stages: frozenset[str]
    ports: tuple[int, ...]
    delays: tuple[int, ...]
    input_stages: int
    control_cycle: int


def plan_product(
    pe: "ProcessingElement", method: str | dict[str, str], pre: int, *, floating: bool
) -> ProductPipeline:
    """Spend the pre-register budget, leaving the requested output stages intact."""
    if isinstance(method, dict):
        method = method.get(pe.entity_name, "four")
    if method not in ("four", "three", "threealt"):
        raise ValueError('multiplication_method must be "four", "three", or "threealt"')

    # Normalize to left, right, optional accumulator (MAD uses x*y+z, MADS
    # uses z +/- x*y), then translate logical inputs to physical PE ports.
    order = {MAD: (0, 1, 2), MADS: (1, 2, 0)}.get(pe.operation_type, (0, 1))
    accumulate = len(order) == 3
    arrivals = {
        tuple((op.input_port_mapping[i], op.input_latency_offsets[i]) for i in order)
        for op in (p.operation for p in pe.processes)
    }
    if len(arrivals) != 1:
        raise ValueError(
            "Shared complex products require matching input mappings and offsets"
        )
    ports, offsets = zip(*arrivals.pop(), strict=True)
    end = min(offsets) + pre
    if max(offsets) > end:
        raise ValueError(
            "Complex product inputs must arrive before the output pipeline"
        )

    # Split the multipliers from their adders first. With more cycles, isolate
    # accumulation, pre-adders, the extra adder in 'three', and finally the cast.
    priority = ["products"]
    if accumulate:
        priority.append("combine")
    if method != "four":
        priority.append("preadd")
    if method == "three":
        priority.append("partial")
    if not floating and (not accumulate or offsets[2] < end):
        priority.append("result")
    stages = frozenset(priority[: end - max(offsets[:2])])
    start = end - len(stages)
    control_cycle = end - int("result" in stages)
    delays = [start - offset for offset in offsets[:2]]
    if accumulate:
        delays.append(control_cycle - offsets[2])
    # Common delays are cheaper to leave in the wrapper. Only delay the
    # accumulator until the cycle where its controls are consumed.
    common_delay = min(delays)
    return ProductPipeline(
        method,
        stages,
        ports,
        tuple(d - common_delay for d in delays),
        pre - common_delay,
        control_cycle,
    )


def _amd_binary(
    declarations: io.StringIO,
    code: io.StringIO,
    vector: str,
    name: str,
    lhs: str,
    op: str,
    rhs: str,
) -> str:
    """Instantiate a non-blocking AMD multiplier or add/subtract IP."""
    component = "fp_mul" if op == "*" else "fp_addsub"
    common.signal_declaration(declarations, name, vector)
    common.write(code, 1, f"u_{name} : {component}")
    common.write(code, 2, "port map (")
    common.write(code, 3, "aclk => clk,")
    common.write(code, 3, f"s_axis_a_tdata => {lhs},")
    common.write(code, 3, "s_axis_a_tvalid => en,")
    common.write(code, 3, f"s_axis_b_tdata => {rhs},")
    common.write(code, 3, "s_axis_b_tvalid => en,")
    if op != "*":
        common.write(code, 3, f's_axis_operation_tdata => "0000000{int(op == "-")}",')
        common.write(code, 3, "s_axis_operation_tvalid => en,")
    common.write(code, 3, f"m_axis_result_tdata => {name},")
    common.write(code, 3, "m_axis_result_tvalid => open")
    common.write(code, 2, ");")
    return name


def complex_product(
    declarations: io.StringIO,
    code: io.StringIO,
    dt: "_VhdlDataType",
    pipeline: ProductPipeline,
    *,
    subtract: bool = False,
    fp_addsub_latency: int = 0,
) -> tuple[int, int]:
    """Generate the selected network, balancing all paths across each cut."""
    registers = []
    method, stages = pipeline.method, pipeline.stages
    accumulate = len(pipeline.ports) == 3
    floating = dt.num_repr == NumRepresentation.FLOATING_POINT
    if type(fp_addsub_latency) is not int or fp_addsub_latency < 0:
        raise ValueError("fp_addsub_latency must be a non-negative integer")
    bits = dt.bits + int(not floating and not dt.is_signed)
    # Even unsigned components can produce negative differences. The widest
    # partial product is (a+b)*(c+d), with one extra bit on each factor.
    width = 2 * bits + (2 if method == "three" else 1)
    frac_bits = 0 if floating else dt.frac_bits
    frac = max(frac_bits, 2 * frac_bits)
    product_shift = frac - 2 * frac_bits
    acc_shift = frac - frac_bits
    # Align by extending, never discarding bits. Also leave room for every
    # output bit when the binary point lies to the left of the input word.
    result_bits = max(width + product_shift, bits + acc_shift) + int(accumulate)

    def word(name: str, size: int, expr: str, *, clocked: bool = False) -> str:
        common.signal_declaration(
            declarations,
            name,
            dt.slv_type_str if floating else signed_type(size),
            "(others => '0')" if clocked else None,
        )
        if clocked:
            registers.append(f"{name} <= {expr};")
        else:
            common.write(code, 1, f"{name} <= {expr};")
        return name

    def operand(index: int, part: str) -> str:
        source = f"op_{pipeline.ports[index]}.{part}"
        if dt.vhdl_2008:
            source = f"to_slv({source})"
        if floating:
            return source
        if not dt.is_signed:
            source = f"'0' & {source}"
        return f"signed({source})"

    def delay(name: str, size: int, source: str, count: int) -> str:
        for i in range(count):
            source = word(f"{name}_reg_{i}", size, source, clocked=True)
        return source

    common.write(code, 1, f"-- Complex multiplication: {method}")
    a, b, c, d = (
        delay(name, bits, operand(i, part), pipeline.delays[i])
        for i, pair in enumerate(("ab", "cd"))
        for name, part in zip(pair, ("re", "im"), strict=True)
    )

    def binary(name: str, lhs: str, op: str, rhs: str, stage: str) -> str:
        if floating:
            value = _amd_binary(declarations, code, dt.slv_type_str, name, lhs, op, rhs)
            return delay(name, bits, value, int(stage in stages))
        if stage == "preadd":
            lhs = f"resize({lhs}, {bits + 1})"
        expr = f"{lhs} {op} {rhs}"
        if op == "*":
            expr = f"resize({expr}, {width})"
        size = bits + 1 if stage == "preadd" else width
        return word(name, size, expr, clocked=stage in stages)

    # Match the decompositions in complex_conversion._product. Pipeline the
    # unmodified factors and parallel paths across exactly the same cuts.
    if method == "four":
        ac = binary("ac", a, "*", c, "products")
        bd = binary("bd", b, "*", d, "products")
        ad = binary("ad", a, "*", d, "products")
        bc = binary("bc", b, "*", c, "products")
        real = binary("product_re", ac, "-", bd, "combine")
        imag = binary("product_im", ad, "+", bc, "combine")
    else:
        ab = binary("sum_ab", a, "+", b, "preadd")
        cd = binary("sum_cd", c, "+", d, "preadd")
        bypass = int("preadd" in stages) + fp_addsub_latency
        a = delay("factor_a", bits, a, bypass)
        b = delay("factor_b", bits, b, bypass)
        if method == "threealt":
            diff = binary("diff_cd", c, "-", d, "preadd")
            d = delay("factor_d", bits, d, bypass)
            k1 = binary("k1", d, "*", ab, "products")
            k2 = binary("k2", a, "*", cd, "products")
            k3 = binary("k3", b, "*", diff, "products")
            real = binary("product_re", k2, "-", k1, "combine")
            imag = binary("product_im", k1, "+", k3, "combine")
        else:
            c = delay("factor_c", bits, c, bypass)
            d = delay("factor_d", bits, d, bypass)
            ac = binary("ac", a, "*", c, "products")
            bd = binary("bd", b, "*", d, "products")
            cross = binary("cross_product", ab, "*", cd, "products")
            total = binary("sum_ac_bd", ac, "+", bd, "partial")
            diff = binary("diff_ac_bd", ac, "-", bd, "partial")
            cross = delay(
                "cross", width, cross, int("partial" in stages) + fp_addsub_latency
            )
            imag = binary("product_im", cross, "-", total, "combine")
            real = delay(
                "product_re", width, diff, int("combine" in stages) + fp_addsub_latency
            )

    for part, product in (("re", real), ("im", imag)):
        if floating:
            word(f"res_arith_0_{part}", bits, product)
            continue
        value = f"resize({product}, {result_bits})"
        if product_shift:
            value = f"shift_left({value}, {product_shift})"
        if accumulate:
            source = delay(f"acc_{part}", bits, operand(2, part), pipeline.delays[2])
            acc = f"resize({source}, {result_bits})"
            if acc_shift:
                acc = f"shift_left({acc}, {acc_shift})"
            enable = "do_addsub" if subtract else "do_add"
            acc = word(
                f"accumulator_{part}",
                result_bits,
                f"{acc} when {enable} = '1' else (others => '0')",
            )
            value = (
                f"{acc} + {value} when is_add = '1' else {acc} - {value}"
                if subtract
                else f"{acc} + {value}"
            )
        # Conditional signal assignments are concurrent in pre-2008 VHDL.
        clamp = not dt.is_signed and dt.overflow_mode == OverflowMode.SATURATION
        if "result" in stages or clamp:
            value = word(f"result_{part}", result_bits, value)
        if clamp:
            value = (
                f"(others => '0') when {value}({result_bits - 1}) = '1' else {value}"
            )
            if "result" in stages:
                value = word(f"clamped_{part}", result_bits, value)
        word(f"res_arith_0_{part}", result_bits, value, clocked="result" in stages)

    if registers:
        common.synchronous_process_prologue(code)
        common.write(code, 3, "if en = '1' then")
        for assignment in registers:
            common.write(code, 4, assignment)
        common.write(code, 3, "end if;")
        common.synchronous_process_epilogue(code)
    return dt.wl if floating else (result_bits - frac, frac)
