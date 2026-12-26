"""Arithmetic, control and enabled-cycle timing for fixed-point Givens PEs."""

import math
import random

import pytest

from b_asic import ConstantGivensRotation, GivensRotation
from b_asic.code_printer import VhdlPrinter
from b_asic.data_type import DataType
from b_asic.quantization import OverflowMode, QuantizationMode
from test.unit.test_multiport_codegen import simulate
from test.unit.test_vhdl_control_stages import (
    generate_control,
    scheduled_rows,
    shared_pe,
)


@pytest.mark.parametrize("cls", [GivensRotation, ConstantGivensRotation])
@pytest.mark.parametrize("latency", [0, 1, 2, 4])
def test_givens_register_placement(cls, latency):
    pe = shared_pe([cls(latency=latency)])
    rtl = VhdlPrinter(dt=DataType((3, 5))).print_ProcessingElement(pe)
    assert rtl.count(" * ") == 4
    assert rtl.count("-- Quantization of") == 2
    assert rtl.count("-- Overflow handling of") == 2
    for term in ("xc", "ys", "yc", "xs"):
        assert (f"                rot_{term} <=" in rtl) == (latency >= 2)
    assert "    rot_sum <= resize(rot_xc," in rtl
    assert "    rot_diff <= resize(rot_yc," in rtl
    assert ("p_0_in_reg_0" in rtl) == (latency > 2)
    for port in range(2):
        assert (f"res_overflow_{port}_reg_0" in rtl) == (latency > 0)


@pytest.mark.parametrize("registered", [False, True])
@pytest.mark.parametrize("split", [(0, 3), (1, 2), (3, 0)])
def test_rotation_coefficient_stage(registered, split):
    pe = shared_pe(
        [ConstantGivensRotation(pair, latency=3) for pair in [(1, 0), (-0.5, 0.25)]]
    )
    table = pe.control_table
    assert table["cosine"].wl == table["sine"].wl == (2, 2)
    assert table["cosine"].values == {0: 1, 1: -0.5}
    assert table["sine"].values == {0: 0, 1: 0.25}
    rtl = generate_control(
        pe,
        VhdlPrinter(dt=DataType(8)),
        pipeline_pe_control=registered,
        pe_registers={"cgrot": split},
    )
    first = max(0, split[0] - 1) - int(registered)
    assert scheduled_rows(rtl).keys() == {first % 8, (first + 1) % 8}


def test_constant_angle():
    op = ConstantGivensRotation(angle=math.pi / 6, latency=2)
    pe = shared_pe([op])
    rtl = VhdlPrinter(dt=DataType((3, 5))).print_ProcessingElement(pe)
    for name, value in zip(("cosine", "sine"), op.value, strict=True):
        field = pe.control_table[name]
        assert field.get_static_value() == value
        bits = int(value * 2**field.frac_bits)
        assert (
            f'constant {name} : signed({field.bits - 1} downto 0) := "{bits:0{field.bits}b}";'
            in rtl
        )


@pytest.mark.vhdl
@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("complex_data", [False, True])
@pytest.mark.parametrize(
    ("latency", "signed", "package", "saturate", "frac", "skew"),
    [
        (0, True, False, False, 3, 0),
        (1, False, True, True, 3, 0),
        (2, True, True, True, 3, 0),
        (3, False, False, False, 3, 0),
        (4, True, False, True, 0, 0),
        (5, True, True, False, -1, 0),
        (2, True, False, False, 9, 0),
        (5, True, True, True, 3, 2),
        (2, True, False, False, 3, 2),
    ],
)
def test_givens_results(
    tmp_path, fixed, complex_data, latency, signed, package, saturate, frac, skew
):
    mode = (
        QuantizationMode.UNBIASED_MAGNITUDE_TRUNCATION
        if latency in (1, 3)
        else QuantizationMode.TRUNCATION
    )
    dt = DataType(
        (6 - frac, frac),
        is_complex=complex_data,
        is_signed=signed,
        overflow_mode=OverflowMode.SATURATION if saturate else OverflowMode.WRAPPING,
        quantization_mode=mode,
    )
    printer = VhdlPrinter(dt=dt, vhdl_2008=package)
    if fixed:
        ops = [
            ConstantGivensRotation(pair, latency=latency)
            for pair in [
                (1, 0),
                (0, -1),
                (-0.5, 0.25),
                (2, -3),
                (0.25, 0.25),
                (-1, 0),
                (0, 0),
                (0.5, -0.125),
            ]
        ]
    else:
        ops = [GivensRotation(latency=latency)]
    for op in ops:
        op.input(1).latency_offset = skew
    registered = fixed and latency >= 2
    rtl = printer.print_ProcessingElement(
        shared_pe(ops), pipeline_pe_control=registered
    )
    (tmp_path / "dut.vhdl").write_text(rtl)
    sources = ["dut.vhdl"]
    if complex_data:
        (tmp_path / "types.vhdl").write_text(printer.print_types())
        sources.insert(0, "types.vhdl")

    low, high = (-32, 31) if signed else (0, 63)
    rng = random.Random(12)

    def sample():
        re = rng.randint(low, high)
        return complex(re, rng.randint(low, high)) if complex_data else re

    # Work in raw LSBs. The first row distinguishes rounding the sum from
    # rounding its products; extrema exercise guard bits and cancellation.
    samples = [
        (3, 3, 2, 1),
        (low, low, low, low),
        (high, low, low, high),
        (high, high, high, high),
        (low, high, high, low),
    ]
    samples += [tuple(sample() for _ in range(4)) for _ in range(25)]

    def literal(value):
        return f'"{int(value) & 63:06b}"'

    def expected(value):
        raw = math.floor(value) if mode == QuantizationMode.TRUNCATION else int(value)
        return literal(max(low, min(high, raw)) if saturate else raw)

    statements = []
    tick = "clk <= '1' after 1 ns; wait for 2 ns; clk <= '0'; wait for 1 ns;"
    if registered:
        statements.extend(["rst <= '1';", tick, "rst <= '0';"])
    names = ["x", "y"] if fixed else ["x", "y", "c", "s"]
    for cycle in range(len(samples) + latency):
        statements.append(f"cnt <= to_unsigned({cycle % 8}, 3);")
        for i, name in enumerate(names):
            offset = ops[0].input(i).latency_offset
            value = samples[(cycle - offset) % len(samples)][i]
            word = (
                f"(re => {literal(value.real)}, im => {literal(value.imag)})"
                if complex_data
                else literal(value)
            )
            statements.append(f"{name} <= {word};")
        statements.append("wait for 1 ns;")
        t = cycle - latency
        if t >= 0:
            x, y, c, s = samples[t]
            op = ops[t % len(ops)]
            outputs = (
                op.evaluate(x, y)
                if fixed
                else op.evaluate(x, y, c * 2**-frac, s * 2**-frac)
            )
            for name, result in zip(("u", "v"), outputs, strict=True):
                for part in ("re", "im") if complex_data else ("re",):
                    signal = f"{name}.{part}" if complex_data else name
                    bits = printer._dt.scalar_to_bits(signal)
                    value = result.real if part == "re" else result.imag
                    statements.append(
                        f'assert {bits} = {expected(value)} report "sample {t} {signal}" severity failure;'
                    )
        if cycle % 5 == 3:
            statements.extend(["en <= '0';", tick])
        statements.extend(["en <= '1';", tick])
    simulate(
        tmp_path,
        sources,
        f"""
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
{"use ieee.fixed_pkg.all;" if package else ""}
{"use work.types.all;" if complex_data else ""}
entity tb is end;
architecture sim of tb is
    signal clk, en, rst : std_logic := '0';
    signal cnt : unsigned(2 downto 0) := (others => '0');
    signal x, y, c, s, u, v : {printer.type_str};
begin
    dut : entity work.shared_pe port map (clk, en, cnt, {", ".join(names)}, u, v{", rst" if registered else ""});
    process begin
        {chr(10).join(statements)}
        report "PASS"; wait;
    end process;
end;
""",
    )
