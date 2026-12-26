"""Real multiply-add data, control and latency checks."""

import pytest

from b_asic import MAD
from b_asic.code_printer import VhdlPrinter
from b_asic.data_type import DataType, NumRepresentation
from b_asic.quantization import OverflowMode
from test.unit.test_multiport_codegen import simulate
from test.unit.test_vhdl_control_stages import generate_control, shared_pe
from test.unit.test_vhdl_floating_point import amd_model, hex_float


def test_mad_insufficient_alignment_registers():
    pe = shared_pe([MAD(latency=3, latency_offsets={"in2": 2})])
    with pytest.raises(ValueError, match="MAD inputs"):
        VhdlPrinter(dt=DataType(8)).print_ProcessingElement(
            pe, pe_registers={"shared_pe": (1, 2)}
        )


@pytest.mark.vhdl
@pytest.mark.parametrize("package", [False, True])
@pytest.mark.parametrize("format_name", ["signed", "unsigned", "float"])
@pytest.mark.parametrize(("latency", "offset"), [(0, 0), (3, 1), (2, 2)])
def test_real_mad(tmp_path, package, format_name, latency, offset):
    floating = format_name == "float"
    signed = format_name == "signed"
    dt = (
        DataType((8, 23), num_repr=NumRepresentation.FLOATING_POINT)
        if floating
        else DataType((3, 3), is_signed=signed, overflow_mode=OverflowMode.SATURATION)
    )
    printer = VhdlPrinter(dt=dt, vhdl_2008=package)
    pe = shared_pe(
        [
            MAD(do_add=bool(i % 2), latency=latency, latency_offsets={"in2": offset})
            for i in range(8)
        ]
    )
    options = {"fp_backend": {"shared_pe": "amd"}} if floating else {}
    rtl = generate_control(pe, printer, pipeline_pe_control=bool(latency), **options)
    sources = []
    if floating:
        (tmp_path / "ip.vhdl").write_text(amd_model("fp_fma"))
        sources.append("ip.vhdl")
    (tmp_path / "dut.vhdl").write_text(rtl)
    sources.append("dut.vhdl")

    def literal(value):
        if floating:
            return f'x"{hex_float(value / 8)}"'
        return f'"{value & 63:06b}"'

    # Raw Q3.3 words. In slot 1 the signed product overflows on its own,
    # but adding -31 before saturation brings the result back into range.
    low, high = (-32, 31) if signed else (0, 63)
    samples = [
        (3, 5, 23),
        (20, 16, low + 1),
        (high, high, 1),
        (3, 7, 9),
        (low, 7, high),
        (low, high, 3),
        (0, 2, 7),
        (high, 4, high),
    ]
    statements = []
    for cycle in range(len(samples) + latency):
        x, y, _ = samples[cycle % 8]
        z = samples[(cycle - offset) % 8][2]
        statements.extend(
            [
                f"cnt <= to_unsigned({cycle % 8}, 3);",
                f"x <= {literal(x)}; y <= {literal(y)}; z <= {literal(z)};",
                "wait for 1 ns;",
            ]
        )
        t = cycle - latency
        if t >= 0:
            a, b, c = samples[t]
            total = a * b + (8 * c if t % 2 else 0)
            expected = total / 8 if floating else max(low, min(high, total // 8))
            result = printer._dt.scalar_to_bits("result")
            statements.append(
                f'assert {result} = {literal(expected)} report "sample {t}" severity failure;'
            )
        if cycle == 3:
            statements.append(
                "en <= '0'; clk <= '1' after 1 ns; wait for 2 ns; clk <= '0'; wait for 1 ns;"
            )
        statements.append(
            "en <= '1'; clk <= '1' after 1 ns; wait for 2 ns; clk <= '0';"
        )
    simulate(
        tmp_path,
        [*sources, "dut.vhdl"],
        f"""
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use ieee.fixed_pkg.all;
use ieee.float_pkg.all;
entity tb is end;
architecture sim of tb is
    signal clk, en : std_logic := '0';
    signal cnt : unsigned(2 downto 0) := (others => '0');
    signal x, y, z, result : {printer.type_str};
begin
    dut : entity work.shared_pe port map (clk, en, cnt, x, y, z, result);
    process begin
        {chr(10).join(statements)}
        report "PASS"; wait;
    end process;
end;
""",
    )
