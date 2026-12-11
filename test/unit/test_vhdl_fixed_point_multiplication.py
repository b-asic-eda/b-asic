"""Simulate fixed-point multiplication through quantization and overflow."""

import pytest

from b_asic import Multiplication
from b_asic.architecture import ProcessingElement
from b_asic.code_printer import VhdlPrinter
from b_asic.data_type import DataType
from b_asic.process import OperatorProcess
from b_asic.quantization import OverflowMode, QuantizationMode
from b_asic.resources import ProcessCollection
from test.unit.test_multiport_codegen import simulate


@pytest.mark.vhdl
@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.parametrize("overflow", [OverflowMode.WRAPPING, OverflowMode.SATURATION])
@pytest.mark.parametrize(
    "quantization",
    [QuantizationMode.TRUNCATION, QuantizationMode.UNBIASED_MAGNITUDE_TRUNCATION],
)
@pytest.mark.parametrize("wl", [(2, 2), (4, 0)])
def test_fixed_point_multiplication(tmp_path, signed, overflow, quantization, wl):
    check_multiplication(tmp_path, signed, overflow, quantization, wl)


@pytest.mark.vhdl
@pytest.mark.parametrize("signed", [False, True])
def test_pipelined_fixed_point_multiplication(tmp_path, signed):
    check_multiplication(
        tmp_path,
        signed,
        OverflowMode.WRAPPING,
        QuantizationMode.TRUNCATION,
        (2, 2),
        latency=3,
    )


@pytest.mark.vhdl
def test_unsigned_magnitude_truncation(tmp_path):
    check_multiplication(
        tmp_path,
        False,
        OverflowMode.WRAPPING,
        QuantizationMode.MAGNITUDE_TRUNCATION,
        (2, 2),
    )


@pytest.mark.vhdl
@pytest.mark.parametrize(
    "mode",
    [
        QuantizationMode.MAGNITUDE_TRUNCATION,
        QuantizationMode.UNBIASED_MAGNITUDE_TRUNCATION,
    ],
)
def test_fixed_pkg_signed_magnitude_truncation(tmp_path, mode):
    check_multiplication(
        tmp_path, True, OverflowMode.SATURATION, mode, (2, 2), vhdl_2008=True
    )


def check_multiplication(
    tmp_path, signed, overflow, quantization, wl, latency=0, vhdl_2008=False
):
    printer = VhdlPrinter(
        dt=DataType(
            wl,
            is_signed=signed,
            overflow_mode=overflow,
            quantization_mode=quantization,
        ),
        vhdl_2008=vhdl_2008,
    )
    operation = Multiplication(latency=latency, execution_time=1)
    operation.graph_id = "mul0"
    pe = ProcessingElement(
        ProcessCollection([OperatorProcess(0, operation)], 8, cyclic=True),
        entity_name="dut",
    )
    (tmp_path / "dut.vhdl").write_text(printer.print_ProcessingElement(pe))
    bits = sum(wl)
    minimum = -(1 << (bits - 1)) if signed else 0
    maximum = (1 << (bits - int(signed))) - 1
    mask = (1 << bits) - 1

    def literal(value):
        return f'"{value & mask:0{bits}b}"'

    statements = []
    result_bits = printer._dt.scalar_to_bits("result")
    # Exhaust every pair of representable inputs, including extrema and zero.
    for a in range(minimum, maximum + 1):
        for b in range(minimum, maximum + 1):
            product = a * b
            expected = product // (1 << wl[1])
            if quantization == QuantizationMode.MAGNITUDE_TRUNCATION and wl[1] > 0:
                expected += int(product < 0)
            elif quantization == QuantizationMode.UNBIASED_MAGNITUDE_TRUNCATION:
                expected = (abs(product) >> wl[1]) * (-1 if product < 0 else 1)
            if overflow == OverflowMode.SATURATION:
                expected = max(minimum, min(maximum, expected))
            statements.extend(
                [
                    f"a <= {literal(a)}; b <= {literal(b)};",
                    "wait for 40 ns;",
                    f'assert {result_bits} = {literal(expected)} report "{a} * {b}" severity failure;',
                ]
            )
    vhdl_type = printer.scalar_type_str
    simulate(
        tmp_path,
        ["dut.vhdl"],
        f"""library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
{"use ieee.fixed_pkg.all;" if vhdl_2008 else ""}
entity tb is end;
architecture sim of tb is
    signal clk : std_logic := '0';
    signal done : boolean := false;
    signal a, b, result : {vhdl_type} := (others => '0');
begin
    clk <= not clk after 5 ns when not done else '0';
    dut : entity work.dut port map (
        clk => clk, en => '1', schedule_cnt => "000",
        p_0_in => a, p_1_in => b, p_0_out => result);
    process begin
        {chr(10).join(statements)}
        done <= true;
        report "PASS";
        wait;
    end process;
end;
""",
    )
