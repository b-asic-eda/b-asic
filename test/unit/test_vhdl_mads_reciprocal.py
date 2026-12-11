"""Numerical regressions for fixed-point MADS and reciprocal RTL."""

import pytest

from b_asic.architecture import ProcessingElement
from b_asic.code_printer import VhdlPrinter
from b_asic.core_operations import MADS, Reciprocal
from b_asic.data_type import DataType
from b_asic.process import OperatorProcess
from b_asic.quantization import OverflowMode, QuantizationMode
from b_asic.resources import ProcessCollection
from test.unit.test_multiport_codegen import simulate
from test.unit.test_vhdl_sign_order_operations import check_operation


def render(ops, dt):
    processes = []
    for cycle, op in enumerate(ops):
        op.graph_id = f"op{cycle}"
        processes.append(OperatorProcess(cycle, op))
    pe = ProcessingElement(ProcessCollection(processes, 4), entity_name="dut")
    return VhdlPrinter(dt=dt).print_ProcessingElement(pe)


def check_vectors(tmp_path, rtl, dt, vectors):
    (tmp_path / "dut.vhdl").write_text(rtl)
    inputs = [f"x{i}" for i in range(len(vectors[0][1]))]
    port_map = ", ".join(f"p_{i}_in => {x}" for i, x in enumerate(inputs))
    kind = "signed" if dt.is_signed else "unsigned"
    mask = (1 << dt.bits) - 1
    checks = []
    for cycle, values, expected in vectors:
        checks.append(f"cnt <= to_unsigned({cycle}, 2);")
        for name, value in zip(inputs, values, strict=True):
            checks.append(f'{name} <= "{value & mask:0{dt.bits}b}";')
        checks.append("wait for 1 ns;")
        checks.append(
            f'assert result = "{expected & mask:0{dt.bits}b}" '
            f'report "cycle {cycle}, inputs {values}, expected {expected}" severity failure;'
        )
    simulate(
        tmp_path,
        ["dut.vhdl"],
        f"""
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
entity tb is end;
architecture sim of tb is
    signal cnt : unsigned(1 downto 0) := (others => '0');
    signal {", ".join(inputs)}, result : {kind}({dt.high} downto 0) := (others => '0');
begin
    dut : entity work.dut port map (clk => '0', en => '1', schedule_cnt => cnt,
                                   {port_map}, p_0_out => result);
    process begin
        {chr(10).join(checks)}
        report "PASS"; wait;
    end process;
end;
""",
    )


@pytest.mark.parametrize("signed", [True, False])
@pytest.mark.parametrize("overflow", [OverflowMode.WRAPPING, OverflowMode.SATURATION])
def test_shared_mads(tmp_path, signed, overflow):
    dt = DataType((3, 3), is_signed=signed, overflow_mode=overflow)
    modes = [(True, True), (False, True), (True, False), (False, False)]
    ops = [
        MADS(is_add=add, do_addsub=acc, latency=0, execution_time=1)
        for add, acc in modes
    ]
    minimum = -32 if signed else 0
    maximum = 31 if signed else 63
    vectors = []
    for cycle, (add, acc) in enumerate(modes):
        for a, b, c in [
            (5, 3, 5),
            (maximum, maximum, maximum),
            (minimum, minimum, maximum),
        ]:
            product = b * c if add else -b * c
            expected = ((8 * a if acc else 0) + product) // 8
            if overflow == OverflowMode.SATURATION:
                expected = max(minimum, min(maximum, expected))
            vectors.append((cycle, (a, b, c), expected))
    check_vectors(tmp_path, render(ops, dt), dt, vectors)


@pytest.mark.parametrize("signed", [True, False])
def test_reciprocal_wide_numerator(tmp_path, signed):
    dt = DataType((1, 16), is_signed=signed, overflow_mode=OverflowMode.SATURATION)
    rtl = render([Reciprocal(latency=0, execution_time=1)], dt)
    assert f"({32 + int(signed)} downto 0) := (32 => '1', others => '0')" in rtl
    maximum = (1 << (dt.bits - int(signed))) - 1
    vectors = [
        (0, (0,), 0),
        (0, (1,), maximum),
        (0, (maximum,), min(maximum, (1 << 32) // maximum)),
    ]
    if signed:
        vectors.extend([(0, (-65536,), -65536), (0, (-1,), -65536)])
    check_vectors(tmp_path, rtl, dt, vectors)


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        (QuantizationMode.TRUNCATION, (-6, -4, 5, 2)),
        (QuantizationMode.MAGNITUDE_TRUNCATION, (-5, -4, 5, 2)),
        (QuantizationMode.UNBIASED_MAGNITUDE_TRUNCATION, (-5, -4, 5, 2)),
        (QuantizationMode.ROUNDING, (-5, -4, 5, 3)),
        (QuantizationMode.UNBIASED_ROUNDING, (-5, -4, 5, 3)),
        (QuantizationMode.JAMMING, (-5, -3, 5, 3)),
        (QuantizationMode.UNBIASED_JAMMING, (-5, -4, 5, 3)),
    ],
)
def test_reciprocal_quantization(tmp_path, mode, expected):
    dt = DataType((2, 2), quantization_mode=mode)
    vectors = [(0, (x,), y) for x, y in zip((-3, -4, 3, 6), expected, strict=True)]
    check_vectors(
        tmp_path,
        render([Reciprocal(latency=0, execution_time=1)], dt),
        dt,
        [*vectors, (0, (0,), 0)],
    )


@pytest.mark.parametrize(
    ("wl", "mode", "cases"),
    [
        ((2, 2), QuantizationMode.TRUNCATION, [([-3], [-6]), ([-4], [-4])]),
        ((4, -1), QuantizationMode.TRUNCATION, [([-1], [-1]), ([1], [0])]),
        ((4, 0), QuantizationMode.ROUNDING, [([2], [1]), ([-2], [0])]),
        ((4, 0), QuantizationMode.UNBIASED_ROUNDING, [([2], [0]), ([-2], [0])]),
    ],
)
def test_fixed_pkg_reciprocal(tmp_path, wl, mode, cases):
    check_operation(
        tmp_path, Reciprocal, DataType(wl, quantization_mode=mode), True, cases
    )
