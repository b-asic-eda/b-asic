"""Bit-accurate tests for conditional sign, zero and pivot selection."""

from functools import partial
from itertools import product

import pytest

from b_asic.code_printer import VhdlPrinter
from b_asic.comparison_operations import ReplaceZero
from b_asic.data_type import DataType, NumRepresentation
from b_asic.quantization import OverflowMode
from b_asic.special_arithmetic_operations import (
    ConditionalNegation,
    JacobiPivot,
    ReplaceZeroWithIndicator,
)
from test.unit.test_multiport_codegen import simulate
from test.unit.test_vhdl_control_stages import (
    generate_control,
    scheduled_rows,
    shared_pe,
)
from test.unit.test_vhdl_sign_order_operations import check_operation

FP16 = DataType((5, 10), num_repr=NumRepresentation.FLOATING_POINT)


@pytest.mark.vhdl
@pytest.mark.parametrize("zero_at_zero", [False, True])
@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.parametrize("overflow", [OverflowMode.WRAPPING, OverflowMode.SATURATION])
def test_conditional_negation_fixed(tmp_path, zero_at_zero, signed, overflow):
    dt = DataType((2, 2), is_signed=signed, overflow_mode=overflow)
    values = range(-8, 8) if signed else range(16)
    op = ConditionalNegation(zero_at_zero=zero_at_zero)
    cases = []
    for x, c in product(values, repeat=2):
        y = op.evaluate(x, c)
        if signed and overflow == OverflowMode.SATURATION:
            y = min(y, 7)
        cases.append(([x, c], [y]))
    check_operation(
        tmp_path, ConditionalNegation, dt, signed, cases, zero_at_zero=zero_at_zero
    )


@pytest.mark.vhdl
@pytest.mark.parametrize("zero_at_zero", [False, True])
@pytest.mark.parametrize("package", [False, True])
def test_conditional_negation_float(tmp_path, zero_at_zero, package):
    words = [0, 0x8000, 1, 0x8001, 0x7C00, 0xFC00, 0x7E03, 0xFE03]
    cases = []
    for x, c in product(words, repeat=2):
        magnitude = c & 0x7FFF
        y = x ^ (c & 0x8000)
        if zero_at_zero and (magnitude == 0 or magnitude > 0x7C00):
            y = 0
        cases.append(([x, c], [y]))
    check_operation(
        tmp_path,
        ConditionalNegation,
        FP16,
        package,
        cases,
        latency=3,
        zero_at_zero=zero_at_zero,
    )


@pytest.mark.vhdl
@pytest.mark.parametrize(
    ("overflow", "one"), [(OverflowMode.WRAPPING, -8), (OverflowMode.SATURATION, 7)]
)
def test_replace_zero_with_indicator_one_overflow(tmp_path, overflow, one):
    dt = DataType((1, 3), overflow_mode=overflow)
    cases = [([x], [x, 0] if x else [one, one]) for x in range(-8, 8)]
    check_operation(tmp_path, ReplaceZeroWithIndicator, dt, True, cases)


@pytest.mark.vhdl
@pytest.mark.parametrize("package", [False, True])
@pytest.mark.parametrize("floating", [False, True])
def test_replace_zero_real(tmp_path, package, floating):
    if floating:
        dt = FP16
        values, zeros, replacement = [0, 0x8000, 1, 0x7E03, 0xFC00], {0, 0x8000}, 0xB800
    else:
        dt = DataType((2, 2))
        values, zeros, replacement = range(-8, 8), {0}, -2
    cases = [([x], [replacement if x in zeros else x]) for x in values]
    check_operation(tmp_path, partial(ReplaceZero, -0.5), dt, package, cases, latency=2)


@pytest.mark.vhdl
@pytest.mark.parametrize("floating", [False, True])
@pytest.mark.parametrize("real_only", [False, True])
@pytest.mark.parametrize("indicator", [False, True])
def test_replace_zero_complex(tmp_path, floating, real_only, indicator):
    if floating:
        dt = DataType(
            (5, 10), num_repr=NumRepresentation.FLOATING_POINT, is_complex=True
        )
        values, zeros, one = [0, 0x8000, 1, 0xFC00, 0x7E03], {0, 0x8000}, 0x3C00
    else:
        dt = DataType((2, 2), is_complex=True)
        values, zeros, one = [-8, -1, 0, 1, 7], {0}, 4
    replacement = (one, 0 if real_only else (0xB800 if floating else -2))
    operation = (
        ReplaceZeroWithIndicator
        if indicator
        else partial(ReplaceZero, 1 if real_only else 1 - 0.5j)
    )
    cases = []
    for re, im in product(values, repeat=2):
        y = (re, 0 if real_only else im)
        is_zero = all(v in zeros for v in y)
        if indicator:
            expected = [(one, 0), (one, 0)] if is_zero else [y, (0, 0)]
        else:
            expected = [replacement if is_zero else y]
        cases.append(([(re, im)], expected))
    check_operation(
        tmp_path,
        operation,
        dt,
        floating,
        cases,
        latency=2,
        real_valued=real_only,
    )


@pytest.mark.vhdl
@pytest.mark.parametrize("threshold", [0.0, 0.5, 0.51, 2.0, 4.0])
@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.parametrize("overflow", [OverflowMode.WRAPPING, OverflowMode.SATURATION])
def test_jacobi_pivot_fixed(tmp_path, threshold, signed, overflow):
    dt = DataType((2, 2), is_signed=signed, overflow_mode=overflow)
    op = JacobiPivot(threshold=threshold)
    cases = []
    for x in range(-8, 8) if signed else range(16):
        retained, magnitude = op.evaluate(x / 4)
        active = int(4 * magnitude)
        if signed and overflow == OverflowMode.SATURATION:
            active = min(active, 7)
        cases.append(([x], [int(4 * retained), active]))
    check_operation(tmp_path, JacobiPivot, dt, signed, cases, threshold=threshold)
    if threshold == 0:
        assert "pivot_active" not in (tmp_path / "dut.vhdl").read_text()


@pytest.mark.vhdl
@pytest.mark.parametrize(
    ("threshold", "first_active"), [(-0.0, 0), (0.5, 0x3800), (0.50001, 0x3801)]
)
@pytest.mark.parametrize("retain", [False, True])
def test_jacobi_pivot_float(tmp_path, threshold, first_active, retain):
    cases = []
    for mag, sign in product(
        [0, 1, 0x37FF, 0x3800, 0x3801, 0x7C00, 0x7E03], [0, 0x8000]
    ):
        x = mag | sign
        active = threshold == 0 or first_active <= mag <= 0x7C00
        cases.append(([x], [0, mag] if active else [x if retain else 0, 0]))
    check_operation(
        tmp_path,
        JacobiPivot,
        FP16,
        retain,
        cases,
        threshold=threshold,
        retain_small_pivots=retain,
    )


@pytest.mark.parametrize("cls", [JacobiPivot, ConditionalNegation])
def test_real_only_operations_reject_complex(cls):
    pe = shared_pe([cls(latency=1)])
    with pytest.raises(ValueError, match="complex"):
        VhdlPrinter(dt=DataType(8, is_complex=True)).print_ProcessingElement(pe)


@pytest.mark.parametrize("registered", [False, True])
@pytest.mark.parametrize(
    "cls", [JacobiPivot, ConditionalNegation, ReplaceZero, ReplaceZeroWithIndicator]
)
def test_shared_guarded_controls(cls, registered):
    if cls is JacobiPivot:
        ops = [
            cls(threshold=v / 2, retain_small_pivots=bool(v), latency=3) for v in (0, 1)
        ]
    elif cls is ConditionalNegation:
        ops = [cls(zero_at_zero=v, latency=3) for v in (False, True)]
    elif cls is ReplaceZero:
        ops = [cls(value=v, latency=3) for v in (0, 0.5)]
    else:
        ops = [cls(real_valued=v, latency=3) for v in (False, True)]
    dt = DataType(8, is_complex=cls is ReplaceZeroWithIndicator)
    code = generate_control(
        shared_pe(ops), VhdlPrinter(dt=dt), pipeline_pe_control=registered
    )
    stage = 2 - int(registered)
    assert scheduled_rows(code) == {stage: "0", stage + 1: "1"}


@pytest.mark.vhdl
def test_guarded_staggered_ports(tmp_path):
    """Align the sign one cycle later and stall both zero-guard outputs together."""
    printer = VhdlPrinter(dt=DataType((2, 2)))
    neg = shared_pe([ConditionalNegation(latency=1, latency_offsets={"in1": 1})])
    guard = shared_pe(
        [ReplaceZeroWithIndicator(latency=3, latency_offsets={"out1": 1})]
    )
    neg.set_entity_name("neg")
    guard.set_entity_name("guard")
    for pe in (neg, guard):
        (tmp_path / f"{pe.entity_name}.vhdl").write_text(
            printer.print_ProcessingElement(pe)
        )
    simulate(
        tmp_path,
        ["neg.vhdl", "guard.vhdl"],
        """library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
entity tb is end;
architecture sim of tb is
    signal clk, en : std_logic := '0';
    signal x, c, y, z, indicator : signed(3 downto 0);
begin
    n : entity work.neg port map (clk, en, "000", x, c, y);
    g : entity work.guard port map (clk, en, "000", x, z, indicator);
    process
        procedure tick is
        begin
            clk <= '0'; wait for 1 ns; clk <= '1'; wait for 1 ns;
        end procedure;
    begin
        en <= '1'; x <= "0011"; c <= "0000"; tick;
        x <= "0000"; c <= "1111"; wait for 1 ns;
        assert y = -3 and indicator = 0 severity failure;
        tick;
        assert y = 0 and indicator = 4 severity failure;
        en <= '0'; x <= "0111"; tick;
        assert y = 0 and indicator = 4 and z = 0 severity failure;
        en <= '1'; tick;
        assert y = -7 and indicator = 0 and z = 3 severity failure;
        tick;
        assert z = 4 severity failure;
        report "PASS";
        wait;
    end process;
end;
""",
    )
