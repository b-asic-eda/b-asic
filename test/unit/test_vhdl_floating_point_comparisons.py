"""Compare IEEE-like packed words against an exact numeric reference."""

import io
import math
from fractions import Fraction
from types import SimpleNamespace

import pytest

from b_asic import (
    Comparison,
    Equal,
    GreaterThan,
    GreaterThanOrEqual,
    Input,
    LessThan,
    LessThanOrEqual,
    NotEqual,
    SignalType,
)
from b_asic.architecture import ProcessingElement
from b_asic.code_printer import VhdlPrinter
from b_asic.code_printer.vhdl import top_level
from b_asic.data_type import DataType, NumRepresentation
from b_asic.process import OperatorProcess
from b_asic.resources import ProcessCollection
from test.unit.test_multiport_codegen import simulate
from test.unit.test_vhdl_comparisons import PREDICATES


def floating_value(raw, wl):
    exponent_bits, fraction_bits = wl
    exponent = (raw >> fraction_bits) & ((1 << exponent_bits) - 1)
    fraction = raw & ((1 << fraction_bits) - 1)
    sign = -1 if raw >> sum(wl) else 1
    if exponent == (1 << exponent_bits) - 1:
        return sign * math.inf if fraction == 0 else None
    significand = fraction if exponent == 0 else fraction + (1 << fraction_bits)
    power = (exponent or 1) - ((1 << (exponent_bits - 1)) - 1) - fraction_bits
    return sign * Fraction(significand) * Fraction(2) ** power


@pytest.mark.vhdl
@pytest.mark.parametrize("wl", [(2, 2), (4, 6), (5, 10), (6, 12), (8, 23), (11, 52)])
@pytest.mark.parametrize("package", [False, True])
def test_floating_point_predicates(tmp_path, wl, package):
    check_predicates(tmp_path, wl, Comparison, tuple(PREDICATES), package)


@pytest.mark.vhdl
@pytest.mark.parametrize(
    ("cls", "predicate"),
    [
        (LessThan, "<"),
        (LessThanOrEqual, "<="),
        (GreaterThan, ">"),
        (GreaterThanOrEqual, ">="),
        (Equal, "=="),
        (NotEqual, "!="),
    ],
)
def test_dedicated_floating_point_predicate(tmp_path, cls, predicate):
    check_predicates(tmp_path, (4, 6), cls, (predicate,), False)


@pytest.mark.vhdl
def test_shared_floating_point_equality(tmp_path):
    check_predicates(tmp_path, (6, 12), Comparison, ("==", "!="), False)


def check_predicates(tmp_path, wl, cls, predicates, package):
    printer = VhdlPrinter(
        dt=DataType(wl, num_repr=NumRepresentation.FLOATING_POINT), vhdl_2008=package
    )
    a, b = Input(), Input()
    operations = [
        cls(predicate, a, b, latency=0, execution_time=1)
        if cls is Comparison
        else cls(a, b, latency=0, execution_time=1)
        for predicate in predicates
    ]
    for i, op in enumerate(operations):
        op.graph_id = f"cmp{i}"
    pe = ProcessingElement(
        ProcessCollection(
            [OperatorProcess(i, op) for i, op in enumerate(operations)], 8
        ),
        entity_name="comparator",
    )
    (tmp_path / "comparator.vhdl").write_text(
        printer.print_ProcessingElement_boolean(pe)
    )
    bits = 1 + sum(wl)
    sign = 1 << (bits - 1)
    infinity = ((1 << wl[0]) - 1) << wl[1]
    one = ((1 << (wl[0] - 1)) - 1) << wl[1]
    positives = [
        0,
        1,
        (1 << wl[1]) - 1,
        1 << wl[1],
        one - 1,
        one,
        one + 1,
        infinity - 1,
        infinity,
    ]
    patterns = (
        range(1 << bits) if bits == 5 else positives + [raw | sign for raw in positives]
    )
    values = [(raw, floating_value(raw, wl)) for raw in patterns]
    values = [(raw, value) for raw, value in values if value is not None]
    # Use the generated interconnect to test float_pkg-to-packed conversion too.
    source_pes = [
        ProcessingElement(
            ProcessCollection([OperatorProcess(0, source)], 8), entity_name=f"source{i}"
        )
        for i, source in enumerate((a, b))
    ]
    wiring = io.StringIO()
    top_level._write_interconnect(
        wiring,
        printer._dt,
        [(pe, i, [(0, f"source{i}_0_out")]) for i in range(2)],
        [],
        SimpleNamespace(processing_elements=source_pes, memories=[]),
    )
    checks = []
    for first, a_value in values:
        for second, b_value in values:
            for i, raw in enumerate((first, second)):
                literal = f'"{raw:0{bits}b}"'
                expression = (
                    f"to_float(std_logic_vector'({literal}), {wl[0]}, {wl[1]})"
                    if package
                    else literal
                )
                checks.append(f"source{i}_0_out <= {expression};")
            for index, predicate in enumerate(predicates):
                expected = int(PREDICATES[predicate](a_value, b_value))
                checks.extend(
                    [
                        f"schedule_cnt <= to_unsigned({index}, 3);",
                        "wait for 1 ns;",
                        f"assert result = '{expected}' report \"{predicate}: {first}, {second}\" severity failure;",
                    ]
                )
    simulate(
        tmp_path,
        ["comparator.vhdl"],
        f"""library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use ieee.float_pkg.all;
entity tb is end;
architecture sim of tb is
    signal source0_0_out, source1_0_out : {printer._dt.type_str};
    signal comparator_0_in, comparator_1_in : std_logic_vector({bits - 1} downto 0);
    signal schedule_cnt : unsigned(2 downto 0);
    signal result : std_logic;
begin
    {wiring.getvalue()}
    dut : entity work.comparator port map (
        clk => '0', en => '1', schedule_cnt => schedule_cnt,
        p_0_in => comparator_0_in, p_1_in => comparator_1_in, p_0_out => result);
    process begin
        {chr(10).join(checks)}
        report "PASS";
        wait;
    end process;
end;
""",
    )


def test_floating_integer_comparator_sharing_rejected():
    floating = Comparison("<", Input(), Input(), latency=0, execution_time=1)
    integer = Comparison(
        "<",
        Input(signal_type=SignalType.INTEGER),
        Input(signal_type=SignalType.INTEGER),
        latency=0,
        execution_time=1,
    )
    floating.graph_id, integer.graph_id = "floating", "integer"
    pe = ProcessingElement(
        ProcessCollection(
            [OperatorProcess(0, floating), OperatorProcess(1, integer)], 2
        )
    )
    printer = VhdlPrinter(
        dt=DataType((8, 23), num_repr=NumRepresentation.FLOATING_POINT)
    )
    with pytest.raises(NotImplementedError, match="cannot share a PE"):
        printer.print_ProcessingElement_boolean(pe)
