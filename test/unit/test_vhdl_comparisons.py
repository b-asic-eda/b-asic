"""Comparison predicate sharing, input-format dispatch, and std_logic results."""

import operator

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
    Select,
    SignalType,
)
from b_asic.architecture import ProcessingElement
from b_asic.code_printer import VhdlPrinter
from b_asic.data_type import DataType
from b_asic.process import OperatorProcess
from b_asic.resources import ProcessCollection
from test.unit.test_multiport_codegen import simulate

PREDICATES = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "==": operator.eq,
    "!=": operator.ne,
}


@pytest.mark.parametrize(
    ("cls", "predicates"),
    [
        (LessThan, ("<",)),
        (LessThanOrEqual, ("<=",)),
        (GreaterThan, (">",)),
        (GreaterThanOrEqual, (">=",)),
        (Equal, ("==",)),
        (NotEqual, ("!=",)),
        (Comparison, ("==", "!=")),
        (Comparison, ("<", ">=")),
        (Comparison, tuple(PREDICATES)),
    ],
)
@pytest.mark.parametrize(
    ("kind", "signed"),
    [
        (SignalType.ALGORITHM, True),
        (SignalType.INTEGER, True),
        (SignalType.INTEGER, False),
    ],
)
def test_comparison_predicates(tmp_path, cls, predicates, kind, signed):
    a, b = Input(signal_type=kind), Input(signal_type=kind)
    operations = [
        cls(predicate, a, b, latency=0, execution_time=1)
        if cls is Comparison
        else cls(a, b, latency=0, execution_time=1)
        for predicate in predicates
    ]
    for index, operation in enumerate(operations):
        operation.graph_id = f"cmp{index}"
    period = max(2, len(operations))
    pe = ProcessingElement(
        ProcessCollection(
            [OperatorProcess(index, op) for index, op in enumerate(operations)], period
        ),
        entity_name="comparator",
    )
    printer = VhdlPrinter(DataType((1, 8)), integer_bits=8, integer_signed=signed)
    code = printer.print_ProcessingElement_boolean(pe)
    (tmp_path / "comparator.vhdl").write_text(code)
    assert "p_0_out : out std_logic" in code
    ordered = set(predicates) - {"==", "!="}
    if ordered:
        assert code.count(" - resize(") == 1
        assert "op_0 = op_1" not in code
        if set(predicates) <= {"<", ">="}:
            assert "comparison_zero" not in code
    else:
        assert "comparison_difference" not in code
        assert code.count("op_0 = op_1") == 1
    if len(predicates) == 1:
        assert "with comparison_type select" not in code
    else:
        core = code.split("with comparison_type select", 1)[1]
        assert core.count('when b"') == len(predicates)

    if kind == SignalType.ALGORITHM:
        cases = [(0, 0), (0, 1), (1, 0), (-256, 255), (255, -256), (-256, -256)]
    elif signed:
        cases = [(0, 0), (0, 1), (1, 0), (-128, 127), (127, -128), (-128, -128)]
    else:
        cases = [(0, 0), (0, 1), (1, 0), (0, 255), (255, 0), (255, 255)]
    bits = printer._dt.for_port(pe, 0).bits
    checks = []
    for first, second in cases:
        for index, predicate in enumerate(predicates):
            expected = int(PREDICATES[predicate](first, second))
            checks.extend(
                [
                    f"a <= to_signed({first}, {bits}); b <= to_signed({second}, {bits});",
                    f"schedule_cnt <= to_unsigned({index}, {max(1, (period - 1).bit_length())});",
                    "wait for 1 ns;",
                    f"assert result = '{expected}' report \"{predicate}: {first}, {second}\" severity failure;",
                ]
            )
    simulate(
        tmp_path,
        ["comparator.vhdl"],
        f"""
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
entity tb is end;
architecture sim of tb is
signal a, b : signed({bits - 1} downto 0);
signal result : std_logic;
signal schedule_cnt : unsigned({max(1, (period - 1).bit_length()) - 1} downto 0);
begin
dut: entity work.comparator port map (
    clk => '0', en => '1', schedule_cnt => schedule_cnt,
    p_0_in => a, p_1_in => b, p_0_out => result);
process begin
    {" ".join(checks)}
    report "PASS"; std.env.stop; wait;
end process;
end;
""",
    )


@pytest.mark.parametrize(
    "kind", [SignalType.ALGORITHM, SignalType.INTEGER, SignalType.BOOLEAN]
)
def test_select_data_format(tmp_path, kind):
    condition = Input(signal_type=SignalType.BOOLEAN)
    a, b = Input(signal_type=kind), Input(signal_type=kind)
    operation = Select(condition, a, b, latency=0, execution_time=1)
    pe = ProcessingElement(
        ProcessCollection([OperatorProcess(0, operation)], 2), entity_name="selector"
    )
    printer = VhdlPrinter(DataType((1, 8)), integer_bits=10, integer_signed=False)
    suffix = "" if kind == SignalType.ALGORITHM else f"_{kind.value}"
    code = getattr(printer, f"print_ProcessingElement{suffix}")(pe)
    assert "p_0_in : in std_logic" in code
    data_type = printer._dt.for_port(pe, 1)
    assert f"p_1_in : in {data_type.type_str}" in code
    (tmp_path / "selector.vhdl").write_text(code)
    if kind == SignalType.BOOLEAN:
        first, second = "'0'", "'1'"
    elif kind == SignalType.INTEGER:
        first, second = "to_unsigned(0, 10)", "to_unsigned(1023, 10)"
    else:
        first, second = "to_signed(-256, 9)", "to_signed(255, 9)"
    simulate(
        tmp_path,
        ["selector.vhdl"],
        f"""
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
entity tb is end;
architecture sim of tb is
signal condition : std_logic := '0';
signal a, b, result : {data_type.type_str};
begin
dut: entity work.selector port map (
    clk => '0', en => '1', schedule_cnt => "0",
    p_0_in => condition, p_1_in => a, p_2_in => b, p_0_out => result);
process begin
    a <= {first}; b <= {second}; wait for 1 ns;
    assert result = b report "False branch" severity failure;
    condition <= '1'; wait for 1 ns;
    assert result = a report "True branch" severity failure;
    report "PASS"; std.env.stop; wait;
end process;
end;
""",
    )
