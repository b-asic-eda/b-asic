"""Check compact per-PE Boolean controls and simulate the emitted logic."""

import pytest

from b_asic.boolean_operations import TwoInputBoolean, TwoInputBooleanMode
from b_asic.code_printer import VhdlPrinter
from b_asic.data_type import DataType
from test.codegen.golden._operator_support import make_pe
from test.unit.test_multiport_codegen import simulate


@pytest.mark.parametrize("count", range(1, 17))
def test_boolean_mode_width(count):
    modes = list(TwoInputBooleanMode)[:count]
    # Duplicate scheduled operations do not require additional mode codes.
    operations = [TwoInputBoolean(mode) for mode in [*modes, *modes]]
    pe = make_pe(operations, start_times=range(2 * count), schedule_time=32)
    code = VhdlPrinter(dt=DataType(8)).print_ProcessingElement_boolean(pe)
    if count == 1:
        assert not pe.control_table
        assert "with mode select" not in code
        assert "res_overflow_0 <= '0';" in code
    else:
        control = pe.control_table["mode"]
        assert control.bits == (count - 1).bit_length()
        assert control.get_used_values() == set(range(count))
        assert all(control.values[i] == control.values[i + count] for i in range(count))
        assert code.count(' when b"') == count


@pytest.mark.vhdl
@pytest.mark.parametrize(
    "modes",
    [
        ("not",),
        ("xor", "not", "xor"),
        ("not_b", "nand", "and_not"),
        tuple(TwoInputBooleanMode),
    ],
)
def test_boolean_vhdl(tmp_path, modes):
    ops = [TwoInputBoolean(mode) for mode in modes]
    pe = make_pe(ops, latency=0, start_times=range(len(ops)), schedule_time=16)
    code = VhdlPrinter(dt=DataType(8)).print_ProcessingElement_boolean(pe)
    (tmp_path / "operator.vhdl").write_text(code)
    checks = []
    for cycle, op in enumerate(ops):
        required = op.inputs_required_for_output(0)
        for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
            x = a if 0 in required else "-"
            y = b if 1 in required else "-"
            checks.append(
                f"cnt <= to_unsigned({cycle}, 4); a <= '{x}'; b <= '{y}'; wait for 1 ns; "
                f"assert result = '{int(op.evaluate(a, b))}' report \"{op.mode}: {x}{y}\" severity failure;"
            )
    simulate(
        tmp_path,
        ["operator.vhdl"],
        f"""library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
entity tb is end;
architecture sim of tb is
    signal cnt : unsigned(3 downto 0);
    signal a, b, result : std_logic;
begin
    dut : entity work.operator port map ('0', '1', cnt, a, b, result);
    process begin
        {chr(10).join(checks)}
        report "PASS";
        wait;
    end process;
end;
""",
    )
