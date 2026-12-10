from io import StringIO

import pytest

from b_asic.code_printer.vhdl.common import (
    component_instantiation,
    is_valid_vhdl_identifier,
    synchronous_process_prologue,
)


def test_is_valid_vhdl_identifier():
    identifier_pass = {
        "COUNT",
        "X",
        "c_out",
        "FFT",
        "Decoder",
        "VHSIC",
        "X1",
        "PageCount",
        "STORE_NEXT_ITEM",
        "ValidIdentifier123",
        "valid_identifier",
    }
    identifier_fail = {
        "",
        "architecture",
        "Architecture",
        "ArChItEctUrE",
        "entity",
        "invalid+",
        "invalid}",
        "not-valid",
        "(invalid)",
        "invalid£",
        "1nvalid",
        "_abc",
        "abc_",
        "a__b",
    }

    for identifier in identifier_pass:
        assert is_valid_vhdl_identifier(identifier)

    for identifier in identifier_fail:
        assert not is_valid_vhdl_identifier(identifier)


@pytest.mark.parametrize(
    ("generics", "ports", "expected"),
    [
        (None, None, "u: dut;\n"),
        (["N => 2"], [], "u: dut\n    generic map (\n        N => 2\n    );\n"),
        ([], ["x => y"], "u: dut\n    port map (\n        x => y\n    );\n"),
        (
            ["N => 2"],
            ["x => y", "z => w"],
            "u: dut\n    generic map (\n        N => 2\n    )\n"
            "    port map (\n        x => y,\n        z => w\n    );\n",
        ),
    ],
)
def test_component_instantiation(generics, ports, expected):
    output = StringIO()
    component_instantiation(output, "u", "dut", generics, ports, indent=0)
    assert output.getvalue() == expected


def test_synchronous_process_custom_clock():
    output = StringIO()
    synchronous_process_prologue(output, clk="bus_clk", indent=0)
    assert (
        output.getvalue()
        == "process(bus_clk)\nbegin\n    if rising_edge(bus_clk) then\n"
    )
