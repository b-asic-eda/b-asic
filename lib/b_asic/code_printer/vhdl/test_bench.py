"""
Module for VHDL code generation of test benches.
"""

from typing import TYPE_CHECKING, TextIO

from b_asic.code_printer.vhdl import common, streaming, top_level
from b_asic.data_type import _VhdlDataType

if TYPE_CHECKING:
    from b_asic.architecture import Architecture


def entity(f: TextIO, arch: "Architecture") -> None:
    common.entity_declaration(f, f"{arch.entity_name}_tb")


def architecture(
    f: TextIO,
    arch: "Architecture",
    dt: _VhdlDataType,
    enable_pin: bool = True,
    streams: list[streaming.Endpoint] | None = None,
) -> None:
    common.write(f, 0, f"architecture tb of {arch.entity_name}_tb is")

    arch.write_component_declaration(f, dt, enable_pin=enable_pin, streams=streams)
    common.constant_declaration(f, "CLK_PERIOD", "time", "2 ns")
    for port in top_level.port_declarations(arch, dt, enable_pin, streams):
        name, spec = port.split(" : ")
        _, signal_type = spec.split(" ", 1)
        initial = "'0'" if signal_type == "std_logic" else "(others => '0')"
        common.signal_declaration(f, f"tb_{name}", signal_type, initial)
    common.write(f, 0, "begin")

    arch.write_component_instantiation(f, dt, enable_pin=enable_pin, streams=streams)
    _write_clock_generation(f)
    _write_stimulus_generation(f, enable_pin)
    common.write(f, 0, "end architecture tb;", start="", end="\n\n")


def _write_clock_generation(f: TextIO) -> None:
    common.write(f, 1, "-- Clock generation", start="\n")
    common.write_lines(
        f,
        [
            (1, "CLK_GEN : process"),
            (1, "begin"),
            (2, "tb_clk <= '0';"),
            (2, "wait for CLK_PERIOD / 2;"),
            (2, "tb_clk <= '1';"),
            (2, "wait for CLK_PERIOD / 2;"),
            (1, "end process CLK_GEN;"),
        ],
    )


def _write_stimulus_generation(f: TextIO, enable_pin: bool = True) -> None:
    common.write(f, 1, "-- Stimulus generation", start="\n")
    lines = [
        (1, "process"),
        (1, "begin"),
        (2, "tb_rst <= '1';"),
        (2, "wait for CLK_PERIOD;"),
        (2, "tb_rst <= '0';"),
    ]
    if enable_pin:
        lines.append((2, "tb_en <= '1';"))
    lines += [
        (2, "-- WRITE CODE HERE"),
        (2, "wait;"),
        (1, "end process;"),
    ]
    common.write_lines(f, lines)
