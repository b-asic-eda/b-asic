"""Integration checks at the boundaries between VHDL generators."""

import io

import pytest

from b_asic import Constant, Output
from b_asic.architecture import Architecture, ProcessingElement
from b_asic.code_printer import VhdlPrinter
from b_asic.code_printer.util import selector_bits
from b_asic.code_printer.vhdl import common, test_bench
from b_asic.data_type import DataType, NumRepresentation
from b_asic.process import MemoryVariable, OperatorProcess
from b_asic.resources import ProcessCollection
from test.unit.test_multiport_codegen import make_architecture, simulate


@pytest.mark.parametrize(("depth", "bits"), [(1, 1), (15, 4), (16, 4), (17, 5)])
def test_ram_address_width(depth, bits):
    assert selector_bits(depth) == bits


@pytest.mark.parametrize("storage", ["RAM", "register"])
@pytest.mark.parametrize(
    ("dt", "vhdl_2008"),
    [
        (DataType(16, input_wl=8, output_wl=12), False),
        (DataType(16, is_complex=True), False),
        (
            DataType(
                (5, 10), num_repr=NumRepresentation.FLOATING_POINT, is_complex=True
            ),
            True,
        ),
        (DataType((5, 10), num_repr=NumRepresentation.FLOATING_POINT), True),
    ],
)
def test_vector_storage_and_generated_bench(tmp_path, storage, dt, vhdl_2008):
    arch = make_architecture(1, 2, storage)
    printer = VhdlPrinter(dt=dt, vhdl_2008=vhdl_2008)
    printer.print(arch=arch, path=tmp_path, std_logic_vector=True, enable_pin=False)
    bench = io.StringIO()
    common.ieee_header(bench)
    test_bench.entity(bench, arch)
    test_bench.architecture(bench, arch, printer._dt, enable_pin=False)
    assert "tb_en" not in bench.getvalue()
    assert "wait;\n" in bench.getvalue()
    (tmp_path / "bench.vhdl").write_text(bench.getvalue())
    simulate(
        tmp_path,
        [*printer.get_compile_order(arch), "bench.vhdl"],
        """
entity tb is end;
architecture sim of tb is begin
    bench: entity work.multiport_tb;
    process begin wait for 10 ns; report "PASS"; std.env.stop; wait; end process;
end;
""",
    )


@pytest.mark.parametrize("central", [False, True])
def test_mid_schedule_control_reset(tmp_path, central):
    values = [Constant(1), Constant(2)]
    sinks = [Output(value) for value in values]
    for i, (value, sink) in enumerate(zip(values, sinks, strict=True)):
        value.graph_id, sink.graph_id = f"c{i}", f"o{i}"
    pes = [
        ProcessingElement(
            ProcessCollection([OperatorProcess(i, op) for i, op in enumerate(ops)], 2),
            entity_name=name,
        )
        for ops, name in [(values, "constants"), (sinks, "sink")]
    ]
    direct = ProcessCollection(
        [
            MemoryVariable(i, value.output(0), {sink.input(0): 0}, f"v{i}")
            for i, (value, sink) in enumerate(zip(values, sinks, strict=True))
        ],
        2,
    )
    arch = Architecture(pes, [], "alternating", direct_interconnects=direct)
    printer = VhdlPrinter(dt=DataType((8, 0)))
    printer.print(
        arch=arch, path=tmp_path, centralize_control=central, pipeline_pe_control=True
    )
    simulate(
        tmp_path,
        printer.get_compile_order(arch),
        """
library ieee;
use ieee.std_logic_1164.all;
entity tb is end;
architecture sim of tb is
    signal clk, rst, en : std_logic := '0';
    signal result : std_logic_vector(7 downto 0);
begin
    dut: entity work.alternating port map(clk, rst, en, result);
    process
        procedure tick is begin clk <= '1'; wait for 1 ns; clk <= '0'; wait for 1 ns; end;
    begin
        rst <= '1'; wait for 1 ns; tick;
        en <= '1'; rst <= '0'; wait for 1 ns;
        assert result = x"01" severity failure;
        tick; assert result = x"02" severity failure;
        -- Reset while stalled on the other word: reset must take priority over enable.
        en <= '0'; rst <= '1'; tick; rst <= '0'; tick;
        en <= '1'; wait for 1 ns;
        assert result = x"01" severity failure;
        tick; assert result = x"02" severity failure;
        report "PASS"; wait;
    end process;
end;
""",
    )


def test_design_name_collisions(tmp_path, arch_simple):
    printer = VhdlPrinter(dt=DataType(8, is_complex=True))
    for name in (
        arch_simple.entity_name.upper(),
        arch_simple.memories[0].entity_name,
        "Types",
    ):
        arch_simple.processing_elements[0].set_entity_name(name)
        with pytest.raises(ValueError, match="Duplicate VHDL design unit"):
            printer.print(arch=arch_simple, path=tmp_path)
        assert not list(tmp_path.iterdir())


def test_render_failure_preserves_existing_design(tmp_path, arch_simple, monkeypatch):
    printer = VhdlPrinter(dt=DataType(8))
    printer.print(arch=arch_simple, path=tmp_path, ip_xact="2014")
    saved = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    def fail(*args, **kwargs):
        raise ValueError("metadata rendering failed")

    monkeypatch.setattr(printer, "print_ip_xact", fail)
    with pytest.raises(ValueError, match="metadata rendering failed"):
        printer.print(arch=arch_simple, path=tmp_path, ip_xact="2014", vhdl_ls=True)
    assert saved == {path.name: path.read_bytes() for path in tmp_path.iterdir()}
