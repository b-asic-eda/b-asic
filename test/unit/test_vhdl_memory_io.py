"""VHDL generation for scheduled external memory interfaces."""

import io
import subprocess

import pytest

from b_asic.architecture import Architecture, ProcessingElement
from b_asic.code_printer import VhdlPrinter
from b_asic.data_type import DataType, NumRepresentation
from b_asic.list_schedulers import HybridScheduler
from b_asic.process import MemoryVariable, OperatorProcess
from b_asic.resource_assigner import assign_processing_elements_and_memories
from b_asic.resources import ProcessCollection
from b_asic.schedule import Schedule
from b_asic.sfg_generators import ldlt_matrix_inverse
from b_asic.signal_type import SignalType
from b_asic.special_operations import MemoryRead, MemoryWrite
from test.vhdl import vhdl_commands


def _architecture(latency=2, signal_type=None):
    reads = [
        MemoryRead(0, memory_name="A", latency=latency, signal_type=signal_type),
        MemoryRead(17, memory_name="B", latency=latency, signal_type=signal_type),
    ]
    writes = [
        MemoryWrite(7, reads[0], memory_name="C", signal_type=signal_type),
        MemoryWrite(8, reads[1], memory_name="C", signal_type=signal_type),
    ]
    schedule_time = 8
    read_pe = ProcessingElement(
        ProcessCollection(
            [OperatorProcess(0, reads[0]), OperatorProcess(2, reads[1])], schedule_time
        ),
        entity_name="reader",
    )
    write_pe = ProcessingElement(
        ProcessCollection(
            [
                OperatorProcess(latency, writes[0]),
                OperatorProcess(2 + latency, writes[1]),
            ],
            schedule_time,
        ),
        entity_name="writer",
    )
    direct = ProcessCollection(
        [
            MemoryVariable(latency, reads[0].output(0), {writes[0].input(0): 0}),
            MemoryVariable(2 + latency, reads[1].output(0), {writes[1].input(0): 0}),
        ],
        schedule_time,
    )
    return Architecture([read_pe, write_pe], [], "memory_design", direct)


@pytest.mark.parametrize(
    ("maximum", "bits"), [(0, 1), (1, 1), (7, 3), (8, 4), (17, 5), (255, 8), (256, 9)]
)
@pytest.mark.parametrize("operation_type", [MemoryRead, MemoryWrite])
def test_address_width_uses_values(maximum, bits, operation_type):
    pe = ProcessingElement(
        ProcessCollection(
            [
                OperatorProcess(0, operation_type(0)),
                OperatorProcess(1, operation_type(maximum)),
            ],
            4,
        ),
        entity_name="memory_access",
    )
    printer = VhdlPrinter(dt=DataType(8))
    code = printer.print_ProcessingElement(pe)
    assert f"p_memory_0_address : out std_logic_vector({bits - 1} downto 0)" in code
    assert pe.control_table == {}


@pytest.mark.parametrize("address", [-1, 1.5, "3"])
def test_invalid_address(address):
    pe = ProcessingElement(
        ProcessCollection([OperatorProcess(0, MemoryRead(address))], 2),
        entity_name="memory_access",
    )
    with pytest.raises(ValueError, match="non-negative integers"):
        VhdlPrinter(dt=DataType(8)).print_ProcessingElement(pe)


def test_local_columns_shared_across_memory_io_tables():
    reader, _ = _architecture().processing_elements
    code = VhdlPrinter(dt=DataType(8)).print_ProcessingElement(reader)
    # Bank B is requested in the cycle that bank A returns. The address,
    # request enable, and return mux must all use the same physical column.
    assert "signal local_control_word : std_logic_vector(2 downto 0);" in code
    assert (
        "alias bank_1_address : std_logic_vector(4 downto 0) is local_decoded_word(7 downto 3);"
        in code
    )
    assert "alias bank_1_active : std_logic is local_decoded_word(2);" in code
    assert (
        "alias return_bank : unsigned(1 downto 0) is local_decoded_word_unsigned(1 downto 0);"
        in code
    )
    assert "local_decoded_word_unsigned <= unsigned(local_decoded_word);" in code
    assert '0 => "001"' in code
    assert '2 => "010"' in code
    assert '4 => "100"' in code
    bit = "local_control_word"
    assert (
        f"local_decoded_word <= {bit}(0) & {bit}(1) & '0' & '0' & '0' & "
        f"{bit}(1) & {bit}(1) & {bit}(2) & {bit}(1);"
    ) in code


def test_requests_and_read_return_timing():
    arch = _architecture()
    reader, writer = arch.processing_elements
    printer = VhdlPrinter(dt=DataType(8))
    read_code = printer.print_ProcessingElement(reader, compress_control_columns=False)
    write_code = printer.print_ProcessingElement(writer, compress_control_columns=False)
    assert "-- memory_0: memory name 'A'" in read_code
    assert "-- memory_1: memory name 'B'" in read_code
    assert "p_memory_0_enable <= en and bank_0_active;" in read_code
    assert "p_memory_1_enable <= en and bank_1_active;" in read_code
    # B's address bits share with its enable and the low return-bank bit.
    assert (
        "local_control_word(1) & '0' & '0' & '0' & local_control_word(1)" in read_code
    )
    assert '0 => "001"' in read_code
    assert '2 => "010"' in read_code
    assert '4 => "100"' in read_code
    assert "p_memory_0_0_in when 1" in read_code
    assert "p_memory_1_0_in when 2" in read_code
    # Writer address 7 or 8: the three low address bits are identical.
    assert (
        "local_control_word(1) & local_control_word(1) & local_control_word(1)"
        in write_code
    )
    assert '2 => "110"' in write_code
    assert '4 => "101"' in write_code
    assert "res_overflow_0_reg" not in read_code


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"centralize_control": False},
        {"centralize_control": True, "pipeline_control": True},
        {"io_registers": True},
        {"enable_pin": False},
    ],
)
def test_architecture_wiring_and_enable(options):
    arch = _architecture()
    printer = VhdlPrinter(dt=DataType(8))
    code = printer.print_Architecture(arch, **options)
    assert "reader_memory_0_address : out std_logic_vector(0 downto 0)" in code
    assert "reader_memory_1_address : out std_logic_vector(4 downto 0)" in code
    assert "writer_memory_0_address : out std_logic_vector(3 downto 0)" in code
    assert "p_memory_1_address => reader_memory_1_address" in code
    assert "p_memory_0_enable => writer_memory_0_enable" in code
    enable = (
        "'1'"
        if options.get("enable_pin") is False
        else ("en_internal" if options.get("io_registers") else "en")
    )
    assert f"memory_io_en <= {enable} and not rst;" in code
    assert "en => memory_io_en" in code
    assert "reader_memory_0_0_in_internal" not in code
    declaration = io.StringIO()
    arch.write_component_declaration(declaration, printer._dt)
    assert "reader_memory_1_address" in declaration.getvalue()


@pytest.mark.vhdl
@pytest.mark.parametrize(
    "data_type",
    [
        DataType(8),
        DataType(8, is_complex=True),
        DataType((5, 10), num_repr=NumRepresentation.FLOATING_POINT),
    ],
)
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"centralize_control": False},
        {"centralize_control": True, "pipeline_control": True, "io_registers": True},
    ],
)
def test_generate_and_compile(tmp_path, data_type, options):
    arch = _architecture()
    printer = VhdlPrinter(dt=data_type)
    printer.print(arch=arch, path=tmp_path, **options)
    for command in vhdl_commands(
        printer.get_compile_order(arch), arch.entity_name, simulate=False
    ):
        result = subprocess.run(
            command,
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.vhdl
def test_matrix_inverse_memory_codegen(tmp_path):
    graph = ldlt_matrix_inverse(2, pe="mads", mem=True)
    for operation_type in ("mads", "rec"):
        graph.set_latency_of_type_name(operation_type, 2)
        graph.set_execution_time_of_type_name(operation_type, 1)
    graph.set_latency_of_type_name("read", 2)
    schedule = Schedule(
        graph,
        HybridScheduler(
            input_times={f"read{i}": i for i in range(3)},
            output_delta_times={f"write{2 - i}": i for i in range(3)},
        ),
    )
    pes, memories, direct = assign_processing_elements_and_memories(
        schedule,
        strategy="left_edge",
        memory_read_ports=1,
        memory_write_ports=1,
        memory_total_ports=2,
    )
    arch = Architecture(pes, memories, "inverse_memory", direct)
    printer = VhdlPrinter(dt=DataType((4, 4)))
    printer.print(arch=arch, path=tmp_path)
    for command in vhdl_commands(
        printer.get_compile_order(arch), arch.entity_name, simulate=False
    ):
        result = subprocess.run(
            command,
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.vhdl
@pytest.mark.parametrize("kind", list(SignalType))
def test_memory_timing_enable_and_reset_simulation(tmp_path, kind):
    arch = _architecture(signal_type=kind)
    printer = VhdlPrinter(dt=DataType(8), integer_bits=12)
    printer.print(arch=arch, path=tmp_path)
    data_type, zero, first, second = {
        SignalType.ALGORITHM: (
            "std_logic_vector(7 downto 0)",
            "(others => '0')",
            'x"25"',
            'x"5A"',
        ),
        SignalType.INTEGER: (
            "std_logic_vector(11 downto 0)",
            "(others => '0')",
            'x"825"',
            'x"45A"',
        ),
        SignalType.BOOLEAN: ("std_logic", "'0'", "'1'", "'0'"),
    }[kind]
    testbench = f"""
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity memory_test is end entity;
architecture test of memory_test is
    signal clk : std_logic := '0';
    signal rst, en : std_logic := '1';
    signal a_data, b_data, c_data : {data_type};
    signal a_address : std_logic_vector(0 downto 0);
    signal b_address : std_logic_vector(4 downto 0);
    signal c_address : std_logic_vector(3 downto 0);
    signal a_enable, b_enable, c_enable : std_logic;
    signal a_pending, b_pending : {data_type} := {zero};
    signal writes : natural := 0;
begin
    clk <= not clk after 5 ns;
    dut : entity work.memory_design port map (
        clk => clk, rst => rst, en => en,
        reader_memory_0_0_in => a_data,
        reader_memory_0_address => a_address,
        reader_memory_0_enable => a_enable,
        reader_memory_1_0_in => b_data,
        reader_memory_1_address => b_address,
        reader_memory_1_enable => b_enable,
        writer_memory_0_0_out => c_data,
        writer_memory_0_address => c_address,
        writer_memory_0_enable => c_enable
    );
    memory_model : process(clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                a_pending <= {zero}; b_pending <= {zero};
                a_data <= {zero}; b_data <= {zero};
                writes <= 0;
            elsif en = '1' then
                -- Two-cycle external read latency, with stalls shared by the design.
                a_data <= a_pending; b_data <= b_pending;
                if a_enable = '1' then
                    assert unsigned(a_address) = 0 report "wrong A address" severity failure;
                    a_pending <= {first};
                end if;
                if b_enable = '1' then
                    assert unsigned(b_address) = 17 report "wrong B address" severity failure;
                    b_pending <= {second};
                end if;
                if c_enable = '1' then
                    if writes mod 2 = 0 then
                        assert unsigned(c_address) = 7 and c_data = {first}
                            report "wrong first write address/data/latency" severity failure;
                    else
                        assert unsigned(c_address) = 8 and c_data = {second}
                            report "wrong second write address/data/latency" severity failure;
                    end if;
                    writes <= writes + 1;
                end if;
            end if;
        end if;
    end process;
    stimulus : process
    begin
        wait for 12 ns;
        assert a_enable = '0' and b_enable = '0' and c_enable = '0'
            report "access during reset" severity failure;
        rst <= '0';
        wait until falling_edge(clk);
        wait until rising_edge(clk);
        wait for 1 ns;
        assert c_enable = '1' report "missing first write" severity failure;
        en <= '0';
        wait for 1 ns;
        assert a_enable = '0' and b_enable = '0' and c_enable = '0'
            report "access while disabled" severity failure;
        wait for 20 ns;
        en <= '1';
        wait for 100 ns;
        assert writes >= 2 report "missing writes after resume" severity failure;
        std.env.stop;
        wait;
    end process;
end architecture;
"""
    (tmp_path / "memory_test.vhdl").write_text(testbench)
    sources = [*printer.get_compile_order(arch), "memory_test.vhdl"]
    for command in vhdl_commands(sources, "memory_test", stop_time="200ns"):
        result = subprocess.run(
            command,
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
