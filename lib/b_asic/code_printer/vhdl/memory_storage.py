"""
Module for VHDL code generation of memory based storage.
"""

import math
from typing import TYPE_CHECKING, TextIO, cast

from b_asic.code_printer.util import bin_str, selector_bits, time_bin_str
from b_asic.code_printer.vhdl import common, control
from b_asic.code_printer.vhdl.util import schedule_time_type, unsigned_type
from b_asic.data_type import _VhdlDataType
from b_asic.process import MemoryVariable, PlainMemoryVariable

if TYPE_CHECKING:
    from b_asic.architecture import Memory


def entity(
    f: TextIO,
    mem: "Memory",
    dt: _VhdlDataType,
    external_schedule_counter: bool = True,
    std_logic_vector: bool = False,
    controls=(),
    external_control: bool = False,
    control_reset: bool = False,
) -> None:
    """
    Generate entity for memory storage.

    Parameters
    ----------
    f : TextIO
        File object to write to.
    mem : :class:`~b_asic.architecture.Memory`
        Memory object to generate entity for.
    dt : :class:`~b_asic.data_type._VhdlDataType`
        Data type information.
    external_schedule_counter : bool, default: True
        If True, schedule counter is an input port. If False, it's generated internally.
    control_reset : bool, default: False
        Reset the registered local control word when the schedule restarts.
    controls : sequence
        Control ports supplied by the enclosing architecture.
    external_control : bool, default: False
        Receive control signals from the enclosing architecture or generate them internally.
    std_logic_vector : bool, default: False
        If True, use std_logic_vector for data signals. If False, use dt.type_str.
    """
    is_memory_variable = all(
        isinstance(process, MemoryVariable) for process in mem.collection
    )
    is_plain_memory_variable = all(
        isinstance(process, PlainMemoryVariable) for process in mem.collection
    )
    if not (is_memory_variable or is_plain_memory_variable):
        raise ValueError(
            "HDL can only be generated for ProcessCollection of (Plain)MemoryVariables"
        )

    declarations = ports(
        mem,
        dt,
        external_schedule_counter,
        std_logic_vector,
        ((item.port, item.vhdl_type) for item in controls),
        external_control,
        control_reset,
    )
    common.entity_declaration(f, mem.entity_name, ports=declarations)


def word_type(dt: _VhdlDataType, packed: bool) -> str:
    if packed and not dt.is_boolean:
        return f"std_logic_vector({dt.bits * (2 if dt.is_complex else 1) - 1} downto 0)"
    return dt.type_str


def ports(
    mem,
    dt,
    external_schedule_counter,
    std_logic_vector,
    control_ports,
    external_control,
    control_reset,
):
    ports = ["clk : in std_logic"]
    # Add rst port if internal schedule counter
    if not external_control and not external_schedule_counter:
        ports.append("rst : in std_logic")
    ports.append("en : in std_logic")
    if not external_control and external_schedule_counter:
        ports.append(f"schedule_cnt : in {schedule_time_type(mem.schedule_time)}")
    ports += [f"{name} : in {port_type}" for name, port_type in control_ports]
    data_type = word_type(dt, std_logic_vector)
    ports += [f"p_{count}_in : in {data_type}" for count in range(mem.input_count)]
    ports += [f"p_{count}_out : out {data_type}" for count in range(mem.output_count)]
    if control_reset and external_schedule_counter:
        ports.append("rst : in std_logic := '0'")
    return ports


def architecture(
    f: TextIO,
    memory: "Memory",
    dt: _VhdlDataType,
    *,
    output_sync: bool = True,
    external_schedule_counter: bool = True,
    std_logic_vector: bool = False,
    pipeline_control_signals: bool = False,
    external_control: bool = False,
    controls=(),
    share_memory_control: bool | None = None,
    compress_control_columns: control.CompressionOption = True,
    control_reset: bool = False,
    control_compression_strategy: control.CompressionStrategy = "greedy",
    control_compression_time_limit: float | None = None,
) -> None:
    """
    Generate the VHDL architecture for a memory-based storage architecture.

    Settings should be sanitized when calling this function, e.g. from calling
    generate_memory_based_storage_vhdl from one of the memory classes.

    Parameters
    ----------
    f : TextIO
        File object (or other TextIO object) to write the architecture onto.
    memory : :class:`~b_asic.architecture.Memory`
        Memory object to generate code for.
    dt : :class:`~b_asic.data_type.DataType`
        Meta information of data signals.
    output_sync : bool, default: True
        Add registers to the output signal.
    external_schedule_counter : bool, default: True
        If True, schedule counter comes from external input port.
        If False, schedule counter is generated internally with synchronous reset.
    std_logic_vector : bool, default: False
        If True, use std_logic_vector for data signals. If False, use dt.type_str.
    pipeline_control_signals : bool, default: False
        If True, register the control signals.
    share_memory_control : bool, optional
        Combine RAM addresses, write enables and forwarding selectors in one
        local control table instead of separate ROMs. By default, use a table
        when controls are supplied. External controls are already decoded.
    compress_control_columns : bool or dict, default: True
        Allow merging across different don't-care positions. Identical and
        complementary columns always share. A dict selects by entity name.
    control_compression_strategy : {"greedy", "heuristic", "hybrid"}, default: "greedy"
        Search strategy for merging don't-care columns.
    control_compression_time_limit : float or None, default: None
        Seconds per ROM for the hybrid solver, or None for no time limit.
    control_reset : bool, default: False
        Reset the registered local control word when the schedule restarts.
    controls : sequence
        Control ports supplied by the enclosing architecture.
    external_control : bool, default: False
        Receive control signals from the enclosing architecture or generate them locally.
    """
    # Code settings
    mem_depth = len(memory.assignment)
    mem_adress_bits = selector_bits(mem_depth)
    schedule_time = next(iter(memory.assignment)).schedule_time

    # Data type selection based on flag
    data_type = word_type(dt, std_logic_vector)
    initial = (
        "(others => '0')" if std_logic_vector and not dt.is_boolean else dt.init_val
    )

    # Address generation "ROM" (single non-pipelined table)
    elements_per_rom = int(
        2 ** math.ceil(math.log2(schedule_time))
    )  # Next power-of-two

    common.write(f, 0, f"architecture rtl of {memory.entity_name} is", end="\n\n")
    scheduled = controls or control.memory_controls(
        memory,
        {"output_sync": output_sync, "pipeline_mem_control": pipeline_control_signals},
    )
    if share_memory_control is None:
        share_memory_control = bool(controls)
    decoded_control = external_control or share_memory_control
    if decoded_control:
        control.local_constants(f, scheduled)
    local_table = None
    if share_memory_control and not external_control:
        local_table = control.LocalControlTable(
            scheduled,
            schedule_time,
            compress=control.compression_for(
                compress_control_columns, memory.entity_name
            ),
            strategy=control_compression_strategy,
            time_limit=control_compression_time_limit,
        )
        local_table.declarations(f)

    #
    # Architecture declarative region begin
    #
    # Schedule counter (only declare if internal)
    if not external_control and not external_schedule_counter:
        common.write(f, 1, "-- Schedule counter")
        common.signal_declaration(
            f,
            name="schedule_cnt",
            signal_type=schedule_time_type(schedule_time),
            default_value="(others => '0')",
        )

    common.write(f, 1, "-- HDL memory description")
    common.type_declaration(
        f,
        "mem_type",
        f"array(0 to {mem_depth - 1}) of {data_type}",
    )
    common.signal_declaration(
        f,
        name="memory",
        signal_type="mem_type",
        default_value=f"(others => {initial})",
    )

    ADR_LEN = (memory.schedule_time - 1).bit_length()

    # Address generation signals
    common.write(f, 1, "-- Memory address generation", start="\n")
    for i in range(memory.output_count):
        common.signal_declaration(f, f"read_port_{i}", data_type)
        common.signal_declaration(f, f"read_adr_{i}", unsigned_type(mem_adress_bits))
    for i in range(memory.input_count):
        common.signal_declaration(f, f"write_port_{i}", data_type)
        common.signal_declaration(f, f"write_adr_{i}", unsigned_type(mem_adress_bits))
        common.signal_declaration(f, f"write_en_{i}", "std_logic")

    # Address generation signals (single ROM instance)
    if not decoded_control:
        common.write(f, 1, "-- Address generation multiplexing signals", start="\n")
        for write_port_idx in range(memory.input_count):
            common.signal_declaration(
                f,
                f"write_adr_{write_port_idx}_0_0",
                unsigned_type(mem_adress_bits),
            )
        for write_port_idx in range(memory.input_count):
            common.signal_declaration(
                f,
                f"write_en_{write_port_idx}_0_0",
                signal_type="std_logic",
            )
        for read_port_idx in range(memory.output_count):
            common.signal_declaration(
                f,
                f"read_adr_{read_port_idx}_0_0",
                unsigned_type(mem_adress_bits),
            )

    # Type conversion signals for interface
    common.write(f, 1, "-- Type conversion for interface", start="\n")
    for i in range(memory.input_count):
        common.signal_declaration(
            f, f"p_{i}_in_internal", data_type, default_value=initial
        )
    for i in range(memory.output_count):
        common.signal_declaration(
            f, f"p_{i}_out_internal", data_type, default_value=initial
        )

    ports = memory.port_assignment
    single_port = memory.input_count == memory.output_count == 1
    forward_controls = [
        item for item in scheduled if item.port.startswith("ctrl_forward")
    ]

    # Forwarding selectors for registered outputs
    for item in forward_controls:
        common.signal_declaration(f, item.port.removeprefix("ctrl_"), item.vhdl_type)

    #
    # Architecture body begin
    #
    # common.write(f, 1, "begin")
    common.write(f, 0, "begin", start="\n", end="\n\n")
    if local_table is not None:
        local_table.statements(f, reset=control_reset or not external_schedule_counter)

    # Generate internal schedule counter if needed
    if not external_control and not external_schedule_counter:
        common.write(f, 1, "-- Schedule counter")
        common.synchronous_process_prologue(f, name="schedule_cnt_proc")
        common.write_lines(
            f,
            [
                (3, "if rst = '1' then"),
                (4, "schedule_cnt <= (others => '0');"),
                (3, "elsif en = '1' then"),
                (4, f"if schedule_cnt = {schedule_time - 1} then"),
                (5, "schedule_cnt <= (others => '0');"),
                (4, "else"),
                (5, "schedule_cnt <= schedule_cnt + 1;"),
                (4, "end if;"),
                (3, "end if;"),
            ],
        )
        common.synchronous_process_epilogue(
            f=f,
            name="schedule_cnt_proc",
            clk="clk",
        )

    # Type conversions
    common.write(f, 1, "-- Type conversions", start="\n")
    for i in range(memory.input_count):
        common.write(f, 1, f"p_{i}_in_internal <= p_{i}_in;")
    for i in range(memory.output_count):
        common.write(f, 1, f"p_{i}_out <= p_{i}_out_internal;")

    # Register control signals generated by address ROMs.
    if pipeline_control_signals and not decoded_control:
        common.write(f, 1, "-- Control signal registers", start="\n")
        common.synchronous_process_prologue(f, name="control_regs_proc")
        common.write(f, 3, "if en = '1' then")
        for i in range(memory.output_count):
            common.write(f, 4, f"read_adr_{i} <= read_adr_{i}_0_0;")
        for i in range(memory.input_count):
            common.write(f, 4, f"write_adr_{i} <= write_adr_{i}_0_0;")
            common.write(f, 4, f"write_en_{i} <= write_en_{i}_0_0;")
        common.write(f, 3, "end if;")
        common.synchronous_process_epilogue(f, clk="clk", name="control_regs_proc")

    # Infer the memory
    common.write(f, 1, "-- Memory", start="\n")
    common.asynchronous_read_memory(
        f=f,
        clk="clk",
        name=f"mem_{0}_proc",
        read_ports={
            (f"read_port_{i}", f"read_adr_{i}") for i in range(memory.output_count)
        },
        write_ports={
            (f"write_port_{i}", f"write_adr_{i}", f"write_en_{i}")
            for i in range(memory.input_count)
        },
        enable="en",
    )
    for i in range(memory.output_count):
        source = f"ctrl_read_adr_{i}" if decoded_control else f"read_adr_{i}_0_0"
        if decoded_control or not pipeline_control_signals:
            common.write(f, 1, f"read_adr_{i} <= {source};")
    for i in range(memory.input_count):
        if decoded_control or not pipeline_control_signals:
            for signal in (f"write_adr_{i}", f"write_en_{i}"):
                source = f"ctrl_{signal}" if decoded_control else f"{signal}_0_0"
                common.write(f, 1, f"{signal} <= {source};")
        common.write(f, 1, f"write_port_{i} <= p_{i}_in_internal;")

    # Each registered output can bypass any physical write port independently.
    if output_sync:
        common.write(f, 1, "-- Input and output assignments", start="\n")
        common.synchronous_process_prologue(f, name="output_reg_proc")
        common.write(f, 3, "if en = '1' then")
        for port, item in enumerate(forward_controls):
            selector = item.port.removeprefix("ctrl_")
            if single_port:
                common.write(f, 4, f"if {selector} = '1' then")
                common.write(f, 5, "p_0_out_internal <= p_0_in_internal;")
                common.write(f, 4, "else")
                common.write(f, 5, "p_0_out_internal <= read_port_0;")
                common.write(f, 4, "end if;")
            else:
                common.write(f, 4, f"case {selector} is")
                for write_port in range(memory.input_count):
                    value = bin_str(write_port + 1, item.bits)
                    common.write(
                        f,
                        5,
                        f'when "{value}" => p_{port}_out_internal <= p_{write_port}_in_internal;',
                    )
                common.write(
                    f, 5, f"when others => p_{port}_out_internal <= read_port_{port};"
                )
                common.write(f, 4, "end case;")
        common.write(f, 3, "end if;")
        common.synchronous_process_epilogue(f, clk="clk", name="output_reg_proc")
        for item in forward_controls:
            selector = item.port.removeprefix("ctrl_")
            if decoded_control:
                common.write(f, 1, f"{selector} <= {item.port};")
                continue
            if pipeline_control_signals:
                common.synchronous_process_prologue(f, name=f"{selector}_rom_proc")
                common.write(f, 3, "if en = '1' then")
                common.write(f, 4, "case schedule_cnt is")
                for time, value in enumerate(item.values):
                    literal = f"'{value}'" if single_port else f'"{value}"'
                    common.write(
                        f,
                        5,
                        f'when "{time_bin_str(time, schedule_time)}" => {selector} <= {literal};',
                    )
                default = "'-'" if single_port else "(others => '-')"
                common.write(f, 5, f"when others => {selector} <= {default};")
                common.write(f, 4, "end case;")
                common.write(f, 3, "end if;")
                common.synchronous_process_epilogue(
                    f, clk="clk", name=f"{selector}_rom_proc"
                )
            else:
                common.write(f, 1, "with schedule_cnt select", start="\n")
                common.write(f, 2, f"{selector} <=")
                for time, value in enumerate(item.values):
                    literal = f"'{value}'" if single_port else f'"{value}"'
                    common.write(
                        f, 3, f'{literal} when "{time_bin_str(time, schedule_time)}",'
                    )
                default = "'-'" if single_port else "(others => '-')"
                common.write(f, 3, f"{default} when others;")
    else:
        for i in range(memory.output_count):
            common.write(f, 1, f"p_{i}_out_internal <= read_port_{i};")

    if decoded_control:
        common.write(f, 0, "end architecture rtl;")
        return

    #
    # ROM Write address generation
    #
    common.write(f, 1, "--", start="\n")
    common.write(f, 1, "-- Memory write address generation", start="")
    common.write(f, 1, "--")

    for port in range(memory.input_count):
        # Extract all the write addresses
        write_list: list[tuple[int, MemoryVariable] | None] = [
            None for _ in range(schedule_time)
        ]
        for i, collection in enumerate(memory.assignment):
            for mv in collection:
                mv = cast("MemoryVariable", mv)
                if mv.start_time >= schedule_time:
                    raise ValueError("start_time greater than schedule_time")
                if ports[mv, None] == port and control.ram_write_required(
                    mv.execution_time, output_sync
                ):
                    write_list[mv.start_time] = (i, mv)

        common.process_prologue(
            f, sensitivity_list="schedule_cnt", name=f"mem_write_address_proc_{port}"
        )
        indent_offset = 0
        common.write(f, 3 + indent_offset, "case schedule_cnt is")
        for i, mv in filter(None, write_list[:elements_per_rom]):
            write_time = mv.start_time % schedule_time
            if pipeline_control_signals:
                write_time = (write_time - 1) % schedule_time
            bin_time = bin_str(write_time % elements_per_rom, ADR_LEN)
            common.write_lines(
                f,
                [
                    (
                        4 + indent_offset,
                        f"-- Variable {mv.name!r}, start time {mv.start_time}",
                    ),
                    (4 + indent_offset, (f'when "{bin_time}" =>')),
                    (
                        5 + indent_offset,
                        f"write_adr_{port}_0_0 <= to_unsigned({i}, write_adr_{port}_0_0'length);",
                    ),
                    (5 + indent_offset, f"write_en_{port}_0_0 <= '1';"),
                ],
            )
        common.write_lines(
            f,
            [
                (4 + indent_offset, "when others =>"),
                (5 + indent_offset, f"write_adr_{port}_0_0 <= (others => '-');"),
                (5 + indent_offset, f"write_en_{port}_0_0 <= '0';"),
                (3 + indent_offset, "end case;"),
            ],
        )
        common.process_epilogue(
            f, sensitivity_list="clk", name=f"mem_write_address_proc_{port}"
        )
        common.blank(f)

    #
    # ROM read address generation
    #
    common.write(f, 1, "--", start="\n")
    common.write(f, 1, "-- Memory read address generation", start="")
    common.write(f, 1, "--")

    for port in range(memory.output_count):
        # Extract all the read addresses
        read_list: list[tuple[int, MemoryVariable] | None] = [
            None for _ in range(schedule_time)
        ]
        for i, collection in enumerate(memory.assignment):
            for mv in collection:
                mv = cast("MemoryVariable", mv)
                for read_time in sorted(set(mv.reads.values())):
                    if ports[mv, read_time] != port:
                        continue
                    read_list[(mv.start_time + read_time) % schedule_time] = (i, mv)

        common.process_prologue(
            f, sensitivity_list="schedule_cnt", name=f"mem_read_address_proc_{port}"
        )
        indent_offset = 0
        common.write(f, 3 + indent_offset, "case schedule_cnt is")
        for idx in range(elements_per_rom):
            if idx < schedule_time:
                tp = read_list[idx]
                if tp is None:
                    continue
                i = tp[0]
                mv = tp[1]
                time = idx % elements_per_rom
                if output_sync:
                    time -= 1  # Account for output register
                if pipeline_control_signals:
                    time -= 1  # Account for control-signal register stage
                time = time % schedule_time
                common.write_lines(
                    f,
                    [
                        (
                            4 + indent_offset,
                            f"-- Variable {mv.name!r}, start time {mv.start_time}",
                        ),
                        (
                            4 + indent_offset,
                            f'when "{bin_str(time, ADR_LEN)}" =>',
                        ),
                        (
                            5 + indent_offset,
                            f"read_adr_{port}_0_0 <= to_unsigned({i}, read_adr_{port}_0_0'length);",
                        ),
                    ],
                )
        common.write_lines(
            f,
            [
                (4 + indent_offset, "when others =>"),
                (
                    5 + indent_offset,
                    f"read_adr_{port}_0_0 <= to_unsigned(0, read_adr_{port}_0_0'length);",
                ),
                (3 + indent_offset, "end case;"),
            ],
        )
        common.process_epilogue(
            f, sensitivity_list="clk", name=f"mem_read_address_proc_{port}"
        )
        common.blank(f)

    common.write(f, 0, "end architecture rtl;")
