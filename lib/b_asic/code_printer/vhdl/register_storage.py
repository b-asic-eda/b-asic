"""
Module for VHDL code generation of register based storage.
"""

from typing import TYPE_CHECKING, TextIO

from b_asic.code_printer.vhdl import common, control, memory_storage
from b_asic.data_type import _VhdlDataType
from b_asic.resources import _ForwardBackwardTable

if TYPE_CHECKING:
    from b_asic.architecture import Memory


def entity(
    f: TextIO,
    memory: "Memory",
    dt: _VhdlDataType,
    std_logic_vector: bool = True,
    controls=(),
    external_control: bool = False,
    control_reset: bool = False,
) -> None:
    """
    Generate entity for register-based storage.

    Parameters
    ----------
    f : TextIO
        File object to write to.
    memory : :class:`~b_asic.architecture.Memory`
        Memory object to generate entity for.
    dt : :class:`~b_asic.data_type._VhdlDataType`
        Data type information.
    std_logic_vector : bool, default: True
        If True, use std_logic_vector for data signals. If False, use dt.type_str.
    control_reset : bool, default: False
        Reset the registered local control word when the schedule restarts.
    controls : sequence
        Control ports supplied by the enclosing architecture.
    external_control : bool, default: False
        Receive control signals from the enclosing architecture or generate them internally.
    """
    memory_storage.entity(
        f,
        memory,
        dt,
        external_schedule_counter=True,
        std_logic_vector=std_logic_vector,
        controls=controls,
        external_control=external_control,
        control_reset=control_reset,
    )


def architecture(
    f: TextIO,
    forward_backward_table: "_ForwardBackwardTable",
    memory: "Memory",
    dt: _VhdlDataType,
    sync_rst: bool = False,
    async_rst: bool = False,
    std_logic_vector: bool = True,
    pipeline_output_mux: bool = False,
    pipeline_back_edge_mux: bool = False,
    external_control: bool = False,
    controls=(),
    compress_control_columns: control.CompressionOption = True,
    control_reset: bool = False,
    share_memory_control: bool | None = None,
    control_compression_strategy: control.CompressionStrategy = "greedy",
    control_compression_time_limit: float | None = None,
) -> None:
    """
    Generate architecture for register-based storage.

    Parameters
    ----------
    f : TextIO
        File object to write to.
    forward_backward_table : :class:`~b_asic.resources._ForwardBackwardTable`
        Forward-backward allocation table.
    memory : :class:`~b_asic.architecture.Memory`
        Memory object.
    dt : :class:`~b_asic.data_type._VhdlDataType`
        Data type information.
    sync_rst : bool, default: False
        Enable synchronous reset.
    async_rst : bool, default: False
        Enable asynchronous reset.
    std_logic_vector : bool, default: True
        If True, use std_logic_vector for data signals. If False, use dt.type_str.
    pipeline_output_mux : bool, default: False
        If True, register the output multiplexer select signal, decoding it one
        clock cycle earlier to compensate for the added register stage.
    pipeline_back_edge_mux : bool, default: False
        If True, register the back-edge multiplexer select signal, decoding it
        one clock cycle earlier to compensate for the added register stage.
    external_control : bool, default: False
        Receive decoded selectors from the enclosing architecture instead of
        generating local control, regardless of ``share_memory_control``.
    controls : sequence, optional
        Scheduled binary selector fields. If omitted, derive the fields needed
        for shared control from the memory assignment and mux pipeline settings.
    compress_control_columns : bool or dict, default: True
        Allow merging across different don't-care positions. Identical and
        complementary columns always share. A dict selects by entity name.
    control_compression_strategy : {"greedy", "heuristic", "hybrid"}, default: "greedy"
        Search strategy for merging don't-care columns.
    control_compression_time_limit : float or None, default: None
        Seconds per ROM for the hybrid solver, or None for no time limit.
    control_reset : bool, default: False
        Reset the registered local control word when the schedule restarts.
    share_memory_control : bool, optional
        Combine back-edge and output mux selectors in one local control ROM.
        If False, decode each selector directly from the schedule counter.
        By default, share control only when controls are supplied.
    """
    schedule_time = len(forward_backward_table)

    # Number of registers in this design
    reg_cnt = len(forward_backward_table[0].regs)

    output_sources = control.register_output_sources(memory)
    output_mux_tables = [
        control.register_output_codes(sources) for sources in output_sources
    ]
    back_edge_table, back_schedule = control.register_back_edge_codes(
        forward_backward_table
    )
    has_output_mux = any(len(codes) > 1 for codes in output_mux_tables)

    #
    # Architecture declarative region begin
    #
    # Write architecture header
    common.write(f, 0, f"architecture rtl of {memory.entity_name} is", end="\n\n")
    if share_memory_control is None:
        share_memory_control = bool(controls)
    decoded_control = external_control or share_memory_control
    local_table = None
    if decoded_control:
        scheduled = controls or control.memory_controls(
            memory,
            {
                "pipeline_back_edge_mux": pipeline_back_edge_mux,
                "pipeline_output_mux": pipeline_output_mux,
            },
        )
        control.local_constants(f, scheduled)
        if not external_control:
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

    needs_counter = not decoded_control and (bool(back_edge_table) or has_output_mux)
    if needs_counter:
        common.write(f, 1, "-- Schedule counter")
        common.signal_declaration(
            f,
            name="schedule_cnt_int",
            signal_type=f"integer range 0 to {schedule_time - 1}",
            name_pad=18,
        )

    initial = (
        "(others => '0')" if std_logic_vector and not dt.is_boolean else dt.init_val
    )
    # Shift register
    if reg_cnt:
        common.write(f, 1, "-- Shift register", start="\n")
        data_type = memory_storage.word_type(dt, std_logic_vector)
        common.type_declaration(
            f,
            name="shift_reg_type",
            alias=f"array(0 to {reg_cnt}-1) of {data_type}",
        )
        common.signal_declaration(
            f,
            name="shift_reg",
            signal_type="shift_reg_type",
            name_pad=18,
            default_value=f"(others => {initial})",
        )

    # Back edge mux decoder
    if back_edge_table:
        common.write(f, 1, "-- Back-edge mux select signal", start="\n")
        common.signal_declaration(
            f,
            name="back_edge_mux_sel",
            signal_type=f"integer range 0 to {len(back_edge_table)}",
            name_pad=18,
        )

    # Output mux selector
    if has_output_mux:
        common.write(f, 1, "-- Output mux select signal", start="\n")
    for port, output_mux_table in enumerate(output_mux_tables):
        if len(output_mux_table) == 1:
            continue
        selector = "out_mux_sel" if memory.output_count == 1 else f"out_mux_sel_{port}"
        common.signal_declaration(
            f,
            name=selector,
            signal_type=f"integer range 0 to {len(output_mux_table) - 1}",
            name_pad=18,
        )

    #
    # Architecture body begin
    #
    common.write(f, 0, "begin", start="\n", end="\n\n")
    if local_table is not None:
        local_table.statements(f, reset=control_reset)

    # Schedule counter logic
    # Convert external unsigned schedule_cnt to integer
    if needs_counter:
        common.write(
            f, 1, "-- Convert unsigned schedule counter to integer", start="\n"
        )
        common.write(f, 1, "schedule_cnt_int <= to_integer(schedule_cnt);")

    if back_edge_table:
        common.write(f, 1, "-- Shift register back-edge decoding", start="\n")
        if decoded_control:
            common.write(f, 1, "back_edge_mux_sel <= to_integer(ctrl_back_edge);")
        else:
            _write_selector_decode(
                f,
                "back_edge_mux_sel",
                back_schedule,
                schedule_time,
                pipeline_back_edge_mux,
            )

    if reg_cnt:
        _write_shift_register(f, reg_cnt, initial, sync_rst, back_edge_table)

    for port, (sources, output_mux_table) in enumerate(
        zip(output_sources, output_mux_tables, strict=True)
    ):
        if len(output_mux_table) == 1:
            source = _register_source(next(iter(output_mux_table)))
            common.write(f, 1, f"p_{port}_out <= {source};", start="\n")
            continue
        selector = "out_mux_sel" if memory.output_count == 1 else f"out_mux_sel_{port}"
        control_port = (
            "ctrl_output" if memory.output_count == 1 else f"ctrl_output_{port}"
        )
        # Output multiplexer decoding logic
        common.write(f, 1, "-- Output multiplexer decoding logic", start="\n")
        if decoded_control:
            common.write(f, 1, f"{selector} <= to_integer({control_port});")
        else:
            codes = {
                time: output_mux_table[register] for time, register in sources.items()
            }
            _write_selector_decode(
                f, selector, codes, schedule_time, pipeline_output_mux
            )

        # Output multiplexer logic
        common.write(f, 1, "-- Output multiplexer", start="\n")
        common.write(f, 1, f"with {selector} select")
        common.write(f, 2, f"p_{port}_out <=")
        for register, code in output_mux_table.items():
            common.write(f, 3, f"{_register_source(register)} when {code},")
        common.write(f, 3, f"{initial} when others;")

    common.write(f, 0, "end architecture rtl;", start="\n")


def _register_source(register: int) -> str:
    return f"p_{-1 - register}_in" if register < 0 else f"shift_reg({register})"


def _write_selector_decode(
    f: TextIO, selector: str, codes: dict[int, int], period: int, registered: bool
) -> None:
    """Decode a stand-alone mux when no local or external control word is supplied."""
    if not registered:
        common.write(f, 1, "with schedule_cnt_int select")
        common.write(f, 2, f"{selector} <=")
        for time, code in sorted(codes.items()):
            common.write(f, 3, f"{code} when {time},")
        common.write(f, 3, "0 when others;")
        return

    name = f"{selector}_proc"
    common.synchronous_process_prologue(f, clk="clk", name=name)
    common.write(f, 3, "if en = '1' then")
    common.write(f, 4, "case schedule_cnt_int is")
    for time, code in sorted(codes.items()):
        common.write(f, 5, f"when {(time - 1) % period} => {selector} <= {code};")
    common.write_lines(
        f,
        [
            (5, f"when others => {selector} <= 0;"),
            (4, "end case;"),
            (3, "end if;"),
        ],
    )
    common.synchronous_process_epilogue(f, clk="clk", name=name)


def _write_shift_register(
    f: TextIO,
    reg_cnt: int,
    init_val: str,
    sync_rst: bool,
    back_edges: dict[tuple[int, int], int],
) -> None:
    common.synchronous_process_prologue(f, clk="clk", name="shift_reg_proc")
    if sync_rst:
        common.write(f, 3, "if rst = '1' then")
        for register in range(reg_cnt):
            common.write(f, 4, f"shift_reg({register}) <= {init_val};")
        common.write(f, 3, "elsif en = '1' then")
    else:
        common.write(f, 3, "if en = '1' then")

    common.write(f, 4, "shift_reg(0) <= p_0_in;")
    for register in range(1, reg_cnt):
        common.write(f, 4, f"shift_reg({register}) <= shift_reg({register - 1});")
    if back_edges:
        common.write(f, 4, "case back_edge_mux_sel is")
        for (src, dst), code in back_edges.items():
            common.write(f, 5, f"when {code} =>")
            common.write(f, 6, f"shift_reg({dst}) <= shift_reg({src});")
        common.write(f, 5, "when others => null;")
        common.write(f, 4, "end case;")
    common.write(f, 3, "end if;")
    common.synchronous_process_epilogue(f, clk="clk", name="shift_reg_proc")
