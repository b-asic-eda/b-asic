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
    compress_control_columns: bool = True,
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
    compress_control_columns : bool
        Share compatible columns in the local control ROM.
    controls : sequence
        Scheduled controls for this unit; invariant fields are declared locally.
    external_control : bool, default: False
        Receive control signals from the enclosing architecture or generate them locally.
    """
    schedule_time = len(forward_backward_table)

    # Number of registers in this design
    reg_cnt = len(forward_backward_table[0].regs)

    output_sources = control.register_output_sources(memory)
    output_mux_tables = [
        {reg: index for index, reg in enumerate(sorted(set(sources.values())) or [-1])}
        for sources in output_sources
    ]

    # Back-edge register indices
    back_edges: set[tuple[int, int]] = {
        (frm, to)
        for entry in forward_backward_table
        for frm, to in entry.back_edge_to.items()
    }
    back_edge_table: dict[tuple[int, int], int] = {
        edge: i + 1 for i, edge in enumerate(back_edges)
    }

    #
    # Architecture declarative region begin
    #
    # Write architecture header
    common.write(f, 0, f"architecture rtl of {memory.entity_name} is", end="\n\n")
    control.local_constants(f, controls)
    local_table = (
        control.LocalControlTable(
            controls, memory.schedule_time, compress=compress_control_columns
        )
        if controls and not external_control
        else None
    )
    if local_table is not None:
        local_table.declarations(f)
    decoded_control = external_control or local_table is not None

    # Schedule time counter
    if not decoded_control:
        common.write(f, 1, "-- Schedule counter")
        common.signal_declaration(
            f,
            name="schedule_cnt_int",
            signal_type=f"integer range 0 to {schedule_time - 1}",
            name_pad=18,
        )

    # Shift register
    common.write(f, 1, "-- Shift register", start="\n")
    data_type = (
        f"std_logic_vector({dt.high} downto 0)" if std_logic_vector else dt.type_str
    )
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
        default_value=f"(others => {dt.init_val})",
    )

    # Back edge mux decoder
    common.write(f, 1, "-- Back-edge mux select signal", start="\n")
    common.signal_declaration(
        f,
        name="back_edge_mux_sel",
        signal_type=f"integer range 0 to {len(back_edges)}",
        name_pad=18,
    )

    # Output mux selector
    common.write(f, 1, "-- Output mux select signal", start="\n")
    for port, output_mux_table in enumerate(output_mux_tables):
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
        local_table.statements(f)

    # Schedule counter logic
    # Convert external unsigned schedule_cnt to integer
    if not decoded_control:
        common.write(
            f, 1, "-- Convert unsigned schedule counter to integer", start="\n"
        )
        common.write(f, 1, "schedule_cnt_int <= to_integer(schedule_cnt);")

    # Shift register back-edge decoding
    common.write(f, 1, "-- Shift register back-edge decoding", start="\n")
    if decoded_control:
        common.write(f, 1, "back_edge_mux_sel <= to_integer(ctrl_back_edge);")
    elif pipeline_back_edge_mux:
        common.synchronous_process_prologue(
            f, clk="clk", name="shift_reg_back_edge_decode_proc"
        )
        common.write(f, 3, "if en = '1' then")
        common.write(f, 4, "case schedule_cnt_int is")
        for time, entry in enumerate(forward_backward_table):
            if entry.back_edge_to:
                assert len(entry.back_edge_to) == 1
                for src, dst in entry.back_edge_to.items():
                    mux_idx = back_edge_table[(src, dst)]
                    time_val = (time - 1) % schedule_time
                    common.write_lines(
                        f,
                        [
                            (5, f"when {time_val} =>"),
                            (6, f"-- ({src} -> {dst})"),
                            (6, f"back_edge_mux_sel <= {mux_idx};"),
                        ],
                    )
        common.write_lines(
            f,
            [
                (5, "when others =>"),
                (6, "back_edge_mux_sel <= 0;"),
                (4, "end case;"),
                (3, "end if;"),
            ],
        )
        common.synchronous_process_epilogue(
            f,
            clk="clk",
            name="shift_reg_back_edge_decode_proc",
        )
    else:
        common.write(f, 1, "with schedule_cnt_int select")
        common.write(f, 2, "back_edge_mux_sel <=")
        for time, entry in enumerate(forward_backward_table):
            if entry.back_edge_to:
                assert len(entry.back_edge_to) == 1
                for src, dst in entry.back_edge_to.items():
                    mux_idx = back_edge_table[(src, dst)]
                    time_val = time % schedule_time
                    common.write(
                        f, 3, f"{mux_idx} when {time_val}, -- ({src} -> {dst})"
                    )
        common.write(f, 3, "0 when others;")

    # Shift register multiplexer logic
    common.write(f, 1, "-- Multiplexers for shift register", start="\n")
    common.synchronous_process_prologue(f, clk="clk", name="shift_reg_proc")
    if sync_rst:
        common.write(f, 3, "if rst = '1' then")
        for reg_idx in range(reg_cnt):
            common.write(f, 4, f"shift_reg({reg_idx}) <= {dt.init_val};")
        common.write(f, 3, "elsif en = '1' then")
    else:
        common.write(f, 3, "if en = '1' then")

    if reg_cnt:
        common.write(f, 3, "-- Default case")
        common.write(f, 3, "shift_reg(0) <= p_0_in;")
    for reg_idx in range(1, reg_cnt):
        common.write(f, 3, f"shift_reg({reg_idx}) <= shift_reg({reg_idx - 1});")
    common.write(f, 3, "case back_edge_mux_sel is")
    for edge, mux_sel in back_edge_table.items():
        common.write_lines(
            f,
            [
                (4, f"when {mux_sel} =>"),
                (5, f"shift_reg({edge[1]}) <= shift_reg({edge[0]});"),
            ],
        )
    common.write_lines(
        f,
        [
            (4, "when others => null;"),
            (3, "end case;"),
        ],
    )

    common.write(f, 3, "end if;")

    common.synchronous_process_epilogue(
        f,
        clk="clk",
        name="shift_reg_proc",
    )

    for port, (sources, output_mux_table) in enumerate(
        zip(output_sources, output_mux_tables, strict=True)
    ):
        selector = "out_mux_sel" if memory.output_count == 1 else f"out_mux_sel_{port}"
        control_port = (
            "ctrl_output" if memory.output_count == 1 else f"ctrl_output_{port}"
        )
        # Output multiplexer decoding logic
        common.write(f, 1, "-- Output multiplexer decoding logic", start="\n")
        if decoded_control:
            common.write(f, 1, f"{selector} <= to_integer({control_port});")
        elif pipeline_output_mux:
            decode_entries = [
                ((time - 1) % schedule_time, output_mux_table[register])
                for time, register in sources.items()
            ]
            common.synchronous_process_prologue(f, clk="clk", name=f"{selector}_proc")
            common.write(f, 3, "if en = '1' then")
            common.write(f, 4, "case schedule_cnt_int is")
            for time_val, sel in decode_entries:
                common.write(f, 5, f"when {time_val} =>")
                common.write(f, 6, f"{selector} <= {sel};")
            common.write_lines(
                f,
                [
                    (5, "when others =>"),
                    (6, f"{selector} <= 0;"),
                    (4, "end case;"),
                    (3, "end if;"),
                ],
            )
            common.synchronous_process_epilogue(
                f,
                clk="clk",
                name=f"{selector}_proc",
            )
        else:
            decode_entries = [
                (time, output_mux_table[register]) for time, register in sources.items()
            ]
            common.write(f, 1, "with schedule_cnt_int select")
            common.write(f, 2, f"{selector} <=")
            for time_val, sel in decode_entries:
                common.write(f, 3, f"{sel} when {time_val},")
            common.write(f, 3, "0 when others;")

        # Output multiplexer logic
        common.write(f, 1, "-- Output multiplexer", start="\n")
        mux_items = list(output_mux_table.items())
        common.write(f, 1, f"with {selector} select")
        common.write(f, 2, f"p_{port}_out <=")
        for reg_i, mux_i in mux_items:
            rhs = f"p_{-1 - reg_i}_in" if reg_i < 0 else f"shift_reg({reg_i})"
            common.write(f, 3, f"{rhs} when {mux_i},")
        common.write(f, 3, f"{dt.init_val} when others;")

    common.write(f, 0, "end architecture rtl;", start="\n")
