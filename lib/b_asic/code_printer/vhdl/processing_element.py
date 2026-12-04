"""
Module for VHDL code generation of processing elements.
"""

from typing import TYPE_CHECKING, TextIO

import apytypes as apy
import numpy as np

from b_asic.code_printer.util import bin_str, time_bin_str
from b_asic.code_printer.vhdl import common, control, memory_io
from b_asic.code_printer.vhdl.util import schedule_time_type
from b_asic.data_type import _VhdlDataType
from b_asic.process import OperatorProcess
from b_asic.special_operations import Input, Output

if TYPE_CHECKING:
    from b_asic.architecture import ProcessingElement


def entity(f: TextIO, pe: "ProcessingElement", dt: _VhdlDataType, controls=()) -> None:
    if not all(isinstance(process, OperatorProcess) for process in pe.collection):
        raise ValueError(
            "HDL can only be generated for ProcessCollection of OperatorProcesses"
        )

    ports = [
        "clk : in std_logic",
        "en : in std_logic",
        f"schedule_cnt : in {schedule_time_type(pe.schedule_time)}",
    ]
    ports += [f"{item.port} : in {item.vhdl_type}" for item in controls]
    ports += [
        f"p_{count}_in : in {dt.for_port(pe, count).type_str}"
        for count in range(pe.input_count)
    ]
    if pe.operation_type == Input:
        ports.extend(dt.get_input_port_declaration("p"))

    ports += [
        f"p_{count}_out : out {dt.for_port(pe, count, output=True).type_str}"
        for count in range(pe.output_count)
    ]
    if pe.operation_type == Output:
        ports.extend(dt.get_output_port_declaration("p"))

    ports.extend(memory_io.ports(pe, dt, "p"))

    common.entity_declaration(f, pe.entity_name, ports=ports)


def architecture(
    f: TextIO,
    pe: "ProcessingElement",
    dt: _VhdlDataType,
    core_code: tuple[str, str],
    register_split: tuple[int, int],
    control_cycle: dict[str, int] | None = None,
    pipeline_control_signals: bool = False,
    external_control: bool = False,
    controls=(),
    compress_control_columns: bool = True,
) -> None:
    common.write(f, 0, f"architecture rtl of {pe.entity_name} is", end="\n\n")
    io_controls = memory_io.scheduled_controls(pe)
    control.local_constants(f, [*controls, *io_controls])
    local_controls = [*io_controls] if external_control else [*controls, *io_controls]
    local_table = control.LocalControlTable(
        local_controls, pe.schedule_time, compress=compress_control_columns
    )
    local_table.declarations(f)
    decoded_control = external_control or bool(controls)
    common.write(f, 1, "-- Pipeline, operand, and control signals")
    n_in, n_out = register_split
    _declarative_region_common(
        f, pe, dt, n_in, n_out, pipeline_control_signals, decoded_control
    )
    memory_io.declarations(f, pe, dt)
    common.write(f, 1, "-- Arithmetic core signals", start="\n")
    common.write(f, 0, core_code[0])
    common.write(f, 0, "begin", end="\n\n")
    local_table.statements(f)
    memory_io.statements(f, pe, dt)
    common.write(f, 1, "-- Pipeline registers, operands, and control")
    _statement_region_common(
        f,
        pe,
        dt,
        n_in,
        n_out,
        control_cycle,
        pipeline_control_signals,
        decoded_control,
    )
    common.write(f, 1, "-- Arithmetic core", start="\n")
    common.write(f, 0, core_code[1].removeprefix("\n"))
    common.write(f, 0, "end architecture rtl;")


def _declarative_region_common(
    f: TextIO,
    pe: "ProcessingElement",
    dt: _VhdlDataType,
    n_in: int,
    n_out: int,
    pipeline_control_signals: bool,
    external_control: bool,
) -> None:
    # Define output pipeline registers
    for k in range(n_out):
        for output_port in range(pe.output_count):
            common.signal_declaration(
                f,
                f"res_overflow_{output_port}_reg_{k}",
                dt.for_port(pe, output_port, output=True).type_str,
                dt.for_port(pe, output_port, output=True).init_val,
            )

    # Define input pipeline registers
    for k in range(n_in):
        for input_port in range(pe.input_count):
            common.signal_declaration(
                f,
                f"p_{input_port}_in_reg_{k}",
                dt.for_port(pe, input_port).type_str,
                dt.for_port(pe, input_port).init_val,
            )

    # Define inputs to arithmetic blocks (can be pipelined)
    for input_port in range(pe.input_count):
        common.signal_declaration(
            f, f"op_{input_port}", dt.for_port(pe, input_port).type_str
        )

    # Define control signals
    for name, entry in control.pe_control_table(pe, dt).items():
        if isinstance(next(iter(entry.values.values())), bool):
            vhdl_type = "std_logic"
            default_value = "'0'"
        elif entry.is_signed:
            vhdl_type = f"signed({entry.bits - 1} downto 0)"
            default_value = "(others => '0')"
        else:
            vhdl_type = f"unsigned({entry.bits - 1} downto 0)"
            default_value = "(others => '0')"
        if not external_control:
            common.signal_declaration(f, name, vhdl_type, default_value=default_value)
        if pipeline_control_signals and not external_control:
            common.signal_declaration(f, f"{name}_comb", vhdl_type)


def _statement_region_common(
    f: TextIO,
    pe: "ProcessingElement",
    dt: _VhdlDataType,
    n_in: int,
    n_out: int,
    control_cycle: dict[str, int] | None,
    pipeline_control_signals: bool,
    external_control: bool,
) -> None:
    # Generate pipeline registers
    if (
        n_in > 0
        or n_out > 0
        or (
            pipeline_control_signals
            and not external_control
            and control.pe_control_table(pe, dt)
        )
    ):
        common.synchronous_process_prologue(f)
        common.write(f, 3, "if en = '1' then")

        # Output registers: res_overflow_*_reg_0 <= res_overflow_*; then shift chain
        if n_out > 0:
            for count in range(pe.output_count):
                common.write(
                    f, 4, f"res_overflow_{count}_reg_0 <= res_overflow_{count};"
                )
            for k in range(1, n_out):
                for count in range(pe.output_count):
                    common.write(
                        f,
                        4,
                        f"res_overflow_{count}_reg_{k} <= res_overflow_{count}_reg_{k - 1};",
                    )

        # Input registers: p_*_in_reg_0 <= p_*_in; then shift chain
        if n_in > 0:
            for count in range(pe.input_count):
                common.write(f, 4, f"p_{count}_in_reg_0 <= p_{count}_in;")
            for k in range(1, n_in):
                for count in range(pe.input_count):
                    common.write(
                        f,
                        4,
                        f"p_{count}_in_reg_{k} <= p_{count}_in_reg_{k - 1};",
                    )

        if pipeline_control_signals and not external_control:
            for name in control.pe_control_table(pe, dt):
                common.write(f, 4, f"{name} <= {name}_comb;")

        common.write(f, 3, "end if;")
        common.synchronous_process_epilogue(f)

    # Connect (possibly pipelined) inputs to arithmetic core
    for input_port in range(pe.input_count):
        if n_in > 0:
            common.write(
                f,
                1,
                f"op_{input_port} <= p_{input_port}_in_reg_{n_in - 1};",
            )
        else:
            common.write(f, 1, f"op_{input_port} <= p_{input_port}_in;")

    # Generate control signals
    control_cycle = {} if control_cycle is None else control_cycle
    for name, entry in (
        () if external_control else control.pe_control_table(pe, dt).items()
    ):
        ctrl_target = f"{name}_comb" if pipeline_control_signals else name
        if entry.is_static:
            val = entry.get_static_value()
            if isinstance(val, bool):
                val_str = f"'{int(val)}'"
            elif isinstance(val, (int, np.integer, float, np.floating)):
                int_val = int(val * 2**entry.frac_bits)
                val_str = f'b"{bin_str(int_val, entry.bits)}"'
            else:
                raise NotImplementedError
            common.write(f, 1, f"{ctrl_target} <= {val_str};\n")
            continue
        common.write(f, 1, "with schedule_cnt select")
        common.write(f, 2, f"{ctrl_target} <=")
        target_cycle = control_cycle.get(name)
        for time, val in entry.values.items():
            if isinstance(val, bool):
                val_str = f"'{int(val)}'"
            elif isinstance(val, (int, np.integer, float, np.floating)):
                int_val = int(val * 2**entry.frac_bits)
                val_str = f'b"{bin_str(int_val, entry.bits)}"'
            elif isinstance(val, apy.APyFixed):
                val_str = f'b"{bin_str(val.to_bits(), entry.bits)}"'
            else:
                raise NotImplementedError
            # Control is applied n_in cycles early (data delayed by input registers).
            # If absolute control cycle is configured, use that instead.
            control_cycle_now = target_cycle if target_cycle is not None else n_in
            if pipeline_control_signals:
                # One register stage means decode must happen one cycle earlier.
                control_cycle_now -= 1
            avail_time = (time + control_cycle_now) % pe.schedule_time
            common.write(
                f, 3, f'{val_str} when "{time_bin_str(avail_time, pe.schedule_time)}",'
            )
        if isinstance(val, bool):
            common.write(f, 3, "'-' when others;", end="\n\n")
        else:
            common.write(f, 3, "(others => '-') when others;", end="\n\n")

    # Connect arithmetic output through output register chain (or directly)
    if n_out > 0:
        for count in range(pe.output_count):
            common.write(
                f, 1, f"p_{count}_out <= res_overflow_{count}_reg_{n_out - 1};"
            )
    else:
        for count in range(pe.output_count):
            common.write(f, 1, f"p_{count}_out <= res_overflow_{count};")
