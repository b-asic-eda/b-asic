"""
Module for VHDL code generation of processing elements.
"""

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, TextIO

from b_asic.code_printer.vhdl import common, control, memory_io
from b_asic.code_printer.vhdl.util import schedule_time_type
from b_asic.data_type import _VhdlDataType
from b_asic.process import OperatorProcess
from b_asic.special_operations import Input, Output

if TYPE_CHECKING:
    from b_asic.architecture import ProcessingElement


def entity(
    f: TextIO,
    pe: "ProcessingElement",
    dt: _VhdlDataType,
    controls: Iterable[control.Control] = (),
    *,
    control_reset: bool = False,
) -> None:
    if not all(isinstance(process, OperatorProcess) for process in pe.collection):
        raise ValueError(
            "HDL can only be generated for ProcessCollection of OperatorProcesses"
        )

    control_ports = ((item.port, item.vhdl_type) for item in controls)
    common.entity_declaration(
        f,
        pe.entity_name,
        ports=ports(pe, dt, control_ports, control_reset=control_reset),
    )


def ports(
    pe: "ProcessingElement",
    dt: _VhdlDataType,
    control_ports: Iterable[tuple[str, str]],
    *,
    control_reset: bool = False,
) -> list[str]:
    """Build the ordered port declarations shared by a PE entity and its component."""
    declarations = [
        "clk : in std_logic",
        "en : in std_logic",
        f"schedule_cnt : in {schedule_time_type(pe.schedule_time)}",
    ]
    declarations += [f"{name} : in {vhdl_type}" for name, vhdl_type in control_ports]
    declarations += [
        f"p_{count}_in : in {dt.for_port(pe, count).type_str}"
        for count in range(pe.input_count)
    ]
    if pe.operation_type == Input:
        declarations.extend(dt.get_input_port_declaration("p"))

    declarations += [
        f"p_{count}_out : out {dt.for_port(pe, count, output=True).type_str}"
        for count in range(pe.output_count)
    ]
    if pe.operation_type == Output:
        declarations.extend(dt.get_output_port_declaration("p"))

    declarations.extend(memory_io.ports(pe, dt, "p"))
    if control_reset:
        declarations.append("rst : in std_logic := '0'")
    return declarations


def architecture(
    f: TextIO,
    pe: "ProcessingElement",
    dt: _VhdlDataType,
    core_code: tuple[str, str],
    register_split: tuple[int, int],
    control_cycle: dict[str, int] | None = None,
    pipeline_control_signals: bool = False,
    external_control: bool = False,
    controls: Sequence[control.Control] | None = None,
    compress_control_columns: bool = True,
    control_reset: bool = False,
) -> None:
    common.write(f, 0, f"architecture rtl of {pe.entity_name} is", end="\n\n")
    n_in, n_out = register_split
    if controls is None and not external_control:
        controls = control.pe_controls(
            pe, n_in, control_cycle or {}, pipeline_control_signals, data_type=dt
        )
    io_controls = memory_io.scheduled_controls(pe)
    all_controls = [*(controls or ()), *io_controls]
    control.local_constants(f, all_controls)
    local_table = control.LocalControlTable(
        io_controls if external_control else all_controls,
        pe.schedule_time,
        compress=compress_control_columns,
    )
    local_table.declarations(f)
    common.write(f, 1, "-- Pipeline, operand, and control signals")
    _declarative_region_common(f, pe, dt, n_in, n_out)
    memory_io.declarations(f, pe, dt)
    common.write(f, 1, "-- Arithmetic core signals", start="\n")
    common.write(f, 0, core_code[0])
    common.write(f, 0, "begin", end="\n\n")
    local_table.statements(f, reset=control_reset)
    memory_io.statements(f, pe, dt)
    common.write(f, 1, "-- Pipeline registers, operands, and control")
    _statement_region_common(f, pe, n_in, n_out)
    common.write(f, 1, "-- Arithmetic core", start="\n")
    common.write(f, 0, core_code[1].removeprefix("\n"))
    common.write(f, 0, "end architecture rtl;")


def _declarative_region_common(
    f: TextIO,
    pe: "ProcessingElement",
    dt: _VhdlDataType,
    n_in: int,
    n_out: int,
) -> None:
    input_types = [dt.for_port(pe, port) for port in range(pe.input_count)]
    output_types = (
        [dt.for_port(pe, port, output=True) for port in range(pe.output_count)]
        if n_out > 0
        else []
    )
    # Define output pipeline registers
    for k in range(n_out):
        for output_port, port_type in enumerate(output_types):
            common.signal_declaration(
                f,
                f"res_overflow_{output_port}_reg_{k}",
                port_type.type_str,
                port_type.init_val,
            )

    # Define input pipeline registers
    for k in range(n_in):
        for input_port, port_type in enumerate(input_types):
            common.signal_declaration(
                f,
                f"p_{input_port}_in_reg_{k}",
                port_type.type_str,
                port_type.init_val,
            )

    # Define inputs to arithmetic blocks (can be pipelined)
    for input_port, port_type in enumerate(input_types):
        common.signal_declaration(f, f"op_{input_port}", port_type.type_str)


def _statement_region_common(
    f: TextIO, pe: "ProcessingElement", n_in: int, n_out: int
) -> None:
    # Generate pipeline registers
    if n_in > 0 or n_out > 0:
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

    # Connect arithmetic output through output register chain (or directly)
    if n_out > 0:
        for count in range(pe.output_count):
            common.write(
                f, 1, f"p_{count}_out <= res_overflow_{count}_reg_{n_out - 1};"
            )
    else:
        for count in range(pe.output_count):
            common.write(f, 1, f"p_{count}_out <= res_overflow_{count};")
