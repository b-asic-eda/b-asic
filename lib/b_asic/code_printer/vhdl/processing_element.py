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
    """
    Write the VHDL entity for a scheduled processing element.

    Parameters
    ----------
    f : TextIO
        Destination for the entity declaration.
    pe : :class:`~b_asic.architecture.ProcessingElement`
        Processing element containing the scheduled operator processes.
    dt : _VhdlDataType
        Data format used to derive the operand and result port types.
    controls : iterable of Control, optional
        Dynamic controls driven by the enclosing architecture. Local controls
        and constants do not need input ports.
    control_reset : bool, default: False
        Include a synchronous reset input for registered local controls.

    Raises
    ------
    ValueError
        If the collection contains a process other than an operator process.
    """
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
    """
    Build matching port lists for the PE entity and its component declaration.

    Parameters
    ----------
    pe : :class:`~b_asic.architecture.ProcessingElement`
        Processing element defining the schedule, operands and interfaces.
    dt : _VhdlDataType
        Data format used to derive each port type.
    control_ports : iterable of tuple of str
        Name and VHDL type of each externally driven control, in port order.
    control_reset : bool, default: False
        Append a reset input for registered local controls.

    Returns
    -------
    list of str
        Ordered VHDL port declarations, including any external memory interfaces.
    """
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
    compress_control_columns: control.CompressionOption = True,
    control_reset: bool = False,
    control_compression_strategy: control.CompressionStrategy = "greedy",
    control_compression_time_limit: float | None = None,
) -> None:
    """
    Write the PE architecture around an arithmetic core.

    All dynamic local controls share one schedule-indexed ROM.

    Parameters
    ----------
    f : TextIO
        Destination for the architecture.
    pe : :class:`~b_asic.architecture.ProcessingElement`
        Processing element whose schedule determines the control ROM contents.
    dt : _VhdlDataType
        Data format used for operands, results and inferred controls.
    core_code : tuple of str
        VHDL declarations and concurrent statements for the arithmetic core.
    register_split : tuple of int
        Number of pipeline stages before and after the core, respectively.
    control_cycle : dict of str to int, optional
        Consumption cycle of each inferred control relative to the operation
        start. Unspecified controls use the input pipeline depth.
    pipeline_control_signals : bool, default: False
        Register inferred controls and address their ROMs one cycle early.
    external_control : bool, default: False
        Receive dynamic arithmetic controls through input ports. Memory I/O
        controls are always generated locally.
    controls : sequence of Control, optional
        Scheduled binary fields with their VHDL types and register timing.
        If omitted, infer local arithmetic controls from the PE. An empty
        sequence suppresses inference. Static fields become constants.
    compress_control_columns : bool or dict, default: True
        Allow merging across different don't-care positions. Identical and
        complementary columns always share. A dict selects by entity name.
    control_compression_strategy : {"greedy", "heuristic", "hybrid"}, default: "greedy"
        Search strategy for merging don't-care columns.
    control_compression_time_limit : float or None, default: None
        Seconds per ROM for the hybrid solver, or None for no time limit.
    control_reset : bool, default: False
        Reset registered local controls to the word for the first cycle.
        The entity must expose the corresponding reset port.
    """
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
        compress=control.compression_for(compress_control_columns, pe.entity_name),
        strategy=control_compression_strategy,
        time_limit=control_compression_time_limit,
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
    """Declare typed core operands and the input and output pipeline registers."""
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
    """Connect the core to the PE ports, advancing pipeline stages only on enable."""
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
