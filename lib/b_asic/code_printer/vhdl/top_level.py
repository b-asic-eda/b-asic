"""
Module for VHDL code generation of top level designs.
"""

from itertools import product
from typing import TYPE_CHECKING, TextIO

from b_asic.code_printer.util import selector_bits, time_bin_str
from b_asic.code_printer.vhdl import common, control, memory_io, streaming
from b_asic.code_printer.vhdl.control import unique_sources as _unique_sources
from b_asic.data_type import _VhdlDataType
from b_asic.process import MemoryOutputPort
from b_asic.special_operations import Input, Output
from b_asic.utility_operations import DontCare

if TYPE_CHECKING:
    from b_asic.architecture import Architecture


def port_declarations(
    arch: "Architecture",
    dt: _VhdlDataType,
    enable_pin: bool = True,
    streams: list[streaming.Endpoint] | None = None,
) -> list[str]:
    """Return the external ports of the generated VHDL entity."""
    ports = [
        "clk : in std_logic",
        "rst : in std_logic",
    ]
    if enable_pin:
        ports.append("en : in std_logic")

    streamed = {pe.entity_name for ep in streams or [] for pe in ep.pes}
    if streams:
        ports += streaming.ports(streams, dt)
    ports += [
        port
        for pe in arch.processing_elements
        if pe.operation_type == Input and pe.entity_name not in streamed
        for port in dt.for_resource(pe).get_input_port_declaration(pe.entity_name)
    ]
    ports += [
        port
        for pe in arch.processing_elements
        if pe.operation_type == Output and pe.entity_name not in streamed
        for port in dt.for_resource(pe).get_output_port_declaration(pe.entity_name)
    ]
    for pe in arch.processing_elements:
        ports.extend(memory_io.ports(pe, dt, pe.entity_name))
    return ports


def entity(
    f: TextIO,
    arch: "Architecture",
    dt: _VhdlDataType,
    enable_pin: bool = True,
    streams: list[streaming.Endpoint] | None = None,
) -> None:
    ports = port_declarations(arch, dt, enable_pin, streams)
    common.entity_declaration(f, arch.entity_name, ports=ports)


def architecture(
    f: TextIO,
    arch: "Architecture",
    dt: _VhdlDataType,
    input_register: bool = False,
    output_register: bool = False,
    multiplexer_control_registered: bool = True,
    enable_pin: bool = True,
    controls: dict[str, list[control.Control]] | None = None,
    streams: list[streaming.Endpoint] | None = None,
    external_schedule_counter: bool = True,
) -> None:
    controls = controls or {}
    unfolded = arch.memory_schedule_time != arch.schedule_time
    memory_counter = "memory_schedule_cnt" if unfolded else "schedule_cnt"
    if streams:
        en_sig = "core_en"
    elif not enable_pin:
        en_sig = "'1'"
    elif input_register:
        en_sig = "en_internal"
    else:
        en_sig = "en"
    common.write(f, 0, f"architecture rtl of {arch.entity_name} is", end="\n\n")

    common.write(f, 1, "-- Component declaration")
    for pe in arch.processing_elements:
        pe.write_component_declaration(
            f,
            dt,
            control_ports=[
                (item.port, item.vhdl_type) for item in controls.get(pe.entity_name, [])
            ],
        )
    for mem in arch.memories:
        mem.write_component_declaration(
            f,
            dt,
            include_schedule_counter=mem.entity_name not in controls,
            external_schedule_counter=external_schedule_counter,
            control_ports=[
                (item.port, item.vhdl_type)
                for item in controls.get(mem.entity_name, [])
            ],
        )
    common.write(f, 1, "-- Component interconnect and schedule counter signals")
    arch.write_signal_declarations(f, dt)
    if streams:
        streaming.declarations(f, streams, dt)
    pe_mux_info, mem_mux_info = _collect_mux_info(arch)
    if controls:
        controls = dict(controls)
        controls[""] = control.mux_controls(
            arch.memory_schedule_time,
            [mux for mux in pe_mux_info if mux[0].entity_name in controls],
            [mux for mux in mem_mux_info if mux[0].entity_name in controls],
            multiplexer_control_registered,
        )
    local_pe_muxes = [mux for mux in pe_mux_info if mux[0].entity_name not in controls]
    local_mem_muxes = [
        mux for mux in mem_mux_info if mux[0].entity_name not in controls
    ]
    all_controls = [item for items in controls.values() for item in items]
    if unfolded:
        pe_controls = [
            item
            for pe in arch.processing_elements
            for item in controls.get(pe.entity_name, [])
        ]
        memory_controls = [
            item
            for name in [*(mem.entity_name for mem in arch.memories), ""]
            for item in controls.get(name, [])
        ]
        control_groups = [
            (pe_controls, arch.schedule_time, "pe_", "schedule_cnt"),
            (memory_controls, arch.memory_schedule_time, "memory_", memory_counter),
        ]
    else:
        control_groups = [(all_controls, arch.schedule_time, "", "schedule_cnt")]
    for items, period, prefix, _ in control_groups:
        control.declarations(f, items, period, prefix=prefix)
    has_memory_io = any(memory_io.is_memory_io(pe) for pe in arch.processing_elements)
    if has_memory_io:
        common.signal_declaration(f, "memory_io_en", "std_logic")

    if input_register or output_register:
        _write_io_register_signal_declarations(
            f, arch, dt, input_register, output_register, enable_pin
        )

    # Fetch information about multiplexers needed and declare control signals for them
    if local_pe_muxes or local_mem_muxes:
        _write_mux_control_signal_declarations(
            f, local_pe_muxes, local_mem_muxes, multiplexer_control_registered
        )

    common.write(f, 0, "begin", end="\n\n")
    if has_memory_io:
        common.write(f, 1, f"memory_io_en <= {en_sig} and not rst;")
    if streams:
        streaming.statements(f, arch, streams, dt, enable_pin)

    if input_register or output_register:
        _write_io_registers(f, arch, dt, input_register, output_register, enable_pin)

    common.write(f, 1, "-- Component instantiation")
    for pe in arch.processing_elements:
        pe.write_component_instantiation(
            f,
            dt,
            en_sig="memory_io_en" if memory_io.is_memory_io(pe) else en_sig,
            input_register=input_register,
            output_register=output_register,
            control_ports=[
                (item.port, control.port_signal(item))
                for item in controls.get(pe.entity_name, [])
            ],
        )
    for mem in arch.memories:
        mem.write_component_instantiation(
            f,
            en_sig=en_sig,
            include_schedule_counter=mem.entity_name not in controls,
            external_schedule_counter=external_schedule_counter,
            schedule_counter=memory_counter,
            control_ports=[
                (item.port, control.port_signal(item))
                for item in controls.get(mem.entity_name, [])
            ],
        )

    _write_schedule_counter(f, arch, en_sig, enable_pin or bool(streams))
    if unfolded:
        _write_schedule_counter(
            f,
            arch,
            en_sig,
            enable_pin or bool(streams),
            schedule_time=arch.memory_schedule_time,
            counter=memory_counter,
        )
    if all_controls:
        common.write(f, 1, "-- Centralized control")
    for items, period, prefix, counter in control_groups:
        control.statements(f, items, en_sig, period, prefix=prefix, counter=counter)
    if all_controls:
        common.blank(f)

    # Generate control signals for multiplexers and then connect the top-level
    if local_pe_muxes or local_mem_muxes:
        _write_mux_control_signals(
            f,
            arch.memory_schedule_time,
            local_pe_muxes,
            local_mem_muxes,
            multiplexer_control_registered,
            en_sig,
            enable_pin or bool(streams),
            counter=memory_counter,
        )
    _write_interconnect(f, dt, pe_mux_info, mem_mux_info, arch)

    common.write(f, 0, "end architecture rtl;")


def _collect_mux_info(arch: "Architecture") -> tuple[list[tuple], list[tuple]]:
    ports = {mem: mem.port_assignment for mem in arch.memories}
    # Collect PE input multiplexer info
    pe_mux_info = []  # List of (pe, port_number, assignments)
    for pe in arch.processing_elements:
        pe.validate_port_mapping()
        assignments_by_port = [[] for _ in range(pe.input_count)]
        for process, phase in product(
            sorted(pe.collection),
            range(arch.memory_schedule_time // arch.schedule_time),
        ):
            op = process.operation
            if isinstance(op, Input):
                continue
            for op_input_port in op.inputs:
                port_number = op.input_port_mapping[op_input_port.index]
                assignments = assignments_by_port[port_number]
                source_port = op_input_port.signals[0].source
                source_op = source_port.operation
                source_port_index = source_op.output_port_mapping[source_port.index]
                if isinstance(source_op, DontCare):
                    continue
                is_found = False

                input_latency = op_input_port.latency_offset or 0
                time = (
                    process.start_time + input_latency
                ) % arch.schedule_time + phase * arch.schedule_time
                for mem in arch.memories:
                    for var in mem.collection:
                        if op_input_port not in var.reads:
                            continue
                        delay = var.reads[op_input_port]
                        if (var.start_time + delay) % arch.memory_schedule_time == time:
                            source_resource = mem
                            is_found = True
                            source_port_index = ports[mem][var, delay]
                            break
                    if is_found:
                        break

                if not is_found:
                    for other_pe in arch.processing_elements:
                        for pro in other_pe.collection:
                            if pro.operation == source_op:
                                source_resource = other_pe
                                is_found = True
                                break
                        if is_found:
                            break

                if not is_found:
                    raise ValueError("Source resource not found.")

                source_signal = f"{source_resource.entity_name}_{source_port_index}_out"
                assignments.append((time, source_signal))

        for port_number in range(pe.input_count):
            assignments = assignments_by_port[port_number]
            if assignments:
                pe_mux_info.append((pe, port_number, assignments))

    # Collect memory input multiplexer info
    mem_mux_info = []  # List of (mem, port_number, assignments)
    for mem in arch.memories:
        assignments_by_port = [[] for _ in range(mem.input_count)]
        for var in mem.collection:
            assignments = assignments_by_port[ports[mem][var, None]]
            is_found = False
            time = var.start_time % arch.memory_schedule_time

            if isinstance(var.write_port, MemoryOutputPort):
                # Source is another memory variable (chained lifetime split)
                source_var = var.write_port.source_variable
                for other_mem in arch.memories:
                    if any(ov is source_var for ov in other_mem.collection):
                        delay = next(
                            delay
                            for delay in sorted(set(source_var.reads.values()))
                            if (source_var.start_time + delay)
                            % arch.memory_schedule_time
                            == time
                        )
                        source_index = ports[other_mem][source_var, delay]
                        source_signal = f"{other_mem.entity_name}_{source_index}_out"
                        assignments.append((time, source_signal))
                        is_found = True
                        break
                if not is_found:
                    raise ValueError(
                        f"Source memory not found for chained variable {var.name!r}"
                    )
            else:
                # Source is a PE output port
                source_op = var.write_port.operation
                source_port_index = source_op.output_port_mapping[var.write_port.index]
                for other_pe in arch.processing_elements:
                    for pro in other_pe.collection:
                        if pro.operation is source_op:
                            source_pe = other_pe
                            is_found = True
                            break
                    if is_found:
                        break
                if not is_found:
                    raise ValueError("Source resource not found.")
                source_signal = f"{source_pe.entity_name}_{source_port_index}_out"
                assignments.append((time, source_signal))

        for port_number, assignments in enumerate(assignments_by_port):
            if assignments:
                mem_mux_info.append((mem, port_number, assignments))

    return pe_mux_info, mem_mux_info


def _write_mux_control_signal_declarations(
    f: TextIO,
    pe_mux_info: list,
    mem_mux_info: list,
    multiplexer_control_registered: bool = False,
) -> None:
    if not pe_mux_info and not mem_mux_info:
        return

    common.write(f, 1, "-- Multiplexer control signals")

    # PE input mux control signals
    for pe, port_number, assignments in pe_mux_info:
        unique_sources = _unique_sources(assignments)
        if len(unique_sources) > 1:
            # Calculate number of bits needed for selector
            sel_bits = selector_bits(len(unique_sources))
            common.signal_declaration(
                f,
                f"{pe.entity_name}_{port_number}_sel",
                f"std_logic_vector({sel_bits - 1} downto 0)",
            )
            if multiplexer_control_registered:
                common.signal_declaration(
                    f,
                    f"{pe.entity_name}_{port_number}_sel_next",
                    f"std_logic_vector({sel_bits - 1} downto 0)",
                )

    # Memory input mux control signals
    for mem, port_number, assignments in mem_mux_info:
        unique_sources = _unique_sources(assignments)
        if len(unique_sources) > 1:
            sel_bits = selector_bits(len(unique_sources))
            common.signal_declaration(
                f,
                f"{mem.entity_name}_{port_number}_sel",
                f"std_logic_vector({sel_bits - 1} downto 0)",
            )
            if multiplexer_control_registered:
                common.signal_declaration(
                    f,
                    f"{mem.entity_name}_{port_number}_sel_next",
                    f"std_logic_vector({sel_bits - 1} downto 0)",
                )

    common.blank(f)


def _write_mux_control_signals(
    f: TextIO,
    schedule_time: int,
    pe_mux_info: list,
    mem_mux_info: list,
    multiplexer_control_registered: bool = False,
    en_sig: str = "en",
    enable_pin: bool = True,
    *,
    counter: str = "schedule_cnt",
) -> None:
    if not pe_mux_info and not mem_mux_info:
        return

    common.write(f, 1, "-- Multiplexer control signal generation")

    # PE input mux control signals
    for pe, port_number, assignments in pe_mux_info:
        unique_sources = _unique_sources(assignments)
        if len(unique_sources) > 1:
            # Build source to index mapping
            source_to_idx = {src: idx for idx, src in enumerate(unique_sources)}

            common.write(f, 1, f"with {counter} select")
            if multiplexer_control_registered:
                common.write(f, 2, f"{pe.entity_name}_{port_number}_sel_next <=")
            else:
                common.write(f, 2, f"{pe.entity_name}_{port_number}_sel <=")
            sel_bits = selector_bits(len(unique_sources))
            for time, source_signal in assignments:
                idx = source_to_idx[source_signal]
                sel_value = format(idx, f"0{sel_bits}b")
                schedule_time_val = (
                    (time - 1) % schedule_time
                    if multiplexer_control_registered
                    else time
                )
                common.write(
                    f,
                    3,
                    f'"{sel_value}" when "{time_bin_str(schedule_time_val, schedule_time)}",',
                )
            common.write(
                f, 3, f'"{"{}".format("-" * sel_bits)}" when others;', end="\n"
            )

            if multiplexer_control_registered:
                common.write(f, 1, "process(clk)")
                common.write(f, 1, "begin")
                common.write(f, 2, "if rising_edge(clk) then")
                if enable_pin:
                    common.write(f, 3, f"if {en_sig} = '1' then")
                    common.write(
                        f,
                        4,
                        f"{pe.entity_name}_{port_number}_sel <= {pe.entity_name}_{port_number}_sel_next;",
                    )
                    common.write(f, 3, "end if;")
                else:
                    common.write(
                        f,
                        3,
                        f"{pe.entity_name}_{port_number}_sel <= {pe.entity_name}_{port_number}_sel_next;",
                    )
                common.write(f, 2, "end if;")
                common.write(f, 1, "end process;", end="\n\n")
            else:
                common.blank(f)

    # Memory input mux control signals
    for mem, port_number, assignments in mem_mux_info:
        unique_sources = _unique_sources(assignments)
        if len(unique_sources) > 1:
            # Build source to index mapping
            source_to_idx = {src: idx for idx, src in enumerate(unique_sources)}

            common.write(f, 1, f"with {counter} select")
            if multiplexer_control_registered:
                common.write(f, 2, f"{mem.entity_name}_{port_number}_sel_next <=")
            else:
                common.write(f, 2, f"{mem.entity_name}_{port_number}_sel <=")
            sel_bits = selector_bits(len(unique_sources))
            for time, source_signal in assignments:
                idx = source_to_idx[source_signal]
                sel_value = format(idx, f"0{sel_bits}b")
                schedule_time_val = (
                    (time - 1) % schedule_time
                    if multiplexer_control_registered
                    else time
                )
                common.write(
                    f,
                    3,
                    f'"{sel_value}" when "{time_bin_str(schedule_time_val, schedule_time)}",',
                )
            common.write(
                f, 3, f'"{"{}".format("-" * sel_bits)}" when others;', end="\n"
            )

            if multiplexer_control_registered:
                common.write(f, 1, "process(clk)")
                common.write(f, 1, "begin")
                common.write(f, 2, "if rising_edge(clk) then")
                if enable_pin:
                    common.write(f, 3, f"if {en_sig} = '1' then")
                    common.write(
                        f,
                        4,
                        f"{mem.entity_name}_{port_number}_sel <= {mem.entity_name}_{port_number}_sel_next;",
                    )
                    common.write(f, 3, "end if;")
                else:
                    common.write(
                        f,
                        3,
                        f"{mem.entity_name}_{port_number}_sel <= {mem.entity_name}_{port_number}_sel_next;",
                    )
                common.write(f, 2, "end if;")
                common.write(f, 1, "end process;", end="\n\n")
            else:
                common.blank(f)


def _write_interconnect(
    f: TextIO,
    dt: _VhdlDataType,
    pe_mux_info: list,
    mem_mux_info: list,
    arch: "Architecture | None" = None,
) -> None:
    common.write(f, 1, "-- Interconnect")
    source_types = {}
    if arch is not None:
        for pe in arch.processing_elements:
            outputs = pe.processes[0].operation.outputs
            for port in outputs:
                index = pe.processes[0].operation.output_port_mapping[port.index]
                source_types[f"{pe.entity_name}_{index}_out"] = port.signal_type
        for mem in arch.memories:
            for index in range(mem.output_count):
                source_types[f"{mem.entity_name}_{index}_out"] = mem.signal_type

    def adapt(source, resource, port_number):
        if hasattr(resource, "signal_type"):
            target_dt = dt.for_resource(resource)
        else:
            target_dt = dt.for_port(resource, port_number)
        source_dt = dt.for_signal_type(source_types.get(source))
        if source_dt.type_str != target_dt.type_str:
            target_type = target_dt.type_str.split("(")[0]
            source_type = source_dt.type_str.split("(")[0]
            if source_type == "float" and target_type == "std_logic_vector":
                return f"to_slv({source})"
            if source_dt.is_boolean:
                return (
                    f"{target_type}(resize(unsigned'(0 => {source}), {target_dt.bits}))"
                )
            if source_type in {"sfixed", "ufixed"} and target_type in {
                "signed",
                "unsigned",
            }:
                # Comparators consume raw words. Preserve the binary point and
                # extend using the source's sign, including unsigned fixed data.
                source_type = "signed" if source_dt.is_signed else "unsigned"
                source = f"to_slv({source})"
            return f"{target_type}(resize({source_type}({source}), {target_dt.bits}))"
        return source

    # Define PE input interconnect
    for pe, port_number, assignments in pe_mux_info:
        unique_sources = _unique_sources(assignments)

        if len(unique_sources) == 1:
            # Direct assignment
            common.write(
                f,
                1,
                f"{pe.entity_name}_{port_number}_in <= {adapt(assignments[0][1], pe, port_number)};",
                end="\n\n",
            )
        else:
            # Multiplexer needed - use control signal
            common.write(f, 1, f"with {pe.entity_name}_{port_number}_sel select")
            common.write(f, 2, f"{pe.entity_name}_{port_number}_in <=")
            sel_bits = selector_bits(len(unique_sources))
            for idx, source_signal in enumerate(unique_sources):
                sel_value = format(idx, f"0{sel_bits}b")
                common.write(
                    f,
                    3,
                    f'{adapt(source_signal, pe, port_number)} when "{sel_value}",',
                )
            common.write(
                f,
                3,
                f"{dt.for_port(pe, port_number).dontcare_str} when others;",
                end="\n\n",
            )

    # Define memory input interconnect
    for mem, port_number, assignments in mem_mux_info:
        unique_sources = _unique_sources(assignments)

        if len(unique_sources) == 1:
            # Direct assignment
            common.write(
                f,
                1,
                f"{mem.entity_name}_{port_number}_in <= {adapt(assignments[0][1], mem, port_number)};",
                end="\n\n",
            )
        else:
            # Multiplexer needed - use control signal
            common.write(f, 1, f"with {mem.entity_name}_{port_number}_sel select")
            common.write(f, 2, f"{mem.entity_name}_{port_number}_in <=")
            sel_bits = selector_bits(len(unique_sources))
            for idx, source_signal in enumerate(unique_sources):
                sel_value = format(idx, f"0{sel_bits}b")
                common.write(
                    f,
                    3,
                    f'{adapt(source_signal, mem, port_number)} when "{sel_value}",',
                )
            common.write(
                f, 3, f"{dt.for_resource(mem).dontcare_str} when others;", end="\n\n"
            )


def _write_schedule_counter(
    f: TextIO,
    arch: "Architecture",
    en_sig: str = "en",
    enable_pin: bool = True,
    *,
    schedule_time: int | None = None,
    counter: str = "schedule_cnt",
) -> None:
    if schedule_time is None:
        schedule_time = arch.schedule_time
    common.write(f, 1, "-- Schedule counter")
    common.synchronous_process_prologue(f, name=f"{counter}_proc")
    if enable_pin:
        common.write_lines(
            f,
            [
                (3, "if rst = '1' then"),
                (4, f"{counter} <= (others => '0');"),
                (3, f"elsif {en_sig} = '1' then"),
                (4, f"if {counter} = {schedule_time - 1} then"),
                (5, f"{counter} <= (others => '0');"),
                (4, "else"),
                (5, f"{counter} <= {counter} + 1;"),
                (4, "end if;"),
                (3, "end if;"),
            ],
        )
    else:
        common.write_lines(
            f,
            [
                (3, "if rst = '1' then"),
                (4, f"{counter} <= (others => '0');"),
                (3, "else"),
                (4, f"if {counter} = {schedule_time - 1} then"),
                (5, f"{counter} <= (others => '0');"),
                (4, "else"),
                (5, f"{counter} <= {counter} + 1;"),
                (4, "end if;"),
                (3, "end if;"),
            ],
        )
    common.synchronous_process_epilogue(f, name=f"{counter}_proc", clk="clk")
    common.blank(f)


def _write_io_register_signal_declarations(
    f: TextIO,
    arch: "Architecture",
    dt: _VhdlDataType,
    input_register: bool = False,
    output_register: bool = False,
    enable_pin: bool = True,
) -> None:
    common.write(f, 1, "-- Internal signals for pipelined I/O")
    if enable_pin and input_register:
        common.signal_declaration(f, "en_internal", "std_logic")

    # Pipelined inputs
    if input_register:
        for pe in arch.processing_elements:
            if pe.operation_type == Input:
                for port in dt.for_resource(pe).get_input_port_declaration(
                    pe.entity_name, "_internal"
                ):
                    port_parts = port.split(":")
                    signal_name = port_parts[0].strip()
                    signal_type = ":".join(port_parts[1:]).strip()
                    signal_type = signal_type.replace("in ", "").replace("out ", "")
                    common.signal_declaration(f, signal_name, signal_type)

    # Pipelined outputs
    if output_register:
        for pe in arch.processing_elements:
            if pe.operation_type == Output:
                for port in dt.for_resource(pe).get_output_port_declaration(
                    pe.entity_name, "_internal"
                ):
                    port_parts = port.split(":")
                    signal_name = port_parts[0].strip()
                    signal_type = ":".join(port_parts[1:]).strip()
                    signal_type = signal_type.replace("in ", "").replace("out ", "")
                    common.signal_declaration(f, signal_name, signal_type)
    common.blank(f)


def _write_io_registers(
    f: TextIO,
    arch: "Architecture",
    dt: _VhdlDataType,
    input_register: bool = False,
    output_register: bool = False,
    enable_pin: bool = True,
) -> None:
    common.write(f, 1, "-- Pipelining of I/O")

    if enable_pin and input_register:
        # Pipeline the enable signal by one cycle to align with input data
        common.synchronous_process_prologue(f, name="en_reg_proc")
        common.write(f, 3, "en_internal <= en;")
        common.synchronous_process_epilogue(f, name="en_reg_proc", clk="clk")
        common.blank(f)

    # Pipelining of inputs
    input_pes = [pe for pe in arch.processing_elements if pe.operation_type == Input]
    if input_register and input_pes:
        common.synchronous_process_prologue(f, name="input_reg_proc")
        if enable_pin:
            common.write(f, 3, "if en = '1' then")
        for pe in input_pes:
            indent = 4 if enable_pin else 3
            if dt.for_resource(pe).is_complex:
                common.write(
                    f,
                    indent,
                    f"{pe.entity_name}_0_in_re_internal <= {pe.entity_name}_0_in_re;",
                )
                common.write(
                    f,
                    indent,
                    f"{pe.entity_name}_0_in_im_internal <= {pe.entity_name}_0_in_im;",
                )
            else:
                common.write(
                    f,
                    indent,
                    f"{pe.entity_name}_0_in_internal <= {pe.entity_name}_0_in;",
                )
        if enable_pin:
            common.write(f, 3, "end if;")
        common.synchronous_process_epilogue(f, name="input_reg_proc", clk="clk")
        common.blank(f)

    # Pipelining of outputs
    output_pes = [pe for pe in arch.processing_elements if pe.operation_type == Output]
    if output_register and output_pes:
        output_en_sig = "en_internal" if input_register else "en"
        common.synchronous_process_prologue(f, name="output_reg_proc")
        if enable_pin:
            common.write(f, 3, f"if {output_en_sig} = '1' then")
        for pe in output_pes:
            indent = 4 if enable_pin else 3
            if dt.for_resource(pe).is_complex:
                common.write(
                    f,
                    indent,
                    f"{pe.entity_name}_0_out_re <= {pe.entity_name}_0_out_re_internal;",
                )
                common.write(
                    f,
                    indent,
                    f"{pe.entity_name}_0_out_im <= {pe.entity_name}_0_out_im_internal;",
                )
            else:
                common.write(
                    f,
                    indent,
                    f"{pe.entity_name}_0_out <= {pe.entity_name}_0_out_internal;",
                )
        if enable_pin:
            common.write(f, 3, "end if;")
        common.synchronous_process_epilogue(f, name="output_reg_proc", clk="clk")
        common.blank(f)
