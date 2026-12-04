"""Schedule-indexed control words for generated architectures."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, TextIO

import apytypes as apy
import numpy as np

from b_asic.code_printer.util import bin_str, selector_bits
from b_asic.code_printer.vhdl import common
from b_asic.core_operations import Constant
from b_asic.data_type import NumRepresentation, _VhdlDataType
from b_asic.quantization import OverflowMode
from b_asic.signal_type import SignalType
from b_asic.utils import _fixed_point_bits

if TYPE_CHECKING:
    from b_asic.architecture import ControlTable, Memory, ProcessingElement


@dataclass
class Control:
    name: str
    port: str
    vhdl_type: str
    bits: int
    values: list[str]
    registered: bool = False

    @property
    def constant_value(self) -> str | None:
        """Return the sole scheduled word, ignoring unconstrained cycles."""
        words = set(self.values) - {"-" * self.bits}
        if len(words) > 1:
            return None
        return next(iter(words), "0" * self.bits)


def dynamic_controls(controls: list[Control]) -> list[Control]:
    return [item for item in controls if item.constant_value is None]


def local_constants(f: TextIO, controls) -> None:
    for item in controls:
        value = item.constant_value
        if value is not None:
            quote = "'" if item.vhdl_type == "std_logic" else '"'
            common.write(
                f,
                1,
                f"constant {item.port} : {item.vhdl_type} := {quote}{value}{quote};",
            )


def _encode(value, bits: int, frac_bits: int) -> str:
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, apy.APyFixed):
        return bin_str(value.to_bits(), bits)
    if isinstance(value, (int, np.integer, float, np.floating)):
        return bin_str(int(value * 2**frac_bits), bits)
    raise NotImplementedError


def unique_sources(assignments: list[tuple[int, str]]) -> list[str]:
    return list(dict.fromkeys(signal for _, signal in assignments))


def _constant_bits(value, dt: _VhdlDataType) -> int:
    """Quantize a scalar constant once and return its unsigned encoding."""
    if dt.num_repr == NumRepresentation.FLOATING_POINT:
        if isinstance(value, apy.APyFloat):
            bias = (1 << (dt.exp_bits - 1)) - 1
            if (value.exp_bits, value.man_bits, value.bias) == (
                dt.exp_bits,
                dt.man_bits,
                bias,
            ):
                return value.to_bits()
            encoded = value.cast(
                exp_bits=dt.exp_bits,
                man_bits=dt.man_bits,
                bias=bias,
            )
        else:
            encoded = apy.APyFloat.from_float(
                value, exp_bits=dt.exp_bits, man_bits=dt.man_bits
            )
        return encoded.to_bits()
    if not isinstance(value, apy.APyFixed):
        int_bits, frac_bits = _fixed_point_bits(value, True)
        value = apy.APyFixed.from_float(value, int_bits=int_bits, frac_bits=frac_bits)
    mask = (1 << dt.bits) - 1
    if not dt.is_signed and dt.overflow_mode == OverflowMode.SATURATION:
        maximum = apy.APyFixed(mask, int_bits=dt.int_bits + 1, frac_bits=dt.frac_bits)
        if value < 0:
            return 0
        if value > maximum:
            return mask
    return (
        value.cast(
            int_bits=dt.int_bits + int(not dt.is_signed),
            frac_bits=dt.frac_bits,
            quantization=dt.quantization_mode.to_apytypes(),
            overflow=dt.overflow_mode.to_apytypes(),
        ).to_bits()
        & mask
    )


def pe_control_table(
    pe: "ProcessingElement", dt: _VhdlDataType
) -> dict[str, "ControlTable"]:
    """Use encoded constant words for formats without numeric control values."""
    from b_asic.architecture import ControlTable  # noqa: PLC0415

    if not issubclass(pe.operation_type, Constant):
        return pe.control_table
    kind = pe.processes[0].operation.output(0).signal_type
    dt = dt.for_signal_type(kind)
    if kind != SignalType.ALGORITHM:
        return pe.control_table
    components = ("real", "imag") if dt.is_complex else ("real",)
    tables = {}
    for component in components:
        name = f"value_{component}" if dt.is_complex else "value"
        values = {
            process.start_time: _constant_bits(
                getattr(process.operation.value, component), dt
            )
            for process in pe.processes
        }
        tables[name] = ControlTable(name, (dt.bits, 0), values, False)
    return tables


def pe_controls(
    pe: "ProcessingElement",
    input_registers: int,
    cycles: dict[str, int],
    registered: bool,
    data_type: _VhdlDataType | None = None,
) -> list[Control]:
    controls = []
    table = pe.control_table if data_type is None else pe_control_table(pe, data_type)
    for name, entry in table.items():
        value = next(iter(entry.values.values()))
        is_boolean = isinstance(value, bool)
        bits = 1 if is_boolean else entry.bits
        vhdl_type = (
            "std_logic"
            if is_boolean
            else f"{'signed' if entry.is_signed else 'unsigned'}({bits - 1} downto 0)"
        )

        if entry.is_static:
            values = [
                _encode(entry.get_static_value(), bits, entry.frac_bits)
            ] * pe.schedule_time
        else:
            values = ["-" * bits for _ in range(pe.schedule_time)]
            offset = cycles.get(name, input_registers) - int(registered)
            for time, value in entry.values.items():
                values[(time + offset) % pe.schedule_time] = _encode(
                    value, bits, entry.frac_bits
                )
        controls.append(
            Control(
                f"{pe.entity_name}_{name}", name, vhdl_type, bits, values, registered
            )
        )
    return controls


def register_output_sources(memory: "Memory") -> list[dict[int, int]]:
    """Map each physical read port and cycle to its allocated register or input."""
    if memory.input_count != 1:
        raise ValueError("Register-based memories support only one write port")
    table = memory._forward_backward_table
    if table is None:
        raise ValueError(
            "Memory assignment must be performed before generating register-based code."
        )
    ports = memory.port_assignment
    sources: list[dict[int, int]] = [{} for _ in range(memory.output_count)]
    for variable in memory.collection:
        for delay in sorted(set(variable.reads.values())):
            time = (variable.start_time + delay) % memory.schedule_time
            register = -1 if delay == 0 else table[time].regs.index(variable)
            sources[ports[variable, delay]][time] = register
    return sources


def memory_controls(memory: "Memory", options: dict) -> list[Control]:
    schedule_time = memory.schedule_time
    if memory._memory_type == "RAM":
        bits = len(memory.assignment).bit_length()
        registered = bool(options.get("pipeline_mem_control", False))
        ports = memory.port_assignment
        write_addresses = [
            ["-" * bits] * schedule_time for _ in range(memory.input_count)
        ]
        write_enables = [["0"] * schedule_time for _ in range(memory.input_count)]
        read_addresses = [
            ["0" * bits] * schedule_time for _ in range(memory.output_count)
        ]
        single_port = memory.input_count == memory.output_count == 1
        forward_bits = selector_bits(memory.input_count + 1)
        forward = [
            ["0" * forward_bits] * schedule_time for _ in range(memory.output_count)
        ]
        output_sync = bool(options.get("output_sync", True))
        for address, collection in enumerate(memory.assignment):
            for variable in collection:
                write_port = ports[variable, None]
                write_time = (variable.start_time - int(registered)) % schedule_time
                if variable.execution_time:
                    write_addresses[write_port][write_time] = bin_str(address, bits)
                    write_enables[write_port][write_time] = "1"
                for delay in sorted(set(variable.reads.values())):
                    read_port = ports[variable, delay]
                    time = (
                        variable.start_time + delay - int(output_sync) - int(registered)
                    ) % schedule_time
                    read_addresses[read_port][time] = bin_str(address, bits)
                    # A one-cycle read captures the input before the RAM write
                    # becomes visible. Encode the physical write port to bypass.
                    forward[read_port][time] = bin_str(
                        write_port + 1 if delay == 1 else 0, forward_bits
                    )
        entries = []
        for port in range(memory.input_count):
            entries.extend(
                [
                    (f"ctrl_write_adr_{port}", bits, write_addresses[port], False),
                    (f"ctrl_write_en_{port}", 1, write_enables[port], True),
                ]
            )
        for port in range(memory.output_count):
            entries.append((f"ctrl_read_adr_{port}", bits, read_addresses[port], False))
            if output_sync:
                name = "ctrl_forward" if single_port else f"ctrl_forward_{port}"
                entries.append((name, forward_bits, forward[port], single_port))
        return [
            Control(
                f"{memory.entity_name}_{name}",
                name,
                "std_logic" if scalar else f"unsigned({width - 1} downto 0)",
                width,
                values,
                registered,
            )
            for name, width, values, scalar in entries
        ]

    table = memory._forward_backward_table
    if table is None:
        raise ValueError(
            "Memory assignment must be performed before generating register-based code."
        )
    output_sources = register_output_sources(memory)
    back_edges = {
        (source, target)
        for entry in table
        for source, target in entry.back_edge_to.items()
    }
    back_table = {edge: index + 1 for index, edge in enumerate(back_edges)}
    back_bits = selector_bits(len(back_edges) + 1)
    back_registered = bool(options.get("pipeline_back_edge_mux", False))
    output_registered = bool(options.get("pipeline_output_mux", False))
    back_values = ["0" * back_bits for _ in range(schedule_time)]
    for time, entry in enumerate(table):
        if entry.back_edge_to:
            if len(entry.back_edge_to) != 1:
                raise ValueError("Only one back edge per cycle is supported")
            edge = next(iter(entry.back_edge_to.items()))
            back_values[(time - int(back_registered)) % schedule_time] = bin_str(
                back_table[edge], back_bits
            )
    result = [
        Control(
            f"{memory.entity_name}_ctrl_back_edge",
            "ctrl_back_edge",
            f"unsigned({back_bits - 1} downto 0)",
            back_bits,
            back_values,
            back_registered,
        ),
    ]
    for port, sources in enumerate(output_sources):
        registers = sorted(set(sources.values())) or [-1]
        output_bits = selector_bits(len(registers))
        output_values = ["0" * output_bits for _ in range(schedule_time)]
        for time, register in sources.items():
            output_values[(time - int(output_registered)) % schedule_time] = bin_str(
                registers.index(register), output_bits
            )
        name = "ctrl_output" if memory.output_count == 1 else f"ctrl_output_{port}"
        result.append(
            Control(
                f"{memory.entity_name}_{name}",
                name,
                f"unsigned({output_bits - 1} downto 0)",
                output_bits,
                output_values,
                output_registered,
            )
        )
    return result


def mux_controls(
    schedule_time: int, pe_mux_info: list, mem_mux_info: list, registered: bool
) -> list[Control]:
    result = []
    muxes = [
        (pe.entity_name, port, assignments) for pe, port, assignments in pe_mux_info
    ]
    muxes += [
        (memory.entity_name, port, assignments)
        for memory, port, assignments in mem_mux_info
    ]
    for name, port, assignments in muxes:
        sources = unique_sources(assignments)
        if len(sources) < 2:
            continue
        bits = selector_bits(len(sources))
        values = ["-" * bits for _ in range(schedule_time)]
        for time, source in assignments:
            values[(time - int(registered)) % schedule_time] = bin_str(
                sources.index(source), bits
            )
        result.append(
            Control(
                f"{name}_{port}_sel",
                "",
                f"std_logic_vector({bits - 1} downto 0)",
                bits,
                values,
                registered,
            )
        )
    return result


def declarations(
    f: TextIO, controls: list[Control], schedule_time: int, *, prefix: str = ""
) -> None:
    if not controls:
        return
    width = sum(item.bits for item in controls)
    depth = 2 ** max(1, (schedule_time - 1).bit_length())
    common.write(f, 1, "-- Control signals")
    common.write(
        f,
        1,
        f"type {prefix}control_rom_type is array (0 to {depth - 1}) of std_logic_vector({width - 1} downto 0);",
    )
    common.write(f, 1, f"constant {prefix}control_rom : {prefix}control_rom_type := (")
    for time in range(schedule_time):
        word = "".join(item.values[time] for item in controls)
        common.write(f, 2, f'{time} => "{word}",')
    common.write(f, 2, "others => (others => '-')")
    common.write(f, 1, ");")
    if any(not item.registered for item in controls):
        common.signal_declaration(
            f, f"{prefix}control_word", f"std_logic_vector({width - 1} downto 0)"
        )
    if any(item.registered for item in controls):
        common.signal_declaration(
            f,
            f"{prefix}control_word_reg",
            f"std_logic_vector({width - 1} downto 0)",
            default_value=f"{prefix}control_rom({schedule_time - 1})",
        )
    high = width - 1
    for item in controls:
        word = prefix + ("control_word_reg" if item.registered else "control_word")
        low = high - item.bits + 1
        if item.vhdl_type == "std_logic":
            alias_type = "std_logic"
            target = f"{word}({high})"
        else:
            alias_type = f"std_logic_vector({item.bits - 1} downto 0)"
            target = f"{word}({high} downto {low})"
        common.write(f, 1, f"alias {item.name} : {alias_type} is {target};")
        high = low - 1
    common.blank(f)


def port_signal(item: Control) -> str:
    if item.vhdl_type.startswith("unsigned"):
        return f"unsigned({item.name})"
    if item.vhdl_type.startswith("signed"):
        return f"signed({item.name})"
    return item.name


def statements(
    f: TextIO,
    controls: list[Control],
    en_sig: str,
    schedule_time: int,
    *,
    prefix: str = "",
    counter: str = "schedule_cnt",
) -> None:
    if not controls:
        return
    if any(not item.registered for item in controls):
        common.write(
            f, 1, f"{prefix}control_word <= {prefix}control_rom(to_integer({counter}));"
        )
    if any(item.registered for item in controls):
        common.synchronous_process_prologue(f, name=f"{prefix}control_rom_proc")
        common.write(f, 3, "if rst = '1' then")
        common.write(
            f,
            4,
            f"{prefix}control_word_reg <= {prefix}control_rom({schedule_time - 1});",
        )
        common.write(f, 3, f"elsif {en_sig} = '1' then")
        common.write(
            f,
            4,
            f"{prefix}control_word_reg <= {prefix}control_rom(to_integer({counter}));",
        )
        common.write(f, 3, "end if;")
        common.synchronous_process_epilogue(f, name=f"{prefix}control_rom_proc")
