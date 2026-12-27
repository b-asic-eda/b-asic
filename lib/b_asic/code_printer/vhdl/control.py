"""Schedule-indexed control words for generated architectures."""

import logging
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, TextIO

import apytypes as apy
import numpy as np

from b_asic.code_printer.util import bin_str, selector_bits
from b_asic.code_printer.vhdl import common
from b_asic.code_printer.vhdl._control_compression import (
    Column,
    CompressionStrategy,
    merge_dont_cares,
)
from b_asic.comparison_operations import ConstantSelect, ConstantSemiSelect, ReplaceZero
from b_asic.core_operations import Constant
from b_asic.data_type import NumRepresentation, _VhdlDataType
from b_asic.quantization import OverflowMode
from b_asic.signal_type import SignalType
from b_asic.special_arithmetic_operations import JacobiPivot, ReplaceZeroWithIndicator
from b_asic.utils import _fixed_point_bits

if TYPE_CHECKING:
    from b_asic.architecture import ControlTable, Memory, ProcessingElement
    from b_asic.resources import _ForwardBackwardTable


log = logging.getLogger("b_asic.logger")

type CompressionOption = bool | dict[str, bool]


def compression_for(option: CompressionOption, unit: str) -> bool:
    """Resolve the column sharing policy for a unit and its input muxes."""
    mode = (
        option.get(unit, option.get("*", True)) if isinstance(option, dict) else option
    )
    if not isinstance(mode, bool):
        raise ValueError(
            f"compress_control_columns must be a bool for {unit!r}, got {mode!r}"
        )
    return mode


def _constant_bit(column: tuple[str, ...]) -> str | None:
    """Only a bit scheduled as both zero and one needs storage."""
    if "1" in column:
        return None if "0" in column else "1"
    return "0" if "0" in column else "-"


@dataclass
class Control:
    name: str
    port: str
    vhdl_type: str
    bits: int
    values: list[str]
    registered: bool = False
    unit: str = ""

    @property
    def constant_value(self) -> str | None:
        """Return the constant word if no bit requires both zero and one."""
        words = set(self.values) - {"-" * self.bits}
        if len(words) <= 1:
            return next(iter(words), "-" * self.bits)
        bits = []
        for column in zip(*words, strict=True):
            bit = _constant_bit(column)
            if bit is None:
                return None
            bits.append(bit)
        return "".join(bits)


def dynamic_controls(controls: list[Control]) -> list[Control]:
    return [item for item in controls if item.constant_value is None]


def needs_reset(controls: list[Control]) -> bool:
    """Only registered, nonconstant fields retain state across a schedule restart."""
    return any(item.registered and item.constant_value is None for item in controls)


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


def constant_bits(value, dt: _VhdlDataType) -> int:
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


def _pivot_threshold(value: float, dt: _VhdlDataType) -> int:
    """First representable magnitude >= value, without wrapping the threshold."""
    if value == 0:
        return 0
    if dt.num_repr == NumRepresentation.FLOATING_POINT:
        return (
            apy.APyFloat.from_float(value, exp_bits=11, man_bits=52)
            .cast(
                exp_bits=dt.exp_bits,
                man_bits=dt.man_bits,
                quantization=apy.QuantizationMode.TO_POS,
            )
            .to_bits()
        )
    numerator, denominator = value.as_integer_ratio()
    numerator <<= max(dt.frac_bits, 0)
    denominator <<= max(-dt.frac_bits, 0)
    # One past the largest unsigned word is an always-inactive threshold.
    return min(-(-numerator // denominator), 1 << dt.bits)


def pe_control_table(
    pe: "ProcessingElement", dt: _VhdlDataType
) -> dict[str, "ControlTable"]:
    """Use encoded constant words for formats without numeric control values."""
    from b_asic.architecture import ControlTable  # noqa: PLC0415

    if pe.operation_type is JacobiPivot:
        thresholds = {
            p.start_time: _pivot_threshold(p.operation.threshold, dt)
            for p in pe.processes
        }
        retain = {p.start_time: p.operation.retain_small_pivots for p in pe.processes}
        width = dt.bits + int(max(thresholds.values()) >= 1 << dt.bits)
        return {
            "threshold": ControlTable("threshold", (width, 0), thresholds, False),
            "retain_small_pivots": ControlTable(
                "retain_small_pivots", (1, 0), retain, False
            ),
        }
    if pe.operation_type is ReplaceZeroWithIndicator and dt.is_complex:
        values = {p.start_time: bool(p.operation.real_valued) for p in pe.processes}
        return {"real_only": ControlTable("real_only", (1, 0), values, False)}
    selector = issubclass(pe.operation_type, (ConstantSelect, ConstantSemiSelect))
    if not selector and not issubclass(pe.operation_type, (Constant, ReplaceZero)):
        return pe.control_table
    kind = pe.processes[0].operation.output(0).signal_type
    dt = dt.for_signal_type(kind)
    if not selector and kind != SignalType.ALGORITHM:
        return pe.control_table
    components = ("real", "imag") if dt.is_complex else ("real",)
    tables = {}
    if pe.operation_type is ReplaceZero:
        if dt.is_complex:
            values = {p.start_time: bool(p.operation.real_valued) for p in pe.processes}
            tables["real_only"] = ControlTable("real_only", (1, 0), values, False)
        elif any(p.operation.value.imag != 0 for p in pe.processes):
            raise ValueError("A complex ReplaceZero value requires a complex data type")
    if pe.operation_type is ConstantSemiSelect:
        values = {p.start_time: p.operation.constant_on_true for p in pe.processes}
        tables["constant_on_true"] = ControlTable(
            "constant_on_true", (1, 0), values, False
        )
    parameters = pe.operation_type._constant_parameters if selector else ("value",)
    for parameter in parameters:
        literals = {p.start_time: p.operation.param(parameter) for p in pe.processes}
        if (
            selector
            and not dt.is_complex
            and any(v.imag != 0 for v in literals.values())
        ):
            raise ValueError("A complex selector value requires a complex data type")
        for component in components:
            name = f"{parameter}_{component}" if dt.is_complex else parameter
            values = {
                time: constant_bits(getattr(value, component), dt)
                if kind == SignalType.ALGORITHM
                else int(value.real) % (1 << dt.bits)
                for time, value in literals.items()
            }
            tables[name] = ControlTable(name, (dt.bits, 0), values, False)
    return tables


def pe_controls(
    pe: "ProcessingElement",
    input_registers: int,
    cycles: dict[str, int],
    registered: bool,
    data_type: _VhdlDataType | None = None,
    operand_ports: dict[str, int] | None = None,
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
            arrivals = {}
            if operand_ports and name in operand_ports and name not in cycles:
                port = operand_ports[name]
                arrivals = {
                    p.start_time: p.operation.input_latency_offsets[port]
                    for p in pe.processes
                }
            for time, value in entry.values.items():
                values[(time + offset + arrivals.get(time, 0)) % pe.schedule_time] = (
                    _encode(value, bits, entry.frac_bits)
                )
        controls.append(
            Control(
                f"{pe.entity_name}_{name}",
                name,
                vhdl_type,
                bits,
                values,
                registered,
                unit=pe.entity_name,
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


def register_output_codes(sources: dict[int, int]) -> dict[int, int]:
    """Assign selector codes in register order; an unused port bypasses input 0."""
    registers = sorted(set(sources.values())) or [-1]
    return {register: code for code, register in enumerate(registers)}


def register_back_edge_codes(
    table: "_ForwardBackwardTable",
) -> tuple[dict[tuple[int, int], int], dict[int, int]]:
    """Return codes by edge and by active cycle; zero is reserved for normal shift."""
    scheduled = {}
    for time, entry in enumerate(table):
        if len(entry.back_edge_to) > 1:
            raise ValueError("Only one back edge per cycle is supported")
        if entry.back_edge_to:
            scheduled[time] = next(iter(entry.back_edge_to.items()))
    edges = sorted(set(scheduled.values()))
    codes = {edge: code for code, edge in enumerate(edges, start=1)}
    return codes, {time: codes[edge] for time, edge in scheduled.items()}


def ram_write_required(last_read_delay: int, output_sync: bool) -> bool:
    """Return whether any read needs the array rather than input forwarding."""
    return last_read_delay > (1 if output_sync else 0)


def memory_controls(memory: "Memory", options: dict) -> list[Control]:
    schedule_time = memory.schedule_time
    if memory._memory_type == "RAM":
        bits = selector_bits(len(memory.assignment))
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
                if ram_write_required(variable.execution_time, output_sync):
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
                unit=memory.entity_name,
            )
            for name, width, values, scalar in entries
        ]

    table = memory._forward_backward_table
    if table is None:
        raise ValueError(
            "Memory assignment must be performed before generating register-based code."
        )
    output_sources = register_output_sources(memory)
    back_codes, back_schedule = register_back_edge_codes(table)
    result = []
    if back_codes:
        back_bits = selector_bits(len(back_codes) + 1)
        back_registered = bool(options.get("pipeline_back_edge_mux", False))
        back_values = ["0" * back_bits] * schedule_time
        for time, code in back_schedule.items():
            back_values[(time - int(back_registered)) % schedule_time] = bin_str(
                code, back_bits
            )
        result.append(
            Control(
                f"{memory.entity_name}_ctrl_back_edge",
                "ctrl_back_edge",
                f"unsigned({back_bits - 1} downto 0)",
                back_bits,
                back_values,
                back_registered,
                unit=memory.entity_name,
            )
        )
    output_registered = bool(options.get("pipeline_output_mux", False))
    for port, sources in enumerate(output_sources):
        output_codes = register_output_codes(sources)
        if len(output_codes) == 1:
            continue
        output_bits = selector_bits(len(output_codes))
        output_values = ["0" * output_bits for _ in range(schedule_time)]
        for time, register in sources.items():
            output_values[(time - int(output_registered)) % schedule_time] = bin_str(
                output_codes[register], output_bits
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
                unit=memory.entity_name,
            )
        )
    return result


def mux_controls(
    schedule_time: int, pe_mux_info: list, mem_mux_info: list, registered: bool
) -> list[Control]:
    controls = []
    for unit, port, assignments in [*pe_mux_info, *mem_mux_info]:
        name = unit.entity_name
        sources = unique_sources(assignments)
        if len(sources) < 2:
            continue
        bits = selector_bits(len(sources))
        values = ["-" * bits for _ in range(schedule_time)]
        for time, source in assignments:
            values[(time - int(registered)) % schedule_time] = bin_str(
                sources.index(source), bits
            )
        controls.append(
            Control(
                f"{name}_{port}_sel",
                "",
                f"std_logic_vector({bits - 1} downto 0)",
                bits,
                values,
                registered,
                unit=name,
            )
        )
    return controls


@dataclass
class CompressedColumns:
    rows: list[str]
    fields: dict[str, list[str]]


def compress_columns(
    controls: list[Control],
    period: int,
    prefix: str,
    *,
    compress: CompressionOption = True,
    strategy: CompressionStrategy = "greedy",
    time_limit: float | None = None,
) -> CompressedColumns:
    """Fold constants and exact matches, optionally merging don't-cares."""
    patterns: dict[Column, bool] = {}
    logical: dict[str, list[str | Column]] = {}
    for item in controls:
        enabled = compression_for(compress, item.unit)
        bits: list[str | Column] = []
        for column in zip(*item.values, strict=True):
            constant = _constant_bit(column)
            if constant is not None:
                bits.append(f"'{constant}'")
                continue
            ones = int("".join(column).replace("-", "0"), 2)
            zeros = int("".join("1" if bit == "0" else "0" for bit in column), 2)
            pattern = (zeros, ones)
            patterns[pattern] = enabled and patterns.get(pattern, True)
            bits.append(pattern)
        logical[item.name] = bits

    merged = merge_dont_cares(patterns, period, strategy, time_limit)
    # Even a newly filled column can be identical to an exact-only one.
    # Assign physical indices only after selecting the final packing.
    stored: list[Column] = []
    placements: dict[Column, tuple[int, bool]] = {}
    origins: dict[int, tuple[str, Column]] | None = (
        {} if log.isEnabledFor(logging.DEBUG) else None
    )
    fields = {}
    for item in controls:
        word = prefix + ("control_word_reg" if item.registered else "control_word")
        parts = []
        for pattern in logical[item.name]:
            if isinstance(pattern, str):
                parts.append(pattern)
                continue
            key = merged.get(pattern, pattern)
            if key not in placements:
                index = len(stored)
                stored.append(key)
                placements[key] = (index, False)
                placements[key[::-1]] = (index, True)
            index, inverted = placements[key]
            if origins is not None:
                name = (
                    f"{item.unit}.{item.port}" if item.unit and item.port else item.name
                )
                source = f"{name}[{item.bits - 1 - len(parts)}]"
                if index in origins:
                    origin, original = origins[index]
                    exact = pattern == (original[::-1] if inverted else original)
                    log.debug(
                        "Merged control bit %s with %s in %scontrol_rom column %d (%s, %s)",
                        source,
                        origin,
                        prefix,
                        index,
                        "inverted" if inverted else "direct",
                        "exact" if exact else "compatible",
                    )
                else:
                    origins[index] = source, pattern
            bit = f"{word}({index})"
            parts.append(f"(not {bit})" if inverted else bit)
        fields[item.name] = parts

    # Stored index zero is the rightmost bit in the VHDL word.
    columns = []
    for zeros, ones in reversed(stored):
        # A cycle remains unconstrained unless at least one consumer needs it.
        care = format(zeros | ones, f"0{period}b")
        values = format(ones, f"0{period}b")
        columns.append(
            "".join(
                bit if used == "1" else "-"
                for bit, used in zip(values, care, strict=True)
            )
        )
    rows = ["".join(row) for row in zip(*columns, strict=True)]
    return CompressedColumns(rows, fields)


class LocalControlTable:
    """One schedule ROM and typed field aliases for a local control group."""

    def __init__(
        self,
        controls,
        period: int,
        prefix: str = "local_",
        *,
        compress: CompressionOption = True,
        strategy: CompressionStrategy = "greedy",
        time_limit: float | None = None,
    ):
        self.items = [
            replace(item, name=item.port or item.name)
            for item in dynamic_controls(controls)
        ]
        self.period = period
        self.prefix = prefix
        self.word = prefix + "decoded_word"
        self.compressed = compress_columns(
            self.items,
            period,
            prefix,
            compress=compress,
            strategy=strategy,
            time_limit=time_limit,
        )
        # VHDL object aliases cannot cast their target. Provide a wire-only
        # view for each numeric array type actually consumed by this unit.
        self.numeric_types = sorted(
            {
                item.vhdl_type.split("(")[0]
                for item in self.items
                if item.vhdl_type.startswith(("signed(", "unsigned("))
            }
        )

    def declarations(self, f: TextIO) -> None:
        if not self.items:
            return
        declarations(
            f,
            self.items,
            self.period,
            prefix=self.prefix,
            compressed=self.compressed,
            declare_fields=False,
        )
        high = sum(item.bits for item in self.items) - 1
        common.signal_declaration(f, self.word, f"std_logic_vector({high} downto 0)")
        for kind in self.numeric_types:
            common.signal_declaration(
                f, f"{self.word}_{kind}", f"{kind}({high} downto 0)"
            )
        for item in self.items:
            low = high - item.bits + 1
            kind = item.vhdl_type.split("(")[0]
            word = f"{self.word}_{kind}" if kind in self.numeric_types else self.word
            index = str(high) if kind == "std_logic" else f"{high} downto {low}"
            common.write(
                f, 1, f"alias {item.name} : {item.vhdl_type} is {word}({index});"
            )
            high = low - 1

    def statements(
        self,
        f: TextIO,
        en_sig: str = "en",
        counter: str = "schedule_cnt",
        *,
        reset: bool = False,
    ) -> None:
        if not self.items:
            return
        parts = [bit for field in self.compressed.fields.values() for bit in field]
        expression = " & ".join(parts) if len(parts) > 1 else f"(0 => {parts[0]})"
        common.write(f, 1, f"{self.word} <= {expression};")
        for kind in self.numeric_types:
            common.write(f, 1, f"{self.word}_{kind} <= {kind}({self.word});")
        if self.compressed.rows:
            statements(
                f,
                self.items,
                en_sig,
                self.period,
                prefix=self.prefix,
                counter=counter,
                reset=reset,
            )


def declarations(
    f: TextIO,
    controls: list[Control],
    schedule_time: int,
    *,
    prefix: str = "",
    compressed: CompressedColumns,
    declare_fields: bool = True,
) -> None:
    if declare_fields:
        for item in controls:
            signal_type = (
                "std_logic"
                if item.vhdl_type == "std_logic"
                else f"std_logic_vector({item.bits - 1} downto 0)"
            )
            common.signal_declaration(f, item.name, signal_type)
    rows = compressed.rows
    if not rows:
        return
    width = len(rows[0])
    depth = 2 ** max(1, (schedule_time - 1).bit_length())
    common.write(f, 1, "-- Control signals")
    common.write(
        f,
        1,
        f"type {prefix}control_rom_type is array (0 to {depth - 1}) of std_logic_vector({width - 1} downto 0);",
    )
    common.write(f, 1, f"constant {prefix}control_rom : {prefix}control_rom_type := (")
    for time, word in enumerate(rows):
        if word != "-" * width:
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
    compressed: CompressedColumns | None = None,
    reset: bool = True,
) -> None:
    if compressed is not None:
        for item in controls:
            expression = " & ".join(compressed.fields[item.name])
            if item.bits == 1 and item.vhdl_type != "std_logic":
                expression = f"(0 => {expression})"
            common.write(f, 1, f"{item.name} <= {expression};")
        if not compressed.rows:
            return
    if not controls:
        return
    if any(not item.registered for item in controls):
        common.write(
            f, 1, f"{prefix}control_word <= {prefix}control_rom(to_integer({counter}));"
        )
    if any(item.registered for item in controls):
        common.synchronous_process_prologue(f, name=f"{prefix}control_rom_proc")
        if reset:
            common.write(f, 3, "if rst = '1' then")
            common.write(
                f,
                4,
                f"{prefix}control_word_reg <= {prefix}control_rom({schedule_time - 1});",
            )
        branch = "elsif" if reset else "if"
        enabled = "true" if en_sig == "'1'" else f"{en_sig} = '1'"
        common.write(f, 3, f"{branch} {enabled} then")
        common.write(
            f,
            4,
            f"{prefix}control_word_reg <= {prefix}control_rom(to_integer({counter}));",
        )
        common.write(f, 3, "end if;")
        common.synchronous_process_epilogue(f, name=f"{prefix}control_rom_proc")
