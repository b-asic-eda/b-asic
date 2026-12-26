"""External memory interfaces for scheduled MemoryRead and MemoryWrite PEs."""

from operator import index
from typing import TYPE_CHECKING, TextIO

from b_asic.code_printer.util import bin_str
from b_asic.code_printer.vhdl import common, control
from b_asic.data_type import _VhdlDataType
from b_asic.special_operations import MemoryRead, MemoryWrite

if TYPE_CHECKING:
    from b_asic.architecture import ProcessingElement
    from b_asic.process import OperatorProcess


def is_memory_io(pe: "ProcessingElement") -> bool:
    return issubclass(pe.operation_type, (MemoryRead, MemoryWrite))


def interfaces(pe: "ProcessingElement") -> list[tuple[str, list["OperatorProcess"]]]:
    """Group a PE's accesses by memory name, in sorted name order."""
    if not is_memory_io(pe):
        return []
    banks = {}
    for process in pe.processes:
        banks.setdefault(process.operation.memory_name, []).append(process)
    return sorted(banks.items())


def _address_bits(processes: list["OperatorProcess"]) -> int:
    addresses = []
    for process in processes:
        try:
            address = index(process.operation.address)
        except TypeError as error:
            raise ValueError(
                "Memory addresses must be non-negative integers"
            ) from error
        if address < 0:
            raise ValueError("Memory addresses must be non-negative integers")
        addresses.append(address)
    return max(1, max(addresses).bit_length())


def ports(pe: "ProcessingElement", dt: _VhdlDataType, prefix: str) -> list[str]:
    """Declare one data/address/enable interface for each memory used by a PE."""
    result = []
    for bank, (_, processes) in enumerate(interfaces(pe)):
        name = f"{prefix}_memory_{bank}"
        bits = _address_bits(processes)
        if issubclass(pe.operation_type, MemoryRead):
            result.extend(dt.get_input_port_declaration(name))
        else:
            result.extend(dt.get_output_port_declaration(name))
        result += [
            f"{name}_address : out std_logic_vector({bits - 1} downto 0)",
            f"{name}_enable : out std_logic",
        ]
    return result


def port_mappings(pe: "ProcessingElement", dt: _VhdlDataType) -> list[str]:
    local = ports(pe, dt, "p")
    external = ports(pe, dt, pe.entity_name)
    return [
        f"{left.split(':')[0].strip()} => {right.split(':')[0].strip()}"
        for left, right in zip(local, external, strict=True)
    ]


def declarations(f: TextIO, pe: "ProcessingElement", dt: _VhdlDataType) -> None:
    if not is_memory_io(pe):
        return
    data_ports = (
        dt.get_input_port_declaration("p")
        if issubclass(pe.operation_type, MemoryRead)
        else dt.get_output_port_declaration("p")
    )
    for port in data_ports:
        name, direction_type = port.split(":", maxsplit=1)
        signal_type = direction_type.strip().split(maxsplit=1)[1]
        common.signal_declaration(f, name.strip(), signal_type)
    for bank, (memory_name, _) in enumerate(interfaces(pe)):
        common.write(f, 1, f"-- memory_{bank}: memory name {memory_name!r}")


def _requests(pe, processes, read):
    requests = {}
    for process in processes:
        offset = 0 if read else (process.operation.input(0).latency_offset or 0)
        time = (process.start_time + offset) % pe.schedule_time
        if time in requests:
            raise ValueError(
                f"Multiple memory accesses at cycle {time} in {pe.entity_name}"
            )
        requests[time] = process.operation.address
    return requests


def scheduled_controls(pe: "ProcessingElement") -> list[control.Control]:
    result = []
    banks = interfaces(pe)
    read = issubclass(pe.operation_type, MemoryRead)
    for bank, (_, processes) in enumerate(banks):
        bits = _address_bits(processes)
        addresses = ["0" * bits] * pe.schedule_time
        enables = ["0"] * pe.schedule_time
        for time, address in _requests(pe, processes, read).items():
            addresses[time] = bin_str(address, bits)
            enables[time] = "1"
        for suffix, values, width, vhdl_type in (
            ("address", addresses, bits, f"std_logic_vector({bits - 1} downto 0)"),
            ("active", enables, 1, "std_logic"),
        ):
            name = f"bank_{bank}_{suffix}"
            result.append(
                control.Control(
                    name, name, vhdl_type, width, values, unit=pe.entity_name
                )
            )
    if read and len(banks) > 1:
        bits = len(banks).bit_length()
        values = ["0" * bits] * pe.schedule_time
        for bank, (_, processes) in enumerate(banks):
            for process in processes:
                time = (
                    process.start_time + process.operation.latency
                ) % pe.schedule_time
                values[time] = bin_str(bank + 1, bits)
        result.append(
            control.Control(
                "return_bank",
                "return_bank",
                f"unsigned({bits - 1} downto 0)",
                bits,
                values,
                unit=pe.entity_name,
            )
        )
    return result


def statements(f: TextIO, pe: "ProcessingElement", dt: _VhdlDataType) -> None:
    if not is_memory_io(pe):
        return
    banks = interfaces(pe)
    read = issubclass(pe.operation_type, MemoryRead)
    parts = ("_re", "_im") if dt.is_complex else ("",)
    for bank in range(len(banks)):
        prefix = f"p_memory_{bank}"
        common.write(f, 1, f"{prefix}_address <= bank_{bank}_address;")
        common.write(f, 1, f"{prefix}_enable <= en and bank_{bank}_active;")
        if not read:
            for part in parts:
                common.write(f, 1, f"{prefix}_0_out{part} <= p_0_out{part};")

    if read:
        for part in parts:
            if len(banks) == 1:
                common.write(f, 1, f"p_0_in{part} <= p_memory_0_0_in{part};")
                continue
            common.write(f, 1, "with to_integer(return_bank) select")
            common.write(f, 2, f"p_0_in{part} <=")
            for bank in range(len(banks)):
                common.write(f, 3, f"p_memory_{bank}_0_in{part} when {bank + 1},")
            unused = "'-'" if dt.is_boolean else "(others => '-')"
            common.write(f, 3, f"{unused} when others;")
    common.blank(f)
