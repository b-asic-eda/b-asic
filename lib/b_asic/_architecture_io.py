"""Store resource bindings and allocations without invoking an assigner."""

from collections import Counter
from graphlib import TopologicalSorter

from b_asic._memory_ports import _memory_access_groups
from b_asic._serialization import _network, _port, _restore_network
from b_asic.architecture import Architecture, Memory, ProcessingElement
from b_asic.process import (
    MemoryInputPort,
    MemoryOutputPort,
    MemoryVariable,
    OperatorProcess,
)
from b_asic.resources import (
    ProcessCollection,
    _ForwardBackwardEntry,
    _ForwardBackwardTable,
)


def encode_architecture(arch: Architecture) -> dict:
    """Assign file-local IDs, including for repeated or unnamed processes."""
    groups = [
        resource.collection for resource in (*arch.processing_elements, *arch.memories)
    ]
    direct = arch.direct_interconnects
    if direct is not None:
        groups.append(direct)
    processes = [p for group in groups for p in group]
    ids = {p: str(i) for i, p in enumerate(processes)}
    # Include connected placeholders (DontCare, Sink) without PE bindings.
    ops = dict.fromkeys(
        p.operation for p in processes if isinstance(p, OperatorProcess)
    )
    pending = list(ops)
    while pending:
        op = pending.pop()
        for other in (*op.preceding_operations, *op.subsequent_operations):
            if other not in ops:
                ops[other] = None
                pending.append(other)
    op_ids = {op: str(i) for i, op in enumerate(ops)}

    def endpoint(port):
        if isinstance(port, MemoryOutputPort):
            return ids[port.source_variable]
        if isinstance(port, MemoryInputPort):
            return ids[port.destination_variable]
        return [op_ids[port.operation], port.index]

    def process(p):
        record = {"name": p.name, "start": p.start_time}
        if isinstance(p, OperatorProcess):
            record["op"] = op_ids[p.operation]
            record["execution_time"] = p.execution_time
        elif isinstance(p, MemoryVariable):
            record["write"] = endpoint(p.write_port)
            record["reads"] = [
                [endpoint(port), delay] for port, delay in p.reads.items()
            ]
        else:
            raise TypeError(f"Unsupported process: {type(p).__name__}")
        return record

    def group(collection):
        return {
            "period": collection.schedule_time,
            "cyclic": collection._cyclic,
            "members": [ids[p] for p in collection],
        }

    def resource(r):
        record = {
            "name": r._entity_name,
            "collection": group(r.collection),
            "assignment": [group(cell) for cell in r.assignment]
            if r.is_assigned
            else None,
        }
        if isinstance(r, Memory):
            record.update(
                memory_type=r._memory_type,
                read_ports=r.output_count,
                write_ports=r.input_count,
                total_ports=r._total_ports,
                ports=[
                    [ids[p], delay, port]
                    for (p, delay), port in r.collection._memory_port_assignment.items()
                ],
            )
            if r.is_assigned and r._memory_type == "register":
                record["registers"] = [
                    {
                        "inputs": [ids[p] for p in row.inputs],
                        "outputs": [ids[p] for p in row.outputs],
                        "regs": [ids[p] if p is not None else None for p in row.regs],
                        "back_edges": list(row.back_edge_to.items()),
                        "outputs_from": row.outputs_from,
                    }
                    for row in r._forward_backward_table
                ]
        return record

    return {
        "name": arch._entity_name,
        "network": _network(op_ids),
        "processes": {key: process(p) for p, key in ids.items()},
        "pes": [resource(pe) for pe in arch.processing_elements],
        "memories": [resource(mem) for mem in arch.memories],
        "direct": group(direct) if direct is not None else None,
    }


def _restore_processes(records, operations):
    # Reads point downstream, writes upstream. Allocate the variables first so
    # both references resolve to the same object, independent of file order.
    result = {}
    dependencies = {}
    for key, record in records.items():
        if type(record["start"]) is not int or record["start"] < 0:
            raise ValueError("Invalid process start time")
        if "op" in record:
            result[key] = OperatorProcess(
                record["start"], operations[record["op"]], record["name"]
            )
            if result[key].execution_time != record["execution_time"]:
                raise ValueError("Operator execution time does not match operation")
        else:
            result[key] = MemoryVariable.__new__(MemoryVariable)
            source = record["write"]
            dependencies[key] = [source] if isinstance(source, str) else []
    for key in TopologicalSorter(dependencies).static_order():
        record = records[key]
        source = record["write"]
        write = (
            MemoryOutputPort(result[source])
            if isinstance(source, str)
            else _port(operations, source, output=True)
        )
        reads = {}
        for dest, delay in record["reads"]:
            if isinstance(dest, str):
                if records[dest]["write"] != key:
                    raise ValueError("Inconsistent memory chain")
                port = MemoryInputPort(result[dest])
            else:
                port = _port(operations, dest, output=False)
            if type(delay) is not int or delay < 0 or port in reads:
                raise ValueError("Invalid memory read")
            reads[port] = delay
        MemoryVariable.__init__(
            result[key], record["start"], write, reads, record["name"]
        )
    return result


def _restore_registers(memory, rows, processes):
    members = set(memory.collection)
    if len(rows) != memory.schedule_time or not rows:
        raise ValueError("Wrong number of register cycles")
    width = len(rows[0]["regs"])
    table = _ForwardBackwardTable.__new__(_ForwardBackwardTable)
    table._collection = members
    table._live_variables = []
    table.table = []
    for row in rows:
        regs = [processes[k] if k is not None else None for k in row["regs"]]
        inputs = [processes[k] for k in row["inputs"]]
        outputs = [processes[k] for k in row["outputs"]]
        edges = dict(row["back_edges"])
        if (
            len(regs) != width
            or not members.issuperset(set(regs + inputs + outputs) - {None})
            or any(not 0 <= i < width for pair in edges.items() for i in pair)
            or (
                row["outputs_from"] is not None
                and not -1 <= row["outputs_from"] < width
            )
        ):
            raise ValueError("Invalid register allocation")
        table.table.append(
            _ForwardBackwardEntry(
                inputs, outputs, regs, edges, outputs_from=row["outputs_from"]
            )
        )
        table._live_variables.append(sum(p is not None for p in regs))
    for cycle, row in enumerate(table):
        row.back_edge_from = {v: k for k, v in table[cycle - 1].back_edge_to.items()}
    if not table._forward_backward_is_complete():
        raise ValueError("Incomplete register allocation")
    return table


def decode_architecture(data: dict) -> Architecture:
    """Rebuild shared ports and derived interconnect maps, not assignments."""
    processes = _restore_processes(data["processes"], _restore_network(data["network"]))

    def group(record):
        if type(record["period"]) is not int or record["period"] <= 0:
            raise ValueError("Invalid collection period")
        return ProcessCollection(
            [processes[k] for k in record["members"]],
            record["period"],
            record["cyclic"],
        )

    def restore(record, *, memory):
        collection = group(record["collection"])
        if memory:
            ports = {(processes[k], delay): port for k, delay, port in record["ports"]}
            if len(ports) != len(record["ports"]):
                raise ValueError("Duplicate memory access")
            if ports:
                groups = _memory_access_groups(collection, collection.schedule_time)
                if set(ports) != {access for accesses in groups for access in accesses}:
                    raise ValueError("Invalid set of memory accesses")
                for accesses in groups:
                    if len({ports[a] for a in accesses}) != len(accesses):
                        raise ValueError("Conflicting port assignment")
                for (_, delay), port in ports.items():
                    limit = record["write_ports" if delay is None else "read_ports"]
                    if type(port) is not int or not 0 <= port < limit:
                        raise ValueError("Invalid memory port")
                collection._memory_port_assignment = ports
            resource = Memory(
                collection,
                record["memory_type"],
                record["name"],
                record["read_ports"],
                record["write_ports"],
                record["total_ports"],
                assign=False,
            )
            # Passing the resolved read/write counts makes Memory infer a total.
            # Preserve the absence of an explicit combined limit as well.
            resource._total_ports = record["total_ports"]
        else:
            resource = ProcessingElement(collection, record["name"], assign=False)
        if record["assignment"] is not None:
            cells = [group(cell) for cell in record["assignment"]]
            if (
                Counter(p for cell in cells for p in cell) != Counter(collection)
                or any(cell.schedule_time != collection.schedule_time for cell in cells)
                or (isinstance(resource, ProcessingElement) and len(cells) != 1)
            ):
                raise ValueError("Invalid resource assignment")
            resource._assignment = cells
            if record.get("memory_type") == "register":
                resource._forward_backward_table = _restore_registers(
                    resource, record["registers"], processes
                )
        return resource

    return Architecture(
        [restore(pe, memory=False) for pe in data["pes"]],
        [restore(mem, memory=True) for mem in data["memories"]],
        data["name"],
        group(data["direct"]) if data["direct"] is not None else None,
    )
