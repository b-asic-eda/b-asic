"""Version 1 design records. No dynamic imports or executable payloads."""

from enum import Enum
from functools import cache
from inspect import isabstract, signature
from math import isfinite

import apytypes as apy
import numpy as np

import b_asic
from b_asic.architecture import Architecture
from b_asic.operation import AbstractOperation
from b_asic.schedule import Schedule
from b_asic.sfg import SFG
from b_asic.signal import Signal
from b_asic.special_operations import Input, Output

# Only public, built-in operation classes are implicit. Applications may opt in
# their own constructors; a checkpoint cannot request an import.
_OPERATIONS = {
    cls.__name__: cls
    for cls in vars(b_asic).values()
    if isinstance(cls, type)
    and issubclass(cls, AbstractOperation)
    and cls.__module__.startswith("b_asic.")
    and not isabstract(cls)
}
_ENUMS = {
    cls.__name__: cls
    for cls in vars(b_asic).values()
    if isinstance(cls, type)
    and issubclass(cls, Enum)
    and cls.__module__.startswith("b_asic.")
}
_SCALARS = {np.dtype(t).name: np.dtype(t) for t in "?bBhHiIqQefdgFDG"}
_FIXED = {cls.__name__: cls for cls in (apy.APyFixed, apy.APyCFixed)}
_FLOAT = {cls.__name__: cls for cls in (apy.APyFloat, apy.APyCFloat)}
_CUSTOM = {}


def register_operation_codec(cls, encode, decode):
    """Register trusted callbacks for a custom operation's constructor data."""
    if not issubclass(cls, AbstractOperation) or cls.__name__ in _OPERATIONS:
        raise ValueError(f"Invalid or duplicate operation type: {cls.__name__}")
    _OPERATIONS[cls.__name__] = cls
    _CUSTOM[cls] = (encode, decode)


def _encode(value):
    if isinstance(value, (apy.APyFixed, apy.APyCFixed)):
        return {
            "fixed": type(value).__name__,
            "bits": _encode(value.to_bits()),
            "int_bits": value.int_bits,
            "frac_bits": value.frac_bits,
        }
    if isinstance(value, (apy.APyFloat, apy.APyCFloat)):
        return {
            "float": type(value).__name__,
            "bits": _encode(value.to_bits()),
            "exp_bits": value.exp_bits,
            "man_bits": value.man_bits,
            "bias": value.bias,
        }
    if isinstance(value, Enum):
        name = type(value).__name__
        if _ENUMS.get(name) is not type(value):
            raise TypeError(f"Unsupported enum: {name}")
        return {"enum": name, "value": value.value}
    if isinstance(value, np.generic) and value.dtype.name in _SCALARS:
        return {"scalar": value.dtype.name, "bytes": value.tobytes().hex()}
    if isinstance(value, complex):
        return {"complex": [value.real, value.imag]}
    if isinstance(value, tuple):
        return {"tuple": [_encode(v) for v in value]}
    if isinstance(value, list):
        return [_encode(v) for v in value]
    if isinstance(value, dict):
        return {"items": [[_encode(k), _encode(v)] for k, v in value.items()]}
    if value is None or isinstance(value, (bool, str, int, float)):
        return value
    raise TypeError(f"Unsupported value of type {type(value).__name__}")


def _decode(value):
    if isinstance(value, list):
        return [_decode(v) for v in value]
    if not isinstance(value, dict):
        return value
    if "fixed" in value:
        return _FIXED[value["fixed"]](
            _decode(value["bits"]), value["int_bits"], value["frac_bits"]
        )
    if "float" in value:
        return _FLOAT[value["float"]].from_bits(
            _decode(value["bits"]), value["exp_bits"], value["man_bits"], value["bias"]
        )
    if "enum" in value:
        return _ENUMS[value["enum"]](value["value"])
    if "scalar" in value:
        return np.frombuffer(
            bytes.fromhex(value["bytes"]), dtype=_SCALARS[value["scalar"]]
        )[0]
    if "complex" in value:
        return complex(*value["complex"])
    if "tuple" in value:
        return tuple(_decode(v) for v in value["tuple"])
    return {_decode(k): _decode(v) for k, v in value["items"]}


def _operation(op):
    cls = type(op)
    if _OPERATIONS.get(cls.__name__) is not cls:
        raise ValueError(f"Unregistered operation {cls.__name__} ({op.graph_id})")
    params = {}
    for key, value in op.params.items():
        try:
            params[key] = _encode(value)
        except TypeError as error:
            raise TypeError(f"{op.graph_id}.{key}: {error}") from error
    record = {
        "type": cls.__name__,
        "id": op.graph_id,
        "name": op.name,
        "params": params,
        "latency_offsets": op.latency_offsets,
        "execution_time": op.execution_time,
        "port_mapping": op.port_mapping,
    }
    if hasattr(op, "_real_valued"):
        record["real_valued"] = op._real_valued
    if isinstance(op, Input):
        record["value"] = _encode(op.value)
    if cls in _CUSTOM:
        record["custom"] = _encode(_CUSTOM[cls][0](op))
    elif isinstance(op, SFG):
        record["graph"] = _graph(op)
    return record


@cache
def _parameters(cls):
    return signature(cls).parameters


def _restore_operation(record):
    cls = _OPERATIONS[record["type"]]
    params = {k: _decode(v) for k, v in record["params"].items()}
    if cls in _CUSTOM:
        op = _CUSTOM[cls][1](_decode(record["custom"]))
        if type(op) is not cls:
            raise TypeError("Custom codec returned the wrong operation type")
    elif cls is SFG:
        op = _restore_graph(record["graph"])
    else:
        op = cls(**{k: v for k, v in params.items() if k in _parameters(cls)})
    for key, value in params.items():
        op.set_param(key, value)
    op.name = record["name"]
    op.graph_id = record["id"]
    if "real_valued" in record:
        op.real_valued = record["real_valued"]
    if isinstance(op, Input):
        op.value = _decode(record["value"])
    op.execution_time = record["execution_time"]
    op.set_latency_offsets(record["latency_offsets"])
    op.set_port_mapping(record["port_mapping"])
    return op


def _network(ids):
    signals = []
    for op in ids:
        for index, port in enumerate(op.outputs):
            for signal in port.signals:
                dest = signal.destination
                signals.append(
                    {
                        "id": signal.graph_id,
                        "name": signal.name,
                        "source": [ids[op], index],
                        "destination": [
                            ids[dest.operation],
                            dest.operation.inputs.index(dest),
                        ],
                    }
                )
    return {
        "operations": {key: _operation(op) for op, key in ids.items()},
        "signals": signals,
    }


def _port(operations, ref, *, output):
    key, index = ref
    if type(index) is not int or index < 0:
        raise ValueError("Invalid port index")
    op = operations[key]
    return op.output(index) if output else op.input(index)


def _restore_network(data):
    operations = {key: _restore_operation(op) for key, op in data["operations"].items()}
    for wire in data["signals"]:
        source = _port(operations, wire["source"], output=True)
        dest = _port(operations, wire["destination"], output=False)
        signal = Signal(source, dest, name=wire["name"])
        signal.graph_id = wire["id"]
    return operations


def _graph(graph):
    ids = {op: op.graph_id for op in graph.operations}
    if len(set(ids.values())) != len(ids):
        raise ValueError("Duplicate operation IDs")
    return {
        **_network(ids),
        "inputs": [ids[op] for op in graph.input_operations],
        "outputs": [ids[op] for op in graph.output_operations],
        "generator": graph._graph_id_generator.__getstate__(),
        "reserved": sorted(graph._used_ids - set(graph._components_by_id)),
        "layout": _current_layout(graph),
    }


def _restore_graph(data):
    operations = _restore_network(data)
    ids = [op.graph_id for op in operations.values()] + [
        s["id"] for s in data["signals"]
    ]
    if (
        not all(ids)
        or len(set(ids)) != len(ids)
        or any(k != op.graph_id for k, op in operations.items())
    ):
        raise ValueError("Duplicate or invalid graph IDs")
    inputs = [operations[k] for k in data["inputs"]]
    outputs = [operations[k] for k in data["outputs"]]
    if not all(isinstance(op, Input) for op in inputs) or not all(
        isinstance(op, Output) for op in outputs
    ):
        raise ValueError("Invalid graph interface")
    graph = SFG(inputs, outputs, _take_ownership=True)
    if len(graph.operations) != len(operations):
        # A probe or sink can be disconnected from both external interfaces.
        graph._operations_dfs_order = list(operations.values())
        graph._refresh_components()
        graph._finalize_construction()
    if set(graph._components_by_id) != set(ids):
        raise ValueError("Unreachable graph components")
    graph._used_ids.update(data["reserved"])
    graph._graph_id_generator.__setstate__(data["generator"])
    graph._layout = data.get("layout", {})
    _validate_layout(graph)
    return graph


def _current_layout(graph):
    """Discard obsolete drawing data after rewrites or delay removal."""
    if not graph._layout:
        return {}
    positions = {
        key: pos
        for key, pos in graph._layout.get("positions", {}).items()
        if isinstance(graph.find_by_id(key), AbstractOperation)
    }
    routes = {
        key: route.copy()
        for key, route in graph._layout.get("routes", {}).items()
        if isinstance(graph.find_by_id(key), Signal)
    }
    for key, route in routes.items():
        parent = route.get("branch_parent")
        if (
            parent not in routes
            or graph.find_by_id(parent).source is not graph.find_by_id(key).source
        ):
            route.pop("branch_parent", None)
            route.pop("branch_fraction", None)
    return {"positions": positions, "routes": routes}


def _validate_layout(graph):
    layout = graph._layout
    for key, (x, y, flipped, angle) in layout.get("positions", {}).items():
        if not isinstance(graph.find_by_id(key), AbstractOperation) or not (
            isfinite(x)
            and isfinite(y)
            and isinstance(flipped, bool)
            and angle in (0, 90, 180, 270)
        ):
            raise ValueError(f"Invalid placement for {key}")
    wires = layout.get("routes", {})
    for key, route in wires.items():
        signal = graph.find_by_id(key)
        if not isinstance(signal, Signal) or not all(
            isfinite(x) and isfinite(y) for x, y in route["points"]
        ):
            raise ValueError(f"Invalid route for {key}")
        if not 0 <= route.get("branch_fraction", 0) <= 1:
            raise ValueError("Invalid branch fraction")
        seen = {key}
        parent = route.get("branch_parent")
        while parent is not None:
            if parent in seen or graph.find_by_id(parent).source is not signal.source:
                raise ValueError("Invalid branch parent")
            seen.add(parent)
            parent = wires[parent].get("branch_parent")


def encode_design(design):
    if isinstance(design, SFG):
        return _operation(design)
    if isinstance(design, Schedule):
        return {
            "graph": _operation(design._sfg),
            "schedule_time": design.schedule_time,
            "cyclic": design.cyclic,
            "start_times": design.start_times,
            "laps": dict(design.laps),
            "rows": dict(design._y_locations),
        }
    from b_asic._architecture_io import encode_architecture  # noqa: PLC0415

    return encode_architecture(design)


def decode_design(cls, data):
    if cls is Architecture:
        from b_asic._architecture_io import decode_architecture  # noqa: PLC0415

        return decode_architecture(data)
    graph = _restore_operation(data if cls is SFG else data["graph"])
    if not isinstance(graph, SFG):
        raise ValueError("Expected an SFG")
    if cls is SFG:
        return graph
    if not isinstance(data["start_times"], dict) or not isinstance(data["laps"], dict):
        raise ValueError("Expected start times and laps")
    if type(data["cyclic"]) is not bool or type(data["schedule_time"]) is not int:
        raise ValueError("Invalid schedule time or cyclic flag")
    if any(
        type(n) is not int
        for table in (data["start_times"], data["laps"])
        for n in table.values()
    ):
        raise ValueError("Non-integer schedule time or lap count")
    if any(not isinstance(graph.find_by_id(k), Signal) for k in data["laps"]):
        raise ValueError("Unknown signal in laps")
    result = Schedule(
        graph,
        schedule_time=data["schedule_time"],
        cyclic=data["cyclic"],
        start_times=data["start_times"],
        laps=data["laps"],
    )
    for key, row in data["rows"].items():
        if key not in result.start_times:
            raise ValueError(f"Unknown operation in row assignments: {key}")
        result.set_y_location(key, row)
    return result
