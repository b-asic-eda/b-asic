"""Logical signal types, independent of the chosen numeric representation."""

from collections.abc import Iterable
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from b_asic.operation import Operation
    from b_asic.port import Port

__all__ = ["SignalType"]


class SignalType(StrEnum):
    """
    Separate data paths used by an algorithm.

    ``ALGORITHM`` uses the design's unified numeric representation. ``INTEGER``
    and ``BOOLEAN`` have independent storage and processing resources. Boolean
    results may use either boolean or integer storage, preferring boolean when
    unconstrained. Python literal types do not implicitly select a signal type.
    """

    ALGORITHM = "algorithm"
    BOOLEAN = "boolean"
    INTEGER = "integer"


def _signal_types_compatible(source: SignalType, destination: SignalType) -> bool:
    """Allow a boolean value to be zero-extended on an integer input."""
    return source == destination or (
        source == SignalType.BOOLEAN and destination == SignalType.INTEGER
    )


def _literal_signal_types(value) -> set[SignalType]:
    """Restrict constants and initial state to kinds that represent them exactly."""
    choices = {SignalType.ALGORITHM}
    if value in (0, 1):
        choices.add(SignalType.BOOLEAN)
    try:
        if value.imag == 0 and value.real == int(value.real):
            choices.add(SignalType.INTEGER)
    except (ValueError, OverflowError, TypeError):
        pass
    return choices


def _resolve_signal_types(
    operations: Iterable["Operation"],
) -> dict["Port", SignalType]:
    """
    Solve port equality/type constraints, including feedback and nested SFGs.

    No inferred state is stored on the graph, so reconnecting or copying a graph
    cannot leave stale type annotations. Unconstrained groups prefer ALGORITHM.
    """
    pending = list(operations)
    visited = set()
    parent = {}
    allowed = {}
    connections = set()

    def find(port):
        if port not in parent:
            parent[port] = port
            allowed[port] = set(SignalType)
        root = port
        while parent[root] is not root:
            root = parent[root]
        while parent[port] is not port:
            next_port = parent[port]
            parent[port] = root
            port = next_port
        return root

    def constrain(ports, choices):
        if not ports:
            return
        root = find(ports[0])
        allowed[root].intersection_update(choices)
        for port in ports[1:]:
            other = find(port)
            if root is not other:
                allowed[root].intersection_update(allowed[other])
                parent[other] = root
        if not allowed[root]:
            labels = ", ".join(
                f"{type(p.operation).__name__}({p.operation.graph_id}).{p.name}"
                for p in ports
            )
            raise TypeError(f"Incompatible signal types at {labels}")

    while pending:
        operation = pending.pop()
        if operation in visited:
            continue
        visited.add(operation)
        container = getattr(operation, "_signal_type_parent", None)
        if container is not None and container not in visited:
            pending.append(container)
        for ports, choices in operation._signal_type_constraints():
            constrain(ports, choices)
            pending.extend(
                port.operation for port in ports if port.operation not in visited
            )
        for port in (*operation.inputs, *operation.outputs):
            find(port)
            for signal in port.signals:
                endpoints = [
                    p for p in (signal.source, signal.destination) if p is not None
                ]
                if signal.source is not None and signal.destination is not None:
                    connections.add((signal.source, signal.destination))
                pending.extend(
                    p.operation for p in endpoints if p.operation not in visited
                )

    # Operation constraints still describe equal types. Connections additionally
    # permit widening a boolean source without widening its storage or fanout.
    changed = True
    while changed:
        changed = False
        for source, destination in connections:
            source_root, destination_root = find(source), find(destination)
            source_choices = allowed[source_root]
            destination_choices = allowed[destination_root]
            pairs = {
                (a, b)
                for a in source_choices
                for b in destination_choices
                if _signal_types_compatible(a, b)
            }
            if not pairs:
                raise TypeError(
                    f"Incompatible signal types at {source.operation.graph_id}.{source.name} "
                    f"and {destination.operation.graph_id}.{destination.name}"
                )
            new_source = {a for a, _ in pairs}
            new_destination = {b for _, b in pairs}
            changed |= (
                new_source != source_choices or new_destination != destination_choices
            )
            allowed[source_root] = new_source
            allowed[destination_root] = new_destination

    return {
        port: next(kind for kind in SignalType if kind in allowed[find(port)])
        for port in parent
    }
