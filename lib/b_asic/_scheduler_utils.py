"""Validated connections and resource occupancy shared by schedulers."""

from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from b_asic.operation import Operation
from b_asic.port import InputPort, OutputPort
from b_asic.special_operations import Delay
from b_asic.utility_operations import DontCare

if TYPE_CHECKING:
    from b_asic.schedule import Schedule
    from b_asic.sfg import SFG
    from b_asic.signal import Signal


def _constant_start_candidates(
    schedule: "Schedule",
    original: "SFG",
    port: OutputPort,
    slacks: dict["Signal", int],
    period: int | None,
) -> Iterator[tuple[int, int, int]]:
    """Yield (start, forward shift, lap change) from latest to original placement."""
    horizon = schedule.schedule_time
    old_start = schedule.start_times[port.operation.graph_id]
    offset = cast(int, port.latency_offset)
    wrapped = int(old_start + offset > horizon)
    stages = 0
    deadline = horizon - offset
    if period:
        # A folded start can consume scheduling laps, but not a delay in the
        # original graph: that would change the first output samples.
        available_laps = min(schedule.laps[sig.graph_id] for sig in slacks) + wrapped
        stages = available_laps
        if stages and original is not schedule._sfg:
            for signal in slacks:
                spare = schedule.laps[signal.graph_id] + wrapped
                source = cast(
                    "Signal", original.find_by_id(signal.graph_id)
                ).source_operation
                while isinstance(source, Delay):
                    spare -= 1
                    source = source.input(0).connected_source.operation
                stages = min(stages, max(0, spare))
        deadline = min((stages + 1) * period, (available_laps + 1) * period - offset)

    latest = min(old_start + min(slacks.values()), deadline)
    for time in range(max(old_start, latest), old_start - 1, -1):
        stage = min(time // period, stages) if period else 0
        start = time - stage * horizon
        lap_change = wrapped - stage - int(start + offset > horizon)
        yield start, time - old_start, lap_change


def _execution_occupancy(
    start: int, duration: int, period: int | None = None
) -> Counter[int]:
    """Count occupied slots, including overlapping iterations of one operation."""
    if period is None:
        return Counter(range(start, start + duration))
    full_periods, remainder = divmod(duration, period)
    occupancy = (
        Counter(dict.fromkeys(range(period), full_periods))
        if full_periods
        else Counter()
    )
    occupancy.update((start + offset) % period for offset in range(remainder))
    return occupancy


def _execution_count(
    start: int, duration: int, time: int, period: int | None = None
) -> int:
    """Return occupancy at one slot without constructing an occupancy table."""
    if period is None:
        return int(start <= time < start + duration)
    full_periods, remainder = divmod(duration, period)
    return full_periods + int((time - start) % period < remainder)


@dataclass(frozen=True, slots=True)
class _Connection:
    """A single input connection, with delay chains resolved independently."""

    source: OutputPort
    destination: InputPort
    delay_count: int
    source_offset: int
    destination_offset: int


def _get_connections(
    operations: Iterable[Operation], *, include_dontcare: bool = False
) -> tuple[_Connection, ...]:
    """Validate port offsets and resolve delay chains without merging edges."""
    connections = []
    for op in operations:
        for port in (*op.inputs, *op.outputs):
            if port.latency_offset is None:
                raise ValueError(
                    f"Port {port.index} of operation {op.graph_id} has no latency-offset."
                )
        for port in op.inputs:
            source = port.connected_source
            depth = 0
            seen = set()
            while source is not None and isinstance(source.operation, Delay):
                if id(source.operation) in seen:
                    raise ValueError("A delay-only feedback loop cannot be scheduled.")
                seen.add(id(source.operation))
                source = source.operation.input(0).connected_source
                depth += 1
            if source is None:
                raise ValueError(
                    f"Input port {port.index} of operation {op.graph_id} is unconnected."
                )
            if not include_dontcare and isinstance(source.operation, DontCare):
                continue
            if source.latency_offset is None:
                raise ValueError(
                    f"Output port {source.index} of operation {source.operation.graph_id} has no latency-offset."
                )
            connections.append(
                _Connection(
                    source,
                    port,
                    depth,
                    source.latency_offset,
                    cast(int, port.latency_offset),
                )
            )
    return tuple(connections)
