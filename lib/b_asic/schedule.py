"""
B-ASIC Schedule Module.

Contains the schedule class for scheduling operations in an SFG.
"""

import io
import sys
import tempfile
from collections import defaultdict
from collections.abc import Sequence
from copy import copy, deepcopy
from math import gcd, isqrt
from os import PathLike
from pathlib import Path as FilePath
from statistics import median
from typing import cast

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from graphviz.backend.viewing import view as _view
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch, Polygon
from matplotlib.path import Path
from matplotlib.ticker import MaxNLocator
from natsort import natsorted

from b_asic import Signal
from b_asic._checkpoint import Checkpoint as _Checkpoint
from b_asic._checkpoint import write_file
from b_asic._preferences import (
    DEFAULT_FONT_FAMILY,
    EXECUTION_TIME_COLOR,
    LATENCY_COLOR,
    OPERATION_GAP,
    SCHEDULE_OFFSET,
    SIGNAL_COLOR,
    SIGNAL_LINEWIDTH,
    SPLINE_OFFSET,
)
from b_asic._scheduler_utils import _execution_count, _get_connections
from b_asic.core_operations import Constant
from b_asic.graph_component import GraphID
from b_asic.operation import Operation
from b_asic.port import InputPort, OutputPort
from b_asic.process import MemoryVariable, OperatorProcess
from b_asic.resources import ProcessCollection
from b_asic.scheduler import ASAPScheduler, Scheduler
from b_asic.sfg import SFG
from b_asic.special_operations import Delay, Input, Output
from b_asic.types import TypeName
from b_asic.utility_operations import DontCare, Probe, Sink

# Need RGB from 0 to 1
_EXECUTION_TIME_COLOR: tuple[float, ...] = tuple(
    float(c / 255) for c in EXECUTION_TIME_COLOR
)
_LATENCY_COLOR: tuple[float, ...] = tuple(float(c / 255) for c in LATENCY_COLOR)
_SIGNAL_COLOR: tuple[float, ...] = tuple(float(c / 255) for c in SIGNAL_COLOR)


def _laps_default() -> int:
    """
    Return the default value for _laps.

    Cannot use lambda.
    """
    return 0


def _y_locations_default() -> None:
    """
    Return the default value for _y_locations.

    Cannot use lambda.
    """
    return


class Schedule(_Checkpoint):
    """
    Assign start times to the operations in an SFG.

    Parameters
    ----------
    sfg : :class:`~b_asic.sfg.SFG`
        The signal flow graph to schedule. Probes and computations used only by
        probes are removed from an internal copy before scheduling.
    scheduler : :class:`~b_asic.scheduler.Scheduler`, optional
        The scheduler to use. If omitted, use the supplied start times and
        laps, or schedule as soon as possible if neither is supplied.
    schedule_time : int, optional
        The schedule time. With ``minimize_schedule_time=True`` on a CP or ILP
        scheduler, this is an upper bound instead. If omitted, the scheduler
        determines the time.
    cyclic : bool, default: False
        If the schedule is cyclic.
    start_times : dict, optional
        Start times keyed by operation ID. Supply together with *laps* and
        omit *scheduler* to use an existing schedule.
    laps : dict, optional
        Lap counts keyed by signal ID for the supplied *start_times*.
    """

    _extension = ".bsched"

    def export(self, path: str | PathLike[str]) -> None:
        """Write an editable Python script with the current timing decisions."""
        from b_asic.save_load_structure import schedule_to_python  # noqa: PLC0415

        write_file(FilePath(path), schedule_to_python(self))

    _sfg: SFG
    _start_times: dict[GraphID, int]
    _laps: dict[GraphID, int]
    _schedule_time: int
    _cyclic: bool
    _y_locations: dict[GraphID, int | None]

    def __init__(
        self,
        sfg: SFG,
        scheduler: Scheduler | None = None,
        schedule_time: int | None = None,
        cyclic: bool = False,
        start_times: dict[GraphID, int] | None = None,
        laps: dict[GraphID, int] | None = None,
    ) -> None:
        """Construct a Schedule from an SFG."""
        if not isinstance(sfg, SFG):
            raise TypeError("An SFG must be provided")
        if sfg.has_probes:
            sfg = sfg.without_probes()
        if sfg.is_multirate:
            raise ValueError(
                "Rate-changing operations must be normalized before scheduling. "
                "Use sfg.to_single_rate().sfg."
            )

        self._sfg = sfg
        self._start_times = {}
        self._laps = defaultdict(_laps_default)
        self._cyclic = cyclic
        self._y_locations = defaultdict(_y_locations_default)
        self._schedule_time = schedule_time

        if scheduler:
            self._scheduler = scheduler
            self._scheduler.apply_scheduling(self)
        elif start_times is None and laps is None:
            self._scheduler = ASAPScheduler()
            self._scheduler.apply_scheduling(self)
        else:
            if start_times is None:
                raise ValueError("Must provide start_times when using 'provided'")
            if laps is None:
                raise ValueError("Must provide laps when using 'provided'")
            self._start_times = start_times
            self._laps.update(laps)
            self._remove_delays_no_laps()

        max_end_time = self.get_max_end_time()
        if not self._schedule_time:
            self._schedule_time = max_end_time

        self._validate()

    def copy(self) -> "Schedule":
        """Return an independent copy, including the SFG and scheduler state."""
        return deepcopy(self)

    def unfold(self, factor: int) -> "Schedule":
        """
        Unfold the scheduled SFG without rescheduling its operations.

        For an original period T, copy i of each operation starts at its
        original time plus i*T, in a new schedule of period factor*T.
        """
        if factor < 1:
            raise ValueError("The unfolding factor must be positive")
        if factor == 1:
            return self.copy()

        sfg = self.sfg.unfold(factor)
        period = self.schedule_time * factor
        start_times = {
            GraphID(f"{graph_id}_{i}"): start + i * self.schedule_time
            for i in range(factor)
            for graph_id, start in self.start_times.items()
        }

        # A delay in the unfolded SFG is a whole unfolded period. A producer
        # finishing beyond the period already accounts for one such delay in
        # the schedule's wrapped output time (see _reintroduce_delays).
        laps = {}
        operations = (op for op in sfg.operations if not isinstance(op, Delay))
        for edge in _get_connections(operations, include_dontcare=True):
            ready = start_times[edge.source.operation.graph_id] + edge.source_offset
            signal = edge.destination.signals[0]
            laps[signal.graph_id] = edge.delay_count - int(ready > period)

        unfolded = Schedule(
            sfg,
            schedule_time=period,
            cyclic=self.cyclic,
            start_times=start_times,
            laps=laps,
        )
        for i in range(factor):
            for graph_id, row in self._y_locations.items():
                if row is not None:
                    unfolded.set_y_location(GraphID(f"{graph_id}_{i}"), row)
        return unfolded

    def __str__(self) -> str:
        """Return a string representation of this Schedule."""
        res: list[tuple[GraphID, int, int, int]] = [
            (
                op.graph_id,
                self.start_time_of_operation(op.graph_id),
                cast(int, self.backward_slack(op.graph_id)),
                self.forward_slack(op.graph_id),
            )
            for op in self._sfg.operations
        ]
        res = natsorted(res, key=lambda tup: tup[0])
        res_str = [
            (
                r[0],
                r[1],
                f"{r[2]}".rjust(8) if r[2] < sys.maxsize else "oo".rjust(8),
                f"{r[3]}".rjust(8) if r[3] < sys.maxsize else "oo".rjust(8),
            )
            for r in res
        ]

        string_io = io.StringIO()

        header = ["Graph ID", "Start time", "Backward slack", "Forward slack"]
        string_io.write("|".join(f"{col:^15}" for i, col in enumerate(header)) + "\n")
        string_io.write("-" * (15 * len(header) + len(header) - 1) + "\n")

        for r in res_str:
            row_str = "|".join(f"{item!s:^15}" for i, item in enumerate(r))
            string_io.write(row_str + "\n")

        return string_io.getvalue()

    def _validate(self) -> None:
        self._validate_schedule_time()
        self._validate_start_times()
        self._validate_laps()
        self._validate_slacks()

    def _validate_schedule_time(self) -> None:
        if self._schedule_time is None:
            raise ValueError("Schedule without set scheduling time detected.")
        if not isinstance(self._schedule_time, int):
            raise ValueError("Schedule with non-integer scheduling time detected.")

    def _validate_start_times(self) -> None:
        ops = {op.graph_id for op in self._sfg.operations}
        missing_elems = ops - set(self._start_times)
        extra_elems = set(self._start_times) - ops
        if missing_elems:
            raise ValueError(
                f"Missing operations detected in start_times: {missing_elems}"
            )
        if extra_elems:
            raise ValueError(f"Extra operations detected in start_times: {extra_elems}")
        for graph_id, time in self._start_times.items():
            if time < 0:
                raise ValueError(
                    f"Negative start time detected in Schedule for operation {graph_id}"
                )
            if time > self._schedule_time and not isinstance(
                self._sfg.find_by_id(graph_id), DontCare
            ):
                raise ValueError(
                    f"Start time larger than scheduling time detected in Schedule for operation {graph_id}"
                )

    def _validate_laps(self) -> None:
        for signal_id, lap in self._laps.items():
            if lap < 0:
                raise ValueError(
                    f"Negative lap detected in Schedule for signal {signal_id}"
                )

    def _validate_slacks(self) -> None:
        for graph_id in self._start_times:
            if self.forward_slack(graph_id) < 0:
                raise ValueError(
                    f"Negative forward slack detected in Schedule for operation: {graph_id}, "
                    f"slack: {self.forward_slack(graph_id)}."
                )
            if self.backward_slack(graph_id) < 0:
                raise ValueError(
                    f"Negative backward slack detected in Schedule for operation: {graph_id}, "
                    f"slack: {self.backward_slack(graph_id)}"
                )

    def start_time_of_operation(self, graph_id: GraphID) -> int:
        """
        Return the start time of the specified operation.

        Parameters
        ----------
        graph_id : :data:`~b_asic.types.GraphID`
            The graph id of the operation to get the start time for.
        """
        if graph_id not in self._start_times:
            raise ValueError(f"No operation with graph_id {graph_id!r} in schedule")
        return self._start_times[graph_id]

    def get_max_end_time(self) -> int:
        """Return the current maximum end time among all operations."""
        return self._get_max_end_time()

    def _get_max_end_time(self, *, ignore_sinks: bool = False) -> int:
        max_end_time = 0
        for graph_id, op_start_time in self._start_times.items():
            operation = cast(Operation, self._sfg.find_by_id(graph_id))
            if ignore_sinks and isinstance(operation, Sink):
                continue
            if isinstance(operation, (Output, Sink)):
                max_end_time = max(max_end_time, op_start_time)
            else:
                for outport in operation.outputs:
                    max_end_time = max(
                        max_end_time,
                        op_start_time + cast(int, outport.latency_offset),
                    )
        return max_end_time

    def get_max_non_io_end_time(self) -> int:
        """Return the current maximum end time among all non-IO operations."""
        max_end_time = 0
        for graph_id, op_start_time in self._start_times.items():
            operation = cast(Operation, self._sfg.find_by_id(graph_id))
            if isinstance(operation, Output):
                continue
            for outport in operation.outputs:
                max_end_time = max(
                    max_end_time,
                    op_start_time + cast(int, outport.latency_offset),
                )
        return max_end_time

    def forward_slack(self, graph_id: GraphID) -> int:
        """
        Return how much an operation can be moved forward in time.

        Parameters
        ----------
        graph_id : :data:`~b_asic.types.GraphID`
            The graph id of the operation.

        Returns
        -------
        int
            The number of time steps the operation with *graph_id* can be moved
            forward in time.

        See Also
        --------
        backward_slack : slacks
        """
        if graph_id not in self._start_times:
            raise ValueError(f"No operation with graph_id {graph_id!r} in schedule")
        minimum = sys.maxsize
        for signal_slacks in self._forward_slacks(graph_id).values():
            for slack in signal_slacks.values():
                minimum = min(minimum, slack)
        return minimum

    def _forward_slacks(
        self, graph_id: GraphID
    ) -> dict["OutputPort", dict["Signal", int]]:
        ret = {}
        start_time = self._start_times[graph_id]
        operation = cast(Operation, self._sfg.find_by_id(graph_id))
        for output_port in operation.outputs:
            ret[output_port] = self._output_slacks(output_port, start_time)
        return ret

    def _output_slacks(
        self, output_port: "OutputPort", start_time: int | None = None
    ) -> dict[Signal, int]:
        if start_time is None:
            start_time = self._start_times[output_port.operation.graph_id]
        output_slacks = {}
        available_time = start_time + cast(int, output_port.latency_offset)
        if available_time > self._schedule_time:
            available_time -= self._schedule_time
        for signal in output_port.signals:
            destination = cast(InputPort, signal.destination)
            # Sinks follow their producer and may not be placed yet during retiming.
            if isinstance(destination.operation, Sink):
                continue
            usage_time = (
                cast(int, destination.latency_offset)
                + self._start_times[destination.operation.graph_id]
                + self._schedule_time * self._laps[signal.graph_id]
            )
            output_slacks[signal] = usage_time - available_time
        return output_slacks

    def backward_slack(self, graph_id: GraphID) -> int:
        """
        Return how much an operation can be moved backward in time.

        Parameters
        ----------
        graph_id : :data:`~b_asic.types.GraphID`
            The graph id of the operation.

        Returns
        -------
        int
            The number of time steps the operation with *graph_id* can be moved
            backward in time.
        .. note:: The backward slack is positive, but a call to
            :func:`move_operation` should be negative to move the operation
            backward.

        See Also
        --------
        forward_slack : slacks
        """
        if graph_id not in self._start_times:
            raise ValueError(f"No operation with graph_id {graph_id!r} in schedule")
        minimum = sys.maxsize
        for signal_slacks in self._backward_slacks(graph_id).values():
            for signal, slack in signal_slacks.items():
                if not isinstance(signal.source_operation, DontCare):
                    minimum = min(minimum, slack)
        return minimum

    def _backward_slacks(self, graph_id: GraphID) -> dict[InputPort, dict[Signal, int]]:
        ret = {}
        start_time = self._start_times[graph_id]
        operation = cast(Operation, self._sfg.find_by_id(graph_id))
        for input_port in operation.inputs:
            ret[input_port] = self._input_slacks(input_port, start_time)
        return ret

    def _input_slacks(
        self, input_port: InputPort, start_time: int | None = None
    ) -> dict[Signal, int]:
        if start_time is None:
            start_time = self._start_times[input_port.operation.graph_id]
        input_slacks = {}
        usage_time = start_time + cast(int, input_port.latency_offset)
        for signal in input_port.signals:
            source = cast(OutputPort, signal.source)
            if isinstance(source.operation, (DontCare, Delay)):
                available_time = 0
            else:
                if self._schedule_time is not None:
                    available_time = (
                        cast(int, source.latency_offset)
                        + self._start_times[source.operation.graph_id]
                    )
                    if available_time > self._schedule_time:
                        available_time -= self._schedule_time
                    available_time -= self._schedule_time * self._laps[signal.graph_id]
                else:
                    available_time = (
                        cast(int, source.latency_offset)
                        + self._start_times[source.operation.graph_id]
                    )

            input_slacks[signal] = usage_time - available_time
        return input_slacks

    def slacks(self, graph_id: GraphID) -> tuple[int, int]:
        """
        Return the backward and forward slacks of operation *graph_id*.

        That is, how much the operation can be moved backward and forward in time.

        Parameters
        ----------
        graph_id : :data:`~b_asic.types.GraphID`
            The graph id of the operation.

        Returns
        -------
        tuple(int, int)
            The backward and forward slacks, respectively.
        .. note:: The backward slack is positive, but a call to :func:`move_operation`
            should be negative to move the operation backward.

        See Also
        --------
        backward_slack
        forward_slack
        """
        if graph_id not in self._start_times:
            raise ValueError(f"No operation with graph_id {graph_id!r} in schedule")
        return self.backward_slack(graph_id), self.forward_slack(graph_id)

    def print_slacks(self, order: int = 0, type_name: TypeName | None = None) -> None:
        """
        Print the slack times for all operations in the schedule.

        Parameters
        ----------
        order : int, default: 0
            Sorting order.

            * 0: alphabetical on Graph ID
            * 1: backward slack
            * 2: forward slack

        type_name : :data:`~b_asic.types.TypeName`, optional
            If given, only the slack times for operations of this type will be printed.
        """
        if type_name is None:
            operations = self._sfg.operations
        else:
            operations = [
                op for op in self._sfg.operations if isinstance(op, type_name)
            ]

        res: list[tuple[GraphID, int, int]] = [
            (
                op.graph_id,
                cast(int, self.backward_slack(op.graph_id)),
                self.forward_slack(op.graph_id),
            )
            for op in operations
        ]
        res = natsorted(res, key=lambda tup: tup[order])
        res_str = [
            (
                r[0],
                f"{r[1]}".rjust(8) if r[1] < sys.maxsize else "oo".rjust(8),
                f"{r[2]}".rjust(8) if r[2] < sys.maxsize else "oo".rjust(8),
            )
            for r in res
        ]
        print("Graph ID | Backward |  Forward")
        print("---------|----------|---------")
        for r in res_str:
            print(f"{r[0]:8} | {r[1]} | {r[2]}")

    def _can_set_schedule_time(
        self, time: int, allow_cyclic_wrap: bool = False
    ) -> bool:
        """Return whether the schedule time can be changed to *time*."""
        if time >= self._get_max_end_time(ignore_sinks=True):
            return True
        if not allow_cyclic_wrap or not self._cyclic or time <= 0:
            return False

        candidate = copy(self)
        candidate._laps = self._laps.copy()
        candidate._update_laps_for_schedule_time(time)
        candidate._schedule_time = time

        for graph_id, start_time in self._start_times.items():
            operation = cast(Operation, self._sfg.find_by_id(graph_id))
            if start_time > time and not isinstance(operation, (DontCare, Sink)):
                return False
            if (
                any(
                    start_time + cast(int, output_port.latency_offset) > time
                    for output_port in operation.outputs
                )
                and candidate.forward_slack(graph_id) < 0
            ):
                return False
        return True

    def _update_laps_for_schedule_time(self, time: int) -> None:
        if self._schedule_time is None:
            return

        for signal_id in self._laps:
            port = self._sfg.find_by_id(signal_id).destination
            source_port = port.signals[0].source
            source_op = source_port.operation
            source_end_time = (
                self._start_times[source_op.graph_id]
                + (source_op.latency_offsets[f"out{source_port.index}"])
            )
            if self._schedule_time < source_end_time <= time:
                self._laps[signal_id] += 1
            elif time < source_end_time <= self._schedule_time:
                self._laps[signal_id] -= 1

    def set_schedule_time(
        self, time: int, *, allow_cyclic_wrap: bool = False
    ) -> "Schedule":
        """
        Set a new schedule time.

        Parameters
        ----------
        time : int
            The new schedule time. For cyclic schedules, a shorter time is allowed
            when *allow_cyclic_wrap* is True and all operations wrapping around the
            schedule edge have non-negative forward slack.
        allow_cyclic_wrap : bool, default: False
            Whether to allow a shorter cyclic schedule time when edge operations have
            non-negative forward slack. Operations starting at the new boundary are
            moved to time zero, except for Output and Sink operations.

        See Also
        --------
        get_max_time
        """
        max_end_time = self._get_max_end_time(ignore_sinks=True)
        if not self._can_set_schedule_time(time, allow_cyclic_wrap):
            if allow_cyclic_wrap and self._cyclic and 0 < time < max_end_time:
                raise ValueError(
                    f"New schedule time ({time}) would invalidate the cyclic schedule."
                )
            raise ValueError(
                f"New schedule time ({time}) too short, minimum: {max_end_time}."
            )

        old_schedule_time = self._schedule_time
        self._update_laps_for_schedule_time(time)
        self._schedule_time = time
        if allow_cyclic_wrap and self._cyclic:
            self._wrap_start_times()
        if old_schedule_time is not None and time < old_schedule_time:
            for graph_id in self._start_times:
                self._synchronize_sinks(cast(Operation, self._sfg.find_by_id(graph_id)))
        return self

    def _wrap_start_times(self) -> None:
        """Wrap boundary start times while preserving signal slacks."""
        period = self.schedule_time
        for graph_id, start_time in self._start_times.items():
            if start_time != period:
                continue
            operation = cast(Operation, self._sfg.find_by_id(graph_id))
            if isinstance(operation, Output | Sink):
                continue

            self._start_times[graph_id] = 0
            # Input usage moves back by one period. Keep its signal slack.
            for port in operation.inputs:
                for signal in port.signals:
                    self._laps[signal.graph_id] += 1
            for port in operation.outputs:
                offset = cast(int, port.latency_offset)
                old_available = period + offset
                if old_available > period:
                    old_available -= period
                new_available = offset
                if new_available > period:
                    new_available -= period
                lap_delta = (new_available - old_available) // period
                for signal in port.signals:
                    self._laps[signal.graph_id] += lap_delta

    def swap_io_of_operation(self, operation_id: GraphID) -> None:
        """
        Swap the specified operation's inputs and, where applicable, outputs.

        Parameters
        ----------
        operation_id : :data:`~b_asic.types.GraphID`
            The GraphID of the operation to swap.
        """
        self._sfg.swap_io_of_operation(operation_id)

    @property
    def sfg(self) -> SFG:
        """The SFG corresponding to the current schedule."""
        reconstructed_sfg = self._reintroduce_delays()
        return reconstructed_sfg.simplify_delay_element_placement()

    @property
    def start_times(self) -> dict[GraphID, int]:
        """The start times of the operations in the schedule."""
        return self._start_times

    @start_times.setter
    def start_times(self, start_times: dict[GraphID, int]) -> None:
        if not isinstance(start_times, dict):
            raise TypeError("start_times must be a dict")
        for key, value in start_times.items():
            if not isinstance(key, str) or not isinstance(value, int):
                raise TypeError("start_times must be a dict[GraphID, int]")
        self._start_times = start_times

    @property
    def laps(self) -> dict[GraphID, int]:
        """
        Lap counts keyed by signal ID.
        """
        return self._laps

    @property
    def schedule_time(self) -> int:
        """
        The schedule duration, or the iteration period for a cyclic schedule.
        """
        return self._schedule_time

    @property
    def cyclic(self) -> bool:
        """
        Whether the schedule is cyclic.
        """
        return self._cyclic

    def edit(self, inplace=False) -> "Schedule":
        """
        Open the graphical editor and return the edited schedule.

        Parameters
        ----------
        inplace : bool, default: False
            If True, replace the current schedule.
        """
        from b_asic.scheduler_gui.main_window import start_scheduler  # noqa: PLC0415

        new_schedule = start_scheduler(self)
        if inplace:
            self._sfg = new_schedule._sfg
            self._start_times = new_schedule._start_times
            self._laps = new_schedule._laps
            self._schedule_time = new_schedule._schedule_time
            self._y_locations = new_schedule._y_locations
        return new_schedule

    def increase_time_resolution(self, factor: int) -> "Schedule":
        """
        Increase time resolution for a schedule.

        Parameters
        ----------
        factor : int
            The time resolution increment.
        """
        self._start_times = {k: factor * v for k, v in self._start_times.items()}
        for graph_id in self._start_times:
            op = cast(Operation, self._sfg.find_by_id(graph_id))
            if not isinstance(op, (Input, Output, Constant, Sink, DontCare)):
                op._increase_time_resolution(factor)
        self._schedule_time *= factor
        return self

    def _get_all_times(self) -> list[int]:
        """
        Return a list of all times for the schedule.

        Used to check how the resolution can be modified.
        """
        # Local values
        ret = [self._schedule_time, *self._start_times.values()]
        # Loop over operations
        for graph_id in self._start_times:
            operation = cast(Operation, self._sfg.find_by_id(graph_id))
            if not isinstance(operation, (Input, Output, Constant, Sink, DontCare)):
                ret += [
                    cast(int, operation.execution_time),
                    *operation.latency_offsets.values(),
                ]
        # Remove not set values (None)
        return [v for v in ret if v is not None]

    def get_possible_time_resolution_decrements(self) -> list[int]:
        """Return a list with possible factors to reduce time resolution."""
        times = self._get_all_times()
        if any(time < 0 for time in times):
            return [1]
        common = gcd(*times)
        if not common:
            raise ValueError("Cannot determine resolution factors from all-zero times")
        factors = set()
        for divisor in range(1, isqrt(common) + 1):
            if common % divisor == 0:
                factors.update((divisor, common // divisor))
        return sorted(factors)

    def decrease_time_resolution(self, factor: int) -> "Schedule":
        """
        Decrease time resolution for a schedule.

        Parameters
        ----------
        factor : int
            The time resolution decrement.

        See Also
        --------
        get_possible_time_resolution_decrements
        """
        possible_values = self.get_possible_time_resolution_decrements()
        if factor not in possible_values:
            raise ValueError(
                f"Not possible to decrease resolution with {factor}. Possible"
                f" values are {possible_values}"
            )
        self._start_times = {k: v // factor for k, v in self._start_times.items()}
        for graph_id in self._start_times:
            op = cast(Operation, self._sfg.find_by_id(graph_id))
            if not isinstance(op, (Input, Output, Constant, Sink, DontCare)):
                op._decrease_time_resolution(factor)
        self._schedule_time = self._schedule_time // factor
        return self

    def set_execution_time_of_type_name(
        self, type_name: TypeName, execution_time: int
    ) -> None:
        """
        Set the execution time of all operations with the given type name.

        Parameters
        ----------
        type_name : :data:`~b_asic.types.TypeName`
            The type name of the operation. For example, obtained as
            ``Addition.type_name()``.
        execution_time : int
            The execution time of the operation.
        """
        self._sfg.set_execution_time_of_type_name(type_name, execution_time)

    def set_execution_time_of_type(
        self, operation_type: type[Operation], execution_time: int
    ) -> None:
        """
        Set the execution time of all operations of the given type.

        Parameters
        ----------
        operation_type : type of :class:`~b_asic.operation.Operation`
            The operation type. For example, ``Addition``.
        execution_time : int
            The execution time of the operation.
        """
        self._sfg.set_execution_time_of_type(operation_type, execution_time)

    def set_latency_of_type_name(
        self, type_name: TypeName | GraphID, latency: int
    ) -> None:
        """
        Set the latency of all operations with the given type name.

        Parameters
        ----------
        type_name : :data:`~b_asic.types.TypeName` or :data:`~b_asic.types.GraphID`
            The type name of the operation, e.g., obtained as
            ``Addition.type_name()`` or a specific GraphID of an operation.
        latency : int
            The latency of the operation.
        """
        passed = True
        for op in self._sfg.operations:
            if type_name in (op.type_name(), op.graph_id):
                change_in_latency = latency - op.latency
                if change_in_latency > (self.forward_slack(op.graph_id)):
                    passed = False
                    raise ValueError(
                        f"Cannot increase latency for {op.graph_id}. Try increasing forward slack time by rescheduling."
                    )
                    break
        if change_in_latency < 0 or passed:
            for op in self._sfg.operations:
                if type_name in (op.type_name(), op.graph_id):
                    cast(Operation, op).set_latency(latency)

    def set_latency_of_type(
        self, operation_type: type[Operation], latency: int
    ) -> None:
        """
        Set the latency of all operations of the given type.

        Parameters
        ----------
        operation_type : type of :class:`~b_asic.operation.Operation`
            The operation type. For example, ``Addition``.
        latency : int
            The latency of the operation.
        """
        passed = True
        for op in self._sfg.operations:
            if isinstance(op, operation_type):
                change_in_latency = latency - op.latency
                if change_in_latency > (self.forward_slack(op.graph_id)):
                    passed = False
                    raise ValueError(
                        f"Cannot increase latency for {op.graph_id}. Try increasing forward slack time by rescheduling."
                    )
                    break
        if change_in_latency < 0 or passed:
            for op in self._sfg.operations:
                if isinstance(op, operation_type):
                    cast(Operation, op).set_latency(latency)

    def move_y_location(
        self, graph_id: GraphID, new_y: int, insert: bool = False
    ) -> None:
        """
        Move an operation to another row and remove empty rows.

        Parameters
        ----------
        graph_id : :data:`~b_asic.types.GraphID`
            The GraphID of the operation to move.
        new_y : int
            The new y-location of the operation.
        insert : bool, optional
            If True, all operations on that y-location will be moved one position.
            The default is False.
        """
        if insert:
            for gid in self._y_locations:
                row = self.get_y_location(gid)
                if row is not None and row >= new_y:
                    self.set_y_location(gid, row + 1)
        self.set_y_location(graph_id, new_y)
        used = sorted({row for row in self._y_locations.values() if row is not None})
        remapping = {row: index for index, row in enumerate(used)}
        for gid, row in self._y_locations.items():
            if row is not None:
                self._y_locations[gid] = remapping[row]

    def get_y_location(self, graph_id: GraphID) -> int:
        """
        Return the display row of the specified operation.

        Parameters
        ----------
        graph_id : :data:`~b_asic.types.GraphID`
            The GraphID of the operation.

        Returns
        -------
        int
            The y-location of the operation.
        """
        return self._y_locations[graph_id]

    def set_y_location(self, graph_id: GraphID, y_location: int) -> None:
        """
        Set the display row of the specified operation.

        Parameters
        ----------
        graph_id : :data:`~b_asic.types.GraphID`
            The GraphID of the operation to move.
        y_location : int
            The new y-location of the operation.
        """
        self._y_locations[graph_id] = y_location

    def _get_minimum_height(
        self, operation_height: float = 1.0, operation_gap: float = OPERATION_GAP
    ) -> float:
        max_pos_graph_id = max(self._y_locations, key=self._y_locations.get)
        return self._get_y_plot_location(
            max_pos_graph_id, operation_height, operation_gap
        )

    def _place_operation(
        self, op: Operation, time: int, op_laps: dict[GraphID, int]
    ) -> None:
        """
        Schedule *op* at *time*.

        Parameters
        ----------
        op : :class:`~b_asic.operation.Operation`
            Operation to schedule.
        time : int
            Time slot to schedule the operation in.
            If time > schedule_time -> schedule cyclically.
        op_laps : dict[:data:`~b_asic.types.GraphID`, int]
            Laps of all scheduled operations.
        """
        start = time % self._schedule_time if self._schedule_time else time
        self._start_times[op.graph_id] = start

        if not self.schedule_time:
            return

        # update input laps
        for input_port in op.inputs:
            laps = 0
            if self._schedule_time is not None:
                current_lap = time // self._schedule_time
                source_port = cast(OutputPort, input_port.signals[0].source)
                source_op = source_port.operation

                if not isinstance(source_op, (Delay, DontCare)):
                    if op_laps[source_op.graph_id] < current_lap:
                        laps += current_lap - op_laps[source_op.graph_id]
                    source_available_time = (
                        self._start_times[source_op.graph_id]
                        + source_op.latency_offsets[f"out{source_port.index}"]
                    )
                    if source_available_time > self.schedule_time:
                        laps -= 1
            self._laps[input_port.signals[0].graph_id] = laps

        if (
            start == 0
            and isinstance(op, Output)
            and self._laps[op.input(0).signals[0].graph_id] != 0
        ):
            start = self._schedule_time
            self._laps[op.input(0).signals[0].graph_id] -= 1

        if (
            start == 0
            and isinstance(op, DontCare)
            and self._laps[op.output(0).signals[0].graph_id] == 0
        ):
            start = self._schedule_time
        if (
            time > self._schedule_time
            and isinstance(op, DontCare)
            and self._laps[op.output(0).signals[0].graph_id] == 0
        ):
            start = time % self._schedule_time

        self._start_times[op.graph_id] = start

    def move_operation(self, graph_id: GraphID, time: int) -> "Schedule":
        """
        Shift an operation's start time within its available slack.

        Parameters
        ----------
        graph_id : :data:`~b_asic.types.GraphID`
            The graph id of the operation to move.
        time : int
            The time to move. If positive move forward, if negative move backward.
        """
        if graph_id not in self._start_times:
            raise ValueError(f"No operation with graph_id {graph_id!r} in schedule")

        if time == 0:
            return self
        (backward_slack, forward_slack) = self.slacks(graph_id)
        if not -backward_slack <= time <= forward_slack:
            raise ValueError(
                f"Operation {graph_id!r} got incorrect move: {time}. Must be"
                f" between {-backward_slack} and {forward_slack}."
            )

        old_start = self._start_times[graph_id]
        tmp_start = old_start + time
        new_start = tmp_start % self._schedule_time

        # Update input laps
        input_slacks = self._backward_slacks(graph_id)
        for in_port, signal_slacks in input_slacks.items():
            tmp_usage = tmp_start + cast(int, in_port.latency_offset)
            new_usage = tmp_usage % self._schedule_time
            for signal, signal_slack in signal_slacks.items():
                if isinstance(signal.source_operation, DontCare):
                    self._start_times[signal.source_operation.graph_id] = 0
                    self._laps[signal.graph_id] = 0
                    continue
                # New slack
                new_slack = signal_slack + time
                # Compute a lower limit on laps
                laps = new_slack // self._schedule_time
                # Compensate for cases where above is not correct
                tmp_prev_available = tmp_usage - new_slack
                prev_available = tmp_prev_available % self._schedule_time
                # If prev_available == 0 it will come from previous lap, unless it comes
                # from an Input
                source_op = signal.source_operation
                if prev_available == 0 and not isinstance(source_op, Input):
                    prev_available = self._schedule_time
                # Usage time (new_usage) < available time (prev_available) within a
                # schedule period
                if new_usage < prev_available:
                    laps += 1
                self._laps[signal.graph_id] = laps

        # Update output laps
        output_slacks = self._forward_slacks(graph_id)
        for out_port, signal_slacks in output_slacks.items():
            tmp_available = tmp_start + cast(int, out_port.latency_offset)
            new_available = tmp_available % self._schedule_time
            for signal, signal_slack in signal_slacks.items():
                # New slack
                new_slack = signal_slack - time
                # Compute a lower limit on laps
                laps = new_slack // self._schedule_time
                # Compensate for cases where above is not correct
                tmp_next_usage = tmp_available + new_slack
                next_usage = tmp_next_usage % self._schedule_time
                # Usage time (new_usage) < available time (prev_available) within a
                # schedule period
                if new_available == 0 and (new_slack > 0 or next_usage == 0):
                    new_available = self._schedule_time
                if (
                    next_usage < new_available
                    and self._start_times[signal.destination_operation.graph_id]
                    != self.schedule_time
                ):
                    laps += 1
                self._laps[signal.graph_id] = laps

        # Outputs should not start at 0, but at schedule time
        op = self._sfg.find_by_id(graph_id)
        if (
            new_start == 0
            and isinstance(op, Output)
            and self._laps[op.input(0).signals[0].graph_id] != 0
        ):
            new_start = self._schedule_time
            self._laps[op.input(0).signals[0].graph_id] -= 1
        if new_start == 0 and isinstance(op, Input):
            new_start = 0
            for signal in op.output(0).signals:
                if self._laps[signal.graph_id] != 0:
                    self._laps[signal.graph_id] -= 1
        # Set new start time
        self._start_times[graph_id] = new_start
        self._synchronize_sinks(cast(Operation, op))
        return self

    def _synchronize_sinks(self, operation: Operation) -> None:
        for out_port in operation.outputs:
            available_time = self._start_times[operation.graph_id] + cast(
                int, out_port.latency_offset
            )
            if available_time > self._schedule_time:
                available_time -= self._schedule_time
            for signal in out_port.signals:
                if isinstance(signal.destination_operation, Sink):
                    sink_start = min(available_time, self._schedule_time)
                    laps = 0
                    if available_time > self._schedule_time:
                        sink_start = (
                            available_time % self._schedule_time or self._schedule_time
                        )
                        laps = (available_time - sink_start) // self._schedule_time
                    self._start_times[signal.destination_operation.graph_id] = (
                        sink_start
                    )
                    self._laps[signal.graph_id] = laps

    def move_operation_alap(self, graph_id: GraphID) -> "Schedule":
        """
        Move an operation as late as possible in the schedule.

        This is basically the same as::

            schedule.move_operation(graph_id, schedule.forward_slack(graph_id))

        but operations with no real succeeding operation will only move as late as
        their latency allows within the schedule.

        Parameters
        ----------
        graph_id : :data:`~b_asic.types.GraphID`
            The graph id of the operation to move.
        """
        return self.move_operation(graph_id, self._alap_shift(graph_id))

    def _alap_shift(self, graph_id: GraphID) -> int:
        """Limit operations without real consumers to the schedule horizon."""
        slack = self.forward_slack(graph_id)
        if slack != sys.maxsize:
            return slack
        operation = cast(Operation, self._sfg.find_by_id(graph_id))
        return max(
            0, self.schedule_time - operation.latency - self._start_times[graph_id]
        )

    def move_operation_asap(self, graph_id: GraphID) -> "Schedule":
        """
        Move an operation as soon as possible in the schedule.

        This is basically the same as::

            schedule.move_operation(graph_id, -schedule.backward_slack(graph_id))

        but operations that do not have a preceding operation (Inputs and Constants)
        will only move to the start of the schedule.

        Parameters
        ----------
        graph_id : :data:`~b_asic.types.GraphID`
            The graph id of the operation to move.
        """
        backward_slack = self.backward_slack(graph_id)
        if backward_slack == sys.maxsize:
            self.move_operation(graph_id, -self._start_times[graph_id])
        else:
            self.move_operation(graph_id, -backward_slack)
        return self

    def rotate_forward(self) -> "Schedule":
        """Rotate the schedule one cycle forward."""
        if self._schedule_time <= 0:
            raise ValueError("Cannot rotate a schedule with zero duration.")
        if not self._cyclic:
            return self._rotate_noncyclic(forward=True)

        for graph_id, start_time in self._start_times.items():
            op = cast(Operation, self._sfg.find_by_id(graph_id))
            new_time = (start_time + 1) % self._schedule_time

            for input_signal in op.input_signals:
                # move resulted in the input wrapping around
                if (
                    start_time + 1 + input_signal.destination.latency_offset
                    == self._schedule_time
                ):
                    self._laps[input_signal.graph_id] += 1

            for output_signal in op.output_signals:
                # move resulted in the output wrapping around
                if (
                    start_time + output_signal.source.latency_offset
                    == self._schedule_time
                ):
                    self._laps[output_signal.graph_id] -= 1

            if isinstance(op, (Output, Sink)) and start_time == self._schedule_time:
                # special case, output has wrapped around
                for input_signal in op.input_signals:
                    self._laps[input_signal.graph_id] += 1

            # place the operation at the correct position
            if (
                isinstance(op, (Input, DontCare))
                and start_time == self._schedule_time - 1
            ):
                self._start_times[graph_id] = 0
                for output_signal in op.output_signals:
                    self._laps[output_signal.graph_id] -= 1
            elif (
                isinstance(op, (Output, Sink)) and start_time == self._schedule_time - 1
            ):
                self._start_times[graph_id] = self._schedule_time
                for input_signal in op.input_signals:
                    self._laps[input_signal.graph_id] -= 1
            else:
                self._start_times[graph_id] = new_time
        return self

    def rotate_backward(self) -> "Schedule":
        """Rotate one cycle backward, rejecting invalid non-cyclic results."""
        if self._schedule_time <= 0:
            raise ValueError("Cannot rotate a schedule with zero duration.")
        if not self._cyclic:
            return self._rotate_noncyclic(forward=False)

        for graph_id, start_time in self._start_times.items():
            op = cast(Operation, self._sfg.find_by_id(graph_id))
            new_time = (start_time - 1) % self._schedule_time

            for input_signal in op.input_signals:
                # move resulted in the input wrapping around
                if start_time + input_signal.destination.latency_offset == 0:
                    self._laps[input_signal.graph_id] -= 1

            for output_signal in op.output_signals:
                # move resulted in the output wrapping around
                if start_time - 1 + output_signal.source.latency_offset == 0:
                    # normal wrap around
                    self._laps[output_signal.graph_id] += 1
                if (
                    start_time - 1 + output_signal.source.latency_offset
                    == self._schedule_time
                ):
                    # output time now in schedule period
                    self._laps[output_signal.graph_id] += 1

            if isinstance(op, (Input, DontCare)) and start_time == 0:
                # special case, input has wrapped around
                for output_signal in op.output_signals:
                    self._laps[output_signal.graph_id] += 1

            # place the operation at the correct position
            if isinstance(op, (Input, DontCare)) and start_time == 1:
                self._start_times[graph_id] = 0
                for output_signal in op.output_signals:
                    self._laps[output_signal.graph_id] -= 1
            elif isinstance(op, (Output, Sink)) and start_time == 1:
                self._start_times[graph_id] = self._schedule_time
                for input_signal in op.input_signals:
                    self._laps[input_signal.graph_id] -= 1
            else:
                self._start_times[graph_id] = new_time
        return self

    def _rotate_noncyclic(self, *, forward: bool) -> "Schedule":
        candidate = copy(self)
        step = 1 if forward else -1
        candidate._start_times = {
            graph_id: start_time + step
            for graph_id, start_time in self._start_times.items()
        }
        candidate._laps = self._laps.copy()
        try:
            if candidate._get_max_end_time(ignore_sinks=True) > self._schedule_time:
                raise ValueError("An operation crosses the schedule boundary.")
            for operation in candidate._sfg.operations:
                if isinstance(operation, (Output, Sink, DontCare)):
                    continue
                if (
                    operation.execution_time is not None
                    and candidate._start_times[operation.graph_id]
                    + operation.execution_time
                    > self._schedule_time
                ):
                    raise ValueError("An operation crosses the schedule boundary.")
            candidate._validate()
        except ValueError as error:
            raise ValueError(f"Cannot rotate non-cyclic schedule: {error}") from error
        self._start_times.update(candidate._start_times)
        return self

    def _remove_delays_no_laps(self) -> None:
        """Remove delay elements without updating laps. Used when loading schedule."""
        delay_list = self._sfg.find_by_type(Delay)
        while delay_list:
            delay_op = cast(Delay, delay_list[0])
            self._sfg = cast(SFG, self._sfg.remove_operation(delay_op.graph_id))
            delay_list = self._sfg.find_by_type(Delay)

    def remove_delays(self) -> None:
        """Remove delay elements and update the affected signals' lap counts."""
        delay_list = self._sfg.find_by_type(Delay)
        while delay_list:
            delay_op = cast(Delay, delay_list[0])
            delay_input_id = delay_op.input(0).signals[0].graph_id
            delay_output_ids = [sig.graph_id for sig in delay_op.output(0).signals]
            self._sfg = cast(SFG, self._sfg.remove_operation(delay_op.graph_id))
            for output_id in delay_output_ids:
                self._laps[output_id] += 1 + self._laps[delay_input_id]
            del self._laps[delay_input_id]
            delay_list = self._sfg.find_by_type(Delay)

    def _signal_delay_count(self, signal: Signal) -> int:
        """Count whole laps, including a delay when the producing port wraps."""
        if signal.graph_id not in self._laps:
            return 0
        source = cast(OutputPort, signal.source)
        end = self._start_times[source.operation.graph_id] + cast(
            int, source.latency_offset
        )
        return max(0, self._laps[signal.graph_id] + (end > self._schedule_time))

    def _reintroduce_delays(self) -> SFG:
        """
        Reintroduce delay elements to each signal according to the ``_laps`` variable.
        """
        new_sfg = self._sfg()
        destination_laps = []
        for signal_id in self._laps:
            signal = cast(Signal, self._sfg.find_by_id(signal_id))
            port = cast(InputPort, signal.destination)
            destination_laps.append(
                (port.operation.graph_id, port.index, self._signal_delay_count(signal))
            )

        for op, port, lap in destination_laps:
            for _ in range(lap):
                new_sfg = new_sfg.insert_operation_before(op, Delay(), port)
        return new_sfg()

    def _get_memory_variables_list(self) -> list[MemoryVariable]:
        ret: list[MemoryVariable] = []
        for graph_id, start_time in self._start_times.items():
            if isinstance(self._sfg.find_by_id(graph_id), DontCare | Sink):
                continue
            slacks = self._forward_slacks(graph_id)
            for outport, signals in slacks.items():
                reads = {
                    cast(InputPort, signal.destination): slack
                    for signal, slack in signals.items()
                }
                if not reads:
                    continue
                ret.append(
                    MemoryVariable(
                        (start_time + cast(int, outport.latency_offset))
                        % self.schedule_time,
                        outport,
                        reads,
                        outport.name,
                    )
                )
        return ret

    def get_memory_variables(self) -> ProcessCollection:
        """
        Return the memory variables derived from scheduled signal transfers.

        Returns
        -------
        :class:`~b_asic.resources.ProcessCollection`
            Memory variables derived from the scheduled signal transfers, with the
            same schedule time as this schedule. Transfers from DontCare or to
            Sink placeholders are excluded.
        """
        return ProcessCollection(
            set(self._get_memory_variables_list()), self.schedule_time
        )

    def get_operations(self) -> ProcessCollection:
        """
        Return the scheduled operations as a collection of operator processes.

        Returns
        -------
        :class:`~b_asic.resources.ProcessCollection`
            Scheduled operations as operator processes, excluding DontCare and Sink
            operations, with the same schedule time and cyclic setting as this schedule.
        """
        return ProcessCollection(
            {
                OperatorProcess(
                    start_time, cast(Operation, self._sfg.find_by_id(graph_id))
                )
                for graph_id, start_time in self._start_times.items()
                if not isinstance(self._sfg.find_by_id(graph_id), (DontCare, Sink))
            },
            self.schedule_time,
            self.cyclic,
        )

    def get_used_type_names(self) -> list[TypeName]:
        """List the distinct operation type names in the schedule."""
        return self._sfg.get_used_type_names()

    def get_io_latency(self) -> dict[GraphID, dict[GraphID, int]]:
        """
        Return the latency from each input to each output.

        The latency is the minimum number of :class:`~b_asic.special_operations.Delay`
        elements on any path from a :class:`~b_asic.special_operations.Input`
        to a :class:`~b_asic.special_operations.Output`, multiplied by the schedule time,
        plus the difference in their start times within the schedule.

        Returns
        -------
        dict
            Mapping of latency from each :class:`~b_asic.special_operations.Input`
            to each :class:`~b_asic.special_operations.Output`, as a dict of dicts.
        """
        # Parallel signals can have different delay counts (e.g. two inputs
        # of the same adder). Dijkstra uses the cheapest parallel edge.
        graph = nx.MultiDiGraph()
        graph.add_nodes_from(self._start_times)
        for op in self._sfg.operations:
            for signal in op.output_signals:
                destination = cast(InputPort, signal.destination)
                graph.add_edge(
                    op.graph_id,
                    destination.operation.graph_id,
                    weight=self._signal_delay_count(signal) + isinstance(op, Delay),
                )

        outputs = [op.graph_id for op in self._sfg.operations if isinstance(op, Output)]
        result: dict[GraphID, dict[GraphID, int]] = {}
        for op in self._sfg.operations:
            if not isinstance(op, Input):
                continue
            distances = nx.single_source_dijkstra_path_length(graph, op.graph_id)
            start = self._start_times[op.graph_id]
            latencies = {
                out: distances[out] * self._schedule_time
                + self._start_times[out]
                - start
                for out in outputs
                if out in distances
            }
            if latencies:
                result[op.graph_id] = latencies
        return result

    def _get_y_plot_location(
        self, graph_id, operation_height=1.0, operation_gap=OPERATION_GAP
    ) -> float:
        y_location = self._y_locations[graph_id]
        if y_location is None:
            # Assign the lowest row number not yet in use
            used = {loc for loc in self._y_locations.values() if loc is not None}
            possible = set(range(len(self._start_times))) - used
            y_location = min(possible)
            self._y_locations[graph_id] = y_location
        return operation_gap + y_location * (operation_height + operation_gap)

    def sort_y_locations_on_start_times(self, *, pack_rows: bool = False) -> None:
        """
        Order display rows by operation start time.

        Inputs, constants, dontcares, outputs, probes, and sinks are placed next
        to the operations they are connected to.

        With `pack_rows=True`, place each non-endpoint operation in the first
        available row in left-edge order, leaving at least one time unit free
        between operation outlines. Inputs, constants, dontcares, and outputs
        share the row immediately above or below their neighbor when the same
        gap fits. No gap is required across the cycle boundary.

        See Also
        --------
        move_y_location
        set_y_location
        """
        if pack_rows:
            rows = self._pack_operation_rows(self._row_operations())
            self._apply_operation_rows(rows, pack_rows=True)
            return

        def sort_key(graph_id):
            op = self._sfg.find_by_id(graph_id)
            return (
                self._start_times[op.graph_id],
                -self._sfg.find_by_id(graph_id).latency,
            )

        for i, graph_id in enumerate(sorted(self._start_times, key=sort_key)):
            self.set_y_location(graph_id, i)

        self._position_endpoint_rows()

    def _position_endpoint_rows(self, *, pack_rows: bool = False) -> None:
        """Place endpoints on the side selected by their connected port."""
        io_neighbors: dict[GraphID, tuple[GraphID, bool]] = {}
        for graph_id in self._start_times:
            op = cast(Operation, self._sfg.find_by_id(graph_id))
            if isinstance(op, (Output, Probe, Sink)):
                neighbor = op.preceding_operations[0]
                below = (
                    neighbor.output_count == 1
                    or op.input(0).signals[0].source.index >= neighbor.output_count / 2
                )
            elif isinstance(op, (Constant, DontCare, Input)):
                port = min(
                    (
                        dest
                        for signal in op.output(0).signals
                        if (dest := signal.destination) is not None
                    ),
                    key=lambda port: self.get_y_location(port.operation.graph_id),
                    default=None,
                )
                if port is None:
                    continue
                neighbor = port.operation
                below = port.index >= neighbor.input_count / 2
            else:
                continue

            if (
                pack_rows
                and isinstance(op, (Input, Constant, DontCare, Output))
                and not isinstance(neighbor, (Input, Constant, DontCare, Output, Sink))
            ):
                io_neighbors[graph_id] = (neighbor.graph_id, below)
            else:
                self.move_y_location(
                    graph_id, self.get_y_location(neighbor.graph_id) + int(below), True
                )

        if io_neighbors:
            self._pack_io_rows(io_neighbors)

    def _pack_io_rows(self, neighbors: dict[GraphID, tuple[GraphID, bool]]) -> None:
        """Pack both sides of each gap between rows together to preserve adjacency."""
        fixed: dict[int, list[GraphID]] = defaultdict(list)
        for gid, row in self._y_locations.items():
            if gid not in neighbors:
                fixed[row].append(gid)
        order = sorted(fixed)
        rows = [fixed[row] for row in order]
        indices = {row: i for i, row in enumerate(order)}
        gaps: dict[int, list[tuple[GraphID, bool]]] = defaultdict(list)
        for gid, (neighbor, below) in neighbors.items():
            index = indices[self.get_y_location(neighbor)]
            gaps[index + int(below)].append((gid, below))

        spans = {}
        period = self.schedule_time if self.cyclic else 0
        for gid in self._start_times:
            op = cast(Operation, self._sfg.find_by_id(gid))
            start, end = self._plot_interval(op)
            # Boundary I/O stays outside the axes, while a wrapped operation
            # occupies space at both ends of the displayed period.
            if period and end > period and not isinstance(op, (Output, Sink)):
                spans[gid] = [(start, period), (0, end - period)]
            else:
                spans[gid] = [(start, end)]

        def fits(gid: GraphID, row: list[GraphID]) -> bool:
            return all(
                end + 1 <= left or right + 1 <= start
                for start, end in spans[gid]
                for other in row
                for left, right in spans[other]
            )

        # Work upwards so inserting rows does not change unprocessed indices.
        for index in sorted(gaps, reverse=True):
            endpoints = gaps[index]
            # If one endpoint needs a new row, the others must also use the
            # new space rather than sharing a now non-adjacent operation row.
            targets: dict[int, list[GraphID]] = defaultdict(list)
            for gid, below in endpoints:
                target = index if below else index - 1
                if not 0 <= target < len(rows) or not fits(
                    gid, rows[target] + targets[target]
                ):
                    break
                targets[target].append(gid)
            else:
                for target, additions in targets.items():
                    rows[target].extend(additions)
                continue

            extra: list[list[GraphID]] = []
            for gid, below in endpoints:
                side = 0 if below else -1
                if extra and fits(gid, extra[side]):
                    extra[side].append(gid)
                else:
                    extra.insert(0 if below else len(extra), [gid])
            rows[index:index] = extra

        for index, row in enumerate(rows):
            for gid in row:
                self.set_y_location(gid, index)

    def _row_operations(self) -> list[Operation]:
        """Return operations whose rows are assigned before endpoint placement."""
        return [
            op
            for op in self._sfg.operations
            if not isinstance(op, (Constant, DontCare, Input, Output, Probe, Sink))
        ]

    def _plot_interval(self, op: Operation) -> tuple[float, float]:
        """Horizontal extent of the latency and execution outlines before splitting."""
        xs = [x for polygon in op.get_plot_coordinates() for x, _ in polygon]
        time = self._start_times[op.graph_id]
        left = min(xs)
        start = time + left
        period = self.schedule_time if self.cyclic else 0
        if period:
            if time % period == 0 and isinstance(op, (Input, Constant, DontCare)):
                start = left
            elif time % period == 0 and isinstance(op, (Output, Sink)):
                start = period + left
            else:
                start %= period
        return start, start + (max(xs) - left)

    def _pack_operation_rows(
        self,
        operations: list[Operation],
        connections: dict[GraphID, list[tuple[GraphID, int]]] | None = None,
    ) -> dict[GraphID, int]:
        """Pack from left to right, optionally preferring rows near placed neighbors."""
        intervals = []
        period = self.schedule_time if self.cyclic else 0
        for op in operations:
            start, end = self._plot_interval(op)
            intervals.append((start, start - end, op.graph_id))

        rows: dict[GraphID, int] = {}
        # In left-edge order, only the last end and next cycle's first start
        # can constrain an insertion into an existing row.
        bounds: list[tuple[float, float]] = []
        for start, negative_width, graph_id in sorted(intervals):
            end = start - negative_width
            available = (
                i
                for i, (first, last) in enumerate(bounds)
                if last + 1 <= start
                and (not period or end <= period or end + 1 <= first + period)
            )
            if connections is not None:
                neighbor_rows = [
                    rows[neighbor]
                    for neighbor, _ in connections[graph_id]
                    if neighbor in rows
                ]
                row = min(
                    available,
                    key=lambda i: sum(abs(i - n) for n in neighbor_rows),
                    default=len(bounds),
                )
            else:
                row = next(available, len(bounds))
            if row == len(bounds):
                bounds.append((start, end))
            else:
                bounds[row] = (bounds[row][0], end)
            rows[graph_id] = row
        return rows

    def sort_y_locations_on_connections(self, *, pack_rows: bool = False) -> None:
        """
        Reorder visible operations to reduce the sum of signal lengths in rows.

        Start from the current row order, or the start-time order if rows have not
        been assigned. Try swapping rows near the median of their neighbors' rows.
        Keep operations sharing a row together. Minimize total vertical span;
        at equal span, prefer producers above upper input ports and below lower
        input ports. A centered port has no directional preference.
        Wrapped signals are ignored; parallel non-wrapping signals count separately.
        Inputs, constants, dontcares, outputs,
        probes, and sinks are placed next to their neighbors after the swaps.
        With `pack_rows=True`, first pack operations in left-edge order, choosing
        the available row with the shortest total distance to already placed
        neighbors. Inputs, constants, dontcares, and outputs can share adjacent
        rows with the same one-time-unit gap as in start-time packing.
        """
        operations = self._row_operations()
        connections: dict[GraphID, list[tuple[GraphID, int]]] = {
            op.graph_id: [] for op in operations
        }

        def port_time(port: InputPort | OutputPort) -> int:
            time = self._start_times[port.operation.graph_id] + cast(
                int, port.latency_offset
            )
            if self.schedule_time and time > self.schedule_time:
                time %= self.schedule_time
            return time

        for op in operations:
            for port in op.inputs:
                offset = 2 * port.index - (op.input_count - 1)
                direction = (offset > 0) - (offset < 0)
                for signal in port.signals:
                    source = signal.source
                    if source is None or source.operation.graph_id not in connections:
                        continue
                    # A boundary-split wire has no vertical segment between its rows.
                    if self._laps.get(signal.graph_id, 0) > 0 or port_time(
                        port
                    ) < port_time(source):
                        continue
                    other = source.operation.graph_id
                    connections[op.graph_id].append((other, direction))
                    connections[other].append((op.graph_id, -direction))

        if pack_rows:
            original_row = self._pack_operation_rows(operations, connections)
        else:
            if any(self._y_locations.get(op.graph_id) is None for op in operations):
                self.sort_y_locations_on_start_times()
            original_row = {
                op.graph_id: self.get_y_location(op.graph_id) for op in operations
            }
        order = sorted(set(original_row.values()))
        positions = {row: index for index, row in enumerate(order)}
        # Each incident edge records the neighbor and its preferred direction
        # relative to this row (+1 below, -1 above, 0 for a centered port).
        neighbors: dict[int, list[tuple[int, int]]] = {row: [] for row in order}
        for graph_id, edges in connections.items():
            row = original_row[graph_id]
            neighbors[row].extend(
                (original_row[other], direction)
                for other, direction in edges
                if original_row[other] != row
            )

        def swap_gain(row: int, partner: int) -> tuple[int, int]:
            span_gain = alignment_gain = 0
            for moving, target in ((row, partner), (partner, row)):
                for neighbor, direction in neighbors[moving]:
                    before = positions[neighbor] - positions[moving]
                    if neighbor == target:
                        # Both ends move: count this edge once, with reversed direction.
                        if moving == partner:
                            continue
                        after = -before
                    else:
                        after = positions[neighbor] - positions[target]
                    span_gain += abs(before) - abs(after)
                    alignment_gain += (after * direction > 0) - (before * direction > 0)
            return span_gain, alignment_gain

        for sweep in range(8):
            improved = False
            visit_order = order[::-1] if sweep % 2 else order.copy()
            for row in visit_order:
                if not neighbors[row]:
                    continue
                middle = int(median(positions[n] for n, _ in neighbors[row]))
                position = positions[row]
                best_target, best_gain = position, (0, 0)
                for target in range(max(0, middle - 1), min(len(order), middle + 2)):
                    partner = order[target]
                    gain = swap_gain(row, partner)
                    if gain > best_gain:
                        best_target, best_gain = target, gain
                if best_target != position:
                    partner = order[best_target]
                    order[position], order[best_target] = partner, row
                    positions[partner], positions[row] = position, best_target
                    improved = True
            if not improved:
                break

        self._apply_operation_rows(
            {gid: positions[r] for gid, r in original_row.items()}, pack_rows=pack_rows
        )

    def _apply_operation_rows(
        self, rows: dict[GraphID, int], *, pack_rows: bool
    ) -> None:
        """Apply contiguous operation rows and insert the endpoints."""
        self.reset_y_locations()
        for graph_id, row in rows.items():
            self.set_y_location(graph_id, row)
        # Give endpoints provisional rows so even endpoint-to-endpoint connections
        # have a row to refer to during placement.
        next_row = max(rows.values(), default=-1) + 1
        for graph_id in self._start_times:
            if graph_id not in rows:
                self.set_y_location(graph_id, next_row)
                next_row += 1
        self._position_endpoint_rows(pack_rows=pack_rows)

    def _plot_schedule(
        self,
        ax: Axes,
        operation_gap: float = OPERATION_GAP,
        fontsize: int | None = None,
    ) -> None:
        """Draw the schedule."""
        line_cache = []

        def _draw_arrow(
            start: Sequence[float], end: Sequence[float], name: str = "", laps: int = 0
        ) -> None:
            """Draw an arrow from *start* to *end*."""
            if end[0] > self.schedule_time:
                end[0] %= self.schedule_time
            if start[0] > self.schedule_time:
                start[0] %= self.schedule_time
            if end[0] < start[0] or laps > 0:  # Wrap around
                if start not in line_cache:
                    line = Line2D(
                        [start[0], self._schedule_time + SCHEDULE_OFFSET],
                        [start[1], start[1]],
                        color=_SIGNAL_COLOR,
                        lw=SIGNAL_LINEWIDTH,
                    )
                    ax.add_line(line)
                    ax.text(
                        self._schedule_time + SCHEDULE_OFFSET,
                        start[1],
                        name,
                        verticalalignment="center",
                    )
                line = Line2D(
                    [-SCHEDULE_OFFSET, end[0]],
                    [end[1], end[1]],
                    color=_SIGNAL_COLOR,
                    lw=SIGNAL_LINEWIDTH,
                )
                ax.add_line(line)
                ax.text(
                    -SCHEDULE_OFFSET,
                    end[1],
                    f"{name}: {laps}",
                    verticalalignment="center",
                    horizontalalignment="right",
                )
                line_cache.append(start)

            else:
                if end[0] == start[0]:
                    middle_points = [
                        [start[0] + SPLINE_OFFSET, start[1]],
                        [start[0] - SPLINE_OFFSET, end[1]],
                    ]
                else:
                    middle_points = [
                        [(start[0] + end[0]) / 2, start[1]],
                        [(start[0] + end[0]) / 2, end[1]],
                    ]

                path = Path(
                    [
                        start,
                        *middle_points,
                        end,
                    ],
                    [Path.MOVETO] + [Path.CURVE4] * 3,
                )
                path_patch = PathPatch(
                    path,
                    fc="none",
                    ec=_SIGNAL_COLOR,
                    lw=SIGNAL_LINEWIDTH,
                    zorder=10,
                )
                ax.add_patch(path_patch)

        def _draw_offset_arrow(
            start: Sequence[float],
            end: Sequence[float],
            start_offset: Sequence[float],
            end_offset: Sequence[float],
            name: str = "",
            laps: int = 0,
        ) -> None:
            """Draw an arrow from *start* to *end*, but with an offset."""
            _draw_arrow(
                [start[0] + start_offset[0], start[1] + start_offset[1]],
                [end[0] + end_offset[0], end[1] + end_offset[1]],
                name=name,
                laps=laps,
            )

        ytickpositions = []
        yticklabels = []
        ax.set_axisbelow(True)
        ax.grid()
        operations = {
            graph_id: cast(Operation, self._sfg.find_by_id(graph_id))
            for graph_id in self._start_times
            if not isinstance(self._sfg.find_by_id(graph_id), (DontCare, Sink))
        }
        for graph_id in operations:
            self._get_y_plot_location(graph_id, operation_gap=operation_gap)
        visible_rows = {self._y_locations[graph_id] for graph_id in operations}
        hidden_rows = {
            row
            for graph_id, row in self._y_locations.items()
            if graph_id not in operations
            and row is not None
            and row not in visible_rows
        }
        y_positions = {
            graph_id: operation_gap
            + (row - sum(hidden_row < row for hidden_row in hidden_rows))
            * (1 + operation_gap)
            for graph_id in operations
            if (row := self._y_locations[graph_id]) is not None
        }
        for graph_id, operation in operations.items():
            op_start_time = self._start_times[graph_id]
            y_pos = y_positions[graph_id]
            # Rewrite to make better use of NumPy
            (
                latency_coordinates,
                execution_time_coordinates,
            ) = operation.get_plot_coordinates()
            _x, _y = zip(*latency_coordinates, strict=True)
            x = np.array(_x)
            y = np.array(_y)
            xvalues = x + op_start_time
            xy = np.stack((xvalues, y + y_pos))
            ax.add_patch(Polygon(xy.T, fc=_LATENCY_COLOR))
            if any(xvalues > self.schedule_time) and not isinstance(operation, Output):
                xy = np.stack((xvalues - self.schedule_time, y + y_pos))
                ax.add_patch(Polygon(xy.T, fc=_LATENCY_COLOR))
            _label_size = (
                fontsize if fontsize is not None else 10 - (0.05 * len(operations))
            )
            if isinstance(operation, (Input, Constant)):
                ax.annotate(
                    graph_id,
                    xy=(op_start_time - 0.48, y_pos + 0.7),
                    color="black",
                    size=_label_size,
                )
            else:
                ax.annotate(
                    graph_id,
                    xy=(op_start_time + 0.03, y_pos + 0.7),
                    color="black",
                    size=_label_size,
                )
            if execution_time_coordinates:
                _x, _y = zip(*execution_time_coordinates, strict=True)
                x = np.array(_x)
                y = np.array(_y)
                xvalues = x + op_start_time
                ax.plot(
                    xvalues,
                    y + y_pos,
                    color=_EXECUTION_TIME_COLOR,
                    linewidth=3,
                )
                if any(xvalues > self.schedule_time) and not isinstance(
                    operation, (Output, Sink)
                ):
                    ax.plot(
                        xvalues - self.schedule_time,
                        y + y_pos,
                        color=_EXECUTION_TIME_COLOR,
                        linewidth=3,
                    )

            ytickpositions.append(y_pos + 0.5)
            yticklabels.append(operation.name)

            for ports, coordinates, placeholder_type in (
                (operation.inputs, operation.get_input_coordinates(), DontCare),
                (operation.outputs, operation.get_output_coordinates(), Sink),
            ):
                for port in ports:
                    if any(
                        isinstance(
                            signal.source_operation
                            if placeholder_type is DontCare
                            else signal.destination_operation,
                            placeholder_type,
                        )
                        for signal in port.signals
                    ):
                        x, y = coordinates[port.index]
                        x += op_start_time
                        if (
                            self.cyclic
                            and self.schedule_time
                            and (x < 0 or x > self.schedule_time)
                        ):
                            x %= self.schedule_time
                        ax.plot(
                            x,
                            y_pos + y,
                            marker="x",
                            markersize=10,
                            markeredgewidth=1,
                            color=_SIGNAL_COLOR,
                            zorder=11,
                        )

        for graph_id, operation in operations.items():
            op_start_time = self._start_times[graph_id]
            out_coordinates = operation.get_output_coordinates()
            source_y_pos = y_positions[graph_id]

            for output_port in operation.outputs:
                for output_signal in output_port.signals:
                    destination = cast(InputPort, output_signal.destination)
                    destination_op = destination.operation
                    if destination_op.graph_id not in operations:
                        continue
                    destination_start_time = self._start_times[destination_op.graph_id]
                    destination_y_pos = y_positions[destination_op.graph_id]
                    destination_in_coordinates = (
                        destination.operation.get_input_coordinates()
                    )
                    _draw_offset_arrow(
                        out_coordinates[output_port.index],
                        destination_in_coordinates[destination.index],
                        [op_start_time, source_y_pos],
                        [destination_start_time, destination_y_pos],
                        name=graph_id,
                        laps=self._laps[output_signal.graph_id],
                    )

        ax.set_yticks(ytickpositions)
        ax.set_yticklabels(yticklabels)

        # Get operation with maximum position
        y_position_max = max(y_positions.values(), default=0) + 1 + operation_gap
        ax.axis([-0.8, self._schedule_time + 0.8, y_position_max, 0])  # Inverted y-axis
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
        ax.axvline(
            0,
            linestyle="--",
            color="black",
        )
        ax.axvline(
            self._schedule_time,
            linestyle="--",
            color="black",
        )

    def reset_y_locations(self) -> None:
        """Clear all display row assignments."""
        self._y_locations = defaultdict(_y_locations_default)

    def plot(self, ax: Axes, operation_gap: float = OPERATION_GAP) -> None:
        """
        Plot the schedule in a :class:`matplotlib.axes.Axes` or subclass.

        Parameters
        ----------
        ax : :class:`~matplotlib.axes.Axes`
            The :class:`matplotlib.axes.Axes` to plot in.
        operation_gap : float, optional
            The vertical distance between operations in the schedule. The height of
            the operation is always 1.
        """
        self._plot_schedule(ax, operation_gap=operation_gap)

    def show(
        self,
        fmt: str = "pdf",
        operation_gap: float = OPERATION_GAP,
        title: str | None = None,
        fontname: str | None = DEFAULT_FONT_FAMILY,
        fontsize: int | None = None,
        figsize: tuple[float, float] | None = None,
    ) -> None:
        """
        Show the schedule in the default system viewer.

        Parameters
        ----------
        fmt : str, default: "pdf"
            File format to render (e.g. ``"pdf"``, ``"png"``, ``"svg"``).
        operation_gap : float, optional
            The vertical distance between operations in the schedule. The height of
            the operation is always 1.
        title : str, optional
            Figure title.
        fontname : str, optional
            Font to use for all text in the figure. Defaults to
            ``b_asic._preferences.DEFAULT_FONT_FAMILY``, None uses Matplotlib's default.
        fontsize : int, optional
            Base font size for all text in the figure.
        figsize : (float, float), optional
            Figure size in inches as ``(width, height)``. Overrides the
            automatically computed height.
        """
        fig = self._get_figure(
            operation_gap=operation_gap,
            fontname=fontname,
            fontsize=fontsize,
            figsize=figsize,
        )
        if title:
            fig.suptitle(title, fontfamily=fontname)
        with tempfile.NamedTemporaryFile(suffix=f".{fmt}", delete=False) as f:
            tmp_path = f.name
        fig.savefig(tmp_path, format=fmt)
        plt.close(fig)
        _view(tmp_path)

    def _get_figure(
        self,
        operation_gap: float = OPERATION_GAP,
        fontname: str | None = DEFAULT_FONT_FAMILY,
        fontsize: int | None = None,
        figsize: tuple[float, float] | None = None,
    ) -> Figure:
        """
        Create a Figure and an Axes and plot schedule in the Axes.

        Parameters
        ----------
        operation_gap : float, optional
            The vertical distance between operations in the schedule. The height of
            the operation is always 1.
        fontname : str, optional
            Font family for all text in the figure. Defaults to
            ``b_asic._preferences.DEFAULT_FONT_FAMILY``, None uses Matplotlib's default.
        fontsize : int, optional
            Base font size for all text in the figure.
        figsize : (float, float), optional
            Figure size in inches as ``(width, height)``.

        Returns
        -------
        :class:`~matplotlib.figure.Figure`
            Figure containing the plotted schedule.
        """
        rc_overrides: dict[str, object] = {}
        if fontname is not None:
            rc_overrides["font.family"] = fontname
        if fontsize is not None:
            rc_overrides["font.size"] = fontsize
        if figsize is None:
            scale = fontsize / 10 if fontsize is not None else 1.0
            visible_count = sum(
                not isinstance(self._sfg.find_by_id(graph_id), (DontCare, Sink))
                for graph_id in self._start_times
            )
            figsize = (12 * scale, (visible_count * 0.3 + 0.7) * scale)
        with plt.rc_context(rc_overrides):
            fig, ax = plt.subplots(figsize=figsize, layout="constrained")
            self._plot_schedule(ax, operation_gap=operation_gap, fontsize=fontsize)
        return fig

    def _repr_svg_(self) -> str:
        """
        Generate an SVG of the schedule.

        This is automatically displayed in e.g. Jupyter Qt console.
        """
        fig = self._get_figure()
        buffer = io.StringIO()
        fig.savefig(buffer, format="svg")
        plt.close(fig)

        return buffer.getvalue()

    # SVG is valid HTML. This is useful for e.g. sphinx-gallery
    _repr_html_ = _repr_svg_

    def _execution_times_in_time(self, op_type, time: int) -> int:
        count = 0
        period = self._schedule_time if self.cyclic else None
        for other_op_id, start_time in self.start_times.items():
            op = cast(Operation, self._sfg.find_by_id(other_op_id))
            if isinstance(op, op_type):
                count += _execution_count(
                    start_time, cast(int, op.execution_time), time, period
                )
        return count
