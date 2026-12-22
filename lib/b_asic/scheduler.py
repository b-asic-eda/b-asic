"""
B-ASIC Scheduler Module.

Contains classes for automatic scheduling of SFGs.
"""

import copy
import math
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from fractions import Fraction
from functools import cmp_to_key
from graphlib import TopologicalSorter
from heapq import heappush, heapreplace
from typing import TYPE_CHECKING, cast

import pulp

import b_asic.logger
from b_asic._cp_utils import _CPInfeasibleError, _solve_cp_problem
from b_asic._ilp_utils import _ILPInfeasibleError, _solve_ilp_problem
from b_asic._scheduler_utils import (
    _Connection,
    _constant_start_candidates,
    _execution_occupancy,
    _get_connections,
)
from b_asic.core_operations import Constant
from b_asic.operation import Operation
from b_asic.port import InputPort, OutputPort
from b_asic.sfg import SFG
from b_asic.special_operations import Delay, Input, Output
from b_asic.types import TypeName
from b_asic.utility_operations import DontCare, Sink

if TYPE_CHECKING:
    from cpmpy.solvers.solver_interface import SolverInterface

    from b_asic.schedule import Schedule
    from b_asic.types import GraphID, LoopElement

log = b_asic.logger.getLogger()

PriorityTableType = list[tuple["GraphID", int, int, int, int]]


def _normalize_max_resources(
    max_resources: dict[str | type[Operation], int] | None,
) -> dict[TypeName, int]:
    """Accept the same PE limits in the list and optimization schedulers."""
    if max_resources is None:
        return {}
    if not isinstance(max_resources, dict):
        raise ValueError("Provided max_resources must be a dictionary.")
    normalized: dict[TypeName, int] = {}
    for key, value in max_resources.items():
        if isinstance(key, type) and hasattr(key, "type_name"):
            key = key.type_name()
        if not isinstance(key, str):
            raise ValueError(
                "Provided max_resources keys must be strings or operation types."
            )
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError("Provided max_resources values must be integers.")
        if value <= 0:
            raise ValueError("Provided max_resources values must be positive.")
        normalized[TypeName(key)] = value
    return normalized


def _end_offset(op: Operation) -> int:
    """Match Schedule.get_max_end_time: latency, not resource occupancy."""
    return max((cast(int, port.latency_offset) for port in op.outputs), default=0)


class Scheduler(ABC):
    """
    Scheduler base class.

    Before automatic scheduling, constant fanouts are split so each branch
    can be timed independently. After scheduling, constants are placed as late
    as their consumers and resource limits allow. Identical constants needed
    at the same time can share one operation in the scheduled graph.

    Parameters
    ----------
    input_times : dict(:data:`~b_asic.types.GraphID`, int), optional
        The times when inputs arrive.
    output_delta_times : dict(:data:`~b_asic.types.GraphID`, int), optional
        The relative times when outputs should be produced.
    output_times : dict(:data:`~b_asic.types.GraphID`, int), optional
        The times when outputs should be produced.
    sort_y_location : bool, default: True
        If the y-location should be sorted based on start time of operations.
    """

    __slots__ = (
        "_input_times",
        "_op_laps",
        "_output_delta_times",
        "_output_times",
        "_schedule",
        "_sort_y_location",
    )

    _schedule: "Schedule"
    _op_laps: dict["GraphID", int]

    def __init__(
        self,
        input_times: dict["GraphID", int] | None = None,
        output_delta_times: dict["GraphID", int] | None = None,
        output_times: dict["GraphID", int] | None = None,
        sort_y_location: bool = True,
    ) -> None:
        self._op_laps = {}

        if input_times is not None:
            if not isinstance(input_times, dict):
                raise ValueError("Provided input_times must be a dictionary.")
            for key, value in input_times.items():
                if not isinstance(key, str):
                    raise ValueError("Provided input_times keys must be strings.")
                if not isinstance(value, int):
                    raise ValueError("Provided input_times values must be integers.")
            if any(time < 0 for time in input_times.values()):
                raise ValueError("Provided input_times values must be non-negative.")
            self._input_times = input_times.copy()
        else:
            self._input_times = {}

        if output_delta_times is not None:
            if not isinstance(output_delta_times, dict):
                raise ValueError("Provided output_delta_times must be a dictionary.")
            for key, value in output_delta_times.items():
                if not isinstance(key, str):
                    raise ValueError(
                        "Provided output_delta_times keys must be strings."
                    )
                if not isinstance(value, int):
                    raise ValueError(
                        "Provided output_delta_times values must be integers."
                    )
            if any(time < 0 for time in output_delta_times.values()):
                raise ValueError(
                    "Provided output_delta_times values must be non-negative."
                )
            self._output_delta_times = output_delta_times.copy()
        else:
            self._output_delta_times = {}

        if output_times is not None:
            if not isinstance(output_times, dict):
                raise ValueError(
                    f"Provided output_times must be a dictionary, not {type(output_times)} {output_times}."
                )
            for key, value in output_times.items():
                if not isinstance(key, str):
                    raise ValueError("Provided output_times keys must be strings.")
                if not isinstance(value, int):
                    raise ValueError("Provided output_times values must be integers.")
            if any(time < 0 for time in output_times.values()):
                raise ValueError("Provided output_times values must be non-negative.")
            self._output_times = output_times.copy()
        else:
            self._output_times = {}

        self._sort_y_location = sort_y_location

    @abstractmethod
    def apply_scheduling(self, schedule: "Schedule") -> None:
        """
        Apply the scheduling algorithm on the given Schedule.

        Parameters
        ----------
        schedule : :class:`~b_asic.schedule.Schedule`
            Schedule to apply the scheduling algorithm on.
        """
        raise NotImplementedError

    def _begin_scheduling(self, schedule: "Schedule") -> None:
        """Start a run with fresh state and validate timing-map operation IDs."""
        self._schedule = schedule
        self._op_laps = {}
        schedule.start_times = {}
        schedule._laps.clear()
        for label, timings, op_type in (
            ("input time", self._input_times, Input),
            ("output delta time", self._output_delta_times, Output),
            ("output time", self._output_times, Output),
        ):
            for op_id in timings:
                op = schedule._sfg.find_by_id(op_id)
                if op is None:
                    raise ValueError(
                        f"Provided {label} with GraphID {op_id} cannot be found in the provided SFG."
                    )
                if not isinstance(op, op_type):
                    raise ValueError(
                        f"Provided {label} with GraphID {op_id} must identify an {op_type.__name__} operation."
                    )
        if schedule._schedule_time is not None:
            for op_id, time in self._output_times.items():
                if time > schedule._schedule_time:
                    raise ValueError(
                        f"Cannot place output {op_id} at time {time} for scheduling time {schedule._schedule_time}."
                    )

    def _place_fixed_outputs(self) -> None:
        """Apply absolute output times, retaining any relative output group."""
        if not self._output_times:
            return
        schedule = self._schedule
        period = schedule._schedule_time if schedule.cyclic else None
        times = self._output_times.copy()
        output_ids = times.keys() | self._output_delta_times.keys()
        earliest = {
            op_id: schedule.start_times[op_id]
            + self._op_laps.get(op_id, 0) * (period or 0)
            - schedule.backward_slack(op_id)
            for op_id in output_ids
        }
        bases = {
            (time - self._output_delta_times[op_id]) % period
            if period
            else time - self._output_delta_times[op_id]
            for op_id, time in times.items()
            if op_id in self._output_delta_times
        }
        if len(bases) > 1:
            raise ValueError("Fixed output times conflict with output delta times.")
        if bases:
            base = bases.pop()
            if base < 0:
                raise ValueError("Fixed output times conflict with output delta times.")
            if period:
                required = max(
                    max(earliest[op_id], self._output_times.get(op_id, 0)) - delta
                    for op_id, delta in self._output_delta_times.items()
                )
                base += ((max(0, required - base) + period - 1) // period) * period
            times.update(
                (op_id, base + delta)
                for op_id, delta in self._output_delta_times.items()
            )
        if period or isinstance(self, ListScheduler):
            for source_id in schedule.start_times:
                self._op_laps.setdefault(source_id, 0)
        for op_id, time in times.items():
            if period and op_id not in self._output_delta_times:
                time += (
                    (max(0, earliest[op_id] - time) + period - 1) // period
                ) * period
            elif time < earliest[op_id]:
                raise ValueError(
                    f"Cannot place output {op_id} at time {time}; earliest time is {earliest[op_id]}."
                )
            if period or isinstance(self, ListScheduler):
                op = cast(Operation, schedule._sfg.find_by_id(op_id))
                schedule._place_operation(op, time, self._op_laps)
                self._op_laps[op_id] = (
                    (time - schedule.start_times[op_id]) // schedule._schedule_time
                    if schedule._schedule_time
                    else 0
                )
            else:
                schedule.start_times[op_id] = time

    def _place_inputs_on_given_times(self) -> None:
        log.debug("Input placement starting")
        for input_id in self._input_times:
            self._schedule.start_times[input_id] = self._input_times[input_id]
            self._op_laps[input_id] = 0
            log.debug(
                "Input %s at time: %d", input_id, self._schedule.start_times[input_id]
            )
        log.debug("Input placement completed")

    def _place_outputs_asap(
        self, schedule: "Schedule", non_schedulable_ops: list["GraphID"] | None
    ) -> None:
        if non_schedulable_ops is None:
            non_schedulable_ops = []
        for output in schedule._sfg.find_by_type(Output):
            output = cast(Output, output)
            source_port = cast(OutputPort, output.inputs[0].signals[0].source)
            if source_port.operation.graph_id in non_schedulable_ops:
                schedule.start_times[output.graph_id] = 0
            else:
                if source_port.latency_offset is None:
                    raise ValueError(
                        f"Output port {source_port.index} of operation"
                        f" {source_port.operation.graph_id} has no"
                        " latency-offset."
                    )
                schedule.start_times[output.graph_id] = schedule.start_times[
                    source_port.operation.graph_id
                ] + cast(int, source_port.latency_offset)

    def _place_outputs_on_given_times(self) -> None:
        log.debug("Output placement starting")

        # Calculate the maximum end time of non-output operations
        max_non_output_end = 0
        for op_id, start_time in self._schedule.start_times.items():
            op = self._schedule._sfg.find_by_id(op_id)
            if not isinstance(op, Output):
                op = cast(Operation, op)
                for output_port in op.outputs:
                    if output_port.latency_offset is not None:
                        op_end = start_time + output_port.latency_offset
                        if (
                            self._schedule._cyclic
                            and self._schedule._schedule_time is not None
                        ):
                            # Account for lap number in cyclic scheduling
                            lap = self._op_laps.get(op_id, 0)
                            op_end += lap * self._schedule._schedule_time
                        max_non_output_end = max(max_non_output_end, op_end)

        end = (
            max_non_output_end
            if max_non_output_end > 0
            else (self._schedule._schedule_time or self._schedule.get_max_end_time())
        )

        for output in self._schedule._sfg.find_by_type(Output):
            output = cast(Output, output)
            if output.graph_id in self._output_delta_times:
                delta_time = self._output_delta_times[output.graph_id]

                new_time = end + delta_time

                if (
                    self._schedule._cyclic
                    and self._schedule._schedule_time is not None
                    and isinstance(self, ListScheduler)
                ):
                    # Calculate lap number to maintain absolute time relationships
                    self._schedule._place_operation(output, new_time, self._op_laps)
                    self._op_laps[output.graph_id] = (
                        new_time - self._schedule.start_times[output.graph_id]
                    ) // self._schedule._schedule_time
                else:
                    self._schedule.start_times[output.graph_id] = new_time

                modulo_time = (
                    new_time % self._schedule._schedule_time
                    if self._schedule._schedule_time
                    else new_time
                )
                log.debug(
                    "Output %s at time: %d (lap: %d)",
                    output.graph_id,
                    modulo_time,
                    self._op_laps.get(output.graph_id, 0),
                )
        log.debug("Output placement completed")

        log.debug("Output placement optimization starting")

        # Calculate minimum slack across ALL outputs
        all_outputs = list(self._schedule._sfg.find_by_type(Output))
        if all_outputs:
            min_slack = min(
                self._schedule.backward_slack(op.graph_id) for op in all_outputs
            )
            if min_slack > 0:
                # Move all outputs back by the minimum slack to reduce latency
                for output in all_outputs:
                    if (
                        self._schedule._cyclic
                        and self._schedule._schedule_time is not None
                    ):
                        self._schedule.move_operation(output.graph_id, -min_slack)
                    else:
                        self._schedule.start_times[output.graph_id] = (
                            self._schedule.start_times[output.graph_id] - min_slack
                        )
                    new_time = self._schedule.start_times[output.graph_id]
                    if (
                        not self._schedule._cyclic
                        and self._schedule._schedule_time is not None
                        and new_time > self._schedule._schedule_time
                    ):
                        raise ValueError(
                            f"Cannot place output {output.graph_id} at time {new_time} "
                            f"for scheduling time {self._schedule._schedule_time}. "
                            "Try to relax the scheduling time, change the output delta times or enable cyclic."
                        )
                    log.debug(
                        "Output %s moved %d time steps backwards to new time %d",
                        output.graph_id,
                        min_slack,
                        new_time,
                    )
        log.debug("Output placement optimization completed")

    def _handle_utility_operations(self) -> None:
        for dc_op in self._schedule._sfg.find_by_type(DontCare):
            log.debug("Scheduling DontCare operation %s ALAP", dc_op.graph_id)
            self._schedule.start_times[dc_op.graph_id] = 0
            self._schedule.move_operation_alap(dc_op.graph_id)

        for sink_op in self._schedule._sfg.find_by_type(Sink):
            log.debug("Scheduling Sink operation %s ASAP", sink_op.graph_id)
            self._schedule.start_times[sink_op.graph_id] = self._schedule._schedule_time
            self._schedule.move_operation_asap(sink_op.graph_id)


class _AutomaticScheduler(Scheduler):
    """Keep final placement separate from the schedules used as solver bounds."""

    __slots__ = ()

    @abstractmethod
    def _schedule_operations(self, schedule: "Schedule") -> None: ...

    def apply_scheduling(self, schedule: "Schedule") -> None:
        self._prepare_constants(schedule)
        original = schedule._sfg
        self._schedule_operations(schedule)
        constants = cast(list[Constant], schedule._sfg.find_by_type(Constant))
        if constants:
            self._place_constants(schedule, constants, original)
        if self._sort_y_location:
            schedule.sort_y_locations_on_start_times()

    def _can_bound_alap_directly(self, sfg: SFG) -> bool:
        """Leave lap handling, utility placement and relative outputs to full ALAP."""
        return not self._output_delta_times and not any(
            isinstance(op, (Delay, DontCare, Sink)) for op in sfg.operations
        )

    def _absolute_alap_bounds(
        self, sfg: SFG, earliest: dict["GraphID", int], horizon: int
    ) -> dict["GraphID", int]:
        """Propagate deadlines without moving operations or folding at the horizon."""
        latest = dict.fromkeys(earliest, horizon)
        latest.update(self._input_times)
        for step in reversed(sfg.get_precedence_list()):
            for port in step:
                op_id = port.operation.graph_id
                if op_id in self._input_times:
                    continue
                offset = cast(int, port.latency_offset)
                for signal in port.signals:
                    dest = cast(InputPort, signal.destination)
                    deadline = latest[dest.operation.graph_id] + cast(
                        int, dest.latency_offset
                    )
                    latest[op_id] = min(latest[op_id], deadline - offset)
        return latest

    def _prepare_constants(self, schedule: "Schedule") -> None:
        """Split constant fanouts and merge copies whose reads must coincide."""
        # Split once, before list scheduling or building either solver model.
        # The internal ASAP/ALAP bounds must use these same operation IDs.
        if any(
            isinstance(op, SFG)
            or (isinstance(op, Constant) and op.output(0).signal_count > 1)
            for op in schedule._sfg.operations
        ):
            schedule._sfg = schedule._sfg.split_constant_fanout()
        constants = cast(list[Constant], schedule._sfg.find_by_type(Constant))
        equivalents = self._equivalent_constants(schedule, constants)
        if not equivalents:
            return

        # Coalesce only provably simultaneous reads before checking resource
        # bounds. Other sharing decisions need actual scheduled start times.
        groups = defaultdict(list)
        for op in constants:
            signals = op.output(0).signals
            if not signals:
                continue
            dest = signals[0].destination
            if dest is None or isinstance(dest.operation, Sink):
                continue
            op_id, offset = dest.operation.graph_id, dest.latency_offset
            event = ("operation", op_id, offset)
            # A fixed phase in a cyclic schedule does not fix the iteration.
            if not schedule.cyclic and offset is not None:
                if op_id in self._output_times:
                    event = ("absolute", self._output_times[op_id] + offset)
                elif op_id in self._output_delta_times:
                    event = ("relative", self._output_delta_times[op_id] + offset)
            groups[equivalents.get(op, op), event].append(op)
        merges = [group for group in groups.values() if len(group) > 1]
        if merges:
            schedule._sfg = schedule._sfg._merge_operation_groups(merges)

    def _place_constants(
        self, schedule: "Schedule", constants: list[Constant], original: "SFG"
    ) -> None:
        """Shorten constant lifetimes without rescheduling their consumers."""
        horizon = schedule.schedule_time
        period = horizon if schedule.cyclic else None
        resource_limit = write_limit = None
        if isinstance(self, ListScheduler):
            period = self._resource_period()
            resource_limit = self._resource_limits.get(Constant.type_name())
            write_limit = self._max_concurrent_writes or None

        # Reserve the original placements so a move cannot displace another
        # constant. For an optimized schedule, retain the peaks it achieved.
        occupancy = Counter()
        if resource_limit or (
            isinstance(self, _OptimizationScheduler)
            and (self._resource_weight or Constant.type_name() in self._max_resources)
        ):
            for op in constants:
                occupancy.update(
                    _execution_occupancy(
                        schedule.start_times[op.graph_id], op.execution_time, period
                    )
                )
            if resource_limit is None:
                resource_limit = max(occupancy.values(), default=0)

        writes = Counter()
        if write_limit or (
            isinstance(self, _OptimizationScheduler) and self._write_weight
        ):
            _, stored = schedule.get_memory_variables().split_on_length()
            writes.update(stored.write_port_accesses())
            if write_limit is None:
                write_limit = max(writes.values(), default=0)

        equivalents = self._equivalent_constants(schedule, constants)
        groups = defaultdict(list)
        stored_groups = set()
        for op in sorted(constants, key=lambda op: -schedule.start_times[op.graph_id]):
            port = op.output(0)
            old_start = schedule.start_times[op.graph_id]
            slacks = schedule._output_slacks(port)
            if not slacks:
                continue
            offset = cast(int, port.latency_offset)
            earliest, latest = min(slacks.values()), max(slacks.values())
            if resource_limit is not None:
                occupancy.subtract(
                    _execution_occupancy(old_start, op.execution_time, period)
                )
            if write_limit is not None and latest > 0:
                writes[(old_start + offset) % horizon] -= 1

            for start, shift, lap_change in _constant_start_candidates(
                schedule, original, port, slacks, period
            ):
                # Match both the issue slot and the earliest read, including
                # any residual lifetime when the ideal slot was occupied.
                key = (equivalents.get(op, op), start, earliest - shift)
                slots = {}
                if resource_limit is not None and key not in groups:
                    slots = _execution_occupancy(start, op.execution_time, period)
                    if any(occupancy[t] + n > resource_limit for t, n in slots.items()):
                        continue
                if (
                    write_limit is not None
                    and shift < latest
                    and key not in stored_groups
                ):
                    slot = (start + offset) % horizon
                    if writes[slot] >= write_limit:
                        continue
                    writes[slot] += 1
                    stored_groups.add(key)
                occupancy.update(slots)
                groups[key].append(op)
                schedule.start_times[op.graph_id] = start
                for sig in slacks:
                    schedule.laps[sig.graph_id] += lap_change
                schedule._synchronize_sinks(op)
                break

        merges = [group for group in groups.values() if len(group) > 1]
        if merges:
            schedule._sfg = schedule._sfg._merge_operation_groups(merges)
            for group in merges:
                for removed in group[1:]:
                    del schedule.start_times[removed.graph_id]
                    schedule._y_locations.pop(removed.graph_id, None)

    @staticmethod
    def _equivalent_constants(
        schedule: "Schedule", constants: list[Constant]
    ) -> dict[Constant, Constant]:
        """Identify constants that can share a resource without changing its value or format."""
        representatives = defaultdict(list)
        equivalents = {}
        if len(constants) > 1:
            signal_types = schedule._sfg.validate_signal_types()
            for op in constants:
                if type(op) is not Constant:
                    continue
                port = op.output(0)
                # APyTypes values of different formats can compare numerically
                # equal. Their representations include their format and bits.
                key = (
                    type(op.value),
                    repr(op.value),
                    signal_types[port],
                    port.latency_offset,
                    op.execution_time,
                )
                for other in representatives[key]:
                    if op.params == other.params:
                        equivalents[op] = other
                        break
                else:
                    representatives[key].append(op)
        return equivalents


class ASAPScheduler(_AutomaticScheduler):
    """
    Scheduler that implements the as-soon-as-possible (ASAP) algorithm.

    Parameters
    ----------
    input_times : dict(:data:`~b_asic.types.GraphID`, int), optional
        The times when inputs arrive.
    output_delta_times : dict(:data:`~b_asic.types.GraphID`, int), optional
        The relative times when outputs should be produced.
    output_times : dict(:data:`~b_asic.types.GraphID`, int), optional
        The times when outputs should be produced.
    sort_y_location : bool, default: True
        If the y-location should be sorted based on start time of operations.
    """

    def _schedule_operations(self, schedule: "Schedule") -> None:
        self._begin_scheduling(schedule)
        prec_list = schedule._sfg.get_precedence_list()
        if len(prec_list) < 2 and not schedule._sfg.find_by_type(Constant):
            raise ValueError("Empty signal flow graph cannot be scheduled.")

        if self._input_times:
            self._place_inputs_on_given_times()

        log.debug("ASAP scheduling starting")

        # handle the first set in precedence graph (input and delays)
        non_schedulable_ops = []
        for outport in prec_list[0]:
            operation = outport.operation
            if operation.type_name() == Delay.type_name():
                non_schedulable_ops.append(operation.graph_id)
            elif operation.graph_id not in self._input_times:
                schedule.start_times[operation.graph_id] = 0

        # handle the remaining sets
        for outports in prec_list[1:]:
            for outport in outports:
                operation = outport.operation
                if operation.graph_id not in schedule.start_times:
                    op_start_time = 0
                    for current_input in operation.inputs:
                        source_port = cast(OutputPort, current_input.signals[0].source)

                        if source_port.operation.graph_id in non_schedulable_ops:
                            source_end_time = 0
                        else:
                            source_op_time = schedule.start_times[
                                source_port.operation.graph_id
                            ]

                            if source_port.latency_offset is None:
                                raise ValueError(
                                    f"Output port {source_port.index} of"
                                    " operation"
                                    f" {source_port.operation.graph_id} has no"
                                    " latency-offset."
                                )

                            source_end_time = (
                                source_op_time + source_port.latency_offset
                            )

                        if current_input.latency_offset is None:
                            raise ValueError(
                                f"Input port {current_input.index} of operation"
                                f" {current_input.operation.graph_id} has no"
                                " latency-offset."
                            )
                        op_start_time_from_in = (
                            source_end_time - current_input.latency_offset
                        )
                        op_start_time = max(op_start_time, op_start_time_from_in)

                    schedule.start_times[operation.graph_id] = op_start_time

        log.debug("ASAP scheduling completed")
        self._place_outputs_asap(schedule, non_schedulable_ops)
        if self._output_delta_times:
            self._place_outputs_on_given_times()
        schedule.remove_delays()
        self._place_fixed_outputs()

        max_end_time = schedule.get_max_end_time()

        if schedule._schedule_time is None:
            schedule.set_schedule_time(max_end_time)
        elif schedule._schedule_time < max_end_time:
            raise ValueError(f"Too short schedule time. Minimum is {max_end_time}.")

        self._handle_utility_operations()


class ALAPScheduler(_AutomaticScheduler):
    """
    Scheduler that implements the as-late-as-possible (ALAP) algorithm.

    Parameters
    ----------
    input_times : dict(:data:`~b_asic.types.GraphID`, int), optional
        The times when inputs arrive.
    output_delta_times : dict(:data:`~b_asic.types.GraphID`, int), optional
        The relative times when outputs should be produced.
    output_times : dict(:data:`~b_asic.types.GraphID`, int), optional
        The times when outputs should be produced.
    sort_y_location : bool, default: True
        If the y-location should be sorted based on start time of operations.
    """

    def _schedule_operations(self, schedule: "Schedule") -> None:
        self._begin_scheduling(schedule)
        # ASAP removes delays. Keep the original precedence order, where
        # delays break feedback paths, rather than reconstructing the SFG.
        precedence = schedule._sfg.get_precedence_list()
        ASAPScheduler(
            input_times=self._input_times,
            output_delta_times=self._output_delta_times,
            output_times=self._output_times,
            sort_y_location=False,
        )._schedule_operations(schedule)
        self._op_laps = dict.fromkeys(self._input_times, 0)

        log.debug("ALAP scheduling starting")
        # move all outputs ALAP before operations
        for output in schedule._sfg.find_by_type(Output):
            self._op_laps[output.graph_id] = 0
            if (
                output.graph_id in self._output_delta_times
                or output.graph_id in self._output_times
            ):
                continue
            schedule.move_operation_alap(output.graph_id)

        # move all operations ALAP
        for step in reversed(precedence):
            for outport in step:
                op = outport.operation
                # All ports of an operation occur in the same step.
                if (
                    outport.index
                    or isinstance(op, Delay)
                    or op.graph_id in self._input_times
                ):
                    continue
                op_id = op.graph_id
                slack = schedule._alap_shift(op_id)
                latest = schedule.start_times[op_id] + slack
                self._op_laps[op_id] = (
                    latest // schedule.schedule_time if schedule.schedule_time else 0
                )
                schedule.move_operation(op_id, slack)

        log.debug("ALAP scheduling completed")
        # adjust the scheduling time if empty time slots have appeared in the start
        if schedule.schedule_time is None:
            slack = min(schedule.start_times.values())
            for op_id in schedule.start_times:
                schedule.move_operation(op_id, -slack)
            schedule.set_schedule_time(schedule._schedule_time - slack)

        self._handle_utility_operations()


class ListScheduler(_AutomaticScheduler):
    """
    List-based scheduler with optional constraints.

    .. admonition:: Important

       Only works on non-recursive SFGs.
       For recursive SFGs use :class:`RecursiveListScheduler` instead.

    Parameters
    ----------
    sort_order : tuple(tuple(int, bool))
        Specifies which columns in the priority table to sort on and in
        which order, where True is ascending order.
        There are five columns::

            0 - GraphID of the operation.
            1 - Deadline, i.e., the clock cycle that the data is required in the ALAP schedule.
            2 - Output slack, i.e., the start time of the operation in the ALAP schedule when sorted on.
            3 - Fan-out, i.e., the number of operations reading from the output of the operation.
            4 - Memory reads, i.e., the number of memory reads required if operation is scheduled in the
                current time slot.
    max_resources : dict[:data:`~b_asic.types.TypeName`, int], optional
        Max resources available to realize the schedule.
    max_concurrent_reads : int, optional
        Max number of concurrent reads.
    max_concurrent_writes : int, optional
        Max number of concurrent writes.
    input_times : dict(:data:`~b_asic.types.GraphID`, int), optional
        The times when inputs arrive.
    output_delta_times : dict(:data:`~b_asic.types.GraphID`, int), optional
        The relative times when outputs should be produced.
    output_times : dict(:data:`~b_asic.types.GraphID`, int), optional
        The times when outputs should be produced.
    sort_y_location : bool, default: True
        If the y-location should be sorted based on start time of operations.
    """

    __slots__ = (
        "_cached_execution_times",
        "_cached_execution_times_in_time",
        "_current_time",
        "_deadlines",
        "_fan_outs",
        "_max_concurrent_reads",
        "_max_concurrent_writes",
        "_max_resources",
        "_operation_order",
        "_operations",
        "_output_slacks",
        "_remaining_ops",
        "_remaining_ops_set",
        "_remaining_resources",
        "_resource_limits",
        "_sort_order",
        "_used_reads",
        "_used_writes",
    )
    _remaining_ops: list["GraphID"]
    _deadlines: dict["GraphID", int]
    _output_slacks: dict["GraphID", int]
    _fan_outs: dict["GraphID", int]
    _current_time: int
    _cached_execution_times_in_time: dict[type[Operation], defaultdict[int, int]]
    _used_reads: defaultdict[int, set[tuple[OutputPort, int]]]
    _cached_execution_times: dict["GraphID", int]
    _operations: dict["GraphID", Operation]
    _operation_order: dict["GraphID", int]
    _resource_limits: dict[TypeName, int]
    _used_writes: Counter[int]

    def __init__(
        self,
        sort_order: tuple[tuple[int, bool], ...],
        max_resources: dict[TypeName, int] | None = None,
        max_concurrent_reads: int | None = None,
        max_concurrent_writes: int | None = None,
        input_times: dict["GraphID", int] | None = None,
        output_delta_times: dict["GraphID", int] | None = None,
        output_times: dict["GraphID", int] | None = None,
        sort_y_location: bool = True,
    ) -> None:
        super().__init__(
            input_times=input_times,
            output_delta_times=output_delta_times,
            output_times=output_times,
            sort_y_location=sort_y_location,
        )
        self._sort_order = sort_order

        self._max_resources = _normalize_max_resources(max_resources)

        if max_concurrent_reads is not None:
            if not isinstance(max_concurrent_reads, int):
                raise ValueError("Provided max_concurrent_reads must be an integer.")
            if max_concurrent_reads <= 0:
                raise ValueError("Provided max_concurrent_reads must be larger than 0.")
        self._max_concurrent_reads = max_concurrent_reads or 0

        if max_concurrent_writes is not None:
            if not isinstance(max_concurrent_writes, int):
                raise ValueError("Provided max_concurrent_writes must be an integer.")
            if max_concurrent_writes <= 0:
                raise ValueError(
                    "Provided max_concurrent_writes must be larger than 0."
                )
        self._max_concurrent_writes = max_concurrent_writes or 0

    def apply_scheduling(self, schedule: "Schedule") -> None:
        # Doc-string inherited
        super().apply_scheduling(schedule)
        self._validate_constraints()
        log.debug("Scheduling completed")

    def _schedule_operations(self, schedule: "Schedule") -> None:
        log.debug("Scheduler initializing")
        self._initialize_scheduler(schedule)

        if self._input_times:
            self._place_inputs_on_given_times()
            for op_id, time in self._input_times.items():
                self._record_resource_use(self._operations[op_id], time)
            self._remaining_ops = [
                op_id for op_id in self._remaining_ops if op_id not in self._input_times
            ]
            self._remaining_ops_set = set(self._remaining_ops)

        self._schedule_nonrecursive_ops()

        if self._output_delta_times:
            self._place_outputs_on_given_times()
        self._schedule.remove_delays()
        self._place_fixed_outputs()

        if self._schedule._schedule_time is None:
            self._schedule.set_schedule_time(self._schedule.get_max_end_time())
        self._handle_utility_operations()

    def _validate_constraints(self) -> None:
        period = self._resource_period()
        occupancy: dict[type[Operation], Counter[int]] = defaultdict(Counter)
        # A shared producer can occur on several traversal paths; count its
        # scheduled execution once, not once per path.
        for op_id, start in self._schedule.start_times.items():
            op = cast(Operation, self._schedule._sfg.find_by_id(op_id))
            if type(op) in self._remaining_resources:
                occupancy[type(op)].update(
                    _execution_occupancy(start, cast(int, op.execution_time), period)
                )
        for op_type, constraint in self._remaining_resources.items():
            for time_slot, count in occupancy[op_type].items():
                if count > constraint:
                    raise ValueError(
                        f"Derived schedule breaches resource constraints for {op_type} at time slot {time_slot}."
                    )
        if self._max_concurrent_reads or self._max_concurrent_writes:
            _, mem_vars = self._schedule.get_memory_variables().split_on_length()
            if (
                self._max_concurrent_reads
                and mem_vars.read_ports_bound() > self._max_concurrent_reads
            ):
                raise ValueError(
                    "Derived schedule breaches concurrent read constraints."
                )
            if (
                self._max_concurrent_writes
                and mem_vars.write_ports_bound() > self._max_concurrent_writes
            ):
                raise ValueError(
                    "Derived schedule breaches concurrent write constraints."
                )

    def _get_next_op_id(self, priority_table: PriorityTableType) -> "GraphID":
        def compare(left, right):
            for index, ascending in self._sort_order:
                if left[index] != right[index]:
                    result = -1 if left[index] < right[index] else 1
                    return result if ascending else -result
            return self._operation_order[left[0]] - self._operation_order[right[0]]

        return min(priority_table, key=cmp_to_key(compare))[0]

    def _get_priority_table(self, candidate_ids) -> PriorityTableType:
        schedule_time = (
            self._schedule._schedule_time
            if self._schedule._schedule_time is not None
            else 0
        )
        ready_ops = [
            op_id
            for op_id in candidate_ids
            if self._op_is_schedulable(
                cast(Operation, self._schedule._sfg.find_by_id(op_id)), schedule_time
            )
        ]
        memory_reads = (
            self._calculate_memory_reads(ready_ops)
            if any(index == 4 for index, _ in self._sort_order)
            else {}
        )

        return [
            (
                op_id,
                self._deadlines[op_id],
                self._output_slacks[op_id],
                self._fan_outs[op_id],
                memory_reads.get(op_id, 0),
            )
            for op_id in ready_ops
        ]

    def _calculate_deadlines(self) -> dict["GraphID", int]:
        deadlines = {}
        for op_id, start_time in self._output_slacks.items():
            op = self._operations[op_id]
            output_offsets = [cast(int, output.latency_offset) for output in op.outputs]
            deadlines[op_id] = start_time + min(output_offsets, default=0)
        return deadlines

    def _calculate_fan_outs(self) -> dict["GraphID", int]:
        return {
            op_id: len(self._operations[op_id].output_signals)
            for op_id in self._remaining_ops
        }

    def _calculate_memory_reads(
        self, ready_ops: list["GraphID"]
    ) -> dict["GraphID", int]:
        op_reads = {}
        for op_id in ready_ops:
            reads = 0
            op = cast(Operation, self._schedule._sfg.find_by_id(op_id))
            for op_input in op.inputs:
                source_port = cast(OutputPort, op_input.signals[0].source)
                source_op = source_port.operation
                if isinstance(source_op, DontCare):
                    continue
                if isinstance(source_op, Delay):
                    reads += 1
                    continue
                if self._schedule.start_times[source_op.graph_id] + cast(
                    int, source_port.latency_offset
                ) != self._current_time + cast(int, op_input.latency_offset):
                    reads += 1
            op_reads[op_id] = reads
        return op_reads

    def _op_satisfies_resource_constraints(self, op: Operation) -> bool:
        period = self._resource_period()
        demand = _execution_occupancy(
            self._current_time, cast(int, op.execution_time), period
        )
        usage = self._cached_execution_times_in_time[type(op)]
        return all(
            usage.get(time_slot, 0) + count <= self._remaining_resources[type(op)]
            for time_slot, count in demand.items()
        )

    def _record_resource_use(self, op: Operation, time: int) -> None:
        period = self._resource_period()
        for slot, count in _execution_occupancy(
            time, cast(int, op.execution_time), period
        ).items():
            self._cached_execution_times_in_time[type(op)][slot] += count
        if self._max_concurrent_writes:
            self._used_writes.update(self._write_slots(op, time))

    def _resource_period(self) -> int | None:
        """Return the period used for resource sharing during this run."""
        return self._schedule._schedule_time if self._schedule.cyclic else None

    def _write_slots(self, op: Operation, time: int) -> Counter[int]:
        period = self._resource_period()
        ready_times = (time + cast(int, port.latency_offset) for port in op.outputs)
        return Counter(slot % period if period else slot for slot in ready_times)

    def _op_satisfies_concurrent_writes(self, op: Operation) -> bool:
        if not self._max_concurrent_writes:
            return True
        return all(
            self._used_writes[slot] + count <= self._max_concurrent_writes
            for slot, count in self._write_slots(op, self._current_time).items()
        )

    def _memory_read_slots(
        self, op: Operation
    ) -> dict[int, set[tuple[OutputPort, int]]]:
        """One memory read can supply every user of the same value at that time."""
        reads = defaultdict(set)
        period = self._schedule._schedule_time
        for port in op.inputs:
            source = cast(OutputPort, port.connected_source)
            if isinstance(source.operation, (Delay, DontCare)):
                continue
            source_id = source.operation.graph_id
            available = (
                self._schedule.start_times[source_id]
                + self._op_laps[source_id] * (period or 0)
                + cast(int, source.latency_offset)
            )
            time = self._current_time + cast(int, port.latency_offset)
            if time != available:
                # Reads a period apart share a port slot, but not a value
                # from the same iteration, so keep their absolute times.
                reads[time % period if period else time].add((source, time))
        return reads

    def _op_satisfies_concurrent_reads(self, op: Operation) -> bool:
        return not self._max_concurrent_reads or all(
            len(self._used_reads.get(slot, set()) | reads) <= self._max_concurrent_reads
            for slot, reads in self._memory_read_slots(op).items()
        )

    def _op_satisfies_data_dependencies(
        self, op: Operation, schedule_time: int
    ) -> bool:
        for op_input in op.inputs:
            source_port = cast(OutputPort, op_input.signals[0].source)
            source_op = source_port.operation

            if isinstance(source_op, (Delay, DontCare)):
                continue

            if source_op.graph_id in self._remaining_ops_set:
                return False

            available_time = (
                self._schedule.start_times[source_op.graph_id]
                + self._op_laps[source_op.graph_id] * schedule_time
                + cast(int, source_port.latency_offset)
            )

            required_time = self._current_time + cast(int, op_input.latency_offset)
            if available_time > required_time:
                return False
        return True

    def _op_is_schedulable(self, op: Operation, schedule_time: int) -> bool:
        if op.graph_id in self._output_times:
            time = self._output_times[op.graph_id]
            if self._schedule.cyclic and schedule_time:
                if self._current_time % schedule_time != time % schedule_time or (
                    time == schedule_time and self._current_time == 0
                ):
                    return False
            elif self._current_time < time:
                return False
            elif self._current_time > time:
                raise ValueError(
                    f"Cannot place output {op.graph_id} at fixed time {time}."
                )
        return (
            self._op_satisfies_data_dependencies(op, schedule_time)
            and self._op_satisfies_resource_constraints(op)
            and self._op_satisfies_concurrent_writes(op)
            and self._op_satisfies_concurrent_reads(op)
        )

    def _initialize_scheduler(self, schedule: "Schedule") -> None:
        self._begin_scheduling(schedule)
        self._operations = {op.graph_id: op for op in schedule._sfg.operations}
        self._operation_order = {
            op_id: index for index, op_id in enumerate(self._operations)
        }

        for resource_type in self._max_resources:
            if not self._schedule._sfg.find_by_type_name(resource_type):
                raise ValueError(
                    f"Provided max resource of type {resource_type} cannot be found in the provided SFG."
                )

        self._resource_limits = self._max_resources.copy()
        for op in self._operations.values():
            if not isinstance(op, (Delay, DontCare, Sink)):
                self._resource_limits.setdefault(op.type_name(), 1)

        if self._schedule._cyclic and self._schedule._schedule_time is not None:
            iteration_period_bound = self._schedule._sfg.iteration_period_bound()
            if self._schedule._schedule_time < iteration_period_bound:
                raise ValueError(
                    f"Provided scheduling time {self._schedule._schedule_time} must be larger or equal to the"
                    f" iteration period bound: {iteration_period_bound}."
                )

        if self._schedule._schedule_time is not None:
            for resource_type, resource_amount in self._resource_limits.items():
                if resource_amount < self._schedule._sfg.resource_lower_bound(
                    resource_type, self._schedule._schedule_time
                ):
                    raise ValueError(
                        f"Amount of resource: {resource_type} is not enough to "
                        f"realize schedule for scheduling time: {self._schedule._schedule_time}."
                    )

        direct = self._can_bound_alap_directly(schedule._sfg)
        bound_schedule = copy.copy(schedule)
        bound_schedule._laps = schedule._laps.copy()
        bound_schedule._schedule_time = None
        bound_scheduler = (ASAPScheduler if direct else ALAPScheduler)(
            input_times=self._input_times,
            output_delta_times=self._output_delta_times,
            sort_y_location=False,
        )
        bound_scheduler._schedule_operations(bound_schedule)
        minimum_time = bound_schedule.schedule_time
        if (
            not schedule.cyclic
            and schedule.schedule_time
            and minimum_time > schedule.schedule_time
        ):
            raise ValueError(
                f"Provided scheduling time {schedule.schedule_time} cannot be reached, "
                "try to enable the cyclic property or increase the time to at least "
                f"{minimum_time}."
            )

        used_op_types = self._schedule._sfg.get_used_operation_types()

        def find_type_from_type_name(type_name: TypeName) -> type[Operation]:
            for op_type in used_op_types:
                if op_type.type_name() == type_name:
                    return op_type
            raise ValueError(f"Internal bug: {type_name} not in schedule.")

        self._remaining_resources = {
            find_type_from_type_name(type_name): cnt
            for type_name, cnt in self._resource_limits.items()
        }

        self._remaining_ops = list(self._operations)
        self._cached_execution_times = {
            op_id: cast(Operation, self._schedule._sfg.find_by_id(op_id)).execution_time
            for op_id in self._remaining_ops
        }
        self._cached_execution_times_in_time = {
            op_type: defaultdict(int) for op_type in used_op_types
        }
        self._remaining_ops = [
            op_id
            for op_id in self._remaining_ops
            if not isinstance(self._operations[op_id], (Delay, DontCare, Sink))
        ]
        self._remaining_ops = [
            op_id
            for op_id in self._remaining_ops
            if not (
                isinstance(self._operations[op_id], Output)
                and op_id in self._output_delta_times
                and op_id not in self._output_times
            )
        ]

        for op_id in self._remaining_ops:
            op = cast(Operation, self._schedule._sfg.find_by_id(op_id))
            if op.execution_time is None:
                raise ValueError(
                    "All operations in the SFG must have a specified execution time. "
                    f"Missing operation: {op_id}."
                )

        self._remaining_ops_set = set(self._remaining_ops)
        # Only queued operations need priorities. Sinks have ALAP start times
        # but no lap counts, since they follow their producers.
        if direct:
            latest = self._absolute_alap_bounds(
                schedule._sfg, bound_schedule.start_times, minimum_time
            )
            self._output_slacks = {key: latest[key] for key in self._remaining_ops}
        else:
            self._output_slacks = {
                key: bound_schedule.start_times[key]
                + bound_scheduler._op_laps[key] * minimum_time
                for key in self._remaining_ops
            }
        self._deadlines = self._calculate_deadlines()
        self._fan_outs = self._calculate_fan_outs()

        self._schedule.start_times = {}
        self._used_reads = defaultdict(set)
        self._used_writes = Counter()

        self._current_time = 0

    def _schedule_nonrecursive_ops(self) -> None:
        log.debug("Non-recursive operation scheduling starting")
        successors = defaultdict(set)
        unmet = {}
        for op_id in self._remaining_ops:
            dependencies = {
                port.connected_source.operation.graph_id
                for port in self._operations[op_id].inputs
                if not isinstance(port.connected_source.operation, (Delay, DontCare))
                and port.connected_source.operation.graph_id in self._remaining_ops_set
            }
            unmet[op_id] = len(dependencies)
            for source_id in dependencies:
                successors[source_id].add(op_id)
        ready = {op_id for op_id, count in unmet.items() if count == 0}
        idle_phases = set()
        while self._remaining_ops_set:
            if not ready:
                raise ValueError(
                    "Remaining operations have unsatisfied data dependencies."
                )
            prio_table = self._get_priority_table(ready)
            if not prio_table:
                period = self._resource_period()
                release_times = {
                    op_id: self._data_available_time(self._operations[op_id])
                    for op_id in ready
                }
                if period and self._current_time >= max(release_times.values()):
                    phase = self._current_time % period
                    if phase in idle_phases:
                        raise ValueError(
                            "Remaining operations cannot satisfy scheduling constraints in any time slot."
                        )
                    idle_phases.add(phase)
                else:
                    idle_phases.clear()
                self._current_time = self._next_scheduling_time(release_times)
                continue

            next_op_id = self._get_next_op_id(prio_table)
            next_op = self._operations[next_op_id]
            if self._max_concurrent_reads:
                self._update_port_reads(next_op)
            self._remaining_ops_set.remove(next_op_id)
            ready.remove(next_op_id)
            self._schedule._place_operation(next_op, self._current_time, self._op_laps)
            self._op_laps[next_op_id] = (
                (self._current_time - self._schedule.start_times[next_op_id])
                // self._schedule._schedule_time
                if self._schedule._schedule_time
                else 0
            )
            self._record_resource_use(next_op, self._current_time)
            for op_id in successors[next_op_id]:
                unmet[op_id] -= 1
                if unmet[op_id] == 0:
                    ready.add(op_id)
            idle_phases.clear()
            log.debug(
                "Schedule operation: %s at time: %d", next_op_id, self._current_time
            )
        self._remaining_ops = []
        log.debug("Non-recursive operation scheduling completed")

    def _data_available_time(self, op: Operation) -> int:
        period = self._schedule._schedule_time or 0
        available = 0
        for port in op.inputs:
            source = cast(OutputPort, port.connected_source)
            if isinstance(source.operation, (Delay, DontCare)):
                continue
            op_id = source.operation.graph_id
            available = max(
                available,
                self._schedule.start_times[op_id]
                + self._op_laps[op_id] * period
                + cast(int, source.latency_offset)
                - cast(int, port.latency_offset),
            )
        return available

    def _next_scheduling_time(self, release_times: dict["GraphID", int]) -> int:
        """Advance to a data release, fixed output time, or resource release."""
        events = []
        available = []
        for op_id, time in release_times.items():
            if op_id in self._output_times:
                time = max(time, self._output_times[op_id])
            if time > self._current_time:
                events.append(time)
            else:
                available.append(self._operations[op_id])
        if available:
            if self._resource_period() or any(
                self._op_satisfies_resource_constraints(op) for op in available
            ):
                events.append(self._current_time + 1)
            else:
                for counts in self._cached_execution_times_in_time.values():
                    events.extend(
                        slot + 1
                        for slot, count in counts.items()
                        if slot >= self._current_time
                        and count > counts.get(slot + 1, 0)
                    )
        if not events:
            raise ValueError(
                "Remaining operations cannot satisfy scheduling constraints."
            )
        next_time = min(events)
        period = self._schedule._schedule_time
        if (
            period is not None
            and self._resource_period() is None
            and next_time > period
        ):
            raise ValueError(
                f"Remaining operations cannot fit in scheduling time {period}."
            )
        if period is None and available:
            last_event = max(
                [
                    *self._used_reads,
                    *(
                        slot
                        for counts in self._cached_execution_times_in_time.values()
                        for slot in counts
                    ),
                    *(
                        start + cast(int, port.latency_offset)
                        for op_id, start in self._schedule.start_times.items()
                        for port in self._operations[op_id].outputs
                    ),
                    *release_times.values(),
                ],
                default=0,
            )
            if self._current_time > last_event:
                raise ValueError(
                    "Remaining operations cannot satisfy scheduling constraints."
                )
        return next_time

    def _update_port_reads(self, next_op: Operation) -> None:
        for slot, reads in self._memory_read_slots(next_op).items():
            self._used_reads[slot].update(reads)


class RecursiveListScheduler(ListScheduler):
    """
    List-based scheduler for recursive algorithms with optional constraints.

    .. admonition:: Info

       If the SFG does not have any recursive parts, use :class:`ListScheduler` instead.

    Parameters
    ----------
    sort_order : tuple(tuple(int, bool))
        Specifies which columns in the priority table to sort on and in
        which order, where True is ascending order.
        There are five columns::

            0 - GraphID of the operation.
            1 - Deadline, i.e., the clock cycle that the data is required in the ALAP schedule.
            2 - Output slack, i.e., the start time of the operation in the ALAP schedule when sorted on.
            3 - Fan-out, i.e., the number of operations reading from the output of the operation.
            4 - Memory reads, i.e., the number of memory reads required if operation is scheduled in the
                current time slot.
    max_resources : dict[:data:`~b_asic.types.TypeName`, int], optional
        Max resources available to realize the schedule.
    input_times : dict(:data:`~b_asic.types.GraphID`, int), optional
        The times when inputs arrive.
    output_delta_times : dict(:data:`~b_asic.types.GraphID`, int), optional
        The relative times when outputs should be produced.
    output_times : dict(:data:`~b_asic.types.GraphID`, int), optional
        The times when outputs should be produced.
    sort_y_location : bool, default: True
        If the y-location should be sorted based on start time of operations.
    """

    __slots__ = ("_recursive_ops", "_recursive_ops_set", "_remaining_recursive_ops")

    def __init__(
        self,
        sort_order: tuple[tuple[int, bool], ...],
        max_resources: dict[TypeName, int] | None = None,
        input_times: dict["GraphID", int] | None = None,
        output_delta_times: dict["GraphID", int] | None = None,
        output_times: dict["GraphID", int] | None = None,
        sort_y_location: bool = True,
    ) -> None:
        super().__init__(
            sort_order=sort_order,
            max_resources=max_resources,
            input_times=input_times,
            output_delta_times=output_delta_times,
            output_times=output_times,
            sort_y_location=sort_y_location,
        )

    def _schedule_operations(self, schedule: "Schedule") -> None:
        log.debug("Scheduler initializing")
        self._recursive_ops = []
        self._recursive_ops_set = set()
        self._remaining_recursive_ops = []
        self._initialize_scheduler(schedule)

        if self._input_times:
            self._place_inputs_on_given_times()
            for op_id, time in self._input_times.items():
                self._record_resource_use(self._operations[op_id], time)
            self._remaining_ops = [
                op_id for op_id in self._remaining_ops if op_id not in self._input_times
            ]
            self._remaining_ops_set = set(self._remaining_ops)

        if self._schedule._sfg.is_recursive:
            loops = self._schedule._sfg.loops
            if loops:
                log.debug("Scheduling recursive operations")
                self._schedule_recursive_ops(loops)
            else:
                raise ValueError(
                    "No loops despite is_recursive being True, please report the bug"
                )
        else:
            loops = []

        log.debug("Scheduling non-recursive operations")
        self._schedule_nonrecursive_ops()

        if self._output_delta_times:
            self._place_outputs_on_given_times()

        if self._schedule._schedule_time is None:
            self._schedule.set_schedule_time(self._schedule.get_max_end_time())
        period_bound = self._schedule._sfg.iteration_period_bound()
        self._schedule.remove_delays()
        self._place_fixed_outputs()
        if loops:
            if int(period_bound) != period_bound:
                log.warning("Rational iteration period bound: %d", period_bound)
            log.debug("Retiming operations")
            self._retime_ops(math.ceil(period_bound))
        self._handle_utility_operations()

    def _resource_period(self) -> int | None:
        # Recursive sections establish an iteration period before the rest of
        # the graph is placed, also when the caller did not request cyclic.
        if self._recursive_ops:
            return self._schedule._schedule_time
        return super()._resource_period()

    def _get_recursive_ops(self, loops: list[list["LoopElement"]]) -> list["GraphID"]:
        recursive_ops = []
        for loop in loops:
            for op_id, _, _ in loop:
                if op_id not in recursive_ops and not isinstance(
                    self._schedule._sfg.find_by_id(op_id), Delay
                ):
                    recursive_ops.append(op_id)
        return recursive_ops

    def _recursive_op_satisfies_data_dependencies(self, op: Operation) -> bool:
        for op_input in op.inputs:
            source_port = cast(OutputPort, op_input.signals[0].source)
            source_op = source_port.operation
            if isinstance(source_op, (Delay, DontCare)):
                continue
            if (
                source_op.graph_id in self._recursive_ops_set
                and source_op.graph_id in self._remaining_ops_set
            ):
                return False
        return True

    def _get_recursive_priority_table(self) -> list[tuple["GraphID", int]]:
        ready_ops = [
            op_id
            for op_id in self._remaining_recursive_ops
            if self._recursive_op_satisfies_data_dependencies(
                self._schedule._sfg.find_by_id(op_id)
            )
        ]
        return [(op_id, self._deadlines[op_id]) for op_id in ready_ops]

    def _retime_ops(self, period_bound: int) -> None:
        # calculate the time goal
        time_goal = max(
            [period_bound, *self._input_times.values(), *self._output_times.values()]
        )
        for type_name, amount_of_resource in self._resource_limits.items():
            if type_name in ("out", "in"):
                continue
            time_required = self._schedule._sfg.resource_lower_bound(
                type_name, time_goal
            )
            while (
                self._schedule._sfg.resource_lower_bound(type_name, time_required)
                > amount_of_resource
            ):
                time_required += 1
            time_goal = max(time_goal, time_required)

        # retiming loop
        time_out_counter = 100
        while self._schedule._schedule_time > time_goal and time_out_counter > 0:
            sorted_op_ids = sorted(
                self._schedule._start_times,
                key=self._schedule._start_times.get,
                reverse=True,
            )
            # move all operations forward to the next valid step and check if period can be reduced
            for op_id in sorted_op_ids:
                op = self._schedule._sfg.find_by_id(op_id)
                if (
                    op_id not in self._input_times
                    and op_id not in self._output_times
                    and self._schedule.forward_slack(op_id)
                ):
                    delta = 1
                    delta_start_time = self._schedule._start_times[op_id] + delta
                    new_times = (
                        (delta_start_time + time) % self._schedule.schedule_time
                        for time in range(self._cached_execution_times[op_id])
                    )

                    op_type = type(op)
                    exec_counts = (
                        self._schedule._execution_times_in_time(op_type, new_time)
                        for new_time in new_times
                    )
                    while any(
                        count >= self._remaining_resources[op_type]
                        for count in exec_counts
                    ):
                        delta += 1
                        if delta >= self._schedule._schedule_time:
                            break
                        delta_start_time = self._schedule._start_times[op_id] + delta
                        new_times = (
                            (delta_start_time + time) % self._schedule.schedule_time
                            for time in range(self._cached_execution_times[op_id])
                        )
                        exec_counts = (
                            self._schedule._execution_times_in_time(op_type, new_time)
                            for new_time in new_times
                        )
                    if delta > self._schedule.forward_slack(op_id):
                        continue
                    log.debug("Moving operation %s %d time units", op_id, delta)
                    self._schedule.move_operation(op_id, delta)

                # adjust time if a gap exists on the right side of the schedule
                self._schedule._schedule_time = min(
                    self._schedule._schedule_time, self._schedule.get_max_end_time()
                )

                # adjust time if a gap exists on the left side of the schedule
                slack = min(self._schedule._start_times.values())
                if self._input_times or self._output_times:
                    slack = 0
                for other_op_id in sorted_op_ids:
                    op = cast(Operation, self._schedule._sfg.find_by_id(other_op_id))
                    max_end_time = 0
                    op_start_time = self._schedule._start_times[other_op_id]
                    for outport in op.outputs:
                        max_end_time = max(
                            max_end_time,
                            op_start_time + cast(int, outport.latency_offset),
                        )
                    if max_end_time > self._schedule._schedule_time:
                        slack = min(slack, self._schedule.forward_slack(other_op_id))
                if slack > 0:
                    log.debug("Reducing schedule time by %d", slack)
                    for inner_op_id in self._schedule._start_times:
                        self._schedule._start_times[inner_op_id] -= slack

                    self._schedule._schedule_time = (
                        self._schedule._schedule_time - slack
                    )

                if self._schedule._schedule_time <= time_goal:
                    break

            time_out_counter -= 1

    def _schedule_recursive_ops(self, loops: list[list["LoopElement"]]) -> None:
        saved_sched_time = self._schedule._schedule_time
        self._schedule._schedule_time = None

        log.debug("Scheduling of recursive loops starting")
        self._recursive_ops = self._get_recursive_ops(loops)
        self._recursive_ops_set = set(self._recursive_ops)
        self._remaining_recursive_ops = self._recursive_ops.copy()
        log.debug("Generating initial recursive priority table")
        prio_table = self._get_recursive_priority_table()
        while prio_table:
            op = self._get_next_recursive_op(prio_table)
            op_sched_time = 0
            for input_port in op.inputs:
                source_port = cast(OutputPort, input_port.signals[0].source)
                source_op = source_port.operation
                if isinstance(source_op, Delay):
                    continue
                source_start_time = self._schedule.start_times.get(source_op.graph_id)
                if source_start_time is None:
                    continue
                op_sched_time = max(
                    op_sched_time, source_start_time + source_port.latency_offset
                )

            op_type = type(op)
            exec_count = self._schedule._execution_times_in_time(op_type, op_sched_time)
            while exec_count >= self._remaining_resources[op_type]:
                op_sched_time += 1
                exec_count = self._schedule._execution_times_in_time(
                    op_type, op_sched_time
                )

            self._schedule._place_operation(op, op_sched_time, self._op_laps)
            self._op_laps[op.graph_id] = 0
            log.debug("Schedule operation: %s at time: %d", op.graph_id, op_sched_time)
            self._remaining_recursive_ops.remove(op.graph_id)
            self._remaining_ops.remove(op.graph_id)
            self._remaining_ops_set.remove(op.graph_id)

            self._record_resource_use(op, op_sched_time)

            prio_table = self._get_recursive_priority_table()

        self._schedule._schedule_time = self._schedule.get_max_end_time()
        if self._output_times:
            self._schedule._schedule_time = max(
                self._schedule._schedule_time, *self._output_times.values()
            )

        if saved_sched_time and saved_sched_time > self._schedule._schedule_time:
            self._schedule._schedule_time = saved_sched_time
        self._cached_execution_times_in_time = {
            op_type: defaultdict(int)
            for op_type in self._cached_execution_times_in_time
        }
        self._used_writes.clear()
        for op_id, time in self._schedule.start_times.items():
            self._record_resource_use(self._operations[op_id], time)
        log.debug("Scheduling of recursive loops completed")

    def _get_next_recursive_op(self, priority_table: PriorityTableType) -> Operation:
        return cast(
            Operation,
            self._schedule._sfg.find_by_id(
                min(priority_table, key=lambda row: row[1])[0]
            ),
        )

    def _pipeline_input_to_recursive_sections(self) -> None:
        for op_id in self._recursive_ops:
            op = cast(Operation, self._schedule._sfg.find_by_id(op_id))
            for input_port in op.inputs:
                signal = input_port.signals[0]
                source_op = cast(OutputPort, signal.source).operation
                if (
                    not isinstance(source_op, Delay)
                    and source_op.graph_id not in self._recursive_ops_set
                ):
                    # non-recursive to recursive edge found -> pipeline
                    self._schedule.laps[signal.graph_id] += 1

    def _op_satisfies_data_dependencies(
        self, op: Operation, schedule_time: int
    ) -> bool:
        for output_port in op.outputs:
            destination_port = cast(InputPort, output_port.signals[0].destination)
            destination_op = destination_port.operation
            if destination_op.graph_id not in self._remaining_ops_set:
                if isinstance(destination_op, (Delay, Output, Sink)):
                    continue
                # spotted a recursive operation -> check if ok
                op_available_time = self._current_time + cast(
                    int, output_port.latency_offset
                )
                usage_time = (
                    self._schedule.start_times[destination_op.graph_id]
                    + schedule_time
                    * self._schedule.laps[output_port.signals[0].graph_id]
                )
                if op_available_time > usage_time:
                    # constraint is not okay, move all recursive operations one lap by pipelining
                    # across the non-recursive to recursive edge
                    self._pipeline_input_to_recursive_sections()

        for op_input in op.inputs:
            source_port = cast(OutputPort, op_input.signals[0].source)
            source_op = source_port.operation
            if isinstance(source_op, (Delay, DontCare)):
                continue
            if source_op.graph_id in self._remaining_ops_set:
                return False
            available_time = (
                self._schedule.start_times[source_op.graph_id]
                + self._op_laps[source_op.graph_id] * schedule_time
                + cast(int, source_port.latency_offset)
            )
            required_time = self._current_time + cast(int, op_input.latency_offset)
            if available_time > required_time:
                return False
        return True


class _OptimizationScheduler(_AutomaticScheduler):
    """Shared timing bounds and schedule extraction for optimizing schedulers."""

    _connections: tuple[_Connection, ...]
    _max_time: int | None
    _resource_weight: float
    _read_weight: float
    _write_weight: float
    _storage_weight: float
    _is_recursive: bool

    def __init__(
        self,
        input_times: dict["GraphID", int] | None = None,
        output_delta_times: dict["GraphID", int] | None = None,
        output_times: dict["GraphID", int] | None = None,
        sort_y_location: bool = True,
        *,
        max_resources: dict[str | type[Operation], int] | None = None,
        minimize_schedule_time: bool = False,
        warm_start: "Schedule | None" = None,
        resource_weight: float = 1,
        read_weight: float = 0,
        write_weight: float = 0,
        storage_weight: float = 0,
    ) -> None:
        super().__init__(
            input_times=input_times,
            output_delta_times=output_delta_times,
            output_times=output_times,
            sort_y_location=sort_y_location,
        )
        self._max_resources = _normalize_max_resources(max_resources)
        if not isinstance(minimize_schedule_time, bool):
            raise TypeError("minimize_schedule_time must be a boolean.")
        self._minimize_schedule_time = minimize_schedule_time
        if warm_start is not None:
            from b_asic.schedule import Schedule  # noqa: PLC0415

            if not isinstance(warm_start, Schedule):
                raise TypeError("warm_start must be a Schedule.")
        self._warm_start = warm_start
        for name, weight in (
            ("resource_weight", resource_weight),
            ("read_weight", read_weight),
            ("write_weight", write_weight),
            ("storage_weight", storage_weight),
        ):
            if (
                not isinstance(weight, (int, float))
                or not math.isfinite(weight)
                or weight < 0
            ):
                raise ValueError(f"{name} must be a finite non-negative number.")
            setattr(self, f"_{name}", weight)

    def _memory_groups(self) -> dict[OutputPort, list[_Connection]]:
        """Group real consumers by produced value, preserving multicast reads."""
        groups = defaultdict(list)
        for edge in self._connections:
            groups[edge.source].append(edge)
        return groups

    def _add_ilp_memory_objective(
        self,
        problem: pulp.LpProblem,
        choices: dict["GraphID", dict[int, pulp.LpVariable]],
        period: int,
        initial_values: dict[pulp.LpVariable, int] | None = None,
    ) -> pulp.LpAffineExpression:
        """Add only enabled memory costs using time-indexed access/live flags."""
        objective = pulp.lpSum([])
        if not (self._read_weight or self._write_weight or self._storage_weight):
            return objective

        reads, writes, storage = defaultdict(list), defaultdict(list), defaultdict(list)

        def indicator(name, active, conditions):
            conditions = [pulp.lpSum(terms) for terms in conditions if terms]
            if not active or not conditions:
                return None
            active = pulp.lpSum(active)
            variable = problem.add_variable(name, cat=pulp.LpBinary)
            problem.addConstraint(variable <= active)
            problem.addConstraint(variable <= pulp.lpSum(conditions))
            for condition in conditions:
                problem.addConstraint(variable >= active + condition - 1)
            if initial_values is not None:

                def initial(expression):
                    return expression.constant + sum(
                        coefficient * initial_values[var]
                        for var, coefficient in expression.items()
                    )

                initial_values[variable] = int(
                    initial(active) and any(initial(term) for term in conditions)
                )
            return variable

        def add_usage(usage, time, variable):
            if variable is not None:
                usage[time % period if self._schedule.cyclic else time].append(variable)

        for source, edges in self._memory_groups().items():
            name = f"{source.operation.graph_id}_{source.index}"
            produced = {
                time + edges[0].source_offset: var
                for time, var in choices[source.operation.graph_id].items()
            }
            consumed = [
                {
                    time + edge.destination_offset + edge.delay_count * period: var
                    for time, var in choices[
                        edge.destination.operation.graph_id
                    ].items()
                }
                for edge in edges
            ]
            if self._read_weight:
                candidates = defaultdict(set)
                for times in consumed:
                    for time, var in times.items():
                        candidates[time].add(var)
                for time, variables in candidates.items():
                    variable = indicator(
                        f"memory_read_{name}_{time}",
                        [var for start, var in produced.items() if start < time],
                        [[var] for var in variables],
                    )
                    add_usage(reads, time, variable)
            if self._write_weight:
                for time, var in produced.items():
                    variable = indicator(
                        f"memory_write_{name}_{time}",
                        [var],
                        [
                            [var for end, var in times.items() if end > time]
                            for times in consumed
                        ],
                    )
                    add_usage(writes, time, variable)
            if self._storage_weight:
                for time in range(min(produced), max(max(times) for times in consumed)):
                    variable = indicator(
                        f"memory_live_{name}_{time}",
                        [var for start, var in produced.items() if start <= time],
                        [
                            [var for end, var in times.items() if end > time]
                            for times in consumed
                        ],
                    )
                    add_usage(storage, time, variable)

        for name, weight, usage in (
            ("peak_reads", self._read_weight, reads),
            ("peak_writes", self._write_weight, writes),
            ("total_storage", self._storage_weight, storage),
        ):
            if not weight:
                continue
            capacity = problem.add_variable(name, lowBound=0, cat=pulp.LpInteger)
            for terms in usage.values():
                problem += pulp.lpSum(terms) <= capacity
            if initial_values is not None:
                initial_values[capacity] = max(
                    (
                        sum(initial_values[var] for var in terms)
                        for terms in usage.values()
                    ),
                    default=0,
                )
            objective += weight * capacity
        return objective

    def _add_cp_memory_objective(
        self, model, starts, period, initial_starts, initial_values
    ):
        """Add enabled peak memory costs, counting overlapping cyclic lifetimes."""
        if not (self._read_weight or self._write_weight or self._storage_weight):
            return {}
        import cpmpy as cp  # noqa: PLC0415

        groups = self._memory_groups()
        reads, writes, storage = [], [], []
        initial_reads, initial_writes, initial_storage = Counter(), Counter(), Counter()
        storage_upper = 0
        for source, edges in groups.items():
            produced = starts[source.operation.graph_id] + edges[0].source_offset
            consumed = [
                starts[edge.destination.operation.graph_id]
                + edge.destination_offset
                + edge.delay_count * period
                for edge in edges
            ]
            initial_produced = (
                initial_starts[source.operation.graph_id] + edges[0].source_offset
            )
            initial_consumed = {
                initial_starts[edge.destination.operation.graph_id]
                + edge.destination_offset
                + edge.delay_count * period
                for edge in edges
            }
            if self._read_weight:
                for index, time in enumerate(consumed):
                    active = (time > produced) & cp.all(
                        [time != other for other in consumed[:index]]
                    )
                    reads.append((time, active))
                initial_reads.update(
                    time % period if self._schedule.cyclic else time
                    for time in initial_consumed
                    if time > initial_produced
                )
            if self._write_weight or self._storage_weight:
                end = cp.max(consumed)
                initial_end = max(initial_consumed)
                if self._write_weight:
                    writes.append((produced, end > produced))
                    if initial_end > initial_produced:
                        initial_writes.update(
                            [
                                initial_produced % period
                                if self._schedule.cyclic
                                else initial_produced
                            ]
                        )
                if self._storage_weight:
                    storage.append((produced, end - produced, end))
                    initial_storage.update(
                        _execution_occupancy(
                            initial_produced,
                            max(0, initial_end - initial_produced),
                            period if self._schedule.cyclic else None,
                        )
                    )
                    max_duration = (
                        max(
                            starts[edge.destination.operation.graph_id].ub
                            + edge.destination_offset
                            + edge.delay_count * period
                            for edge in edges
                        )
                        - starts[source.operation.graph_id].lb
                        - edges[0].source_offset
                    )
                    storage_upper += (
                        max(0, math.ceil(max_duration / period))
                        if self._schedule.cyclic
                        else 1
                    )

        capacities = {}
        for name, weight, events, initial in (
            ("peak_reads", self._read_weight, reads, initial_reads),
            ("peak_writes", self._write_weight, writes, initial_writes),
            ("total_storage", self._storage_weight, storage, initial_storage),
        ):
            if not weight:
                continue
            capacity = cp.intvar(
                0, storage_upper if name == "total_storage" else len(events), name=name
            )
            capacities[name] = capacity
            initial_values[capacity] = max(initial.values(), default=0)
            if not events:
                model += capacity == 0
            elif self._schedule.cyclic:
                # Shift the slot by whole periods so modulo operands stay non-negative.
                shift = (
                    max(var.ub for var in starts.values())
                    + max(edges[0].source_offset for edges in groups.values())
                ) // period + 1
                for time in range(period):
                    if name == "total_storage":
                        occupancy = [
                            duration // period
                            + (
                                (time + shift * period - start) % period
                                < duration % period
                            )
                            for start, duration, _ in events
                        ]
                    else:
                        occupancy = [
                            active & (start % period == time)
                            for start, active in events
                        ]
                    model += cp.sum(occupancy) <= capacity
            elif name == "total_storage":
                model += cp.Cumulative(
                    [start for start, _, _ in events],
                    [duration for _, duration, _ in events],
                    [end for _, _, end in events],
                    [1] * len(events),
                    capacity,
                )
            else:
                model += cp.Cumulative(
                    [start for start, _ in events],
                    [1] * len(events),
                    [start + 1 for start, _ in events],
                    [active for _, active in events],
                    capacity,
                )
        return capacities

    def _initialize_optimization(self, schedule: "Schedule") -> list[Operation]:
        self._begin_scheduling(schedule)
        if not schedule._sfg.operations:
            raise ValueError("Empty signal flow graph cannot be scheduled.")
        self._is_recursive = schedule._sfg.is_recursive
        # A shared producer can occur on multiple traversal paths. Give each
        # graph ID one variable and count each consumer input exactly once.
        operations = list(
            {
                op.graph_id: op
                for op in schedule._sfg.operations
                if not isinstance(op, (Delay, DontCare, Sink))
            }.values()
        )
        for name in self._max_resources.keys() - {op.type_name() for op in operations}:
            raise ValueError(
                f"Provided max resource of type {name} cannot be found in the provided SFG."
            )
        self._connections = _get_connections(operations)
        for op in operations:
            if op.execution_time is None:
                raise ValueError(f"Operation {op.graph_id} has no execution time.")
        self._seed_starts = self._warm_start_times(operations)
        return operations

    def _warm_start_times(self, ops: list[Operation]) -> dict["GraphID", int] | None:
        """Recover absolute times once, before bounding or hinting the model."""
        seed = self._warm_start
        if seed is not None and all(op.graph_id in seed.start_times for op in ops):
            starts = seed.start_times.copy()
            if seed.cyclic:
                # Undo folding: each lap in excess of the original delays
                # advances the consumer one stage relative to the producer.
                neighbors = defaultdict(list)
                for edge in self._connections:
                    src = edge.source.operation.graph_id
                    dst = edge.destination.operation.graph_id
                    signal = edge.destination.signals[0].graph_id
                    wrapped = starts[src] + edge.source_offset > seed.schedule_time
                    delta = seed.laps.get(signal, 0) + wrapped - edge.delay_count
                    neighbors[src].append((dst, delta))
                    neighbors[dst].append((src, -delta))
                remaining = {op.graph_id for op in ops}
                while remaining:
                    root = remaining.pop()
                    stages = {root: 0}
                    pending = [root]
                    while pending:
                        src = pending.pop()
                        for dst, delta in neighbors[src]:
                            if dst in remaining:
                                remaining.remove(dst)
                                stages[dst] = stages[src] + delta
                                pending.append(dst)
                    base = min(stages.values())
                    for op_id, stage in stages.items():
                        starts[op_id] += (stage - base) * seed.schedule_time
            return starts
        return None

    def _valid_warm_start(self, ops: list[Operation], period: int) -> bool:
        """Check feasibility at the seed period under the *current* constraints."""
        starts = self._seed_starts
        if starts is None or period <= 0:
            return False
        cyclic = self._schedule.cyclic
        horizon = max(period, self._max_time or 0)
        occupancy = defaultdict(Counter)
        stages = {}
        for op in ops:
            key = op.graph_id
            start = starts[key]
            if not isinstance(start, int) or not 0 <= start <= horizon:
                return False
            if not cyclic and start + _end_offset(op) > period:
                return False
            if key in self._input_times and start != self._input_times[key]:
                return False
            if key in self._output_times:
                time = self._output_times[key]
                if cyclic:
                    if (
                        time > period
                        or start % period != time % period
                        or (time == period and not start)
                    ):
                        return False
                elif start != time:
                    return False
            if cyclic:
                stages[key] = (
                    max(0, start - 1) if isinstance(op, Output) else start
                ) // period
            name = op.type_name()
            if name in self._max_resources:
                occupancy[name].update(
                    _execution_occupancy(
                        start, op.execution_time, period if cyclic else None
                    )
                )
        if any(
            max(slots.values(), default=0) > self._max_resources[name]
            for name, slots in occupancy.items()
        ):
            return False
        bases = {starts[key] - delta for key, delta in self._output_delta_times.items()}
        if len(bases) > 1 or min(bases, default=0) < 0:
            return False
        for edge in self._connections:
            src = edge.source.operation.graph_id
            dst = edge.destination.operation.graph_id
            produced = starts[src] + edge.source_offset
            if (
                produced
                > starts[dst] + edge.destination_offset + edge.delay_count * period
            ):
                return False
            if cyclic:
                wrapped = starts[src] % period + edge.source_offset > period
                if edge.delay_count + stages[dst] - stages[src] < wrapped:
                    return False
        return True

    def _initial_starts(
        self,
        ops: list[Operation],
        lower: dict["GraphID", int],
        upper: dict["GraphID", int],
    ) -> dict["GraphID", int]:
        """Prefer the supplied placement to the default ASAP candidate."""
        if self._seed_starts is not None:
            return self._seed_starts

        starts = lower.copy()
        if self._output_delta_times and not self._schedule.cyclic:
            # Shift unspecified outputs too, preserving their spacing.
            outputs = [op.graph_id for op in ops if isinstance(op, Output)]
            shift = min(upper[key] - lower[key] for key in outputs)
            for key in outputs:
                starts[key] += shift
        return starts

    def _time_coefficient(self, ops: list[Operation]) -> Fraction:
        """One cycle must outweigh every possible noncyclic secondary cost."""
        # Each operation uses at most one PE. Each edge accounts for at most
        # one read, one write and one stored value (multicast can reduce these).
        return (
            1
            + len(ops) * Fraction(str(self._resource_weight))
            + len(self._connections)
            * sum(
                Fraction(str(weight))
                for weight in (
                    self._read_weight,
                    self._write_weight,
                    self._storage_weight,
                )
            )
        )

    def _timing_order(
        self, ops: list[Operation], *, reverse: bool = False
    ) -> dict["GraphID", list[tuple["GraphID", int]]]:
        """Topologically ordered dependencies independent of the period."""
        incoming: dict[GraphID, list[tuple[GraphID, int]]] = {
            op.graph_id: [] for op in ops
        }
        order = TopologicalSorter()
        for op_id in incoming:
            order.add(op_id)
        for edge in self._connections:
            if edge.delay_count:
                continue
            src = edge.source.operation.graph_id
            dst = edge.destination.operation.graph_id
            if reverse:
                src, dst = dst, src
            order.add(dst, src)
            incoming[dst].append((src, edge.source_offset - edge.destination_offset))
        return {key: incoming[key] for key in order.static_order()}

    def _propagate_bounds(
        self,
        ops: list[Operation],
        incoming: dict["GraphID", list[tuple["GraphID", int]]],
        bounds: dict["GraphID", int],
    ) -> None:
        """Tighten earliest starts, or negated latest starts on the reversed DAG."""
        counts = Counter(op.type_name() for op in ops if op.execution_time)
        limited = {
            op.graph_id: (op.type_name(), op.execution_time)
            for op in ops
            if op.execution_time
            and op.type_name() in self._max_resources
            and counts[op.type_name()] > self._max_resources[op.type_name()]
        }
        if not limited:
            for dst, edges in incoming.items():
                for src, gap in edges:
                    bounds[dst] = max(bounds[dst], bounds[src] + gap)
            return
        # Retain only the frontier of the transitive closure. A shared
        # ancestor counts once, with its strongest start-to-start separation.
        uses = Counter(src for edges in incoming.values() for src, _ in edges)
        ancestors = {}
        for dst, edges in incoming.items():
            distances = {}
            for src, gap in edges:
                bounds[dst] = max(bounds[dst], bounds[src] + gap)
                for key, distance in ancestors[src].items():
                    candidate = distance + gap
                    distances[key] = max(distances.get(key, candidate), candidate)
                uses[src] -= 1
                if not uses[src]:
                    del ancestors[src]

            groups = defaultdict(list)
            for key, gap in distances.items():
                name, duration = limited[key]
                groups[name].append((gap, bounds[key], duration))
            for name, group in groups.items():
                limit = self._max_resources[name]
                if len(group) <= limit:
                    continue
                # Each prefix must start at least 'gap' before dst. At
                # most 'limit' starts fit in any 'duration' consecutive
                # slots (using the shortest reservation in that prefix).
                # This remains true in reverse and before modulo folding.
                group.sort(reverse=True)
                _, release, duration = group[0]
                for i, (gap, start, busy) in enumerate(group):
                    release = min(release, start)
                    duration = min(duration, busy)
                    bounds[dst] = max(
                        bounds[dst], release + i // limit * duration + gap
                    )
            if uses[dst]:
                if dst in limited:
                    distances[dst] = 0
                ancestors[dst] = distances

    def _greedy_deadline(
        self,
        ops: list[Operation],
        incoming: dict["GraphID", list[tuple["GraphID", int]]],
    ) -> int | None:
        """Bound makespan by a feasible placement, not by individual greedy starts."""
        operations = {op.graph_id: op for op in ops}
        fixed = self._input_times | self._output_times
        starts = {}
        available = defaultdict(list)
        deadline = 1
        for key, edges in incoming.items():
            op = operations[key]
            start = fixed.get(key, 0)
            for src, gap in edges:
                start = max(start, starts[src] + gap)
            name = op.type_name()
            if name in self._max_resources and op.execution_time:
                free = available[name]
                if len(free) < self._max_resources[name]:
                    heappush(free, start + op.execution_time)
                else:
                    start = max(start, free[0])
                    heapreplace(free, start + op.execution_time)
            if key in fixed and start != fixed[key]:
                return None
            starts[key] = start
            deadline = max(deadline, start + _end_offset(op))
        return deadline

    def _solve_shortest(
        self, schedule: "Schedule", ops: list[Operation]
    ) -> tuple[int, int]:
        """Minimize makespan directly, or search for the first feasible period."""
        deadline = schedule.schedule_time
        if self._max_time is not None and not schedule.cyclic:
            raise ValueError("max_time is only supported for cyclic scheduling.")
        if deadline is not None and (not isinstance(deadline, int) or deadline <= 0):
            raise ValueError("A positive schedule time is required.")
        if self._warm_start is not None:
            period = self._warm_start.schedule_time
            if (deadline is None or period < deadline) and self._valid_warm_start(
                ops, period
            ):
                deadline = period
        if deadline is None:
            # Serial execution after the last fixed event leaves room for
            # every latency, PE reservation and relative output offset.
            deadline = (
                max([0, *self._input_times.values(), *self._output_times.values()])
                + max(self._output_delta_times.values(), default=0)
                + sum(max(_end_offset(op), op.execution_time) for op in ops)
            )
            deadline = max(1, deadline, self._max_time or 0)

        # Propagate only within-iteration dependencies. These windows hold
        # for every candidate period, including graphs with feedback.
        predecessors = self._timing_order(ops)
        successors = self._timing_order(ops, reverse=True)
        lower = {op.graph_id: self._input_times.get(op.graph_id, 0) for op in ops}
        self._propagate_bounds(ops, predecessors, lower)
        if (
            self._max_resources
            and not schedule.cyclic
            and not self._output_delta_times
            and self._warm_start is None
            and not any(edge.delay_count for edge in self._connections)
        ):
            candidate = self._greedy_deadline(ops, predecessors)
            if candidate is not None:
                deadline = min(deadline, candidate)

        earliest = max([1, *self._output_times.values()])
        last_start = max(lower.values(), default=0)
        if last_start > (self._max_time or 0):
            earliest = max(earliest, last_start)
        if self._is_recursive:
            earliest = max(earliest, math.ceil(schedule._sfg.iteration_period_bound()))
        if schedule.cyclic:
            for name, limit in self._max_resources.items():
                work = sum(op.execution_time for op in ops if op.type_name() == name)
                earliest = max(earliest, math.ceil(work / limit))

        # Modulo occupancy and delayed memory lifetimes depend on a
        # concrete period. Feasibility need not be monotone (fixed phases),
        # so only skip periods that are provably infeasible.
        search = schedule.cyclic or (
            bool(self._read_weight or self._write_weight or self._storage_weight)
            and any(edge.delay_count for edge in self._connections)
        )
        periods = range(earliest, deadline + 1) if search else [deadline]
        # Distances from the horizon are period-independent except for
        # absolute output deadlines (cyclic output times are phases).
        remaining = {
            op.graph_id: 0 if schedule.cyclic else _end_offset(op) for op in ops
        }
        if schedule.cyclic or not self._output_times:
            self._propagate_bounds(ops, successors, remaining)
        for period in periods:
            horizon = max(period, self._max_time or 0)
            if not schedule.cyclic and self._output_times:
                for key, time in self._output_times.items():
                    remaining[key] = horizon - time
                self._propagate_bounds(ops, successors, remaining)
            upper = {key: horizon - time for key, time in remaining.items()}
            if any(lower[key] > value for key, value in upper.items()):
                continue
            try:
                self._solve_model(
                    schedule,
                    ops,
                    lower,
                    upper,
                    period,
                    horizon,
                    minimize_time=not search,
                    search_period=search,
                )
            except (_CPInfeasibleError, _ILPInfeasibleError):
                if not search:
                    raise
                continue
            if not search:
                period = max(1, schedule.get_max_end_time())
            return period, horizon
        raise ValueError(f"No feasible schedule with schedule time at most {deadline}.")

    def _schedule_operations(self, schedule: "Schedule") -> None:
        ops = self._initialize_optimization(schedule)
        minimize = self._minimize_schedule_time or (
            schedule.schedule_time is None and bool(self._max_resources)
        )
        if minimize:
            period, horizon = self._solve_shortest(schedule, ops)
            schedule._schedule_time = period
        else:
            lower, upper, period, horizon = self._get_timing_bounds(schedule)
            if self._max_resources:
                self._propagate_bounds(ops, self._timing_order(ops), lower)
                backwards = {key: -time for key, time in upper.items()}
                self._propagate_bounds(
                    ops, self._timing_order(ops, reverse=True), backwards
                )
                upper = {key: -time for key, time in backwards.items()}
            self._solve_model(schedule, ops, lower, upper, period, horizon)

        self._prepare_start_times(schedule, period)
        if schedule.cyclic and (
            minimize or self._is_recursive or isinstance(self, CPScheduler)
        ):
            self._finish_cyclic_schedule(schedule, period, horizon)
        else:
            self._finish_schedule(schedule, period)

    @abstractmethod
    def _solve_model(
        self,
        schedule: "Schedule",
        ops: list[Operation],
        lower: dict["GraphID", int],
        upper: dict["GraphID", int],
        Ts: int,
        horizon: int,
        *,
        minimize_time: bool = False,
        search_period: bool = False,
    ) -> None: ...

    def _compact_recursive_io(self, schedule: "Schedule", period: int) -> None:
        """Remove boundary slack in absolute time, before folding cyclic laps."""
        if (
            self._output_times
            or Input.type_name() in self._max_resources
            or Output.type_name() in self._max_resources
            or self._read_weight
            or self._write_weight
            or self._storage_weight
        ):
            return
        starts = schedule.start_times
        inputs = list(schedule._sfg.find_by_type(Input))
        outputs = list(schedule._sfg.find_by_type(Output))

        # Subclasses can also compact a supplied placement without building a
        # solver model first. Normal solver runs reuse their validated edges.
        connections = getattr(self, "_connections", None)
        if connections is None:
            connections = _get_connections(
                op
                for op in schedule._sfg.operations
                if op.graph_id in starts and not isinstance(op, Delay)
            )

        for op in inputs:
            if op.graph_id not in self._input_times:
                starts[op.graph_id] = 0

        slack = [
            starts[edge.destination.operation.graph_id]
            + edge.destination_offset
            + edge.delay_count * period
            - starts[edge.source.operation.graph_id]
            - edge.source_offset
            for edge in connections
            if isinstance(edge.source.operation, Input)
            and not isinstance(edge.destination.operation, Output)
        ]
        moving = starts.keys() - {op.graph_id for op in (*inputs, *outputs)}
        shift = min(slack, default=0)
        if not schedule.cyclic:
            shift = min(shift, min((starts[op_id] for op_id in moving), default=0))
        else:
            # A rotation must also preserve non-negative laps after folding.
            # Port offsets can make some phases infeasible despite positive slack.
            def valid_rotation(amount: int) -> bool:
                for edge in connections:
                    source, port, depth = (
                        edge.source,
                        edge.destination,
                        edge.delay_count,
                    )
                    # Outputs are placed independently below.
                    if isinstance(port.operation, Output):
                        continue
                    source_time = starts[source.operation.graph_id] - (
                        amount if source.operation.graph_id in moving else 0
                    )
                    dest_time = starts[port.operation.graph_id] - amount
                    phase = source_time % period
                    source_stage = source_time // period
                    dest_stage = dest_time // period
                    if (
                        depth
                        + dest_stage
                        - source_stage
                        - int(phase + cast(int, source.latency_offset) > period)
                        < 0
                    ):
                        return False
                return True

            shift = next(
                amount for amount in range(shift, -1, -1) if valid_rotation(amount)
            )
        for op_id in moving:
            starts[op_id] -= shift

        earliest = {output.graph_id: 0 for output in outputs}
        for edge in connections:
            source, port, depth = edge.source, edge.destination, edge.delay_count
            op_id = port.operation.graph_id
            if op_id in earliest:
                earliest[op_id] = max(
                    earliest[op_id],
                    starts[source.operation.graph_id]
                    + cast(int, source.latency_offset)
                    - cast(int, port.latency_offset)
                    - depth * period,
                )
        # Specified deltas share one base; other outputs can move independently.
        base = max(
            (
                earliest[op_id] - delta
                for op_id, delta in self._output_delta_times.items()
            ),
            default=0,
        )
        for output in outputs:
            op_id = output.graph_id
            starts[op_id] = (
                max(0, base) + self._output_delta_times[op_id]
                if op_id in self._output_delta_times
                else earliest[op_id]
            )

    def _prepare_start_times(self, schedule: "Schedule", period: int) -> None:
        """Postprocess solver start times before utility placement and folding."""
        if self._is_recursive:
            self._compact_recursive_io(schedule, period)

    def _get_timing_bounds(
        self, schedule: "Schedule"
    ) -> tuple[dict["GraphID", int], dict["GraphID", int], int, int]:
        """Use the full horizon for feedback and ASAP/ALAP bounds otherwise."""
        if self._max_time is not None and not schedule.cyclic:
            raise ValueError("max_time is only supported for cyclic scheduling.")
        period = schedule.schedule_time
        if period is None or not self._is_recursive:
            lower, asap_time = self._get_asap_start_times(
                schedule,
                self._input_times,
                None if self._is_recursive else self._output_delta_times,
            )
        if period is None:
            period = max(asap_time, max(self._output_times.values(), default=0))
            # A fixed member anchors the whole relative group. Its end must
            # fit in the horizon, not necessarily in a single cyclic period.
            last_delta = max(self._output_delta_times.values(), default=0)
            for op_id in self._output_times.keys() & self._output_delta_times.keys():
                base = self._output_times[op_id] - self._output_delta_times[op_id]
                group_end = base + last_delta
                if group_end > (self._max_time or 0):
                    period = max(period, group_end)
            schedule._schedule_time = period
        if not isinstance(period, int) or period <= 0:
            raise ValueError(
                f"{type(self).__name__} requires a positive schedule time."
            )
        horizon = max(period, self._max_time or period)
        if self._is_recursive:
            self._validate_iteration_period(schedule, period)
            lower, upper = {}, {}
            for op in schedule._sfg.operations:
                if isinstance(op, (Delay, DontCare, Sink)):
                    continue
                lower[op.graph_id] = 0
                upper[op.graph_id] = horizon
                if not schedule.cyclic:
                    upper[op.graph_id] -= max(
                        (port.latency_offset for port in op.outputs), default=0
                    )
            return lower, upper, period, horizon

        if not schedule.cyclic and asap_time > period:
            raise ValueError(
                f"Shortest possible schedule time, {asap_time}, is longer than requested schedule time {period}. Use cyclic scheduling or increase schedule time."
            )
        if asap_time <= horizon and self._can_bound_alap_directly(schedule._sfg):
            upper = self._absolute_alap_bounds(schedule._sfg, lower, horizon)
            return lower, upper, period, horizon

        upper = self._get_alap_start_times(
            schedule,
            self._input_times,
            self._output_delta_times,
            max_time=horizon,
        )
        return lower, upper, period, horizon

    def _validate_iteration_period(self, schedule: "Schedule", period: int) -> None:
        """Reject periods below the feedback bound before building a model."""
        bound = schedule._sfg.iteration_period_bound()
        if period < bound:
            raise ValueError(
                f"Provided scheduling time {period} must be larger or equal to the"
                f" iteration period bound: {bound}."
            )

    def _get_asap_start_times(
        self,
        schedule: "Schedule",
        input_times: dict["GraphID", int] | None = None,
        output_delta_times: dict["GraphID", int] | None = None,
    ) -> tuple[dict["GraphID", int], int]:
        asap_schedule = copy.copy(schedule)
        asap_schedule._laps = schedule._laps.copy()
        asap_schedule._schedule_time = None
        asap_scheduler = ASAPScheduler(
            sort_y_location=False,
            input_times=input_times,
            output_delta_times=output_delta_times,
        )
        asap_scheduler._schedule_operations(asap_schedule)
        return copy.copy(asap_schedule.start_times), asap_schedule.schedule_time

    def _get_alap_start_times(
        self,
        schedule: "Schedule",
        input_times: dict["GraphID", int] | None = None,
        output_delta_times: dict["GraphID", int] | None = None,
        max_time: int | None = None,
    ) -> dict["GraphID", int]:
        alap_schedule = copy.copy(schedule)
        alap_schedule._laps = schedule._laps.copy()
        if max_time is not None:
            alap_schedule._schedule_time = max_time
        alap_scheduler = ALAPScheduler(
            sort_y_location=False,
            input_times=input_times,
            output_delta_times=output_delta_times,
        )
        alap_scheduler._schedule_operations(alap_schedule)
        upper_bounds = copy.copy(alap_schedule.start_times)
        # The model uses absolute times; ALAP folds zero-latency operations
        # at the horizon back to zero, regardless of the objective weights.
        horizon = alap_schedule.schedule_time
        for op_id, laps in alap_scheduler._op_laps.items():
            if laps > 0:
                op = cast(Operation, alap_schedule._sfg.find_by_id(op_id))
                if all(port.latency_offset == 0 for port in op.outputs):
                    upper_bounds[op_id] = horizon
        if output_delta_times:
            # ALAP leaves the relative output group at its ASAP placement.
            # Translate its bounds to use the available horizon. Only the
            # specified outputs determine the group end; unspecified outputs
            # may already be at the horizon.
            slack = horizon - max(upper_bounds[key] for key in output_delta_times)
            for key, time in upper_bounds.items():
                if not input_times or key not in input_times:
                    upper_bounds[key] = min(time + slack, horizon)
        return upper_bounds

    def _finish_schedule(self, schedule: "Schedule", Ts: int) -> None:
        self._handle_utility_operations()
        schedule.remove_delays()

        if self._max_time is not None and self._max_time > Ts:
            schedule._schedule_time = self._max_time
            diff = self._max_time - Ts
            move_order = {
                port.operation.graph_id: level
                for level, step in enumerate(schedule.sfg.get_precedence_list())
                for port in step
            }
            # Move operations ahead in time so that they wrap
            for time in reversed(range(Ts, self._max_time + 1)):
                ops_to_move = set()
                # Find operations to move
                for op_id, op_time in schedule.start_times.items():
                    if op_time == time:
                        ops_to_move.add(op_id)
                # Move consumers first when operations share a start time,
                # so moving their producers does not violate dependencies.
                for op_id in sorted(
                    ops_to_move,
                    key=lambda op_id: move_order.get(op_id, len(move_order)),
                    reverse=True,
                ):
                    schedule.move_operation(op_id, diff)
            # Move any outputs at the schedule edge
            for op_id, op_time in schedule.start_times.items():
                # Any operations still at max_time will be Outputs or Sinks
                # Move back to new schedule time
                if op_time == self._max_time:
                    schedule.move_operation(op_id, -diff)

            # Folded operations may finish after the period boundary. Allow
            # this when their cyclic dependencies remain valid.
            schedule.set_schedule_time(Ts, allow_cyclic_wrap=schedule.cyclic)

    def _finish_cyclic_schedule(
        self, schedule: "Schedule", period: int, horizon: int
    ) -> None:
        # Place utility operations in absolute time before folding the schedule.
        schedule._schedule_time = horizon
        self._handle_utility_operations()
        schedule.remove_delays()
        stages = {}
        for op_id, time in schedule.start_times.items():
            op = cast(Operation, schedule._sfg.find_by_id(op_id))
            phase = time % period
            if phase == 0 and time > 0 and isinstance(op, (Output, Sink)):
                phase = period
            stages[op_id] = (time - phase) // period
            schedule.start_times[op_id] = phase
        for op_id in stages:
            op = cast(Operation, schedule._sfg.find_by_id(op_id))
            for port in op.inputs:
                source = port.connected_source
                source_id = source.operation.graph_id
                wrapped = (
                    schedule.start_times[source_id] + source.latency_offset > period
                )
                schedule.laps[port.signals[0].graph_id] += (
                    stages[op.graph_id] - stages[source_id] - int(wrapped)
                )
        schedule._schedule_time = period


class ILPScheduler(_OptimizationScheduler):
    """
    ILP-based scheduler with weighted resource and memory costs.

    Resource occupancy is determined by execution time. For cyclic schedules,
    occupancy includes overlap between successive iterations.

    Feedback is detected through the SFG's ``is_recursive`` property. Recursive
    graphs use the full scheduling horizon and validate the iteration period
    bound, allowing periods shorter than the ASAP schedule length. Each
    connection contributes one period of available time per intervening Delay.
    Unless I/O limits, fixed outputs or memory costs apply, recursive I/O
    slack is compacted after solving while preserving relative output offsets.

    Parameters
    ----------
    solver : :class:`~pulp.LpSolver`, optional
        .. code-block:: python

            import pulp

            print(pulp.listSolvers(onlyAvailable=True))

    input_times : dict(:data:`~b_asic.types.GraphID`, int), optional
        The times when inputs arrive.
    output_delta_times : dict(:data:`~b_asic.types.GraphID`, int), optional
        Output offsets relative to a common time chosen by the solver. The
        outputs may move together within the scheduling horizon.
    output_times : dict(:data:`~b_asic.types.GraphID`, int), optional
        Exact output times, or phases within the period for cyclic schedules.
        If no schedule time is given, the inferred period includes these times.
    max_time : int, optional
        The time horizon to schedule for in cyclic scheduling.
    sort_y_location : bool, default: True
        If the y-location should be sorted based on start time of operations.
    max_resources : dict, optional
        Hard PE limits by operation class or type name, e.g. ``{Addition: 2,
        "cmul": 1}``. Unlisted types are unrestricted. Limits apply even when
        ``resource_weight=0``. With limits and no schedule time, minimize time.
    minimize_schedule_time : bool, default: False
        Minimize schedule length (iteration period if cyclic), using the
        weighted costs to break ties. A supplied ``schedule_time`` is then an
        upper bound instead of a fixed length.
    warm_start : :class:`~b_asic.schedule.Schedule`, optional
        Candidate placement by operation ID. Only feasible candidates are
        hinted to supporting solvers; starts are never fixed by the hint.
        When minimizing time, a feasible candidate also caps the search at
        its schedule time unless a shorter deadline was supplied.
    resource_weight : float, default: 1
        Weight of the sum of peak resource counts per operation type, including I/O.
    read_weight : float, default: 0
        Weight of the peak number of concurrent memory reads. Simultaneous reads
        of the same value count once; direct transfers require no memory read.
    write_weight : float, default: 0
        Weight of the peak number of concurrent memory writes. A produced value
        is written once if any consumer needs it after its production time.
    storage_weight : float, default: 0
        Weight of the peak number of simultaneously stored values. A value is
        stored from production until its last read, including overlapping cyclic
        iterations. All weights must be finite and non-negative. Zero weights
        omit costs not needed for hard bounds. All-zero weights seek
        feasibility unless minimizing time.
    """

    def __init__(
        self,
        solver: pulp.LpSolver | None = None,
        input_times: dict["GraphID", int] | None = None,
        output_delta_times: dict["GraphID", int] | None = None,
        output_times: dict["GraphID", int] | None = None,
        max_time: int | None = None,
        sort_y_location: bool = True,
        *,
        max_resources: dict[str | type[Operation], int] | None = None,
        minimize_schedule_time: bool = False,
        warm_start: "Schedule | None" = None,
        resource_weight: float = 1,
        read_weight: float = 0,
        write_weight: float = 0,
        storage_weight: float = 0,
    ) -> None:
        self._solver = solver
        super().__init__(
            input_times=input_times,
            output_delta_times=output_delta_times,
            output_times=output_times,
            sort_y_location=sort_y_location,
            max_resources=max_resources,
            minimize_schedule_time=minimize_schedule_time,
            warm_start=warm_start,
            resource_weight=resource_weight,
            read_weight=read_weight,
            write_weight=write_weight,
            storage_weight=storage_weight,
        )
        if max_time is not None and (not isinstance(max_time, int) or max_time <= 0):
            raise ValueError("max_time must be a positive integer.")
        self._max_time = max_time

    def _solve_model(
        self,
        schedule: "Schedule",
        ops: list[Operation],
        lower: dict["GraphID", int],
        upper: dict["GraphID", int],
        Ts: int,
        horizon: int,
        *,
        minimize_time: bool = False,
        search_period: bool = False,
    ) -> None:
        # Inspired by K.K. Parhi https://doi.org/10.1109/CICC.1993.590480
        op_types = (
            list({op.type_name() for op in ops})
            if self._resource_weight
            else list(self._max_resources)
        )

        problem = pulp.LpProblem()
        X = {}
        for op in ops:
            op_id = op.graph_id
            times = range(max(0, lower[op_id]), min(horizon, upper[op_id]) + 1)
            if op_id in self._input_times:
                times = [time for time in times if time == self._input_times[op_id]]
            if op_id in self._output_times:
                output_time = self._output_times[op_id]
                times = [
                    time
                    for time in times
                    if (
                        output_time <= Ts
                        and time % Ts == output_time % Ts
                        and (output_time != Ts or time > 0)
                        if schedule.cyclic
                        else time == output_time
                    )
                ]
            if not times:
                raise _ILPInfeasibleError(
                    "Solution could not be found via ILP, use another method."
                )
            X[op] = problem.add_variable_dicts(f"X_{op_id}", times, cat=pulp.LpBinary)
        R_used = problem.add_variable_dicts(
            "R_used", op_types, lowBound=0, cat=pulp.LpInteger
        )

        for name, limit in self._max_resources.items():
            R_used[name].upBound = limit

        # I/O timing constraints already determine resource requirements.
        # Partial timing maps give lower bounds; complete maps give exact
        # counts. Relative output offsets have translation-invariant overlap.
        for io_type, timing_maps in (
            (Input, (self._input_times,)),
            (Output, (self._output_times, self._output_delta_times)),
        ):
            io_ops = [op for op in ops if isinstance(op, io_type)]
            if not io_ops or io_type.type_name() not in R_used:
                continue
            resource = R_used[io_type.type_name()]
            for timings in timing_maps:
                if not timings:
                    continue
                io_occupancy = Counter(
                    (timings[op.graph_id] + offset) % Ts
                    if schedule.cyclic
                    else timings[op.graph_id] + offset
                    for op in io_ops
                    if op.graph_id in timings
                    for offset in range(op.execution_time)
                )
                required = max(io_occupancy.values(), default=0)
                if resource.upBound is not None and required > resource.upBound:
                    raise _ILPInfeasibleError(
                        "Solution could not be found via ILP, use another method."
                    )
                resource.lowBound = max(resource.lowBound or 0, required)
                if all(op.graph_id in timings for op in io_ops):
                    resource.upBound = min(
                        resource.upBound if resource.upBound is not None else required,
                        required,
                    )

        initial_start_times = self._initial_starts(ops, lower, upper)
        initial_values = {
            X[op][time]: int(time == initial_start_times[op.graph_id])
            for op in ops
            for time in X[op]
        }

        objective = self._resource_weight * pulp.lpSum(R_used.values())
        if minimize_time:
            length = problem.add_variable(
                "schedule_time", lowBound=1, upBound=Ts, cat=pulp.LpInteger
            )
            for op in ops:
                problem += (
                    pulp.lpSum(
                        (time + _end_offset(op)) * var for time, var in X[op].items()
                    )
                    <= length
                )
            initial_values[length] = max(
                1, *(initial_start_times[op.graph_id] + _end_offset(op) for op in ops)
            )
            objective += float(self._time_coefficient(ops)) * length

        # (1) - Each operation should have one and only one start time
        for op in ops:
            problem += pulp.lpSum(X[op].values()) == 1

        if self._output_delta_times:
            # Keep the output offsets relative to a movable common origin.
            # Bounds alone do not enforce the relative output times.
            output_origin = problem.add_variable(
                "output_origin", lowBound=0, cat=pulp.LpInteger
            )
            output_id = next(iter(self._output_delta_times))
            initial_values[output_origin] = (
                initial_start_times[output_id] - self._output_delta_times[output_id]
            )
            for output_id, delta_time in self._output_delta_times.items():
                output_op = schedule._sfg.find_by_id(output_id)
                problem += (
                    pulp.lpSum(time * X[output_op][time] for time in X[output_op])
                    == output_origin + delta_time
                )

        # (2) - At most R_used[resource_type] can be used in each time slot for every resource type
        for op_type in op_types:
            occupancy = defaultdict(list)
            for op in ops:
                if op.type_name() != op_type:
                    continue
                for start_time, variable in X[op].items():
                    # Count every occupied slot, including repeated visits if
                    # execution_time exceeds the period. Latency determines
                    # data availability, not resource occupancy.
                    for time, count in _execution_occupancy(
                        start_time, op.execution_time, Ts if schedule.cyclic else None
                    ).items():
                        occupancy[time].append((variable, count))
            for terms in occupancy.values():
                problem += (
                    pulp.lpSum(var * count for var, count in terms) <= R_used[op_type]
                )
            initial_values[R_used[op_type]] = max(
                (
                    sum(initial_values[var] * count for var, count in terms)
                    for terms in occupancy.values()
                ),
                default=0,
            )

        if schedule.cyclic and (self._is_recursive or search_period):
            stages = {
                op: pulp.lpSum(
                    (max(time - 1, 0) // Ts if isinstance(op, Output) else time // Ts)
                    * var
                    for time, var in X[op].items()
                )
                for op in ops
            }
            wrapped = {
                port: pulp.lpSum(
                    int(time % Ts + cast(int, port.latency_offset) > Ts) * var
                    for time, var in X[op].items()
                )
                for op in ops
                for port in op.outputs
            }

        # (3) - Ensure that all timing constraints are met
        for edge in self._connections:
            source_choices = X[edge.source.operation]
            dest_choices = X[edge.destination.operation]
            gap = edge.source_offset - edge.destination_offset - edge.delay_count * Ts
            for cutoff in dest_choices:
                late = [
                    var for time, var in source_choices.items() if time + gap > cutoff
                ]
                if late:
                    problem += (
                        pulp.lpSum(late)
                        + pulp.lpSum(
                            var for time, var in dest_choices.items() if time <= cutoff
                        )
                        <= 1
                    )
            if schedule.cyclic and (self._is_recursive or search_period):
                # Folding a feedback graph must leave every signal lap non-negative.
                problem += (
                    edge.delay_count
                    + stages[edge.destination.operation]
                    - stages[edge.source.operation]
                    - wrapped[edge.source]
                    >= 0
                )

        problem += objective + self._add_ilp_memory_objective(
            problem,
            {op.graph_id: variables for op, variables in X.items()},
            Ts,
            initial_values,
        )

        # Check the candidate against the complete model before passing
        # it to the solver. Fixed output times or additional resource limits
        # may rule it out even when its data dependencies are satisfied.
        warm_start = all(
            (var.lowBound is None or value >= var.lowBound)
            and (var.upBound is None or value <= var.upBound)
            for var, value in initial_values.items()
        )
        if warm_start:
            for constraint in problem.constraints():
                residual = constraint.constant + sum(
                    coefficient * initial_values[var]
                    for var, coefficient in constraint.items()
                )
                if (
                    constraint.sense == pulp.LpConstraintEQ and residual != 0
                ) or residual * constraint.sense < 0:
                    warm_start = False
                    break
        if warm_start:
            for var, value in initial_values.items():
                var.setInitialValue(value)

        stats = _solve_ilp_problem(problem, self._solver, warm_start=warm_start)

        if not stats.has_solution:
            raise ValueError("Solution could not be found via ILP, use another method.")

        for op in ops:
            for time in X[op]:
                if round(pulp.value(X[op][time])) == 1:
                    schedule.start_times[op.graph_id] = time
                    break


class CPScheduler(_OptimizationScheduler):
    """
    Constraint programming scheduler with weighted resource and memory costs.

    By default minimizes the sum of peak resource counts for each operation type,
    including I/O. For cyclic schedules, resource constraints count overlap between
    successive iterations. I/O timing constraints tighten resource bounds, and
    a feasible ASAP schedule is supplied as a warm start when the solver supports
    solution hints.

    Feedback is detected through the SFG's ``is_recursive`` property. Recursive
    graphs use the full scheduling horizon, validate the iteration period bound,
    and preserve dependencies when folding successive iterations. Unless I/O
    limits, fixed outputs or memory costs apply, recursive I/O slack is compacted
    after solving while preserving relative output offsets.

    Parameters
    ----------
    solver : str or :class:`~cpmpy.solvers.solver_interface.SolverInterface`, optional
        CPMpy solver name (default: ``"ortools"``) or a fresh solver instance.
        Constraints and the objective are added to supplied instances in place,
        preserving native solver settings.
    input_times : dict(GraphID, int), optional
        The times when inputs arrive.
    output_delta_times : dict(GraphID, int), optional
        Output offsets relative to a common time chosen by the solver. The
        outputs may move together within the scheduling horizon.
    output_times : dict(GraphID, int), optional
        Exact output times, or phases within the period for cyclic schedules.
        If no schedule time is given, the inferred period includes these times.
    max_time : int, optional
        The time horizon to schedule for in cyclic scheduling. The iteration
        period is specified by the Schedule's ``schedule_time`` parameter.
    sort_y_location : bool, default: True
        If the y-location should be sorted based on start time of operations.
    max_resources : dict, optional
        Hard PE limits by operation class or type name, e.g. ``{Addition: 2,
        "cmul": 1}``. Unlisted types are unrestricted. Limits apply even when
        ``resource_weight=0``. With limits and no schedule time, minimize time.
    minimize_schedule_time : bool, default: False
        Minimize schedule length (iteration period if cyclic), using the
        weighted costs to break ties. A supplied ``schedule_time`` is then an
        upper bound instead of a fixed length.
    warm_start : :class:`~b_asic.schedule.Schedule`, optional
        Candidate placement by operation ID. Only feasible candidates are
        hinted to supporting solvers; starts are never fixed by the hint.
        When minimizing time, a feasible candidate also caps the search at
        its schedule time unless a shorter deadline was supplied.
    resource_weight : float, default: 1
        Weight of the sum of peak resource counts per operation type, including I/O.
    read_weight : float, default: 0
        Weight of the peak number of concurrent memory reads. Simultaneous reads
        of the same value count once; direct transfers require no memory read.
    write_weight : float, default: 0
        Weight of the peak number of concurrent memory writes. A produced value
        is written once if any consumer needs it after its production time.
    storage_weight : float, default: 0
        Weight of the peak number of simultaneously stored values. A value is
        stored from production until its last read, including overlapping cyclic
        iterations. All weights must be finite and non-negative. Zero weights
        omit costs not needed for hard bounds. All-zero weights seek
        feasibility unless minimizing time. Fractional weights are scaled together to integer
        coefficients for CP solvers, preserving their ratios.
    **kwargs : Any
        Options passed to the CPMpy solver's ``solve()`` method, for example
        ``time_limit=60`` or, for OR-Tools, ``num_search_workers=4``.

    Examples
    --------
    Schedule an SFG with a given schedule time:

    .. code-block:: python

        from b_asic import CPScheduler, Schedule

        schedule = Schedule(sfg, CPScheduler(), schedule_time=20)
    """

    def __init__(
        self,
        solver: "str | SolverInterface | None" = None,
        input_times: dict["GraphID", int] | None = None,
        output_delta_times: dict["GraphID", int] | None = None,
        output_times: dict["GraphID", int] | None = None,
        max_time: int | None = None,
        sort_y_location: bool = True,
        *,
        max_resources: dict[str | type[Operation], int] | None = None,
        minimize_schedule_time: bool = False,
        warm_start: "Schedule | None" = None,
        resource_weight: float = 1,
        read_weight: float = 0,
        write_weight: float = 0,
        storage_weight: float = 0,
        **kwargs,
    ) -> None:
        super().__init__(
            input_times=input_times,
            output_delta_times=output_delta_times,
            output_times=output_times,
            sort_y_location=sort_y_location,
            max_resources=max_resources,
            minimize_schedule_time=minimize_schedule_time,
            warm_start=warm_start,
            resource_weight=resource_weight,
            read_weight=read_weight,
            write_weight=write_weight,
            storage_weight=storage_weight,
        )
        if max_time is not None and (not isinstance(max_time, int) or max_time <= 0):
            raise ValueError("max_time must be a positive integer.")
        self._solver = solver
        self._max_time = max_time
        self._solver_options = kwargs

    def _solve_model(
        self,
        schedule: "Schedule",
        ops: list[Operation],
        lower: dict["GraphID", int],
        upper: dict["GraphID", int],
        Ts: int,
        horizon: int,
        *,
        minimize_time: bool = False,
        search_period: bool = False,
    ) -> None:
        import cpmpy as cp  # noqa: PLC0415
        from cpmpy.solvers.solver_interface import SolverInterface  # noqa: PLC0415

        if self._solver is not None and not isinstance(
            self._solver, (str, SolverInterface)
        ):
            raise TypeError("CPScheduler requires a CPMpy solver name or instance")

        model = cp.Model()
        starts = {}
        groups = defaultdict(list)
        for op in ops:
            op_id = op.graph_id
            if lower[op_id] > upper[op_id]:
                raise ValueError(
                    "Solution could not be found via CP, use another method."
                )
            if op.execution_time is None:
                raise ValueError(f"Operation {op_id} has no execution time.")
            starts[op_id] = cp.intvar(lower[op_id], upper[op_id], name=op_id)
            # Include isolated and zero-duration operations in the solver model.
            model += starts[op_id] >= lower[op_id]
            groups[op.type_name()].append(op)

        initial_starts = self._initial_starts(ops, lower, upper)
        initial_values = {
            starts[op_id]: time
            for op_id, time in initial_starts.items()
            if op_id in starts
        }
        for op_id, time in self._input_times.items():
            model += starts[op_id] == time
        if self._output_delta_times:
            output_base = cp.intvar(0, horizon, name="output_base")
            output_id = next(iter(self._output_delta_times))
            initial_values[output_base] = (
                initial_starts[output_id] - self._output_delta_times[output_id]
            )
            for op_id, delta in self._output_delta_times.items():
                model += starts[op_id] == output_base + delta
        for op_id, time in self._output_times.items():
            if schedule.cyclic:
                model += starts[op_id] % Ts == time % Ts
                model += time <= Ts
                if time == Ts:
                    model += starts[op_id] > 0
            else:
                model += starts[op_id] == time

        stages = (
            {
                op.graph_id: (
                    cp.max([starts[op.graph_id] - 1, 0]) // Ts
                    if isinstance(op, Output)
                    else starts[op.graph_id] // Ts
                )
                for op in ops
            }
            if schedule.cyclic
            else {}
        )
        # Follow each input separately: parallel edges may have different delays
        # and different latency offsets even when their source operation agrees.
        for edge in self._connections:
            source_id = edge.source.operation.graph_id
            op_id = edge.destination.operation.graph_id
            model += (
                starts[source_id] + edge.source_offset
                <= starts[op_id] + edge.destination_offset + edge.delay_count * Ts
            )
            if schedule.cyclic:
                source_phase = starts[source_id] - stages[source_id] * Ts
                model += (
                    edge.delay_count
                    + stages[op_id]
                    - stages[source_id]
                    - (source_phase + edge.source_offset > Ts)
                    >= 0
                )

        capacities = []
        for op_type, group in groups.items():
            if not self._resource_weight and op_type not in self._max_resources:
                continue
            capacity_lower = 0
            capacity_upper = sum(
                max(1, math.ceil(op.execution_time / Ts)) for op in group
            )
            if op_type in self._max_resources:
                capacity_upper = min(capacity_upper, self._max_resources[op_type])
            timing_maps = ()
            if isinstance(group[0], Input):
                timing_maps = (self._input_times,)
            elif isinstance(group[0], Output):
                timing_maps = (self._output_times, self._output_delta_times)
            for timings in timing_maps:
                if not timings:
                    continue
                # Relative offsets have translation-invariant overlap. Partial
                # maps bound capacity below; complete maps determine it exactly.
                occupancy = Counter(
                    (timings[op.graph_id] + offset) % Ts
                    if schedule.cyclic
                    else timings[op.graph_id] + offset
                    for op in group
                    if op.graph_id in timings
                    for offset in range(op.execution_time)
                )
                required = max(occupancy.values(), default=0)
                capacity_lower = max(capacity_lower, required)
                if all(op.graph_id in timings for op in group):
                    capacity_upper = min(capacity_upper, required)
            if capacity_lower > capacity_upper:
                raise _CPInfeasibleError(
                    "Solution could not be found via CP, use another method."
                )
            capacity = cp.intvar(
                capacity_lower, capacity_upper, name=f"resources_{op_type}"
            )
            capacities.append(capacity)
            initial_occupancy = Counter(
                (initial_starts[op.graph_id] + offset) % Ts
                if schedule.cyclic
                else initial_starts[op.graph_id] + offset
                for op in group
                for offset in range(op.execution_time)
            )
            initial_values[capacity] = max(initial_occupancy.values(), default=0)
            if schedule.cyclic:
                # Count busy instances from all iterations, including execution
                # intervals that cross the period boundary or span full periods.
                for time in range(Ts):
                    model += (
                        cp.sum(
                            [
                                op.execution_time // Ts
                                + (
                                    (
                                        time
                                        + (horizon // Ts + 1) * Ts
                                        - starts[op.graph_id]
                                    )
                                    % Ts
                                    < op.execution_time % Ts
                                )
                                for op in group
                            ]
                        )
                        <= capacity
                    )
            else:
                busy = [op for op in group if op.execution_time > 0]
                if busy:
                    model += cp.Cumulative(
                        [starts[op.graph_id] for op in busy],
                        [op.execution_time for op in busy],
                        [starts[op.graph_id] + op.execution_time for op in busy],
                        [1] * len(busy),
                        capacity,
                    )
        memory_capacities = self._add_cp_memory_objective(
            model, starts, Ts, initial_starts, initial_values
        )
        weights = [
            Fraction(str(weight))
            for weight in (
                self._resource_weight,
                self._read_weight,
                self._write_weight,
                self._storage_weight,
            )
        ]
        scale = math.lcm(*(weight.denominator for weight in weights))
        objective = cp.sum(
            [int(weights[0] * scale) * capacity for capacity in capacities]
            + [
                int(weight * scale) * memory_capacities[name]
                for name, weight in zip(
                    ("peak_reads", "peak_writes", "total_storage"),
                    weights[1:],
                    strict=True,
                )
                if weight
            ]
        )
        if minimize_time:
            length = cp.intvar(1, Ts, name="schedule_time")
            for op in ops:
                model += starts[op.graph_id] + _end_offset(op) <= length
            initial_values[length] = max(
                1, *(initial_starts[op.graph_id] + _end_offset(op) for op in ops)
            )
            objective += int(self._time_coefficient(ops) * scale) * length
        if minimize_time or any(weights):
            model.minimize(objective)
        if search_period and isinstance(self._solver, SolverInterface):
            # A supplied solver accumulates constraints in place. Probe on a
            # fresh instance so rejected periods cannot poison the final solve.
            _solve_cp_problem(
                cp.Model(model.constraints),
                self._solver.name,
                initial_values=initial_values,
                **self._solver_options,
            )
        _solve_cp_problem(
            model,
            self._solver,
            initial_values=initial_values,
            **self._solver_options,
        )
        for op_id, start in starts.items():
            schedule.start_times[op_id] = int(start.value())
