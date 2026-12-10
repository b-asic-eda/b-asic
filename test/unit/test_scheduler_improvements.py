"""Regressions for scheduling constraints, reuse, and model construction."""

from collections import Counter

import apytypes as apy
import pytest

import b_asic.scheduler as scheduler_module
from b_asic import SFG, Addition, Constant, ConstantMultiplication, Delay, Input, Output
from b_asic._scheduler_utils import _get_connections
from b_asic.fft_operations import R2Butterfly
from b_asic.schedule import Schedule
from b_asic.scheduler import (
    ALAPScheduler,
    ASAPScheduler,
    CPScheduler,
    ILPScheduler,
    ListScheduler,
    RecursiveListScheduler,
)


def _chain(latency=2, execution_time=1):
    source = Input()
    op = ConstantMultiplication(
        2, source, latency=latency, execution_time=execution_time
    )
    return SFG(inputs=[source], outputs=[Output(op)])


def _scheduler(scheduler_type, **kwargs):
    if issubclass(scheduler_type, ListScheduler):
        return scheduler_type(((1, True),), **kwargs)
    return scheduler_type(**kwargs)


@pytest.mark.parametrize("scheduler_type", [ILPScheduler, CPScheduler])
def test_noncyclic_fixed_output_zero_is_not_the_end_of_the_schedule(scheduler_type):
    with pytest.raises(ValueError, match="Solution could not be found"):
        Schedule(
            _chain(),
            scheduler_type(input_times={"in0": 0}, output_times={"out0": 0}),
            schedule_time=5,
        )


@pytest.mark.parametrize("scheduler_type", [ILPScheduler, CPScheduler])
@pytest.mark.parametrize("cyclic", [False, True])
def test_inferred_schedule_includes_last_anchored_output(scheduler_type, cyclic):
    sources = [Input(), Input()]
    graph = SFG(
        inputs=sources,
        outputs=[
            Output(ConstantMultiplication(2, source, latency=2, execution_time=1))
            for source in sources
        ],
    )
    schedule = Schedule(
        graph,
        scheduler_type(
            output_times={"out0": 8},
            output_delta_times={"out0": 1, "out1": 3},
            max_time=10 if cyclic else None,
        ),
        cyclic=cyclic,
    )
    assert schedule.start_times["out0"] == 8
    assert schedule.schedule_time == (8 if cyclic else 10)
    assert schedule.start_times["out1"] == (2 if cyclic else 10)


@pytest.mark.parametrize("cyclic", [False, True])
def test_write_limit_at_schedule_boundary(cyclic):
    schedule = Schedule(
        _chain(latency=4),
        _scheduler(
            ListScheduler,
            input_times={"in0": 0},
            output_times={"out0": 4},
            max_concurrent_writes=1,
        ),
        schedule_time=4,
        cyclic=cyclic,
    )
    # Writes at 0 and 4 conflict only when the schedule repeats.
    assert schedule.start_times["cmul0"] == (1 if cyclic else 0)
    assert schedule.start_times["out0"] == 4


@pytest.mark.parametrize("scheduler_type", [ILPScheduler, CPScheduler])
@pytest.mark.parametrize("storage_weight", [0, 1])
def test_zero_latency_upper_bound_is_independent_of_objective(
    scheduler_type, storage_weight
):
    schedule = Schedule(
        _chain(latency=0),
        scheduler_type(input_times={"in0": 3}, storage_weight=storage_weight),
        schedule_time=6,
    )
    assert 3 == schedule.start_times["in0"] <= schedule.start_times["cmul0"]
    assert schedule.start_times["cmul0"] <= schedule.start_times["out0"] <= 6


def test_merged_constant_can_feed_two_inputs_with_one_read_port():
    add = Addition(
        Constant(2),
        Constant(2),
        latency_offsets={"in0": 1, "in1": 1, "out0": 2},
        execution_time=1,
    )
    graph = SFG(outputs=[Output(add)])
    scheduler = _scheduler(ListScheduler, max_concurrent_reads=1)
    schedule = Schedule(graph, scheduler, schedule_time=3)
    assert len(schedule.sfg.find_by_type(Constant)) == 1
    assert schedule.forward_slack("c0") == 0


@pytest.mark.parametrize("timing_map", ["output_times", "output_delta_times"])
def test_constants_with_matching_output_times_share_before_scheduling(timing_map):
    graph = SFG(outputs=[Output(Constant(2)), Output(Constant(2))])
    scheduler = _scheduler(
        ListScheduler,
        max_resources={"c": 1, "out": 2},
        **{timing_map: {"out0": 0, "out1": 0}},
    )
    schedule = Schedule(graph, scheduler, schedule_time=1)
    assert len(schedule.sfg.find_by_type(Constant)) == 1
    assert schedule.start_times["out0"] == schedule.start_times["out1"]


@pytest.mark.parametrize("scheduler_type", [ListScheduler, RecursiveListScheduler])
@pytest.mark.parametrize("cyclic", [False, True])
@pytest.mark.parametrize("other", [2, 3])
def test_constant_sharing_precedes_resource_check(scheduler_type, cyclic, other):
    add = Addition(Constant(2), Constant(other), latency=1, execution_time=1)
    graph = SFG(outputs=[Output(add)])
    scheduler = _scheduler(scheduler_type, max_resources={"c": 1})
    if other != 2:
        with pytest.raises(ValueError, match="Amount of resource: c"):
            Schedule(graph, scheduler, schedule_time=1, cyclic=cyclic)
        return
    schedule = Schedule(graph, scheduler, schedule_time=1, cyclic=cyclic)
    assert len(graph.find_by_type(Constant)) == 2
    scheduled_add = schedule.sfg.find_by_type(Addition)[0]
    assert (
        scheduled_add.input(0).connected_source
        is scheduled_add.input(1).connected_source
    )
    assert len(schedule.sfg.find_by_type(Constant)) == 1


@pytest.mark.parametrize(
    "scheduler_type",
    [
        ASAPScheduler,
        ALAPScheduler,
        ListScheduler,
        RecursiveListScheduler,
        ILPScheduler,
        CPScheduler,
    ],
)
def test_constant_fanout_is_split_and_timed_per_input_port(scheduler_type):
    source = Input()
    value = Constant(3)
    product = ConstantMultiplication(2, source, latency=3, execution_time=1)
    first = Addition(
        product,
        value,
        latency_offsets={"in0": 0, "in1": 1, "out0": 2},
        execution_time=1,
    )
    second = Addition(first, value, latency=2, execution_time=1)
    graph = SFG(inputs=[source], outputs=[Output(second)])

    schedule = Schedule(graph, _scheduler(scheduler_type), schedule_time=8)
    assert len(graph.find_by_type(Constant)) == 1
    scheduled = schedule.sfg
    assert len(scheduled.find_by_type(Constant)) == 2
    for add in scheduled.find_by_type(Addition):
        port = add.input(1)
        const = port.connected_source.operation
        assert isinstance(const, Constant)
        assert const.value == 3
        assert (
            schedule.start_times[const.graph_id]
            == schedule.start_times[add.graph_id] + port.latency_offset
        )


@pytest.mark.parametrize("scheduler_type", [ListScheduler, RecursiveListScheduler])
@pytest.mark.parametrize("cyclic", [True, False])
@pytest.mark.parametrize(
    ("equal", "limit", "expected"),
    [
        (True, 1, [5]),
        (False, 1, [3, 5]),
        (False, 2, [5, 5]),
    ],
)
def test_late_constants_respect_resources_and_share_identical_values(
    scheduler_type, cyclic, equal, limit, expected
):
    source = Input()
    product = ConstantMultiplication(2, source, latency=5, execution_time=1)
    adds = [
        Addition(product, Constant(value), latency=1, execution_time=1)
        for value in (3, 3 if equal else 4)
    ]
    graph = SFG(inputs=[source], outputs=[Output(op) for op in adds])
    graph.set_execution_time_of_type(Constant, 2)
    scheduler = _scheduler(
        scheduler_type, max_resources={"c": limit, "add": 2, "out": 2}
    )
    schedule = Schedule(graph, scheduler, cyclic=cyclic, schedule_time=8)
    constants = schedule.sfg.find_by_type(Constant)
    assert sorted(schedule.start_times[op.graph_id] for op in constants) == expected
    assert len(graph.find_by_type(Constant)) == 2  # Do not rewrite the caller's SFG.
    assert sorted(
        add.input(1).connected_source.operation.value
        for add in schedule.sfg.find_by_type(Addition)
    ) == [3, 3 if equal else 4]


@pytest.mark.parametrize(
    "scheduler_type",
    [
        ASAPScheduler,
        ALAPScheduler,
        ListScheduler,
        RecursiveListScheduler,
        ILPScheduler,
        CPScheduler,
    ],
)
def test_split_constant_branches_can_share_a_simultaneous_read(scheduler_type):
    value = Constant(7)
    graph = SFG(
        outputs=[
            Output(
                Addition(
                    value,
                    value,
                    latency_offsets={"in0": 2, "in1": 2, "out0": 3},
                    execution_time=1,
                )
            )
        ]
    )
    schedule = Schedule(graph, _scheduler(scheduler_type), schedule_time=4)
    scheduled = schedule.sfg
    add = scheduled.find_by_type(Addition)[0]
    assert len(scheduled.find_by_type(Constant)) == 1
    assert add.input(0).connected_source is add.input(1).connected_source
    assert schedule.forward_slack(add.input(0).connected_source.operation.graph_id) == 0


@pytest.mark.parametrize(
    "scheduler_type",
    [
        ASAPScheduler,
        ALAPScheduler,
        ListScheduler,
        RecursiveListScheduler,
        ILPScheduler,
        CPScheduler,
    ],
)
def test_constant_at_schedule_boundary_has_no_artificial_lap(scheduler_type):
    graph = SFG(outputs=[Output(Constant(7))])
    schedule = Schedule(
        graph, _scheduler(scheduler_type, output_times={"out0": 6}), schedule_time=6
    )
    assert schedule.start_times["c0"] == 6
    assert schedule.forward_slack("c0") == 0
    assert not any(schedule.laps.values())


@pytest.mark.parametrize("scheduler_type", [ILPScheduler, CPScheduler])
@pytest.mark.parametrize("equal", [False, True])
def test_optimized_constant_peak_is_preserved(scheduler_type, equal):
    add = Addition(
        Constant(2),
        Constant(2 if equal else 3),
        latency_offsets={"in0": 3, "in1": 3, "out0": 4},
        execution_time=1,
    )
    graph = SFG(outputs=[Output(add)])
    schedule = Schedule(
        graph, scheduler_type(output_times={"out0": 8}), schedule_time=8
    )
    starts = sorted(
        schedule.start_times[op.graph_id] for op in schedule.sfg.find_by_type(Constant)
    )
    read = schedule.start_times["add0"] + 3
    assert starts == ([read] if equal else [read - 1, read])


@pytest.mark.parametrize(
    ("values", "reads"),
    [
        ((3, 3), (2, 4)),
        ((apy.fx(3, 3, 2), apy.fx(3, 4, 2)), (4, 4)),
    ],
)
def test_constants_with_different_reads_or_formats_stay_separate(values, reads):
    add = Addition(
        *(Constant(value) for value in values),
        latency_offsets={"in0": reads[0], "in1": reads[1], "out0": 5},
    )
    schedule = Schedule(SFG(outputs=[Output(add)]))
    assert sorted(
        schedule.start_times[op.graph_id] for op in schedule.sfg.find_by_type(Constant)
    ) == list(reads)


def test_cyclic_constant_crosses_scheduling_lap_but_not_explicit_delay():
    source = Input()
    product = ConstantMultiplication(2, source, latency=6, execution_time=1)
    add = Addition(product, Constant(3), latency=1, execution_time=1)
    graph = SFG(inputs=[source], outputs=[Output(add)])
    schedule = Schedule(
        graph, ListScheduler(((1, True),)), schedule_time=4, cyclic=True
    )
    assert schedule.start_times["c0"] == schedule.start_times["add0"] == 2
    assert schedule.forward_slack("c0") == 0

    source = Input()
    graph = SFG(
        inputs=[source],
        outputs=[Output(Addition(source, Delay(Constant(3)), latency=1))],
    )
    schedule = Schedule(graph, ASAPScheduler(), schedule_time=4, cyclic=True)
    assert len(schedule.sfg.find_by_type(Delay)) == 1


def test_constant_fanout_respects_write_port_limit():
    source, value = Input(), Constant(3)
    first = Addition(source, value, latency=2, execution_time=1)
    second = Addition(first, value, latency=1, execution_time=1)
    graph = SFG(inputs=[source], outputs=[Output(second), Output(source)])
    scheduler = ListScheduler(
        ((1, True),),
        input_times={"in0": 3},
        output_times={"out1": 8},
        max_concurrent_writes=1,
    )
    schedule = Schedule(graph, scheduler, schedule_time=10)
    # Each constant copy now reaches its consumer directly; only the input
    # needs a write at time 3.
    constants = schedule.sfg.find_by_type(Constant)
    assert len(constants) == 2
    assert all(schedule.forward_slack(op.graph_id) == 0 for op in constants)
    _, stored = schedule.get_memory_variables().split_on_length()
    assert stored.write_ports_bound() == 1


@pytest.mark.parametrize("scheduler_type", [ListScheduler, RecursiveListScheduler])
@pytest.mark.parametrize("amount", [0, -1])
def test_nonpositive_resource_limits(scheduler_type, amount):
    with pytest.raises(ValueError, match="must be positive"):
        _scheduler(scheduler_type, max_resources={ConstantMultiplication: amount})


def test_cyclic_resource_demand_includes_overlapping_instances():
    sources = [Input(), Input()]
    ops = [
        ConstantMultiplication(2, source, latency=1, execution_time=4)
        for source in sources
    ]
    schedule = Schedule(
        SFG(inputs=sources, outputs=[Output(op) for op in ops]),
        ListScheduler(((1, True),), max_resources={"in": 2, "out": 2, "cmul": 3}),
        schedule_time=3,
        cyclic=True,
    )
    occupancy = Counter(
        (schedule.start_times[op.graph_id] + offset) % 3
        for op in schedule.sfg.operations
        if isinstance(op, ConstantMultiplication)
        for offset in range(op.execution_time)
    )
    assert max(occupancy.values()) == 3
    assert all(
        schedule._execution_times_in_time(ConstantMultiplication, time)
        == occupancy[time]
        for time in range(3)
    )


def test_cyclic_resource_validation_rejects_invalid_provided_placement():
    scheduler = ListScheduler(((1, True),), max_resources={"cmul": 1})
    schedule = Schedule(_chain(latency=1), scheduler, schedule_time=3, cyclic=True)
    schedule._sfg.set_execution_time_of_type(ConstantMultiplication, 4)
    with pytest.raises(ValueError, match="breaches resource constraints"):
        scheduler._validate_constraints()


def test_resource_count_wraps_across_period_boundary():
    schedule = Schedule(
        _chain(latency=1, execution_time=2),
        ListScheduler(((1, True),), input_times={"in0": 2}),
        schedule_time=3,
        cyclic=True,
    )
    assert [
        schedule._execution_times_in_time(ConstantMultiplication, time)
        for time in range(3)
    ] == [1, 0, 1]


def test_fixed_inputs_count_towards_resource_limits():
    sources = [Input(), Input()]
    ops = [
        ConstantMultiplication(2, source, latency=1, execution_time=1)
        for source in sources
    ]
    with pytest.raises(ValueError, match="breaches resource constraints"):
        Schedule(
            SFG(inputs=sources, outputs=[Output(op) for op in ops]),
            ListScheduler(((1, True),), input_times={"in0": 0, "in1": 0}),
            schedule_time=10,
        )


def test_memory_constraints_build_memory_variables_once(monkeypatch):
    original = Schedule.get_memory_variables
    calls = []

    def track(schedule):
        calls.append(schedule)
        return original(schedule)

    monkeypatch.setattr(Schedule, "get_memory_variables", track)
    Schedule(
        _chain(),
        ListScheduler(((1, True),), max_concurrent_reads=2, max_concurrent_writes=2),
        schedule_time=100,
    )
    assert len(calls) == 1


@pytest.mark.parametrize("scheduler_type", [ListScheduler, RecursiveListScheduler])
def test_scheduler_reuse_on_different_operation_types(scheduler_type):
    scheduler = _scheduler(scheduler_type)
    first = Schedule(_chain(), scheduler)
    first_starts = first.start_times.copy()
    sources = [Input(), Input()]
    op = Addition(*sources, latency=1, execution_time=1)
    second = Schedule(SFG(inputs=sources, outputs=[Output(op)]), scheduler)
    assert "add0" in second.start_times
    assert first.start_times == first_starts
    assert scheduler._max_resources == {}


@pytest.mark.parametrize(
    "scheduler_type",
    [ASAPScheduler, ALAPScheduler, ListScheduler, RecursiveListScheduler],
)
def test_timing_configuration_is_copied(scheduler_type):
    inputs = {"in0": 2}
    outputs = {"out0": 8}
    scheduler = _scheduler(scheduler_type, input_times=inputs, output_times=outputs)
    inputs["in0"] = 99
    outputs["out0"] = 99
    schedule = Schedule(_chain(), scheduler, schedule_time=10)
    assert schedule.start_times["in0"] == 2
    assert schedule.start_times["out0"] == 8


@pytest.mark.parametrize(
    "scheduler_type",
    [ASAPScheduler, ALAPScheduler, ListScheduler, RecursiveListScheduler],
)
@pytest.mark.parametrize("period", [None, 10])
def test_fixed_output_times(scheduler_type, period):
    schedule = Schedule(
        _chain(),
        _scheduler(scheduler_type, output_times={"out0": 8}),
        schedule_time=period,
    )
    assert schedule.start_times["out0"] == 8
    assert schedule.schedule_time == (period or 8)


@pytest.mark.parametrize("scheduler_type", [ListScheduler, RecursiveListScheduler])
@pytest.mark.parametrize("output_time", [0, 2, 5])
def test_fixed_output_phase_after_data_crosses_period(scheduler_type, output_time):
    schedule = Schedule(
        _chain(latency=7),
        _scheduler(scheduler_type, output_times={"out0": output_time}),
        schedule_time=5,
        cyclic=True,
    )
    assert schedule.start_times["out0"] % 5 == output_time % 5
    assert schedule.backward_slack("out0") == (output_time - 7) % 5
    assert all(lap >= 0 for lap in schedule.laps.values())


@pytest.mark.parametrize(
    "scheduler_type",
    [ASAPScheduler, ALAPScheduler, ListScheduler, RecursiveListScheduler],
)
@pytest.mark.filterwarnings(
    "ignore:^Two signals connected to the same output port$:UserWarning"
)
def test_fixed_output_relative_group_crosses_period(scheduler_type):
    source = Input()
    op = ConstantMultiplication(2, source, latency=2, execution_time=1)
    schedule = Schedule(
        SFG(inputs=[source], outputs=[Output(op), Output(op)]),
        _scheduler(
            scheduler_type,
            output_times={"out0": 4},
            output_delta_times={"out0": 0, "out1": 3},
        ),
        schedule_time=5,
        cyclic=True,
    )
    assert schedule.start_times["out0"] == 4
    assert schedule.start_times["out1"] == 2
    assert all(lap >= 0 for lap in schedule.laps.values())


@pytest.mark.parametrize(
    "scheduler_type",
    [ASAPScheduler, ALAPScheduler, ListScheduler, RecursiveListScheduler],
)
def test_impossible_fixed_output_time(scheduler_type):
    with pytest.raises(ValueError, match="Cannot place output"):
        Schedule(
            _chain(),
            _scheduler(scheduler_type, output_times={"out0": 1}),
            schedule_time=10,
        )


@pytest.mark.parametrize(
    "scheduler_type",
    [ASAPScheduler, ALAPScheduler, ListScheduler, RecursiveListScheduler],
)
@pytest.mark.filterwarnings(
    "ignore:^Two signals connected to the same output port$:UserWarning"
)
def test_fixed_output_preserves_relative_output_group(scheduler_type):
    source = Input()
    op = ConstantMultiplication(2, source, latency=2, execution_time=1)
    schedule = Schedule(
        SFG(inputs=[source], outputs=[Output(op), Output(op)]),
        _scheduler(
            scheduler_type,
            output_times={"out0": 8},
            output_delta_times={"out0": 0, "out1": 2},
        ),
        schedule_time=12,
    )
    assert schedule.start_times["out0"] == 8
    assert schedule.start_times["out1"] == 10


@pytest.mark.parametrize(
    "scheduler_type",
    [ASAPScheduler, ALAPScheduler, ListScheduler, RecursiveListScheduler],
)
@pytest.mark.filterwarnings(
    "ignore:^Two signals connected to the same output port$:UserWarning"
)
def test_conflicting_output_timing_constraints(scheduler_type):
    source = Input()
    op = ConstantMultiplication(2, source, latency=2, execution_time=1)
    with pytest.raises(ValueError, match="conflict"):
        Schedule(
            SFG(inputs=[source], outputs=[Output(op), Output(op)]),
            _scheduler(
                scheduler_type,
                output_times={"out0": 8, "out1": 9},
                output_delta_times={"out0": 0, "out1": 2},
            ),
            schedule_time=12,
        )


def test_idle_scheduler_jumps_to_data_release(monkeypatch):
    original = ListScheduler._get_priority_table
    calls = []

    def track(self, candidate_ids):
        calls.append(self._current_time)
        return original(self, candidate_ids)

    monkeypatch.setattr(ListScheduler, "_get_priority_table", track)
    schedule = Schedule(_chain(latency=10000), ListScheduler(((1, True),)))
    assert schedule.start_times["out0"] == 10000
    assert len(calls) < 10


def test_idle_scheduler_jumps_to_resource_release(monkeypatch):
    original = ListScheduler._get_priority_table
    calls = []

    def track(self, candidate_ids):
        calls.append(self._current_time)
        return original(self, candidate_ids)

    monkeypatch.setattr(ListScheduler, "_get_priority_table", track)
    sources = [Input(), Input()]
    ops = [
        ConstantMultiplication(2, source, latency=1, execution_time=1000)
        for source in sources
    ]
    schedule = Schedule(
        SFG(inputs=sources, outputs=[Output(op) for op in ops]),
        ListScheduler(((1, True),), max_resources={"in": 2, "out": 2}),
    )
    assert sorted(
        schedule.start_times[op.graph_id]
        for op in schedule.sfg.operations
        if isinstance(op, ConstantMultiplication)
    ) == [0, 1000]
    assert len(calls) < 16


@pytest.mark.parametrize("cyclic", [False, True])
def test_impossible_write_limit_fails_without_looping(monkeypatch, cyclic):
    original = ListScheduler._get_priority_table
    calls = 0

    def guard(self, candidate_ids):
        nonlocal calls
        calls += 1
        assert calls < 30, "Scheduling did not detect impossible constraints"
        return original(self, candidate_ids)

    monkeypatch.setattr(ListScheduler, "_get_priority_table", guard)
    sources = [Input(), Input()]
    op = R2Butterfly(*sources, latency=1, execution_time=1)
    with pytest.raises(ValueError, match="cannot satisfy scheduling constraints"):
        Schedule(
            SFG(inputs=sources, outputs=[Output(op.output(0)), Output(op.output(1))]),
            ListScheduler(((1, True),), max_concurrent_writes=1),
            schedule_time=5 if cyclic else None,
            cyclic=cyclic,
        )


def test_unused_memory_priority_is_not_calculated(monkeypatch):
    def unexpected(*args):
        pytest.fail("Unused memory-read priorities were calculated")

    monkeypatch.setattr(ListScheduler, "_calculate_memory_reads", unexpected)
    Schedule(_chain(), ListScheduler(((1, True),)))


def test_descending_graph_id_priority():
    sources = [Input(), Input()]
    ops = [
        ConstantMultiplication(2, source, latency=1, execution_time=1)
        for source in sources
    ]
    schedule = Schedule(
        SFG(inputs=sources, outputs=[Output(op) for op in ops]),
        ListScheduler(((0, False),)),
    )
    assert schedule.start_times["in1"] == 0
    assert schedule.start_times["in0"] == 1


def test_ilp_creates_only_feasible_start_variables(monkeypatch):
    source = Input()
    op = source
    for _ in range(20):
        op = ConstantMultiplication(2, op, latency=1, execution_time=1)
    solve = scheduler_module._solve_ilp_problem
    counts = []

    def inspect(problem, solver, **kwargs):
        starts = [var for var in problem.variables() if var.name.startswith("X_")]
        counts.append(len(starts))
        assert all(var.upBound != 0 for var in starts)
        return solve(problem, solver, **kwargs)

    monkeypatch.setattr(scheduler_module, "_solve_ilp_problem", inspect)
    schedule = Schedule(
        SFG(inputs=[source], outputs=[Output(op)]), ILPScheduler(), schedule_time=20
    )
    assert counts == [22]
    assert schedule.start_times["out0"] == 20


@pytest.mark.parametrize("scheduler_type", [ILPScheduler, CPScheduler])
def test_parallel_connections_keep_their_individual_delays(scheduler_type):

    source = Input()
    op = Addition(source, Delay(source), latency=2, execution_time=1)
    schedule = Schedule(
        SFG(inputs=[source], outputs=[Output(op)]),
        scheduler_type(input_times={"in0": 3}, output_times={"out0": 5}),
        schedule_time=10,
    )
    assert schedule.start_times["add0"] == 3
    assert all(schedule.backward_slack(op_id) >= 0 for op_id in schedule.start_times)


def test_recursive_list_retiming_preserves_fixed_io():
    source = Input()
    op = Addition(source, None, latency=1, execution_time=1)
    op.input(1).connect(Delay(op))
    schedule = Schedule(
        SFG(inputs=[source], outputs=[Output(op)]),
        RecursiveListScheduler(
            ((1, True),), input_times={"in0": 2}, output_times={"out0": 8}
        ),
    )
    assert schedule.start_times["in0"] == 2
    assert schedule.start_times["out0"] == 8


@pytest.mark.parametrize("scheduler_type", [ILPScheduler, CPScheduler])
def test_optimization_respects_input_port_offset(scheduler_type):

    source = Input()
    op = ConstantMultiplication(
        2, source, latency_offsets={"in0": 2, "out0": 3}, execution_time=1
    )
    schedule = Schedule(
        SFG(inputs=[source], outputs=[Output(op)]),
        scheduler_type(input_times={"in0": 4}, output_times={"out0": 5}),
        schedule_time=8,
    )
    assert schedule.start_times["cmul0"] == 2


def test_connection_preprocessing_rejects_delay_only_feedback():
    delay = Delay()
    delay.input(0).connect(delay)
    with pytest.raises(ValueError, match="delay-only feedback loop"):
        _get_connections([Output(delay)])
