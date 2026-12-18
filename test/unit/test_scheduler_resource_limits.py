"""Hard resource bounds, shortest schedules and explicit solver hints."""

import pytest

import b_asic.scheduler as scheduler_module
from b_asic import (
    SFG,
    Addition,
    Constant,
    ConstantMultiplication,
    CPScheduler,
    ILPScheduler,
    Input,
    Output,
    Schedule,
)
from test.unit.test_ilp_recursive_schedule import _feedback


@pytest.fixture(params=[CPScheduler, ILPScheduler])
def scheduler_type(request):
    return request.param


def _parallel(count=3, latency=2, duration=2):
    source = Input()
    products = [
        ConstantMultiplication(i + 2, source, latency=latency, execution_time=duration)
        for i in range(count)
    ]
    return SFG(inputs=[source], outputs=[Output(op) for op in products])


@pytest.mark.parametrize("weight", [0, 100])
@pytest.mark.parametrize("cyclic", [False, True])
def test_minimum_length_with_pe_limits(scheduler_type, weight, cyclic):
    graph = _parallel()
    one = Schedule(
        graph,
        scheduler_type(
            max_resources={ConstantMultiplication: 1}, resource_weight=weight
        ),
        cyclic=cyclic,
    )
    assert one.schedule_time == 6
    assert sorted(one.start_times[f"cmul{i}"] for i in range(3)) == [0, 2, 4]
    # The work bound is 3, but three two-cycle executions cannot fit on
    # two PEs in three cycles. A longer solution could use fewer PEs.
    two = Schedule(
        graph,
        scheduler_type(
            max_resources={"cmul": 2},
            minimize_schedule_time=True,
            resource_weight=weight,
            warm_start=one,
        ),
        schedule_time=10,
        cyclic=cyclic,
    )
    assert two.schedule_time == 4
    assert two.get_operations().get_by_type_name("cmul").processing_element_bound() == 2


@pytest.mark.parametrize("cyclic", [False, True])
def test_fixed_length_and_deadline(scheduler_type, cyclic):
    graph = _parallel()
    schedule = Schedule(
        graph,
        scheduler_type(max_resources={"cmul": 1}, resource_weight=0, read_weight=1),
        schedule_time=8,
        cyclic=cyclic,
    )
    assert schedule.schedule_time == 8
    assert (
        schedule.get_operations().get_by_type_name("cmul").processing_element_bound()
        == 1
    )
    for minimize in (False, True):
        with pytest.raises(
            ValueError, match=r"Solution could not be found|No feasible schedule"
        ):
            Schedule(
                graph,
                scheduler_type(
                    max_resources={"cmul": 1},
                    minimize_schedule_time=minimize,
                    resource_weight=0,
                ),
                schedule_time=5,
                cyclic=cyclic,
            )


def test_execution_time_is_not_latency(scheduler_type):
    graph = _parallel(count=1, latency=2, duration=7)
    scheduler = scheduler_type(max_resources={"cmul": 2})
    assert Schedule(graph, scheduler).schedule_time == 2
    assert Schedule(graph, scheduler, cyclic=True).schedule_time == 4


def test_io_only_graph_and_fixed_conflict(scheduler_type):
    source = Input()
    graph = SFG(inputs=[source], outputs=[Output(source), Output(source)])
    result = Schedule(graph, scheduler_type(max_resources={Output: 1}))
    assert result.schedule_time == 1
    assert {result.start_times["out0"], result.start_times["out1"]} == {0, 1}
    with pytest.raises(ValueError, match="Solution could not be found"):
        Schedule(
            graph,
            scheduler_type(
                max_resources={Output: 1},
                output_times={"out0": 1, "out1": 1},
                resource_weight=0,
            ),
        )


def test_cp_instance_does_not_accumulate_failed_periods():
    import cpmpy as cp

    solver = cp.SolverLookup.get("ortools")
    schedule = Schedule(
        _parallel(),
        CPScheduler(solver=solver, max_resources={"cmul": 2}),
        cyclic=True,
    )
    assert schedule.schedule_time == 4
    assert solver.objective_value() == 4


def test_cyclic_search_does_not_treat_timeout_as_infeasible(
    scheduler_type, monkeypatch
):
    calls = []

    def stop(*args, **kwargs):
        calls.append(True)
        raise ValueError("No feasible solution before the solver stopped.")

    monkeypatch.setattr(scheduler_type, "_solve_model", stop)
    with pytest.raises(ValueError, match="solver stopped"):
        Schedule(_parallel(), scheduler_type(max_resources={"cmul": 2}), cyclic=True)
    assert len(calls) == 1


def test_minimum_respects_fixed_and_relative_io(scheduler_type):
    schedule = Schedule(
        _parallel(count=2),
        scheduler_type(
            max_resources={"cmul": 1, Output: 1},
            input_times={"in0": 1},
            output_times={"out0": 5},
            output_delta_times={"out0": 1, "out1": 4},
            storage_weight=0.5,
        ),
    )
    assert schedule.schedule_time == 8
    assert schedule.start_times["out0"] == 5
    assert schedule.start_times["out1"] == 8


def test_recursive_period_can_be_shorter_than_latency(scheduler_type):
    schedule = Schedule(
        _feedback(latency=4, delays=2),
        scheduler_type(max_resources={Addition: 1}, max_time=4),
        cyclic=True,
    )
    assert schedule.schedule_time == 2
    assert min(schedule.laps.values()) >= 0


def test_delayed_memory_cost_uses_minimum_period(scheduler_type):
    schedule = Schedule(
        _feedback(),
        scheduler_type(minimize_schedule_time=True, storage_weight=10),
        schedule_time=8,
    )
    assert schedule.schedule_time == 2
    assert schedule.start_times["out0"] == 2


def test_folded_warm_start_recovers_absolute_times(scheduler_type, monkeypatch):
    source = Input()
    first = ConstantMultiplication(2, source, latency=2, execution_time=1)
    second = ConstantMultiplication(3, first, latency=1, execution_time=1)
    graph = SFG(inputs=[source], outputs=[Output(second)])
    timings = {"input_times": {"in0": 4}, "output_times": {"out0": 2}, "max_time": 10}
    seed = Schedule(graph, scheduler_type(**timings), cyclic=True, schedule_time=5)
    assert seed.start_times["cmul1"] == 1
    scheduler = scheduler_type(**timings, warm_start=seed)
    initial_starts = scheduler._initial_starts
    candidates = []

    def capture(*args):
        candidate = initial_starts(*args)
        candidates.append(candidate)
        return candidate

    monkeypatch.setattr(scheduler, "_initial_starts", capture)
    Schedule(graph, scheduler, cyclic=True, schedule_time=5)
    assert candidates == [{"in0": 4, "cmul0": 4, "cmul1": 6, "out0": 7}]
    assert seed.start_times["cmul1"] == 1


@pytest.mark.parametrize("cyclic", [False, True])
def test_recursive_compaction_preserves_io_limits(scheduler_type, cyclic):
    graph = _feedback()
    source = graph.input_operations[0]
    other = Input()
    graph = SFG(
        inputs=[source, other], outputs=[*graph.output_operations, Output(other)]
    )
    schedule = Schedule(
        graph,
        scheduler_type(max_resources={Input: 1, Output: 1}),
        schedule_time=6,
        cyclic=cyclic,
    )
    assert schedule.start_times["in0"] != schedule.start_times["in1"]
    assert schedule.start_times["out0"] != schedule.start_times["out1"]


def test_constant_postprocessing_preserves_bound(scheduler_type):
    op = Addition(Constant(2), Constant(3), latency=1, execution_time=1)
    graph = SFG(outputs=[Output(op)])
    schedule = Schedule(
        graph, scheduler_type(max_resources={"c": 1}, resource_weight=0)
    )
    assert schedule.schedule_time == 2
    assert schedule.start_times["c0"] != schedule.start_times["c1"]


@pytest.mark.parametrize("valid", [False, True])
def test_warm_start_is_validated_and_not_fixed(scheduler_type, monkeypatch, valid):
    graph = _parallel(count=2, latency=1, duration=1)
    starts = {"in0": 0, "cmul0": 3, "cmul1": 4 if valid else 3, "out0": 5, "out1": 6}
    seed = Schedule(graph, schedule_time=6, start_times=starts.copy(), laps={})
    hints = []
    if scheduler_type is CPScheduler:
        from cpmpy.solvers.ortools import CPM_ortools

        original = CPM_ortools.solution_hint

        def capture(self, variables, values):
            hint = {
                var.name: value for var, value in zip(variables, values, strict=True)
            }
            hints.append((hint["cmul0"], hint["schedule_time"]))
            return original(self, variables, values)

        monkeypatch.setattr(CPM_ortools, "solution_hint", capture)
    else:
        solve = scheduler_module._solve_ilp_problem

        def capture(problem, solver, *, warm_start):
            if warm_start:
                assert problem.valid()
                variables = problem.variablesDict()
                assert variables["X_cmul0_3"].varValue == 1
                hints.append((3, variables["schedule_time"].varValue))
            return solve(problem, solver, warm_start=warm_start)

        monkeypatch.setattr(scheduler_module, "_solve_ilp_problem", capture)
    result = Schedule(
        graph,
        scheduler_type(
            warm_start=seed,
            minimize_schedule_time=True,
            max_resources={"cmul": 1},
            read_weight=2,
            write_weight=3,
            storage_weight=4,
        ),
        schedule_time=8,
    )
    assert hints == ([(3, 6)] if valid else [])
    assert seed.start_times == starts
    assert result.schedule_time == 2


@pytest.mark.parametrize("limits", [{"cmul": 0}, {"cmul": 1.5}, {1: 2}, 1])
def test_invalid_pe_limits(scheduler_type, limits):
    with pytest.raises(ValueError, match="max_resources"):
        scheduler_type(max_resources=limits)


def test_unknown_pe_and_invalid_hint(scheduler_type):
    with pytest.raises(ValueError, match="cannot be found"):
        Schedule(_parallel(), scheduler_type(max_resources={"typo": 1}))
    with pytest.raises(TypeError, match="warm_start"):
        scheduler_type(warm_start={})
