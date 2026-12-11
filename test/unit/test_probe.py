"""Named observations through simulation, graph transforms, and scheduling."""

from copy import deepcopy

import numpy as np
import pytest

from b_asic import (
    SFG,
    Addition,
    ALAPScheduler,
    ASAPScheduler,
    Compression,
    Constant,
    ConstantMultiplication,
    CPScheduler,
    Delay,
    Expansion,
    FastSimulation,
    ILPScheduler,
    Input,
    LeastSlackTimeScheduler,
    Multiplication,
    Negation,
    Output,
    Probe,
    R2Butterfly,
    Schedule,
    SignalType,
    Simulation,
    Sink,
)
from b_asic.data_type import DataType, NumRepresentation
from b_asic.save_load_structure import sfg_to_python


@pytest.fixture(params=[Simulation, FastSimulation])
def simulator(request):
    return request.param


def test_probe_interface():
    probe = Probe(name="observed")
    assert probe.input_count == 1
    assert probe.output_count == 0
    assert probe.latency == 0
    assert probe.execution_time == 0
    assert probe.type_name() == "probe"
    assert probe.key(0, "probe0") == "probe0"
    with pytest.raises(IndexError, match="index 0"):
        probe.key(1)
    with pytest.raises(TypeError, match="without evaluating"):
        probe.evaluate(1)
    assert repr(probe) == "Probe(name='observed')"
    assert probe.get_plot_coordinates()[0]
    assert probe.get_input_coordinates() == ((0, 0.5),)
    assert probe.get_output_coordinates() == ()


def test_probe_multioutput_and_duplicate_names(simulator):
    x, y = Input(), Input()
    butterfly = R2Butterfly(x, y)
    Probe(butterfly.output(0), name="branch")
    Probe(butterfly.output(1), name="branch")
    graph = SFG([x, y], [Output(butterfly.output(0))])
    simulation = simulator(graph, [[3, 5, 1 + 2j], [1, 2, 3 - 4j]])
    simulation.run()

    keys = graph.find_result_keys_by_name("branch")
    assert len(set(keys)) == 2
    traces = [simulation.results[key] for key in keys]
    assert any(np.array_equal(trace, [4, 7, 4 - 2j]) for trace in traces)
    assert any(np.array_equal(trace, [2, 3, -2 + 6j]) for trace in traces)
    np.testing.assert_array_equal(simulation.results["out0"], [4, 7, 4 - 2j])
    simulation.clear_results()
    assert not simulation.results


def test_probe_only_branch_and_feedback(simulator):
    source = Input()
    state = Delay(initial_value=7)
    state <<= Addition(state, source)
    Probe(state, name="state")
    Probe(Addition(state, Constant(10)), name="debug")
    graph = SFG(source, Output(source))
    simulation = simulator(graph, [[1, 2, 3]])
    simulation.run()

    (state_key,) = graph.find_result_keys_by_name("state")
    (debug_key,) = graph.find_result_keys_by_name("debug")
    np.testing.assert_array_equal(simulation.results[state_key], [7, 8, 10])
    np.testing.assert_array_equal(simulation.results[debug_key], [17, 18, 20])
    np.testing.assert_array_equal(simulation.results["out0"], [1, 2, 3])


def test_probe_without_graph_outputs(simulator):
    source = Input()
    Probe(Negation(source), name="only")
    graph = SFG([source], [])
    simulation = simulator(graph, [[1, 2]])
    assert list(simulation.run()) == []
    (key,) = graph.find_result_keys_by_name("only")
    np.testing.assert_array_equal(simulation.results[key], [-1, -2])


def test_nested_probes_and_lookup(simulator):
    source = Input()
    value = Negation(source)
    Probe(value, name="internal")
    child = SFG(source, Output(value))
    outer_input = Input()
    first = child(outer_input)
    second = child(first)
    graph = SFG(outer_input, Output(second))
    assert graph.find_result_keys_by_name("internal") == []
    keys = graph.find_result_keys_by_name("internal", recursive=True)
    assert len(set(keys)) == 2
    simulation = simulator(graph, [[1, 2]])
    simulation.run()

    traces = [simulation.results[key] for key in keys]
    assert any(np.array_equal(trace, [-1, -2]) for trace in traces)
    assert any(np.array_equal(trace, [1, 2]) for trace in traces)
    np.testing.assert_array_equal(simulation.results["out0"], [1, 2])
    assert not graph.without_probes().has_probes


@pytest.mark.parametrize(
    "copy_graph",
    [
        lambda g: g(),
        lambda g: g.copy(),
        deepcopy,
        lambda g: g.flatten(),
        lambda g: g.flatten(expand=True),
    ],
)
def test_copy_retains_disconnected_observed_branch(copy_graph, simulator):
    source = Input()
    observed = Multiplication(source, Constant(0))
    Probe(observed, name="zero")
    graph = SFG(source, Output(source)).constant_propagation()
    copied = copy_graph(graph)
    (key,) = copied.find_result_keys_by_name("zero")
    simulation = simulator(copied, [[2, 5]])
    simulation.run()
    np.testing.assert_array_equal(simulation.results[key], [0, 0])


@pytest.mark.parametrize(
    "transform",
    [
        lambda g: g.constant_propagation(),
        lambda g: g.sink_propagation(),
        lambda g: g.negation_propagation(),
    ],
)
def test_transform_preserves_observed_only_branch(transform, simulator):
    source = Input()
    observed = Negation(Negation(ConstantMultiplication(1, source)))
    Probe(observed, name="value")
    graph = transform(SFG(source, Output(source)))
    (key,) = graph.find_result_keys_by_name("value")
    simulation = simulator(graph, [[2, -3]])
    simulation.run()
    np.testing.assert_array_equal(simulation.results[key], [2, -3])


def test_finite_arithmetic_probe_alias():
    source = Input()
    value = Addition(source, source)
    Probe(value, name="fixed")
    graph = SFG(source, Output(value))
    simulation = Simulation(graph, [[0.3, -0.3]], data_type=DataType(wl=(2, 3)))
    simulation.run()
    (key,) = graph.find_result_keys_by_name("fixed")
    assert simulation.results[key].is_identical(simulation.results["out0"])


@pytest.mark.parametrize("representation", list(NumRepresentation))
def test_finite_arithmetic_complex_conversion_probe(representation):
    source = Input()
    value = ConstantMultiplication(1 + 2j, source)
    Probe(value, name="complex_fixed")
    graph = SFG(source, Output(value)).complex_to_real()
    data_type = DataType(
        wl=(3, 5) if representation == NumRepresentation.FIXED_POINT else (5, 10),
        num_repr=representation,
    )
    simulation = Simulation(graph, [[0.25], [0.125]], data_type=data_type)
    simulation.run()
    (key,) = graph.find_result_keys_by_name("complex_fixed")
    np.testing.assert_array_equal(np.asarray(simulation.results[key]), [0 + 0.625j])


@pytest.mark.parametrize("split_io", [False, True])
def test_complex_conversion_retains_complex_probe(split_io, simulator):
    source = Input()
    value = Multiplication(source, Constant(1 + 2j))
    Probe(value, name="complex")
    graph = SFG(source, Output(value)).complex_to_real(split_io=split_io)
    (key,) = graph.find_result_keys_by_name("complex")
    inputs = [[2, -1], [3, 4]] if split_io else [[2 + 3j, -1 + 4j]]
    simulation = simulator(graph, inputs)
    simulation.run()
    np.testing.assert_array_equal(simulation.results[key], [-4 + 7j, -9 + 2j])
    assert not graph.without_probes().has_probes


def test_multirate_probes_record_native_rates():
    source = Input()
    expanded = Expansion(2, source)
    compressed = Compression(2, expanded)
    Probe(source, name="slow")
    Probe(expanded, name="fast")
    graph = SFG(source, Output(compressed))
    simulation = Simulation(graph, [[3, 5]])
    simulation.run()
    (slow,) = graph.find_result_keys_by_name("slow")
    (fast,) = graph.find_result_keys_by_name("fast")
    np.testing.assert_array_equal(simulation.results[slow], [3, 5])
    np.testing.assert_array_equal(simulation.results[fast], [3, 0, 5, 0])


@pytest.mark.parametrize(
    "scheduler",
    [ASAPScheduler, ALAPScheduler, LeastSlackTimeScheduler, ILPScheduler, CPScheduler],
)
def test_scheduling_ignores_probes_and_debug_computations(scheduler):
    source = Input()
    value = ConstantMultiplication(2, source, latency=2, execution_time=1)
    Probe(value, name="used")
    # No timing metadata: this branch must never reach the scheduler.
    Probe(Multiplication(value, Constant(3)), name="debug")
    graph = SFG(source, Output(value))
    schedule = Schedule(graph, scheduler())
    assert schedule.schedule_time == 2
    assert not schedule.sfg.has_probes
    assert not schedule.sfg.find_by_type(Multiplication)
    assert graph.has_probes
    assert len(graph.find_by_type(Probe)) == 2
    assert all(
        process.operation.type_name() != "probe"
        for process in schedule.get_operations()
    )


def test_strip_preserves_unused_interface_and_multioutput():
    source, unused = Input(), Input()
    butterfly = R2Butterfly(source, source)
    Probe(butterfly.output(1), name="unused_output")
    Probe(unused, name="unused_input")
    graph = SFG([source, unused], Output(butterfly.output(0)))
    stripped = graph.without_probes()
    assert stripped.input_count == 2
    assert stripped.output_count == 1
    assert len(stripped.find_by_type(Sink)) == 2
    assert stripped.evaluate(3, 7) == 6
    assert graph.has_probes


@pytest.mark.parametrize("disconnected", [False, True])
def test_save_load_probe(disconnected):
    source = Input()
    probe = Probe(Constant(3) if disconnected else source, name="saved")
    graph = SFG(source, Output(source), probes=[probe])
    namespace = {}
    exec(sfg_to_python(graph), namespace)
    restored = namespace["prop"]["name"]
    assert restored.find_result_keys_by_name("saved")


def test_explicit_probe_root_without_interface(simulator):
    graph = SFG(probes=Probe(Constant(3), name="standalone"))
    simulation = simulator(graph)
    assert list(simulation.run_for(2)) == []
    (key,) = graph.find_result_keys_by_name("standalone")
    np.testing.assert_array_equal(simulation.results[key], [3, 3])


def test_only_probe_branch_is_multirate():
    source = Input()
    Probe(Expansion(2, source), name="debug_rate")
    value = ConstantMultiplication(2, source, latency=1, execution_time=1)
    graph = SFG(source, Output(value))
    assert graph.is_multirate
    schedule = Schedule(graph)
    assert not schedule.sfg.is_multirate


@pytest.mark.parametrize(
    "transform",
    [
        lambda g: g.constant_propagation(),
        lambda g: g.sink_propagation(),
        lambda g: g.negation_propagation(),
    ],
)
@pytest.mark.parametrize("with_output", [False, True])
def test_nested_observation_is_not_discarded(transform, with_output, simulator):
    inner_input = Input()
    observed = Negation(inner_input)
    Probe(observed, name="nested")
    child = SFG(inner_input, Output(observed) if with_output else [])
    source = Input()
    child_op = child(ConstantMultiplication(0, source))
    if with_output:
        Sink(child_op)
    graph = transform(SFG(source, Output(source)))
    (key,) = graph.find_result_keys_by_name("nested", recursive=True)
    simulation = simulator(graph, [[3, 5]])
    simulation.run()
    np.testing.assert_array_equal(simulation.results[key], [0, 0])


def test_boolean_probe_does_not_constrain_signal_type():
    source = Input(signal_type=SignalType.BOOLEAN)
    Probe(source, name="flag")
    graph = SFG(source, Output(source, signal_type=SignalType.BOOLEAN))
    (probe,) = graph.find_by_type(Probe)
    assert graph.validate_signal_types()[probe.input(0)] == SignalType.BOOLEAN


def test_direct_sfg_evaluation_records_probe():
    source = Input()
    Probe(Negation(source), name="direct")
    graph = SFG(source, Output(source))
    results = {}
    assert graph.evaluate_output(0, [3], results=results) == 3
    (key,) = graph.find_result_keys_by_name("direct")
    assert results[key] == -3


def test_direct_input_output_with_probe_has_unique_topological_nodes():
    source = Input()
    Probe(source, name="input")
    graph = SFG(source, Output(source))
    assert len(graph.operations) == 3
    assert len(list(graph.get_operations_topological_order())) == 3
    assert graph.is_linear


def test_disabled_result_saving(simulator):
    source = Input()
    Probe(source, name="unsaved")
    graph = SFG(source, Output(source))
    simulation = simulator(graph, [[1, 2]])
    simulation.run(save_results=False)
    assert not simulation.results
