"""Rate-changing graphs, phase normalization, and native-rate simulation traces."""

import apytypes as apy
import numpy as np
import pytest

from b_asic import (
    SFG,
    Addition,
    Compression,
    Constant,
    Expansion,
    FastSimulation,
    Input,
    Output,
    R2Butterfly,
    Schedule,
    Sink,
)
from b_asic.data_type import DataType, NumRepresentation
from b_asic.save_load_structure import sfg_to_python
from b_asic.sfg_generators import fir
from b_asic.simulation import Simulation
from b_asic.special_operations import Delay


@pytest.mark.parametrize("operation_type", [Expansion, Compression])
@pytest.mark.parametrize("factor", [0, -1])
def test_invalid_factor(operation_type, factor):
    with pytest.raises(ValueError, match="positive"):
        operation_type(factor)


@pytest.mark.parametrize("operation_type", [Expansion, Compression])
@pytest.mark.parametrize("factor", [True, 2.5, "2"])
def test_noninteger_factor(operation_type, factor):
    with pytest.raises(TypeError, match="integer"):
        operation_type(factor)


@pytest.mark.parametrize("operation_type", [Expansion, Compression])
@pytest.mark.parametrize("phase", [-1, 3])
def test_invalid_phase(operation_type, phase):
    with pytest.raises(ValueError, match="phase"):
        operation_type(3, phase=phase)


@pytest.mark.parametrize("operation_type", [Expansion, Compression])
@pytest.mark.parametrize("phase", [True, 0.5])
def test_noninteger_phase(operation_type, phase):
    with pytest.raises(TypeError, match="integer"):
        operation_type(3, phase=phase)


@pytest.mark.parametrize("operation_type", [Expansion, Compression])
def test_operation_copy_and_serialization(operation_type):
    source = Input()
    graph = SFG(source, Output(operation_type(3, source, name="converter", phase=2)))
    copy = graph()
    operation = copy.find_by_name("converter")[0]
    assert operation.factor == 3
    assert operation.phase == 2
    assert operation.input_count == operation.output_count == 1
    namespace = {}
    exec(sfg_to_python(graph), namespace)
    restored = namespace["sfg"].find_by_name("converter")[0]
    assert restored.factor == 3
    assert restored.phase == 2


@pytest.mark.parametrize(("factor", "phase"), [(1, 0), (2, 0), (2, 1), (3, 2)])
def test_expansion(factor, phase):
    source = Input()
    graph = SFG(source, Output(Expansion(factor, source, phase=phase)))
    samples = np.array([1, -2, 3, 4j])
    simulation = Simulation(graph, [samples])
    simulation.run()
    expected = np.zeros(factor * len(samples), dtype=complex)
    expected[phase::factor] = samples
    np.testing.assert_array_equal(simulation.results["out0"], expected)
    np.testing.assert_array_equal(simulation.results["expand0"], expected)
    np.testing.assert_array_equal(simulation.results["in0"], samples)
    assert simulation.input_samples_per_iteration == (1,)
    assert simulation.output_samples_per_iteration == (factor,)
    assert simulation.iteration == len(samples)
    assert simulation.sfg.is_multirate


@pytest.mark.parametrize(("factor", "phase"), [(1, 0), (2, 0), (2, 1), (3, 2)])
def test_native_expansion(factor, phase):
    source = Input()
    graph = SFG(source, Output(Expansion(factor, source, phase=phase)))
    samples = [1, -2, 3, 4j]
    reference = Simulation(graph, [samples])
    simulation = FastSimulation(graph, [samples])

    assert simulation.run() == reference.run()
    assert simulation.input_samples_per_iteration == (1,)
    assert simulation.output_samples_per_iteration == (factor,)
    assert simulation.iteration == len(samples)
    for key in reference.results:
        np.testing.assert_array_equal(simulation.results[key], reference.results[key])


@pytest.mark.parametrize(("factor", "phase"), [(1, 0), (2, 0), (2, 1), (3, 2)])
@pytest.mark.parametrize("simulator", [Simulation, FastSimulation])
def test_compression(simulator, factor, phase):
    source = Input()
    graph = SFG(source, Output(Compression(factor, source, phase=phase)))
    samples = np.arange(6 * factor)
    simulation = simulator(graph, [samples])
    assert simulation.run() == [samples[phase::factor][-1]]
    np.testing.assert_array_equal(simulation.results["out0"], samples[phase::factor])
    np.testing.assert_array_equal(
        simulation.results["compress0"], samples[phase::factor]
    )
    np.testing.assert_array_equal(simulation.results["in0"], samples)
    assert simulation.input_samples_per_iteration == (factor,)
    assert simulation.output_samples_per_iteration == (1,)
    assert simulation.iteration == 6


@pytest.mark.parametrize("simulator", [Simulation, FastSimulation])
def test_rational_conversion(simulator):
    source = Input()
    graph = SFG(source, Output(Compression(3, Expansion(2, source))))
    samples = np.arange(1, 13)
    simulation = simulator(graph, [samples])
    simulation.run()
    expanded = np.zeros(2 * len(samples))
    expanded[::2] = samples
    np.testing.assert_array_equal(simulation.results["out0"], expanded[::3])
    assert simulation.input_samples_per_iteration == (3,)
    assert simulation.output_samples_per_iteration == (2,)


@pytest.mark.parametrize("position", ["before", "after"])
@pytest.mark.parametrize("operation_type", [Expansion, Compression])
@pytest.mark.parametrize("simulator", [Simulation, FastSimulation])
def test_filter_across_rate_change(simulator, position, operation_type):
    source = Input()
    coefficients = np.array([1.0, -2.0, 0.5, 3.0])
    filter_graph = fir(coefficients)
    if position == "before":
        output = operation_type(3, filter_graph(source))
    else:
        output = filter_graph(operation_type(3, source))
    graph = SFG(source, Output(output))
    samples = np.arange(1.0, 19.0)

    def convert(values):
        if operation_type is Compression:
            return values[::3]
        expanded = np.zeros(3 * len(values))
        expanded[::3] = values
        return expanded

    if position == "before":
        expected = convert(np.convolve(samples, coefficients)[: len(samples)])
    else:
        converted = convert(samples)
        expected = np.convolve(converted, coefficients)[: len(converted)]
    simulation = simulator(graph, [samples])
    simulation.run()
    np.testing.assert_allclose(simulation.results["out0"], expected)


@pytest.mark.parametrize("simulator", [Simulation, FastSimulation])
def test_constants_in_multiple_rate_domains(simulator):
    source = Input()
    constant = Constant(1)
    low = Addition(source, constant)
    high = Addition(Expansion(2, source), constant)
    graph = SFG(source, [Output(low), Output(high)])
    simulation = simulator(graph, [[2, 3, 4]])
    simulation.run()
    np.testing.assert_array_equal(simulation.results["out0"], [3, 4, 5])
    np.testing.assert_array_equal(simulation.results["out1"], [3, 1, 4, 1, 5, 1])


@pytest.mark.parametrize("simulator", [Simulation, FastSimulation])
def test_expanded_constant_is_not_folded_to_constant(simulator):
    graph = SFG([], Output(Expansion(3, Constant(5))))
    simulation = simulator(graph.constant_propagation())
    simulation.run_for(2)
    np.testing.assert_array_equal(simulation.results["out0"], [5, 0, 0, 5, 0, 0])


@pytest.mark.parametrize("simulator", [Simulation, FastSimulation])
def test_two_inputs_with_different_rates(simulator):
    high, low = Input(), Input()
    graph = SFG([high, low], Output(Addition(Compression(3, high), low)))
    simulation = simulator(graph, [np.arange(9), [10, 20, 30]])
    simulation.run()
    np.testing.assert_array_equal(simulation.results["out0"], [10, 23, 36])
    assert simulation.input_samples_per_iteration == (3, 1)


@pytest.mark.parametrize("simulator", [Simulation, FastSimulation])
def test_disconnected_components_share_a_common_period(simulator):
    first, second = Input(), Input()
    graph = SFG(
        [first, second],
        [Output(Compression(2, first)), Output(Compression(3, second))],
    )
    samples = np.arange(12)
    simulation = simulator(graph, [samples, samples])
    simulation.run()
    assert simulation.input_samples_per_iteration == (6, 6)
    assert simulation.output_samples_per_iteration == (3, 2)
    np.testing.assert_array_equal(simulation.results["out0"], samples[::2])
    np.testing.assert_array_equal(simulation.results["out1"], samples[::3])


@pytest.mark.parametrize("simulator", [Simulation, FastSimulation])
def test_callables_use_local_sample_index_and_can_be_replaced(simulator):
    source = Input()
    graph = SFG(source, Output(Compression(3, source)))
    indices = []

    def provider(index):
        indices.append(index)
        return index

    simulation = simulator(graph, [provider])
    assert simulation.step() == [0]
    assert simulation.run_for(2) == [6]
    assert indices == list(range(9))
    simulation.set_input(0, lambda index: 10 + index)
    assert simulation.step() == [19]


@pytest.mark.parametrize("simulator", [Simulation, FastSimulation])
def test_nested_graph_and_hierarchical_trace_keys(simulator):
    inner_input = Input()
    inner = SFG(inner_input, Output(Expansion(2, inner_input)))
    outer_input = Input()
    graph = SFG(outer_input, Output(inner(outer_input)))
    simulation = simulator(graph, [[1, 2, 3]])
    simulation.run()
    expected = [1, 0, 2, 0, 3, 0]
    for key in ("out0", "sfg0", "sfg0.expand0", "sfg0.out0"):
        np.testing.assert_array_equal(simulation.results[key], expected)


@pytest.mark.parametrize("simulator", [Simulation, FastSimulation])
def test_multiple_output_operation(simulator):
    first, second = Input(), Input()
    butterfly = R2Butterfly(Expansion(2, first), Expansion(2, second))
    graph = SFG([first, second], [Output(butterfly.output(i)) for i in range(2)])
    simulation = simulator(graph, [[1, 2], [3, 4]])
    simulation.run()
    np.testing.assert_array_equal(simulation.results["out0"], [4, 0, 6, 0])
    np.testing.assert_array_equal(simulation.results["out1"], [-2, 0, -2, 0])


@pytest.mark.parametrize("simulator", [Simulation, FastSimulation])
def test_feedback_through_rate_changes(simulator):
    source = Input()
    delay = Delay()
    total = Addition(source, Compression(2, Expansion(2, delay)))
    delay <<= total
    graph = SFG(source, Output(total))
    simulation = simulator(graph, [[1, 2, 3, 4]])
    simulation.run()
    np.testing.assert_array_equal(simulation.results["out0"], [1, 3, 6, 10])


@pytest.mark.parametrize("simulator", [Simulation, FastSimulation])
def test_rate_mismatch_and_unbalanced_feedback_are_rejected(simulator):
    source = Input()
    graph = SFG(source, Output(Addition(source, Expansion(2, source))))
    with pytest.raises(ValueError, match="Inconsistent sample rates"):
        simulator(graph)
    assert graph.is_multirate
    delay = Delay()
    expanded = Expansion(2, delay)
    delay <<= expanded
    with pytest.raises(ValueError, match="Inconsistent sample rates"):
        SFG([], Output(expanded)).to_single_rate()


def test_normalization_is_independent_and_can_be_scheduled():
    source = Input()
    graph = SFG(source, Output(Compression(3, Addition(source, source, latency=1))))
    normalization = graph.to_single_rate()
    assert graph.is_multirate
    assert not normalization.sfg.is_multirate
    assert normalization.input_samples == (3,)
    assert normalization.output_samples == (1,)
    assert normalization.input_phases == ((0, 0), (0, 1), (0, 2))
    assert normalization.output_phases == ((0, 0),)
    assert len(normalization.sfg.find_by_type(Sink)) >= 2
    Schedule(normalization.sfg.sink_propagation())
    with pytest.raises(ValueError, match="normalized before scheduling"):
        Schedule(graph)


def test_normalized_graph_with_native_simulator():
    source = Input()
    graph = SFG(source, Output(Expansion(2, source)))
    normalization = graph.to_single_rate()
    simulation = FastSimulation(normalization.sfg, [[1, 2, 3]])
    simulation.run()
    phase_outputs = np.column_stack(
        [simulation.results[f"out{i}"] for i in range(normalization.sfg.output_count)]
    )
    np.testing.assert_array_equal(phase_outputs.ravel(), [1, 0, 2, 0, 3, 0])


def test_single_rate_analysis_requires_normalization():
    source = Input()
    graph = SFG(source, Output(Expansion(2, source)))
    with pytest.raises(ValueError, match="single-rate graph"):
        graph.unfold(2)
    with pytest.raises(ValueError, match="single-rate graph"):
        graph.to_ss()


@pytest.mark.parametrize("simulator", [Simulation, FastSimulation])
def test_complete_periods_and_matching_input_durations_required(simulator):
    first, second = Input(), Input()
    graph = SFG([first, second], Output(Addition(Compression(3, first), second)))
    with pytest.raises(ValueError, match="whole simulation periods"):
        simulator(graph, [[1, 2, 3, 4], [1]])
    with pytest.raises(ValueError, match="Inconsistent input length"):
        simulator(graph, [[1, 2, 3, 4, 5, 6], [1]])


@pytest.mark.parametrize("simulator", [Simulation, FastSimulation])
@pytest.mark.parametrize("data_type", [None, DataType(wl=(8, 0))])
def test_replacing_only_finite_input_changes_run_limit(simulator, data_type):
    source = Input()
    sim = simulator(SFG(source, Output(source)), [[1, 2]], data_type=data_type)
    assert sim.step() == [1]
    sim.set_input(0, [10, 20, 30])
    assert sim.run() == [30]
    np.testing.assert_array_equal(sim.results["out0"], [1, 20, 30])

    sim.set_input(0, lambda n: n)
    with pytest.raises(IndexError, match="unlimited"):
        sim.run()
    assert sim.step() == [3]
    sim.set_input(0, [])
    assert sim.run() == []
    assert sim.iteration == 4


@pytest.mark.parametrize("simulator", [Simulation, FastSimulation])
@pytest.mark.parametrize("data_type", [None, DataType(wl=(8, 0))])
def test_replacing_multirate_inputs_is_atomic(simulator, data_type):
    first, second = Input(), Input()
    graph = SFG([first, second], Output(Compression(2, first) + second))
    sim = simulator(graph, [[1, 2, 3, 4], [10, 20]], data_type=data_type)
    with pytest.raises(ValueError, match="Inconsistent input length"):
        sim.set_inputs([[9, 9, 9, 9], [10]])
    assert sim.step() == [11]

    sim.set_inputs([[1, 2, 3, 4, 5, 6], [10, 20, 30]])
    sim.set_inputs([None, 1])
    assert sim.run() == [6]
    assert sim.iteration == 3
    sim.set_input(0, 0)
    with pytest.raises(IndexError, match="unlimited"):
        sim.run()


@pytest.mark.parametrize("simulator", [Simulation, FastSimulation])
def test_incremental_execution_clear_results_and_clear_state(simulator):
    source = Input()
    graph = SFG(source, Output(Compression(2, Delay(source))))
    simulation = simulator(graph, [lambda index: index + 1])
    assert simulation.step(save_results=False) == [0]
    assert not simulation.results
    assert simulation.step() == [2]
    np.testing.assert_array_equal(simulation.results["out0"], [2])
    simulation.clear_results()
    assert not simulation.results
    simulation.clear_state()
    assert simulation.step() == [0]
    assert simulation.run_until(5) == [8]
    np.testing.assert_array_equal(simulation.results["out0"], [0, 6, 8])


@pytest.mark.parametrize("data_type", [None, DataType(wl=(5, 2))])
def test_latest_result_uses_last_saved_sample_at_each_rate(data_type):
    source = Input()
    graph = SFG(source, Output(Compression(2, source)))
    simulation = Simulation(graph, [lambda index: index + 1], data_type=data_type)
    for _ in range(3):
        simulation.step()
    simulation.step(save_results=False)

    assert simulation.latest_result("in0") == 6
    assert simulation.latest_result("out0") == 5
    with pytest.raises(KeyError):
        simulation.latest_result("unknown")

    simulation.clear_results()
    with pytest.raises(KeyError):
        simulation.latest_result("out0")


def test_finite_word_length_expansion():
    source = Input()
    graph = SFG(source, Output(Expansion(2, Delay(source))))
    simulation = Simulation(graph, [[0.25, 0.5, 0.75]], DataType(wl=(2, 4)))
    simulation.run()
    assert [float(value) for value in simulation.results["out0"]] == [
        0,
        0,
        0.25,
        0,
        0.5,
        0,
    ]


@pytest.mark.parametrize("phase", [0, 1])
@pytest.mark.parametrize(
    ("literal", "data_type", "convert"),
    [
        (apy.fx(0.375, 4, 17), DataType(wl=(2, 4)), apy.fx),
        (apy.fp(0.375, 8, 23), DataType(wl=(2, 4)), apy.fx),
        (
            apy.fp(0.375, 8, 23),
            DataType(wl=(5, 10), num_repr=NumRepresentation.FLOATING_POINT),
            apy.fp,
        ),
    ],
)
def test_constant_formats_and_aliased_phase_storage(phase, literal, data_type, convert):
    coefficient = Constant(literal)
    expanded = Expansion(2, coefficient, phase=phase)
    graph = SFG([], [Output(expanded)])
    sim = Simulation(graph, data_type=data_type)
    sim.step()
    sim.run_for(4, save_results=False)
    sim.run_for(3)

    snapshot = sim.results
    expected = [0, 0]
    expected[phase] = 0.375
    assert snapshot["c0"].is_identical(apy.full((4,), literal))
    assert snapshot["out0"].is_identical(convert(expected * 4, *data_type.wl))
    assert sim._traces["out0"] is sim._traces["expand0"]
    snapshot["expand0"][phase] = convert(0, *data_type.wl)
    assert snapshot["out0"].is_identical(sim.results["expand0"])
    sim.clear_results()
    sim.step()
    assert sim.results["out0"].is_identical(convert(expected, *data_type.wl))


def test_primitive_wrapping_and_single_rate_normalization():
    for operation in (Expansion(3), Compression(2)):
        assert operation.to_sfg().flatten(expand=True).is_multirate
        assert operation.split() == [operation]
        with pytest.raises(ValueError, match="stream evaluation"):
            operation.evaluate(1)
    source = Input()
    graph = SFG(source, Output(Delay(source)))
    normalization = graph.to_single_rate()
    assert normalization.input_samples == normalization.output_samples == (1,)
    simulation = Simulation(normalization.sfg, [[1, 2, 3]])
    simulation.run()
    np.testing.assert_array_equal(
        simulation.results[normalization.sfg.output_operations[0].graph_id],
        [0, 1, 2],
    )
