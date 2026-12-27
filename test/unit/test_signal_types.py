"""Logical signal types, comparisons, and independent architecture resources."""

import operator
from unittest.mock import Mock

import apytypes as apy
import numpy as np
import pytest

from b_asic import (
    SFG,
    Addition,
    Comparison,
    ComparisonType,
    Compression,
    Constant,
    ConstantMultiplication,
    Delay,
    Equal,
    FastSimulation,
    GreaterThan,
    GreaterThanOrEqual,
    Input,
    LessThan,
    LessThanOrEqual,
    NotEqual,
    Output,
    Probe,
    Select,
    Signal,
    SignalType,
    Simulation,
    ops,
)
from b_asic.architecture import Architecture, Memory, ProcessingElement
from b_asic.data_type import DataType, NumRepresentation
from b_asic.process import MemoryOutputPort, MemoryVariable, OperatorProcess
from b_asic.resource_assigner import assign_processing_elements_and_memories
from b_asic.resources import ProcessCollection
from b_asic.save_load_structure import sfg_to_python


@pytest.mark.parametrize(
    ("cls", "predicate", "kind"),
    [
        (LessThan, operator.lt, "<"),
        (LessThanOrEqual, operator.le, "<="),
        (GreaterThan, operator.gt, ">"),
        (GreaterThanOrEqual, operator.ge, ">="),
        (Equal, operator.eq, "=="),
        (NotEqual, operator.ne, "!="),
    ],
)
@pytest.mark.parametrize(
    ("a", "b"), [(1, 2), (2, 1), (2, 2), (-3, 0), (float("nan"), 0)]
)
def test_all_comparisons(cls, predicate, kind, a, b):
    for operation in (cls(), Comparison(kind), Comparison(ComparisonType(kind))):
        assert operation.evaluate(a, b) is predicate(a, b)
        assert operation.output(0).signal_type is SignalType.BOOLEAN
        assert operation.copy().evaluate(a, b) is predicate(a, b)
    assert getattr(ops, cls.__name__) is cls


def test_comparison_configuration_and_complex_values():
    comparison = Comparison("<")
    comparison.comparison_type = ">="
    assert comparison.evaluate(2, 1)
    assert comparison.copy().comparison_type is ComparisonType.GREATER_THAN_OR_EQUAL
    with pytest.raises(ValueError, match="invalid"):
        Comparison("invalid")
    with pytest.raises(ValueError, match="fixed"):
        LessThan().comparison_type = ">"
    with pytest.raises(ValueError, match="complex"):
        comparison.evaluate(1j, 2)
    assert Equal().evaluate(1 + 2j, 1 + 2j)
    assert NotEqual().evaluate(1j, 2j)
    assert LessThan().evaluate(1 + 0j, 2 + 0j)


def test_default_and_explicit_types():
    source = Input()
    result = Addition(source, Constant(1))
    assert result.port_types == ((SignalType.ALGORITHM,) * 2, (SignalType.ALGORITHM,))
    source.signal_type = SignalType.INTEGER
    assert result.input(1).signal_type is SignalType.INTEGER
    assert result.output(0).signals == []
    assert source.copy().signal_type is SignalType.INTEGER
    assert Signal().signal_type is None


def _counter():
    source = Input(signal_type=SignalType.ALGORITHM)
    condition = GreaterThan(source, Constant(0))
    state = Delay(initial_value=0)
    count = Addition(state, condition)
    state <<= count
    selected = Select(condition, source, Constant(-1))
    return SFG([source], [Output(count), Output(selected), Output(condition)])


@pytest.mark.parametrize("simulation_type", [Simulation, FastSimulation])
def test_counter_feedback_and_simulation(simulation_type):
    graph = _counter()
    graph.validate_signal_types()
    assert graph.output(0).signal_type is SignalType.INTEGER
    assert graph.output(1).signal_type is SignalType.ALGORITHM
    assert graph.output(2).signal_type is SignalType.BOOLEAN
    assert graph.find_by_type(Delay)[0].input(0).signal_type is SignalType.INTEGER
    simulation = simulation_type(graph, [[2, -2, 3, 0]])
    simulation.run()
    assert list(simulation.results[graph.output_operations[0].graph_id]) == [1, 1, 2, 2]


@pytest.mark.parametrize("simulator", [Simulation, FastSimulation])
@pytest.mark.parametrize(
    "data_type",
    [
        None,
        DataType((2, 4)),
        DataType((5, 6), num_repr=NumRepresentation.FLOATING_POINT),
    ],
)
def test_integer_datapath_is_exact(simulator, data_type):
    source = Input(signal_type=SignalType.INTEGER)
    delayed = Delay(source, initial_value=-3)
    scaled = Addition(source, delayed, in1_scale=1)
    result = ConstantMultiplication(3.0, scaled)
    predicate = GreaterThan(source, delayed)
    graph = SFG([source], [Output(result), Output(predicate), Output(delayed)])
    samples = [1, 2**63 + 1, -(2**80 + 3)]
    sim = simulator(graph, [samples], data_type=data_type)
    for current, previous in zip(samples, [-3, *samples[:-1]], strict=True):
        answer, condition, state = sim.step()
        assert type(answer) is int
        assert answer == 3 * (current + (previous >> 1))
        assert condition == (current > previous)
        assert type(state) is int
        assert state == previous
    traces = sim.results
    assert traces["in0"].dtype == object
    assert list(traces["in0"]) == samples
    assert all(type(sample) is int for sample in traces["out0"])
    sim.clear_state()
    sim.set_input(0, 7)
    assert sim.step(save_results=False) == [15, True, -3]


@pytest.mark.parametrize("simulator", [Simulation, FastSimulation])
def test_integer_counter_is_independent_of_algorithm_word_length(simulator):
    sim = simulator(_counter(), [[0.5] * 5], data_type=DataType((1, 3)))
    assert sim.run() == [5, 0.5, True]
    assert np.issubdtype(sim.results["out0"].dtype, np.integer)
    np.testing.assert_array_equal(sim.results["out0"], [1, 2, 3, 4, 5])


@pytest.mark.parametrize("simulator", [Simulation, FastSimulation])
@pytest.mark.parametrize("data_type", [None, DataType((1, 5))])
def test_boolean_fanout_to_integer_interfaces(simulator, data_type):
    source = Input()
    condition = GreaterThan(source, Constant(0))
    Probe(condition, signal_type=SignalType.INTEGER)
    graph = SFG(
        [source], [Output(condition, signal_type=SignalType.INTEGER), Output(condition)]
    )
    sim = simulator(graph, [[0.5, 0]], data_type=data_type)
    result, condition = sim.run()
    assert type(result) is int
    assert result == 0
    assert condition is False
    for key in ("out0", "probe0"):
        assert np.issubdtype(sim.results[key].dtype, np.integer)
        np.testing.assert_array_equal(sim.results[key], [1, 0])


@pytest.mark.parametrize("simulator", [Simulation, FastSimulation])
def test_fractional_integer_input_is_not_silently_truncated(simulator):
    source = Input(signal_type=SignalType.INTEGER)
    sim = simulator(SFG(source, Output(source)), [lambda _: 1.5])
    with pytest.raises(ValueError, match="integral"):
        sim.step()


@pytest.mark.parametrize("simulator", [Simulation, FastSimulation])
def test_mixed_integer_input_and_boolean_widening(simulator):
    source = Input(signal_type=SignalType.INTEGER)
    flag = Input(signal_type=SignalType.BOOLEAN)
    graph = SFG([source, flag], [Output(source + flag)])
    value = 2**80 + 1
    sim = simulator(
        graph,
        [[apy.fx(value, 83, 4), apy.fp(-5, 6, 8)], [1, False]],
        data_type=DataType((1, 3)),
    )
    assert sim.step() == [value + 1]
    assert sim.step() == [-5]


@pytest.mark.parametrize("simulator", [Simulation, FastSimulation])
@pytest.mark.parametrize("data_type", [None, DataType((2, 4))])
def test_multirate_integer_delay_keeps_all_phases_integer(simulator, data_type):
    source = Input()
    state = Delay(GreaterThan(source, Constant(0)), signal_type=SignalType.INTEGER)
    graph = SFG([source], [Output(Compression(2, source)), Output(state)])
    sim = simulator(graph, [[1, -1, 1, 1]], data_type=data_type)
    assert type(sim.run()[1]) is int
    traces = sim.results
    assert np.issubdtype(traces["out1"].dtype, np.integer)
    np.testing.assert_array_equal(traces["out1"], [0, 1, 0, 1])


@pytest.mark.parametrize(
    "cls", [LessThan, LessThanOrEqual, GreaterThan, GreaterThanOrEqual, Equal, NotEqual]
)
def test_comparison_integer_storage(cls):
    source = Input(signal_type=SignalType.ALGORITHM)
    condition = cls(source, Constant(0))
    stored = Delay(condition, initial_value=0, signal_type=SignalType.INTEGER)
    graph = SFG([source], [Output(stored)])
    assert graph.find_by_type(cls)[0].output(0).signal_type is SignalType.BOOLEAN
    namespace = {}
    exec(sfg_to_python(graph), namespace)
    restored = namespace["prop"]["name"]
    assert restored.output(0).signal_type is SignalType.INTEGER
    assert restored.find_by_type(cls)[0].output(0).signal_type is SignalType.BOOLEAN


@pytest.mark.parametrize("value", [0, 1, -1, 2])
def test_select_integer_nonzero(value):
    source = Input(signal_type=SignalType.INTEGER)
    condition = NotEqual(source, Constant(0))
    graph = SFG([source], [Output(Select(condition, Constant(3), Constant(4)))])
    assert graph.evaluate_outputs([value]) == [3 if value else 4]


@pytest.mark.parametrize("general", [False, True])
def test_serialization_and_nested_interfaces(general):
    source = Input(signal_type=SignalType.INTEGER)
    comparison = (
        Comparison("<=", source, Constant(4))
        if general
        else LessThanOrEqual(source, Constant(4))
    )
    graph = SFG([source], [Output(comparison)])
    namespace = {}
    exec(sfg_to_python(graph), namespace)
    restored = namespace["prop"]["name"]
    assert restored.input(0).signal_type is SignalType.INTEGER
    assert restored.output(0).signal_type is SignalType.BOOLEAN
    assert restored.evaluate_outputs([3]) == [True]
    outer_input = Input(signal_type=SignalType.INTEGER)
    child = restored(outer_input)
    outer = SFG([outer_input], [Output(child)])
    assert outer.output(0).signal_type is SignalType.BOOLEAN
    assert outer().input(0).signal_type is SignalType.INTEGER


def test_reconnection_and_invalid_graphs():
    algorithm = Input(signal_type=SignalType.ALGORITHM)
    integer = Input(signal_type=SignalType.INTEGER)
    result = Addition(algorithm, Constant(1))
    signal = result.input(0).signals[0]
    assert signal.signal_type is SignalType.ALGORITHM
    signal.set_source(integer)
    assert signal.signal_type is SignalType.INTEGER
    result.input(1).signals[0].set_source(algorithm)
    with pytest.raises(TypeError, match="Incompatible signal types"):
        _ = result.output(0).signal_type
    with pytest.raises(TypeError, match="Incompatible signal types"):
        SFG([algorithm, integer], [Output(result)])
    with pytest.raises(TypeError, match="Incompatible signal types"):
        _ = Select(algorithm, Constant(1), Constant(0)).output(0).signal_type


def _typed_schedule():
    sources = [Input(signal_type=kind) for kind in SignalType]
    outputs = [Output(source) for source in sources]
    variables = []
    processes = []
    for index, (source, output) in enumerate(zip(sources, outputs, strict=True)):
        source.graph_id = f"in{index}"
        output.graph_id = f"out{index}"
        variables.append(MemoryVariable(index, source.output(0), {output.input(0): 3}))
        processes.extend(
            [OperatorProcess(index, source), OperatorProcess(index + 3, output)]
        )
    schedule = Mock()
    schedule.get_memory_variables.return_value = ProcessCollection(variables, 8)
    schedule.get_operations.return_value = ProcessCollection(processes, 8)
    return schedule


@pytest.mark.parametrize("ports", [1, 2])
@pytest.mark.parametrize(
    "strategy",
    [
        "left_edge",
        "greedy_graph_color",
        "ilp_graph_color",
        "greedy_min_mux",
        "ilp_min_mux",
        "cp_min_mux",
    ],
)
def test_resource_assignment_separates_types(strategy, ports):

    if ports == 2 and strategy in ("greedy_graph_color", "ilp_graph_color"):
        pytest.skip("Strategy supports only single-port assignment")
    pes, memories, direct = assign_processing_elements_and_memories(
        _typed_schedule(),
        strategy=strategy,
        memory_read_ports=ports,
        memory_write_ports=ports,
        memory_total_ports=2 * ports,
    )
    assert len(pes) == 6
    assert len(memories) == 3
    assert {memory.signal_type for memory in memories} == set(SignalType)
    Architecture(pes, memories, direct_interconnects=direct)


def test_memory_revalidates_disconnected_read_types():
    source = Input(signal_type=SignalType.BOOLEAN)
    destination = Output(signal_type=SignalType.INTEGER)
    variable = MemoryVariable(0, source.output(0), {destination.input(0): 1})
    # Boolean storage may drive an integer input, but not an algorithm input.
    memory = Memory(ProcessCollection([variable], 4))
    destination.signal_type = SignalType.ALGORITHM
    with pytest.raises(TypeError, match="Memory read has incompatible signal types"):
        memory.validate_signal_types()


def test_manual_resources_reject_mixed_types():
    schedule = _typed_schedule()
    variables = schedule.get_memory_variables()
    with pytest.raises(TypeError, match="signal types"):
        Memory(variables)
    sources = [p for p in schedule.get_operations() if isinstance(p.operation, Input)]
    with pytest.raises(TypeError, match="signal types"):
        ProcessingElement(ProcessCollection(sources, 8))
    memory = Memory(ProcessCollection([next(iter(variables))], 8))
    other = next(p for p in variables if p.signal_type != memory.signal_type)
    with pytest.raises(TypeError, match="signal types"):
        memory.add_process(other)


def test_nested_inference_reaches_internal_ports():
    inner_input = Input()
    inner = SFG([inner_input], [Output(Addition(inner_input, Constant(1)))])
    outer_input = Input(signal_type=SignalType.INTEGER)
    child = inner(outer_input)
    outer = SFG([outer_input], [Output(child)])
    nested = outer.find_by_type(SFG)[0]
    assert nested.find_by_type(Addition)[0].output(0).signal_type is SignalType.INTEGER
    assert nested.input_operations[0].output(0).signal_type is SignalType.INTEGER


@pytest.mark.parametrize(
    ("kind", "value"),
    [
        (SignalType.BOOLEAN, 2),
        (SignalType.INTEGER, 0.5),
        (SignalType.INTEGER, 1j),
    ],
)
def test_invalid_typed_literals(kind, value):
    with pytest.raises(TypeError, match="Incompatible signal types"):
        _ = Constant(value, signal_type=kind).output(0).signal_type
    with pytest.raises(TypeError, match="Incompatible signal types"):
        _ = Delay(initial_value=value, signal_type=kind).output(0).signal_type


def test_constant_folding_preserves_boolean_outputs():
    graph = SFG([], [Output(Equal(Constant(1), Constant(1)))])
    folded = graph.constant_propagation()
    assert folded.output(0).signal_type is SignalType.BOOLEAN
    assert folded.evaluate_outputs([]) == [True]


def test_constant_folding_shares_type_resolution_across_a_chain():
    class CountingAddition(Addition):
        visits = 0

        def _signal_type_constraints(self):
            CountingAddition.visits += 1
            return super()._signal_type_constraints()

    length = 20
    value = Constant(0, signal_type=SignalType.INTEGER)
    for _ in range(length):
        value = CountingAddition(value, Constant(1))
    graph = SFG([], [Output(value), Output(Equal(value, Constant(length)))])
    CountingAddition.visits = 0
    folded = graph.constant_propagation()
    # A full graph solve for every fold would visit the chain quadratically.
    assert CountingAddition.visits <= 3 * length
    assert folded.evaluate_outputs([]) == [length, True]
    assert folded.port_types[1] == (SignalType.INTEGER, SignalType.BOOLEAN)
    assert not folded.find_by_type(CountingAddition)
    assert len(graph.find_by_type(CountingAddition)) == length


def test_control_tables_ignore_types_and_encode_predicates():
    first = Comparison("<", latency=1, execution_time=1)
    second = Comparison(">=", latency=1, execution_time=1)
    pe = ProcessingElement(
        ProcessCollection([OperatorProcess(0, first), OperatorProcess(1, second)], 4)
    )
    assert pe.control_table["comparison_type"].values == {0: 0, 1: 3}
    integer = Input(signal_type=SignalType.INTEGER)
    pe = ProcessingElement(ProcessCollection([OperatorProcess(0, integer)], 4))
    assert "signal_type" not in pe.control_table


@pytest.mark.parametrize("strategy", ["fixed", "min_ports"])
def test_memory_chains_and_unfolding_preserve_type(strategy):
    source = Input(signal_type=SignalType.INTEGER)
    destination = Output(source)
    variable = MemoryVariable(0, source.output(0), {destination.input(0): 12})
    variables = ProcessCollection([variable], 4)
    assert all(v.signal_type is SignalType.INTEGER for v in variables.unfold(3))
    chained = variables.split_into_chains(strategy=strategy)
    assert len(chained) > 1
    assert all(v.signal_type is SignalType.INTEGER for v in chained)
    for v in chained:
        if isinstance(v.write_port, MemoryOutputPort):
            assert v.write_port.signal_type is SignalType.INTEGER
