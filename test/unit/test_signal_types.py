"""Logical signal types, comparisons, and independent architecture resources."""

import operator
from unittest.mock import Mock

import pytest

from b_asic import (
    SFG,
    Addition,
    Comparison,
    ComparisonType,
    Constant,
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
    Select,
    Signal,
    SignalType,
    Simulation,
    ops,
)
from b_asic.architecture import Architecture, Memory, ProcessingElement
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
def test_select_integer_condition(value):
    condition = Input(signal_type=SignalType.INTEGER)
    graph = SFG([condition], [Output(Select(condition, Constant(3), Constant(4)))])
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
    if strategy == "cp_min_mux":
        pytest.importorskip("cpmpy", exc_type=ImportError)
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
