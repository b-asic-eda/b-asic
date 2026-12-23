"""Simplification and propagation of Selects through matching branches."""

from itertools import product

import pytest

from b_asic import (
    SFG,
    ConstantMultiplication,
    Input,
    Multiplication,
    Negation,
    Output,
    Subtraction,
)
from b_asic.comparison_operations import Select
from b_asic.fft_operations import R2Butterfly
from b_asic.simulation import Simulation
from b_asic.special_operations import Delay
from b_asic.utility_operations import Probe, Sink


@pytest.mark.parametrize(
    "operation",
    [Negation, Subtraction, Multiplication, lambda a: ConstantMultiplication(3, a)],
)
def test_select_propagation_matching_operations(operation):
    condition, a, b, c, d = [Input() for _ in range(5)]
    unary = operation is Negation or not isinstance(operation, type)
    left = operation(a) if unary else operation(a, b)
    right = operation(c) if unary else operation(c, d)
    left.name = "shared"
    left.execution_time = 7
    graph = SFG([condition, a, b, c, d], [Output(Select(condition, left, right))])
    original = graph.find_by_name("shared")[0]
    result = graph.select_propagation()
    assert len(result.find_by_type(type(left))) == 1
    assert len(result.find_by_type(Select)) == (1 if unary else 2)
    retained = result.find_by_id(original.graph_id)
    assert retained.name == "shared"
    assert retained.execution_time == 7
    for choice in (0, 1, -2):
        assert result.evaluate(choice, 2, 3, 5, 11) == graph.evaluate(
            choice, 2, 3, 5, 11
        )
    assert len(graph.find_by_type(type(left))) == 2


@pytest.mark.parametrize(
    ("arguments", "count"), [("shared", 1), ("repeated", 1), ("identical", 0)]
)
def test_select_propagation_shares_input_selects(arguments, count):
    condition, a, b, c = [Input() for _ in range(4)]
    left = Multiplication(a, a if arguments == "repeated" else b)
    right = Multiplication(
        a if arguments in ("shared", "identical") else c,
        b if arguments == "identical" else c,
    )
    graph = SFG([condition, a, b, c], [Output(Select(condition, left, right))])
    result = graph.select_propagation()
    assert len(result.find_by_type(Multiplication)) == 1
    assert len(result.find_by_type(Select)) == count
    for choice in (0, 1):
        assert result.evaluate(choice, 2, 3, 5) == graph.evaluate(choice, 2, 3, 5)


@pytest.mark.parametrize(
    "reason", ["type", "parameters", "consumer", "delay", "output_port"]
)
def test_select_propagation_preserves_incompatible_branches(reason):
    condition, a, b = [Input() for _ in range(3)]
    left, right = ConstantMultiplication(2, a), ConstantMultiplication(2, b)
    if reason == "type":
        right = Negation(b)
    elif reason == "parameters":
        right.value = 3
    elif reason == "delay":
        left, right = Delay(a), Delay(b)
    elif reason == "output_port":
        left, right = R2Butterfly(a, b), R2Butterfly(a, b)
    outputs = [
        Output(
            Select(
                condition,
                left.output(0),
                right.output(1 if reason == "output_port" else 0),
            )
        )
    ]
    if reason == "consumer":
        outputs.append(Output(left))
    graph = SFG([condition, a, b], outputs)
    result = graph.select_propagation()
    assert result.operation_counter() == graph.operation_counter()


def test_select_propagation_repeats_through_operation_chain():
    condition, a, b = [Input() for _ in range(3)]
    graph = SFG(
        [condition, a, b],
        [Output(Select(condition, Negation(Negation(a)), Negation(Negation(b))))],
    )
    result = graph.select_propagation()
    assert len(result.find_by_type(Negation)) == 2
    assert len(result.find_by_type(Select)) == 1
    for choice in (0, 1):
        assert result.evaluate(choice, 2, 5) == graph.evaluate(choice, 2, 5)


def test_select_propagation_identical_branch_source():
    condition, a = Input(), Input()
    shared = Negation(a)
    graph = SFG(
        [condition, a], [Output(Select(condition, shared, shared)), Output(shared)]
    )
    result = graph.select_propagation()
    assert not result.find_by_type(Select)
    assert result.evaluate(0, 3) == graph.evaluate(0, 3)


@pytest.mark.parametrize("on_true", [True, False])
def test_repeated_condition_preserves_shared_inner_select(on_true):
    p, a, b, c = inputs = [Input() for _ in range(4)]
    inner = Select(p, a, b, name="inner")
    outer = Select(p, inner, c) if on_true else Select(p, c, inner)
    graph = SFG(inputs, [Output(outer), Output(inner)])

    result = graph.select_propagation()
    retained = result.output_operations[0].input(0).connected_source.operation
    index = 1 if on_true else 2
    assert (
        retained.input(index).connected_source is result.input_operations[index].source
    )
    assert len(result.find_by_type(Select)) == 2
    for choice in (0, 1, -2):
        assert result.evaluate(choice, 3, 5, 7) == graph.evaluate(choice, 3, 5, 7)


def test_repeated_conditions_collapse_both_arms_and_prune_dead_operations():
    p, a, b = inputs = [Input() for _ in range(3)]
    left = Select(p, Select(p, a, Negation(b)), b)
    right = Select(p, b, a)
    graph = SFG(inputs, [Output(Select(p, left, right))])

    result = graph.select_propagation()
    assert not result.find_by_type(Select)
    assert not result.find_by_type(Negation)
    assert result.input_count == 3
    assert result.evaluate(-2, 3, 5) == result.evaluate(0, 3, 5) == 3
    assert len(graph.find_by_type(Select)) == 4
    assert len(graph.find_by_type(Negation)) == 1


def test_repeated_condition_exposes_products_and_keeps_observed_branches():
    p, a, b, c, d = inputs = [Input() for _ in range(5)]
    observed = Negation(a)
    Probe(observed, name="observed")
    Sink(observed)
    inner = Select(p, Multiplication(a, b), observed)
    graph = SFG(inputs, [Output(Select(p, inner, Multiplication(c, d)))])

    result = graph.select_propagation()
    assert len(result.find_by_type(Multiplication)) == 1
    assert len(result.find_by_type(Select)) == 2
    assert len(result.find_by_type(Probe)) == len(result.find_by_type(Sink)) == 1
    assert len(result.find_by_type(Negation)) == 1
    for choice in (0, 1, -2):
        args = choice, 2, 3, 5, 7
        assert result.evaluate(*args) == graph.evaluate(*args)


def test_merge_selects_requires_same_condition_and_ordered_sources():
    p, q, a, b = inputs = [Input() for _ in range(4)]
    graph = SFG(
        inputs,
        [
            Output(Select(p, a, b, name="first")),
            Output(Select(p, a, b, name="second")),
            Output(Select(p, b, a)),
            Output(Select(q, a, b)),
        ],
    )
    result = graph.select_propagation()
    sources = [out.input(0).connected_source for out in result.output_operations]
    assert sources[0] is sources[1]
    assert len(result.find_by_type(Select)) == 3
    assert len(graph.find_by_type(Select)) == 4
    for choices in product((0, 1, -2), repeat=2):
        assert result.evaluate(*choices, 3, 5) == graph.evaluate(*choices, 3, 5)


def test_merge_selects_across_propagated_operations():
    p, q, a, b, c, d = inputs = [Input() for _ in range(6)]
    products = Select(p, a * b, c * d)
    sums = Select(p, a + b, c + d)
    graph = SFG(inputs, [Output(Select(q, products, sums))])

    result = graph.select_propagation()
    assert len(result.find_by_type(Select)) == 3
    assert len(result.find_by_type(Multiplication)) == 1
    assert result.select_propagation().operation_counter() == result.operation_counter()
    for choices in product((0, 1, -2), repeat=2):
        args = *choices, 2, 3, 5, 7
        assert result.evaluate(*args) == graph.evaluate(*args)


def test_selects_with_different_nested_condition_are_not_reordered():
    p, q, a, b = inputs = [Input() for _ in range(4)]
    graph = SFG(inputs, [Output(Select(p, Select(q, a, b), Select(q, b, a)))])
    assert graph.select_propagation().operation_counter() == graph.operation_counter()


def test_select_sharing_distinguishes_output_ports():
    p, a, b = inputs = [Input() for _ in range(3)]
    butterfly = R2Butterfly(a, b)
    graph = SFG(inputs, [Output(Select(p, port, a)) for port in butterfly.outputs])

    result = graph.select_propagation()
    assert len(result.find_by_type(Select)) == 2
    assert result.evaluate(1, 7, 3) == graph.evaluate(1, 7, 3)


def test_repeated_condition_preserves_feedback_state():
    p, a = inputs = [Input(), Input()]
    state = Delay(initial_value=7)
    value = Select(p, Select(p, state, Negation(a)), a)
    state <<= value
    graph = SFG(inputs, [Output(value)])

    result = graph.select_propagation()
    assert len(result.find_by_type(Select)) == 1
    assert not result.find_by_type(Negation)
    for candidate in (graph, result):
        simulation = Simulation(candidate, [[1, 0, -2, 0], [2, 3, 5, 11]])
        simulation.run_for(4)
        assert list(simulation.results["out0"]) == [7, 3, 3, 11]
