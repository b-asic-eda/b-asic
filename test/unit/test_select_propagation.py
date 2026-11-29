"""Direct propagation of Selects through matching branch operations."""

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
from b_asic.special_operations import Delay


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
    "reason", ["type", "parameters", "consumer", "delay", "output_port", "select"]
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
    elif reason == "select":
        left, right = Select(condition, a, b), Select(condition, b, a)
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
