"""Constant and sink propagation for both forms of Givens rotation."""

import pytest

from b_asic.core_operations import (
    Addition,
    Constant,
    ConstantGivensRotation,
    ConstantMultiplication,
    GivensRotation,
    Multiplication,
    Negation,
    Subtraction,
)
from b_asic.sfg import SFG
from b_asic.special_operations import Input, Output
from b_asic.utility_operations import DontCare, Sink


def test_constant_coefficients():
    x, y = Input(), Input()
    rotation = GivensRotation(x, y, Constant(2), Constant(-3), name="plane")
    graph = SFG([x, y], [Output(port) for port in rotation.outputs])
    simplified = graph.constant_propagation(GivensRotation)
    (fixed,) = simplified.find_by_type(ConstantGivensRotation)
    assert fixed.value == (2, -3)
    assert fixed.name == "plane"
    assert not simplified.find_by_type(Constant)
    assert simplified.evaluate(4, 5) == [-7, 22]
    assert graph.constant_propagation(decompose=False).find_by_type(GivensRotation)
    assert graph.find_by_type(GivensRotation)


def test_complex_coefficients_are_not_cast_to_real():
    x, y = Input(), Input()
    rotation = GivensRotation(x, y, Constant(1j), Constant(-2))
    graph = SFG([x, y], [Output(port) for port in rotation.outputs])
    result = graph.constant_propagation()
    assert result.find_by_type(GivensRotation)
    assert result.evaluate(3, 4) == [-8 + 3j, 6 + 4j]


def test_sink_and_zero_coefficient_preserve_shared_input():
    x, y = Input(), Input()
    rotation = GivensRotation(x, y, Constant(0), Constant(-1))
    Sink(rotation.output(0))
    graph = SFG([x, y], [Output(rotation.output(1)), Output(y)])
    result = graph.sink_propagation(decompose=False)
    assert not result.find_by_type(GivensRotation)
    assert not result.find_by_type(Negation)
    assert not result.find_by_type(Sink)
    assert result.evaluate(3, 4) == [3, 4]


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize(
    ("coefficients", "negations", "multipliers"),
    [
        ((1, 0), 0, 0),
        ((-1, 0), 2, 0),
        ((0, 1), 1, 0),
        ((0, -1), 1, 0),
        ((0, 0), 0, 0),
        ((2, 0), 0, 2),
        ((0, 3), 0, 2),
    ],
)
def test_zero_coefficient(fixed, coefficients, negations, multipliers):
    x, y = Input(), Input()
    rotation = (
        ConstantGivensRotation(coefficients, x, y)
        if fixed
        else GivensRotation(x, y, *map(Constant, coefficients))
    )
    graph = SFG([x, y], [Output(port) for port in rotation.outputs])
    result = graph.constant_propagation(type(rotation))
    assert not result.find_by_type(GivensRotation)
    assert not result.find_by_type(ConstantGivensRotation)
    assert len(result.find_by_type(Negation)) == negations
    assert len(result.find_by_type(ConstantMultiplication)) == multipliers
    assert result.evaluate(2 + 1j, 3) == graph.evaluate(2 + 1j, 3)
    if not negations and not multipliers:
        assert not graph.constant_propagation(decompose=False).find_by_type(
            type(rotation)
        )


@pytest.mark.parametrize(
    ("fixed", "zero"),
    [(False, i) for i in range(4)] + [(True, i) for i in range(2)],
)
def test_zero_operand(fixed, zero):
    inputs = [Input() for _ in range(1 if fixed else 3)]
    sources = inputs.copy()
    sources.insert(zero, Constant(0))
    rotation = (
        ConstantGivensRotation((2, -3), *sources) if fixed else GivensRotation(*sources)
    )
    graph = SFG(inputs, [Output(port) for port in rotation.outputs])
    result = graph.constant_propagation()
    assert not result.find_by_type(type(rotation))
    assert not result.find_by_type(Addition)
    assert not result.find_by_type(Subtraction)
    assert (
        len(result.find_by_type(ConstantMultiplication if fixed else Multiplication))
        == 2
    )
    values = [3 + 4j, -2, 7][: len(inputs)]
    assert result.evaluate_outputs(values) == graph.evaluate_outputs(values)


@pytest.mark.parametrize("fixed", [False, True])
def test_all_constant(fixed):
    x, y = Constant(3), Constant(4)
    rotation = (
        ConstantGivensRotation((2, -1), x, y)
        if fixed
        else GivensRotation(x, y, Constant(2), Constant(-1))
    )
    graph = SFG([], [Output(port) for port in rotation.outputs])
    result = graph.constant_propagation(decompose=False)
    assert len(result.find_by_type(Constant)) == 2
    assert result.evaluate_outputs([]) == [2, 11]


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("kept", [0, 1])
@pytest.mark.parametrize("explicit", [False, True])
def test_single_live_row(fixed, kept, explicit):
    inputs = [Input() for _ in range(2 if fixed else 4)]
    rotation = (
        ConstantGivensRotation((2, -3), *inputs) if fixed else GivensRotation(*inputs)
    )
    if explicit:
        Sink(rotation.output(1 - kept))
    Sink(rotation.output(kept))
    graph = SFG(inputs, [Output(rotation.output(kept))])
    result = graph.sink_propagation()
    assert not result.find_by_type(type(rotation))
    assert not result.find_by_type(DontCare)
    assert len(result.find_by_type(Addition)) == (kept == 0)
    assert len(result.find_by_type(Subtraction)) == (kept == 1)
    assert (
        len(result.find_by_type(ConstantMultiplication if fixed else Multiplication))
        == 2
    )
    values = [3 + 4j, -2, 2, -3][: len(inputs)]
    assert result.evaluate_outputs(values) == graph.evaluate_outputs(values)
    assert graph.sink_propagation(decompose=False).find_by_type(type(rotation))


@pytest.mark.parametrize("fixed", [False, True])
def test_both_rows_live_or_unused(fixed):
    inputs = [Input() for _ in range(2 if fixed else 4)]
    rotation = (
        ConstantGivensRotation((2, -3), *inputs) if fixed else GivensRotation(*inputs)
    )
    for port in rotation.outputs:
        Sink(port)
    result = SFG(inputs, []).sink_propagation(decompose=False)
    assert not result.find_by_type(type(rotation))
    assert len(result.find_by_type(Sink)) == len(inputs)
    graph = SFG(inputs, [Output(port) for port in rotation.outputs])
    assert graph.sink_propagation().find_by_type(type(rotation))
    assert graph.constant_propagation().find_by_type(type(rotation))
