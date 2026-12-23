"""Simplification and propagation of Selects through matching branches."""

import math
from itertools import product

import pytest

from b_asic import (
    MAD,
    MADS,
    SFG,
    Addition,
    AddSub,
    ConstantMultiplication,
    Input,
    Max,
    Min,
    Multiplication,
    Negation,
    Output,
    Subtraction,
)
from b_asic.comparison_operations import Equal, LessThan, Select
from b_asic.fft_operations import R2Butterfly
from b_asic.simulation import Simulation
from b_asic.special_operations import Delay
from b_asic.utility_operations import Probe, Sink
from b_asic.wdf_operations import SymmetricTwoportAdaptor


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
    ("operation", "count"),
    [
        (Multiplication, 1),
        (Addition, 1),
        (lambda a, b: AddSub(True, a, b), 1),
        (Equal, 1),
        (Subtraction, 2),
        (lambda a, b: AddSub(False, a, b), 2),
        (lambda a, b: Addition(a, b, in0_scale=1), 2),
        (lambda a, b: Addition(a, b, mul_j=True), 2),
        (LessThan, 2),
        (lambda a, b: SymmetricTwoportAdaptor(0, a, b).output(0), 2),
    ],
)
def test_select_propagation_crossed_operand(operation, count):
    p, a, b, x = inputs = [Input() for _ in range(4)]
    graph = SFG(inputs, [Output(Select(p, operation(a, x), operation(x, b)))])
    result = graph.select_propagation()
    assert len(result.find_by_type(Select)) == count
    for choice in (0, 1, -2):
        args = choice, 2, 3, 5
        assert result.evaluate(*args) == graph.evaluate(*args)


def test_swapped_products_need_no_select():
    p, a, b = inputs = [Input() for _ in range(3)]
    graph = SFG(inputs, [Output(Select(p, a * b, b * a))])
    result = graph.select_propagation()
    assert not result.find_by_type(Select)
    assert len(result.find_by_type(Multiplication)) == 1
    assert len(graph.find_by_type(Multiplication)) == 2
    assert result.evaluate(0, 2, 3) == result.evaluate(1, 2, 3) == 6


@pytest.mark.parametrize("operation", [MAD, lambda a, b, c: MADS(False, c, a, b)])
def test_select_propagation_swaps_only_multiplicands(operation):
    p, a, b, x, y = inputs = [Input() for _ in range(5)]
    graph = SFG(inputs, [Output(Select(p, operation(a, x, y), operation(x, b, y)))])
    result = graph.select_propagation()
    assert len(result.find_by_type(Select)) == 1
    for choice in (0, 1):
        args = choice, 2, 3, 5, 7
        assert result.evaluate(*args) == graph.evaluate(*args)


def test_select_alignment_counts_repeated_pairs_once():
    p, a, b, c, d = inputs = [Input() for _ in range(5)]
    graph = SFG(inputs, [Output(Select(p, MAD(a, b, a), MAD(c, d, d)))])
    result = graph.select_propagation()
    mad = result.find_by_type(MAD)[0]
    assert len(result.find_by_type(Select)) == 2
    assert mad.input(0).connected_source is mad.input(2).connected_source
    for choice in (0, 1):
        args = choice, 2, 3, 5, 7
        assert result.evaluate(*args) == graph.evaluate(*args)


def test_select_alignment_rechecks_parameters_after_swap():
    class SwappableScaledAddition(Addition):
        is_swappable = True

        def swap_io(self, force=False):
            super().swap_io(force)
            self.in0_scale, self.in1_scale = self.in1_scale, self.in0_scale

    p, a, b = inputs = [Input() for _ in range(3)]
    left = SwappableScaledAddition(a, b, in0_scale=1)
    right = SwappableScaledAddition(b, a, in0_scale=1)
    graph = SFG(inputs, [Output(Select(p, left, right))])
    result = graph.select_propagation()
    assert len(result.find_by_type(Select)) == 2
    for choice in (0, 1):
        assert result.evaluate(choice, 2, 6) == graph.evaluate(choice, 2, 6)


def test_select_alignment_reuses_existing_ordered_pair():
    p, a, b, c, d = inputs = [Input() for _ in range(5)]
    graph = SFG(inputs, [Output(Select(p, a * b, c * d)), Output(Select(p, a, d))])
    result = graph.select_propagation()
    assert len(result.find_by_type(Select)) == 2
    mul = result.find_by_type(Multiplication)[0]
    assert (
        mul.input(0).connected_source
        is result.output_operations[1].input(0).connected_source
    )
    for choice in (0, 1):
        args = choice, 2, 3, 5, 7
        assert result.evaluate(*args) == graph.evaluate(*args)


def test_select_alignment_keeps_input_order_on_ties():
    p, a, b, c, d = inputs = [Input() for _ in range(5)]
    graph = SFG(inputs, [Output(Select(p, a * b, c * d))])
    result = graph.select_propagation()
    mul = result.find_by_type(Multiplication)[0]
    for i, port in enumerate(mul.inputs):
        mux = port.connected_source.operation
        assert mux.input(1).connected_source is result.input_operations[i + 1].source
        assert mux.input(2).connected_source is result.input_operations[i + 3].source


@pytest.mark.parametrize("depth", [0, 3])
def test_select_alignment_looks_through_matching_predecessors(depth):
    p, a, b, c, d, e, f, g, h = inputs = [Input() for _ in range(9)]

    def wrap(value):
        for _ in range(depth):
            value = Negation(value)
        return value

    left = wrap(a * b) + wrap(c - d)
    right = wrap(e - f) + wrap(g * h)
    graph = SFG(inputs, [Output(Select(p, left, right))])
    result = graph.select_propagation()
    for operation in (Addition, Multiplication, Subtraction):
        assert len(result.find_by_type(operation)) == 1
        assert len(graph.find_by_type(operation)) == 2
    assert len(result.find_by_type(Negation)) == 2 * depth
    assert len(result.find_by_type(Select)) == 4
    assert result.select_propagation().operation_counter() == result.operation_counter()
    for choice in (0, 1, -2):
        args = choice, 2, 3, 5, 7, 11, 13, 17, 19
        assert result.evaluate(*args) == graph.evaluate(*args)


def test_select_alignment_breaks_arithmetic_tie_by_upstream_select_count():
    p, a, b, c, d, e, f = inputs = [Input() for _ in range(7)]
    graph = SFG(inputs, [Output(Select(p, a * b + c * d, c * e + a * f))])

    result = graph.select_propagation()
    assert len(result.find_by_type(Multiplication)) == 2
    assert len(result.find_by_type(Select)) == 2
    for choice in (0, 1):
        args = choice, 2, 3, 5, 7, 11, 13
        assert result.evaluate(*args) == graph.evaluate(*args)


def test_select_lookahead_counts_shared_boundary_select_once():
    p, a, b, c, d, e, f = inputs = [Input() for _ in range(7)]
    graph = SFG(inputs, [Output(Select(p, (a - b) + (c - a), (d - e) + (e - f)))])

    result = graph.select_propagation()
    # Crossing the two subtractions lets both use Select(p, a, e).
    assert len(result.find_by_type(Subtraction)) == 2
    assert len(result.find_by_type(Select)) == 3
    for choice in (0, 1):
        args = choice, 2, 3, 5, 7, 11, 13
        assert result.evaluate(*args) == graph.evaluate(*args)


@pytest.mark.parametrize("barrier", ["fanout", "delay", "parameters"])
def test_select_lookahead_does_not_credit_blocked_merges(barrier):
    p, a, b, c, d = inputs = [Input() for _ in range(5)]
    if barrier == "delay":
        x, y = Delay(a), Delay(b)
    elif barrier == "parameters":
        x, y = ConstantMultiplication(2, a), ConstantMultiplication(3, b)
    else:
        x, y = Negation(a), Negation(b)
    outputs = [Output(Select(p, x + c, d + y))]
    if barrier == "fanout":
        outputs.append(Output(x))
    graph = SFG(inputs, outputs)
    result = graph.select_propagation()

    # Neither order saves another operation. Keep the original pairing (x, d).
    add = result.find_by_type(Addition)[0]
    mux = add.input(0).connected_source.operation
    assert mux.input(2).connected_source is result.input_operations[4].source
    for choice in (0, 1):
        args = choice, 2, 3, 5, 7
        assert result.evaluate(*args) == graph.evaluate(*args)


@pytest.mark.parametrize("operation", [Min, Max])
def test_select_alignment_preserves_first_operand_for_unordered_values(operation):
    p, a, b = inputs = [Input() for _ in range(3)]
    graph = SFG(inputs, [Output(Select(p, operation(a, b), operation(b, a)))])
    result = graph.select_propagation()
    assert math.isnan(result.evaluate(0, 2, math.nan))
    assert result.evaluate(1, 2, math.nan) == 2
    assert math.copysign(1, result.evaluate(0, 0.0, -0.0)) == -1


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


def test_predicate_exchange_shares_arithmetic_and_input_selects():
    p, q, a, b, c, d = inputs = [Input() for _ in range(6)]
    left = Select(q, a * b, a + b)
    right = Select(q, c * d, c + d)
    root = Select(p, left, right, name="result", execution_time=3)
    graph = SFG(inputs, [Output(root)])

    result = graph.select_propagation()
    assert len(result.find_by_type(Select)) == 3
    for operation in (Addition, Multiplication):
        assert len(result.find_by_type(operation)) == 1
        assert len(graph.find_by_type(operation)) == 2
    original = graph.find_by_name("result")[0]
    retained = result.find_by_id(original.graph_id)
    assert retained.name == "result"
    assert retained.execution_time == 3
    assert retained.input(0).connected_source is result.input_operations[1].source
    assert original.input(0).connected_source is graph.input_operations[0].source
    assert result.select_propagation().operation_counter() == result.operation_counter()
    for choices in product((0, 1, -2), repeat=2):
        args = *choices, 2, 3, 5, 7
        assert result.evaluate(*args) == graph.evaluate(*args)


def test_predicate_exchange_compares_both_cleaned_orders_before_merging():
    p, q, a, b, c, d, e, f = inputs = [Input() for _ in range(8)]
    # Both orders merge one product. Only the exchange pairs a*b with a*f,
    # saving one more Select. Merging a*b with c*d first loses that option.
    left = Select(q, a * b, c * d)
    right = Select(q, a * f, e + f)
    graph = SFG(inputs, [Output(Select(p, left, right))])
    result = graph.select_propagation()
    assert len(result.find_by_type(Multiplication)) == 2
    assert len(result.find_by_type(Select)) == 3
    for choices in product((0, 1), repeat=2):
        args = *choices, 2, 3, 5, 7, 11, 13
        assert result.evaluate(*args) == graph.evaluate(*args)


def test_predicate_exchange_after_propagation_can_trade_selects_for_arithmetic():
    p, q, a, b, c, d, e, f, g, h = inputs = [Input() for _ in range(10)]
    left = Negation(Select(q, a * b, c + d))
    right = Negation(Select(q, e * f, g + h))
    graph = SFG(inputs, [Output(Select(p, left, right))])

    result = graph.select_propagation()
    assert len(result.find_by_type(Negation)) == 1
    assert len(result.find_by_type(Multiplication)) == 1
    assert len(result.find_by_type(Addition)) == 1
    assert len(result.find_by_type(Select)) == 5
    for choices in product((0, 1), repeat=2):
        args = *choices, 2, 3, 5, 7, 11, 13, 17, 19
        assert result.evaluate(*args) == graph.evaluate(*args)


def test_predicate_exchange_reuses_existing_select_and_preserves_shared_child():
    p, q, a, b, c = inputs = [Input() for _ in range(5)]
    shared = Select(q, a, b)
    root = Select(p, shared, Select(q, a, c))
    graph = SFG(inputs, [Output(root), Output(shared), Output(Select(p, b, c))])

    result = graph.select_propagation()
    assert len(result.find_by_type(Select)) == 3
    for choices in product((0, 1, -2), repeat=2):
        args = *choices, 2, 3, 5
        assert result.evaluate(*args) == graph.evaluate(*args)


def test_predicate_exchange_rejects_extra_selects_for_shared_children():
    p, q, a, b, c, d = inputs = [Input() for _ in range(6)]
    left = Select(q, a * b, a + b)
    right = Select(q, c * d, c + d)
    graph = SFG(inputs, [Output(Select(p, left, right)), Output(left), Output(right)])
    result = graph.select_propagation()
    assert result.operation_counter() == graph.operation_counter()
    for choices in product((0, 1), repeat=2):
        args = *choices, 2, 3, 5, 7
        assert result.evaluate(*args) == graph.evaluate(*args)


def test_predicate_exchange_keeps_order_on_ties():
    p, q, a, b = inputs = [Input() for _ in range(4)]
    graph = SFG(inputs, [Output(Select(p, Select(q, a, b), Select(q, b, a)))])
    result = graph.select_propagation()
    assert result.operation_counter() == graph.operation_counter()
    root = result.output_operations[0].input(0).connected_source.operation
    assert root.input(0).connected_source is result.input_operations[0].source


def test_predicate_exchange_requires_same_inner_predicate():
    p, q, r, a, b, c, d = inputs = [Input() for _ in range(7)]
    left = Select(q, a * b, a + b)
    right = Select(r, c * d, c + d)
    graph = SFG(inputs, [Output(Select(p, left, right))])
    result = graph.select_propagation()
    assert result.operation_counter() == graph.operation_counter()
    for choices in product((0, 1), repeat=3):
        args = *choices, 2, 3, 5, 7
        assert result.evaluate(*args) == graph.evaluate(*args)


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
