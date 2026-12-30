"""Operation-level rewrites through the public SFG interface."""

import math

import pytest

from b_asic import (
    MAD,
    MADS,
    SFG,
    Absolute,
    Addition,
    AddSub,
    ConditionalSwap,
    Constant,
    ConstantMultiplication,
    Division,
    Input,
    LeftShift,
    Max,
    Min,
    Multiplication,
    Output,
    R2Butterfly,
    Reciprocal,
    ReplaceZero,
    RightShift,
    Rotation,
    SafeReciprocal,
    SafeReciprocalWithIndicator,
    Select,
    Shift,
    SignalType,
    Sink,
    Subtraction,
)


@pytest.mark.parametrize(
    ("substitute", "is_add"), [(Addition, True), (Subtraction, False)]
)
def test_addsub_rewrite_only_matching_mode(substitute, is_add):
    a, b = Input(), Input()
    matching = AddSub(
        is_add,
        a,
        b,
        name="matching",
        latency_offsets={"in0": 0, "in1": 1, "out0": 3},
        execution_time=2,
        mul_j=True,
        in0_scale=1,
        in1_scale=2,
        out0_scale=3,
        signal_type=SignalType.ALGORITHM,
    )
    other = AddSub(not is_add, a, b, name="other", latency=4, execution_time=3)
    graph = SFG([a, b], [Output(matching), Output(other)])
    (original_other,) = graph.find_by_name("other")

    result = graph.rewrite(substitute, AddSub)

    (replacement,) = result.find_by_type(substitute)
    assert replacement.name == matching.name
    assert replacement.latency_offsets == {"in0": 0, "in1": 0, "out0": 1}
    assert replacement.execution_time == 1
    assert replacement.signal_type == matching.signal_type
    (remaining,) = result.find_by_type(AddSub)
    assert remaining.graph_id == original_other.graph_id
    assert remaining.is_add is not is_add
    assert remaining.latency_offsets == other.latency_offsets
    assert remaining.execution_time == other.execution_time
    assert result.evaluate(16, 8) == graph.evaluate(16, 8)
    assert len(graph.find_by_type(AddSub)) == 2


@pytest.mark.parametrize("do_add", [True, False])
def test_mad_rewrite_to_mads(do_add):
    a, b, c = Input(), Input(), Input()
    mad = MAD(a, b, c, name="original", latency=4, execution_time=2, do_add=do_add)
    graph = SFG([a, b, c], [Output(mad)])

    result = graph.rewrite(MADS, MAD)

    assert not result.find_by_type(MAD)
    (replacement,) = result.find_by_type(MADS)
    assert replacement.is_add
    assert replacement.do_addsub is do_add
    assert replacement.name == mad.name
    assert replacement.execution_time == 1
    assert replacement.latency_offsets == {"in0": 0, "in1": 0, "in2": 0, "out0": 1}
    assert result.evaluate(2, -3, 5) == graph.evaluate(2, -3, 5)


@pytest.mark.parametrize(
    ("source", "substitute", "samples"),
    [
        (Rotation(8, 3), ConstantMultiplication, [0, -2, 1 + 4j]),
        (ConstantMultiplication(2 - 3j), Multiplication, [0, -2, 1 + 4j]),
        (Reciprocal(), Division, [0, -2, 1 + 4j]),
        (Reciprocal(real_valued=True), Division, [0, 3j, 2 + 4j]),
        (Absolute(), Select, [-3, 0, 4]),
        (Absolute(), Max, [-3, 0, 4]),
        (Absolute(real_valued=True), Select, [-3 + 4j, 3j]),
        (Absolute(real_valued=True), Max, [-3 + 4j, 3j]),
        (ReplaceZero(2 - 3j), Select, [0, -0.0, 1e-20, 3j, -4]),
        (ReplaceZero(-2, real_valued=True), Select, [0, 3j, 2 + 4j]),
    ],
)
def test_unary_rewrite(source, substitute, samples):
    x = Input()
    source.input(0).connect(x)
    source.name = "original"
    source.execution_time = 2
    source.set_latency_offsets({"in0": 1, "out0": 4})
    graph = SFG([x], [Output(source)])

    result = graph.rewrite(substitute, type(source))

    assert not result.find_by_type(type(source))
    (replacement,) = result.find_by_type(substitute)
    assert replacement.name == source.name
    assert replacement.execution_time == 1
    assert replacement.input_latency_offsets == [0] * replacement.input_count
    assert replacement.output_latency_offsets == [1]
    if substitute is Multiplication:
        assert result.find_by_type(Constant)[0].value == source.value
    if substitute is Division:
        assert replacement.real_valued is source.real_valued
    for sample in samples:
        assert result.evaluate(sample) == graph.evaluate(sample)


@pytest.mark.parametrize("real_valued", [None, False, True])
def test_reciprocal_to_safe_reciprocal(real_valued):
    x = Input()
    reciprocal = Reciprocal(x, name="pivot", real_valued=real_valued)
    graph = SFG(x, [Output(reciprocal), Output(reciprocal)])

    result = graph.rewrite(SafeReciprocal, Reciprocal)

    assert not result.find_by_type(Reciprocal)
    (guard,) = result.find_by_type(SafeReciprocal)
    assert guard.output_count == 1
    assert not result.find_by_type(Sink)
    assert guard.name == reciprocal.name
    assert guard.real_valued is real_valued
    assert result.evaluate(0) == [1, 1]
    assert result.evaluate(2 + 3j) == graph.evaluate(2 + 3j)

    result = result.rewrite(SafeReciprocalWithIndicator, SafeReciprocal)
    assert not result.find_by_type(SafeReciprocal)
    (guard,) = result.find_by_type(SafeReciprocalWithIndicator)
    assert guard.name == reciprocal.name
    assert guard.real_valued is real_valued
    (sink,) = result.find_by_type(Sink)
    assert sink.input(0).connected_source is guard.output(1)
    assert guard.output(1).signal_count == 1
    assert all(
        out.input(0).connected_source is guard.output(0)
        for out in result.output_operations
    )
    assert result.evaluate(2 + 3j) == graph.evaluate(2 + 3j)
    assert result.evaluate(0) == [1, 1]
    assert graph.evaluate(0) == [math.inf, math.inf]


@pytest.mark.parametrize("count", [0, 3])
def test_shift_rewrites(count):
    x = Input()
    graph = SFG([x], [Output(LeftShift(count, x)), Output(RightShift(count, x))])

    result = graph.rewrite(Shift, [LeftShift, RightShift])

    assert [
        out.input(0).connected_source.operation.value
        for out in result.output_operations
    ] == [-count, count]
    assert len(result.find_by_type(Shift)) == 2
    assert result.evaluate(-7) == graph.evaluate(-7)


@pytest.mark.parametrize("operation", [Min, Max])
def test_ordered_select(operation):
    a, b = Input(), Input()
    graph = SFG([a, b], [Output(operation(a, b))])
    result = graph.rewrite(Select, operation)

    assert not result.find_by_type(operation)
    assert len(result.find_by_type(Select)) == 1
    for values in [(1, 4), (4, 1), (-3, -3), (2, math.nan)]:
        assert result.evaluate(*values) == graph.evaluate(*values)
    assert math.isnan(result.evaluate(math.nan, 2))
    assert math.copysign(1, result.evaluate(-0.0, 0.0)) == -1


def test_select_to_conditional_swap():
    p, a, b = Input(), Input(), Input()
    select = Select(p, a, b, name="choice")
    graph = SFG([p, a, b], [Output(select), Output(select)])

    result = graph.rewrite(ConditionalSwap, Select)

    assert not result.find_by_type(Select)
    (swap,) = result.find_by_type(ConditionalSwap)
    assert swap.name == select.name
    (sink,) = result.find_by_type(Sink)
    assert sink.input(0).connected_source is swap.output(0)
    assert all(
        out.input(0).connected_source is swap.output(1)
        for out in result.output_operations
    )
    for condition in (False, True):
        assert result.evaluate(condition, 2, -3) == graph.evaluate(condition, 2, -3)


def test_conditional_swap_to_selects():
    p, a, b = Input(), Input(), Input()
    swap = ConditionalSwap(p, a, b, name="exchange")
    graph = SFG([p, a, b], [Output(port) for port in swap.outputs])

    result = graph.rewrite(Select, ConditionalSwap)

    assert not result.find_by_type(ConditionalSwap)
    selects = result.find_by_type(Select)
    assert len(selects) == 2
    assert all(op.name == swap.name for op in selects)
    for condition in (False, True):
        assert result.evaluate(condition, 2, -3) == graph.evaluate(condition, 2, -3)


def test_butterfly_rewrite():
    a, b = Input(), Input()
    butterfly = R2Butterfly(
        a,
        b,
        name="butterfly",
        execution_time=2,
        latency_offsets={"in0": 0, "in1": 1, "out0": 3, "out1": 4},
    )
    graph = SFG([a, b], [Output(port) for port in butterfly.outputs])

    result = graph.rewrite(AddSub, R2Butterfly)

    assert not result.find_by_type(R2Butterfly)
    assert len(result.find_by_type(AddSub)) == 2
    for index, out in enumerate(result.output_operations):
        op = out.input(0).connected_source.operation
        assert op.is_add == (index == 0)
        assert op.name == butterfly.name
        assert op.execution_time == 1
        assert op.latency_offsets == {"in0": 0, "in1": 0, "out0": 1}
    assert result.evaluate(2 + 3j, 5 - 1j) == [7 + 2j, -3 + 4j]
