"""Operation-level join rules and their application to signal flow graphs."""

import pytest

from b_asic.core_operations import (
    MAD,
    MADS,
    Absolute,
    Addition,
    AddSub,
    ConstantMultiplication,
    Hypot,
    ImaginaryMultiplication,
    LeftShift,
    Multiplication,
    Negation,
    Reciprocal,
    ReciprocalHypot,
    ReciprocalSquareRoot,
    RightShift,
    Shift,
    SquareRoot,
    Subtraction,
)
from b_asic.sfg import SFG
from b_asic.special_arithmetic_operations import AbsNeg
from b_asic.special_operations import Delay, Input, Output


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize(
    ("arithmetic", "options", "expected"),
    [
        (Addition, {}, MAD),
        (Subtraction, {}, MADS),
        (AddSub, {"is_add": True}, MADS),
        (AddSub, {"is_add": False}, MADS),
    ],
)
def test_product_join(index, arithmetic, options, expected):
    a, b, c = Input(), Input(), Input()
    operands = [c]
    operands.insert(index, Multiplication(a, b))
    result = arithmetic(in0=operands[0], in1=operands[1], name="result", **options)
    graph = SFG([a, b, c], Output(result))
    (edge,) = graph.find_joins(Multiplication, other=arithmetic)
    assert edge.destination.index == index
    assert edge is graph.find_joins(arithmetic, "backward")[0]
    for joined in (
        graph.join(edge.source_operation, other=arithmetic),
        graph.join(arithmetic, "backward", other=[Multiplication]),
    ):
        assert not joined.find_by_type(Multiplication)
        assert joined.find_by_type(expected)[0].name == "result"
        assert joined.evaluate(2, 3, 11) == graph.evaluate(2, 3, 11)
    assert graph.find_by_type(Multiplication)


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("arithmetic", [Addition, Subtraction, AddSub])
def test_imaginary_join(index, arithmetic):
    a, b = Input(), Input()
    operands = [a, b]
    operands[index] = ImaginaryMultiplication(operands[index])
    result = arithmetic(
        in0=operands[0],
        in1=operands[1],
        in0_scale=1,
        in1_scale=2,
        out0_scale=1,
    )
    if arithmetic is AddSub:
        result.is_add = False
    graph = SFG([a, b], Output(result))
    joined = graph.join(ImaginaryMultiplication)
    assert not joined.find_by_type(ImaginaryMultiplication)
    assert joined.find_by_type(arithmetic)[0].mul_j
    assert joined.evaluate(3 + 5j, 7 - 2j) == graph.evaluate(3 + 5j, 7 - 2j)


@pytest.mark.parametrize("shift", [RightShift, Shift])
def test_fold_input_and_output_shifts_in_separate_passes(shift):
    a, b = Input(), Input()
    result = AddSub(False, a, shift(2, b), in1_scale=1, out0_scale=1, mul_j=True)
    graph = SFG([a, b], Output(shift(3, result)))
    joined = graph.join(shift, other=AddSub).join(shift, "backward")
    assert not joined.find_by_type(shift)
    (op,) = joined.find_by_type(AddSub)
    assert (op.in0_scale, op.in1_scale, op.out0_scale) == (0, 3, 4)
    assert joined.evaluate(7, 11) == graph.evaluate(7, 11)


def test_left_shift_requires_representable_scale():
    a, b = Input(), Input()
    graph = SFG([a, b], Output(Addition(LeftShift(2, a), b, in0_scale=3)))
    joined = graph.join(LeftShift)
    assert joined.find_by_type(Addition)[0].in0_scale == 1
    assert joined.evaluate(3, 7) == graph.evaluate(3, 7)
    assert LeftShift(2)._join(Addition()) is None
    assert Addition()._join(Shift(-1)) is None


def test_join_shared_producer_preserves_boundary_signals():
    a, b = Input(), Input()
    norm = Hypot(a, b)
    graph = SFG([a, b], [Output(norm), Output(Reciprocal(norm))])
    (producer,) = graph.find_by_type(Hypot)
    producer.input_signals[0].name = "first"
    output = graph.output_operations[1].input_signals[0]
    output.name = "result"
    assert not graph.find_joins(allow_duplication=False)
    assert not graph.join(Hypot, allow_duplication=False).find_by_type(ReciprocalHypot)
    joined = graph.join(producer)
    (copied,) = joined.find_by_type(Hypot)
    (fused,) = joined.find_by_type(ReciprocalHypot)
    assert copied.input_signals[0].name == fused.input_signals[0].name == "first"
    assert copied.input_signals[0].graph_id != fused.input_signals[0].graph_id
    assert joined.find_by_id(output.graph_id).name == "result"
    assert joined.evaluate(3, 4) == [5, 0.2]


def test_two_joinable_edges_to_one_consumer():
    a, b = Input(), Input()
    product = Multiplication(a, b)
    graph = SFG([a, b], Output(Subtraction(product, product)))
    assert len(graph.find_joins()) == 2
    joined = graph.join(Subtraction, "backward")
    assert len(joined.find_by_type(Multiplication)) == 1
    assert len(joined.find_by_type(MADS)) == 1
    assert joined.evaluate(2, 3) == 0


def test_pass_through_and_fanout():
    a = Input()
    negative = Negation(a)
    graph = SFG([a], [Output(Negation(negative)), Output(negative)])
    joined = graph.join(Negation)
    assert len(joined.find_by_type(Negation)) == 1
    assert joined.evaluate(8) == [8, -8]
    a = Input()
    graph = SFG([a], Output(Negation(Negation(a))))
    joined = graph.join(Negation)
    assert not joined.find_by_type(Negation)
    assert joined.evaluate(8) == 8


def test_overlapping_pairs_require_another_pass():
    a = Input()
    graph = SFG(
        [a],
        Output(
            ConstantMultiplication(
                2, ConstantMultiplication(3, ConstantMultiplication(5, a))
            )
        ),
    )
    assert len(graph.find_joins()) == 2
    joined = graph.join(ConstantMultiplication)
    assert len(joined.find_by_type(ConstantMultiplication)) == 2
    final = joined.join(ConstantMultiplication)
    assert final.find_by_type(ConstantMultiplication)[0].value == 30
    assert final.evaluate(7) == 210


def test_unary_joins():
    a = Input()
    graph = SFG([a], [Output(Reciprocal(SquareRoot(a))), Output(Negation(Absolute(a)))])
    joined = graph.join([SquareRoot, Absolute])
    assert joined.find_by_type(ReciprocalSquareRoot)
    assert joined.find_by_type(AbsNeg)
    assert joined.evaluate(4) == pytest.approx(graph.evaluate(4))
    assert joined.evaluate(3 + 4j) == pytest.approx(graph.evaluate(3 + 4j))
    assert SquareRoot(real_valued=False)._join(Reciprocal(real_valued=True)) is None


def test_unsupported_joins_do_not_remove_operations():
    a, b = Input(), Input()
    graph = SFG([a, b], Output(Addition(Multiplication(a, b), b, in0_scale=1)))
    assert not graph.find_joins()
    assert graph.join(Multiplication).evaluate(2, 3) == 6
    with pytest.raises(ValueError, match="No matching join"):
        graph.join(graph.find_by_type(Multiplication)[0])
    with pytest.raises(ValueError, match="Direction"):
        graph.join(Multiplication, "sideways")
    assert Multiplication()._join(Addition(mul_j=True)) is None
    assert Hypot()._join(Reciprocal(), output_index=1) is None
    a = Input()
    graph = SFG([a], Output(Negation(Delay(Negation(a)))))
    assert not graph.find_joins()


def test_invalid_replacement_is_rejected(monkeypatch):
    a = Input()
    graph = SFG([a], Output(Negation(Negation(a))))
    monkeypatch.setattr(Negation, "_join", lambda *args, **kwargs: Negation())
    with pytest.raises(TypeError, match="SFG or None"):
        graph.join(Negation)
    x, y = Input(), Input()
    wrong = SFG([x, y], Output(Addition(x, y)))
    monkeypatch.setattr(Negation, "_join", lambda *args, **kwargs: wrong)
    with pytest.raises(ValueError, match="port counts"):
        graph.join(Negation)
    assert graph.evaluate(7) == 7
