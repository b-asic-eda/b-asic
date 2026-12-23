"""Special arithmetic operations and shared processing elements."""

import math

import pytest

from b_asic import (
    SFG,
    AbsNeg,
    AbsNegMode,
    Absolute,
    Input,
    Negation,
    OperatorProcess,
    Output,
    ProcessCollection,
    ProcessingElement,
    SignalType,
)


@pytest.mark.parametrize(
    ("mode", "positive", "negative", "complex_result", "zero_sign"),
    [
        (AbsNegMode.NEG, -3, 3, 3 - 4j, -1),
        (AbsNegMode.ABS, 3, 3, 5, 1),
        (AbsNegMode.NEGABS, -3, -3, -5, -1),
    ],
)
def test_absneg_modes(mode, positive, negative, complex_result, zero_sign):
    x = Input()
    op = AbsNeg(mode, x)
    assert op.mode is mode
    assert op.is_linear == (mode is AbsNegMode.NEG)
    assert op.evaluate_output(0, [3]) == positive
    assert op.evaluate_output(0, [-3]) == negative
    assert math.copysign(1, op.evaluate(0.0)) == zero_sign
    graph = SFG(x, Output(op))
    assert graph.evaluate(-3 + 4j) == complex_result
    assert graph.complex_to_real().evaluate(-3, 4) == [
        complex_result.real,
        complex_result.imag,
    ]
    assert AbsNeg(mode, real_valued=True).evaluate(-3 + 4j) == negative


def test_absneg_mode_parameter():
    op = AbsNeg()
    assert op.mode is AbsNegMode.ABS
    assert AbsNeg("neg").mode is AbsNegMode.NEG
    op.mode = "negabs"
    assert op.copy().mode is AbsNegMode.NEGABS
    with pytest.raises(ValueError, match="AbsNegMode"):
        op.mode = "invalid"
    assert op.mode is AbsNegMode.NEGABS


def test_absneg_rewrite_shares_processing_element():
    x = Input()
    graph = SFG(
        x,
        [
            Output(Negation(x, name="negative")),
            Output(Absolute(x, name="magnitude")),
            Output(Absolute(x, name="real", real_valued=True)),
        ],
    )
    result = graph.rewrite(AbsNeg, [Negation, Absolute])
    assert result.evaluate(-3 + 4j) == graph.evaluate(-3 + 4j) == [3 - 4j, 5, 3]
    assert not result.find_by_type(Negation)
    assert not result.find_by_type(Absolute)
    operations = {op.name: op for op in result.find_by_type(AbsNeg)}
    assert operations["negative"].mode is AbsNegMode.NEG
    assert operations["magnitude"].mode is AbsNegMode.ABS
    assert operations["real"].real_valued
    result.set_latency_of_type(AbsNeg, 1)
    result.set_execution_time_of_type(AbsNeg, 1)
    pe = ProcessingElement(
        ProcessCollection(
            [
                OperatorProcess(0, operations["negative"]),
                OperatorProcess(1, operations["magnitude"]),
            ],
            schedule_time=2,
        )
    )
    assert pe.control_table["mode"].values == {0: 0, 1: 1}


def test_absneg_rewrite_preserves_integer_type():
    x = Input()
    graph = SFG(x, Output(Negation(x, signal_type=SignalType.INTEGER)))
    result = graph.rewrite(AbsNeg, Negation)
    (op,) = result.find_by_type(AbsNeg)
    assert op.signal_type == SignalType.INTEGER
    assert result.evaluate(7) == -7
