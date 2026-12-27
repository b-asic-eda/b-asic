"""Special arithmetic operations and shared processing elements."""

import math

import apytypes as apy
import numpy as np
import pytest

from b_asic import (
    SFG,
    AbsNeg,
    AbsNegMode,
    Absolute,
    Addition,
    AddSub,
    AddSubMinMax,
    AddSubMinMaxMode,
    ConditionalNegation,
    Constant,
    ConstantSelect,
    ConstantSemiSelect,
    CopySign,
    Equal,
    FastSimulation,
    GreaterThan,
    Input,
    JacobiParameters,
    JacobiPivot,
    JacobiPivotParams,
    LessThan,
    Max,
    Min,
    Multiplication,
    Negation,
    OperatorProcess,
    Output,
    ProcessCollection,
    ProcessingElement,
    Reciprocal,
    ReplaceZero,
    ReplaceZeroWithIndicator,
    SafeReciprocal,
    SafeReciprocalWithIndicator,
    Select,
    SignalType,
    Simulation,
    Subtraction,
)
from b_asic.data_type import DataType


@pytest.mark.parametrize(
    "kind", [ReplaceZeroWithIndicator, SafeReciprocalWithIndicator]
)
@pytest.mark.parametrize("real_valued", [None, True])
def test_zero_guard(kind, real_valued):
    source = Input()
    op = kind(source, real_valued=real_valued, latency=3, latency_offsets={"out1": 1})
    assert (op.input_count, op.output_count) == (1, 2)
    assert not op.is_linear
    copied = op.copy()
    assert copied.real_valued is real_valued
    assert [port.latency_offset for port in copied.outputs] == [3, 1]
    graph = SFG(source, [Output(port) for port in op.outputs])
    expanded = graph.expand(kind)
    if kind is SafeReciprocalWithIndicator:
        assert len(expanded.find_by_type(Reciprocal)) == 1
        assert len(expanded.find_by_type(ReplaceZeroWithIndicator)) == 1
        expanded = expanded.expand(ReplaceZeroWithIndicator)
    assert len(expanded.find_by_type(Equal)) == 1
    assert len(expanded.find_by_type(ConstantSemiSelect)) == 1
    assert len(expanded.find_by_type(ConstantSelect)) == 1
    assert not expanded.find_by_type(Subtraction)
    for sample in (0, -0.0, 1e-300, -2, 1j, 3 + 4j, math.inf):
        x = sample.real if real_valued else sample
        safe = 1 if x == 0 else x
        expected = [
            1 / safe if kind is SafeReciprocalWithIndicator else safe,
            int(x == 0),
        ]
        assert graph.evaluate(sample) == expected
        assert expanded.evaluate(sample) == expected
    for g in (graph, expanded):
        result, indicator = g.evaluate(math.nan)
        assert math.isnan(result)
        assert indicator == 0
    converted = graph.complex_to_real()
    for x in (0j, 2j, 3 - 4j):
        result, indicator = graph.evaluate(x)
        assert converted.evaluate(x.real, x.imag) == pytest.approx(
            [result.real, result.imag, indicator, 0]
        )


@pytest.mark.parametrize(
    "kind", [ReplaceZeroWithIndicator, SafeReciprocalWithIndicator]
)
@pytest.mark.parametrize("simulator", [Simulation, FastSimulation])
def test_zero_guard_fixed_point(kind, simulator):
    source = Input()
    op = kind(source, real_valued=True)
    graph = SFG(source, [Output(port) for port in op.outputs])
    sim = simulator(graph, [[0, -2]], data_type=DataType(wl=(4, 8)))
    assert sim.step() == [1, 1]
    assert sim.step() == ([-0.5, 0] if kind is SafeReciprocalWithIndicator else [-2, 0])


@pytest.mark.parametrize("real_valued", [None, True])
def test_safe_reciprocal(real_valued):
    source = Input()
    op = SafeReciprocal(source, real_valued=real_valued)
    assert op.output_count == 1
    graph = SFG(source, Output(op))
    expanded = graph.expand(SafeReciprocal)
    assert len(expanded.find_by_type(ReplaceZero)) == 1
    assert len(expanded.find_by_type(Reciprocal)) == 1
    converted = graph.complex_to_real()
    for sample in (0, -0.0, -2, 1j, 3 + 4j):
        x = sample.real if real_valued else sample
        expected = 1 if x == 0 else 1 / x
        assert graph.evaluate(sample) == expanded.evaluate(sample) == expected
        assert converted.evaluate(sample.real, sample.imag) == pytest.approx(
            [expected.real, expected.imag]
        )


def test_conditional_negation():
    value, control = Input(), Input()
    graph = SFG([value, control], [Output(ConditionalNegation(value, control))])
    expanded = graph.expand(ConditionalNegation)
    assert not expanded.find_by_type(ConditionalNegation)
    assert not expanded.find_by_type(Multiplication)
    assert not expanded.find_by_type(CopySign)
    assert len(expanded.find_by_type(GreaterThan)) == 1
    assert len(expanded.find_by_type(LessThan)) == 1
    assert len(expanded.find_by_type(Negation)) == 1
    assert len(expanded.find_by_type(Select)) == 1
    assert len(expanded.find_by_type(ConstantSemiSelect)) == 1
    for g in (graph, expanded):
        assert g.evaluate(-3, 2) == -3
        assert g.evaluate(-3, -2) == 3
        for y in (0.0, -0.0, np.nan):
            assert g.evaluate(-3, y) == 0
        for simulator in (Simulation, FastSimulation):
            sim = simulator(g, [[-3.0, -3.0], [0.0, -0.0]])
            assert sim.step() == [0]
            assert sim.step() == [0]
    with pytest.raises(TypeError, match="zero_at_zero"):
        ConditionalNegation(zero_at_zero=1)


@pytest.mark.parametrize("zero_at_zero", [False, True])
def test_conditional_negation_fixed_point(zero_at_zero):
    op = ConditionalNegation(zero_at_zero=zero_at_zero)
    expanded = op.to_sfg()
    value = apy.APyFixed.from_float(-1.25, int_bits=3, frac_bits=5)
    for sign, expected in ((-1, 1.25), (0, 0 if zero_at_zero else -1.25), (1, -1.25)):
        control = apy.APyFixed.from_float(sign, int_bits=3, frac_bits=5)
        assert op.evaluate(value, control) == expected
        assert expanded.evaluate(value, control) == expected


def test_conditional_negation_sign_bit():
    value, control = Input(), Input()
    op = ConditionalNegation(
        value, control, latency=3, execution_time=1, zero_at_zero=False
    )
    assert not op.copy().zero_at_zero
    assert not op.is_linear
    assert not op.is_swappable
    graph = SFG([value, control], [Output(op)])
    expanded = graph.expand(ConditionalNegation)
    assert not expanded.find_by_type(ConditionalNegation)
    assert len(expanded.find_by_type(Multiplication)) == 1
    (sign,) = expanded.find_by_type(CopySign)
    assert sign.input(0).connected_source.operation.value == 1
    for x in (-3.0, 3.0, -0.0, 0.0):
        for y in (-2.0, 2.0, -0.0, 0.0):
            expected = x * math.copysign(1, y)
            for g in (graph, expanded):
                result = g.evaluate(x, y)
                assert result == expected
                assert math.copysign(1, result) == math.copysign(1, expected)
    for simulator in (Simulation, FastSimulation):
        sim = simulator(graph, [[-3.0, -3.0], [0.0, -0.0]])
        assert sim.step() == [-3.0]
        assert sim.step() == [3.0]
    assert graph.complex_to_real().evaluate(-3, 0, -2, 0) == [3, 0]
    for inputs in ((1j, 2), (1, 2j)):
        with pytest.raises(ValueError, match="complex"):
            op.evaluate(*inputs)


@pytest.mark.parametrize("retain", [True, False])
def test_jacobi_pivot(retain):
    x = Input()
    pivot = JacobiPivot(
        x,
        threshold=0.5,
        retain_small_pivots=retain,
        latency=3,
        latency_offsets={"out0": 2},
    )
    assert (pivot.input_count, pivot.output_count) == (1, 2)
    assert not pivot.is_linear
    copied = pivot.copy()
    assert copied.param("threshold") == 0.5
    assert copied.retain_small_pivots is retain
    assert [port.latency_offset for port in copied.outputs] == [2, 3]
    graph = SFG([x], [Output(port) for port in pivot.outputs])
    expanded = graph.expand(JacobiPivot)
    assert not expanded.find_by_type(JacobiPivot)
    for value in (0, -0.25, 0.25, -0.5, 0.5, -2, 2):
        expected = [value if retain else 0, 0] if abs(value) < 0.5 else [0, abs(value)]
        assert graph.evaluate(value) == expected
        assert expanded.evaluate(value) == expected
    skipped = -0.25 if retain else 0
    for simulator in (Simulation, FastSimulation):
        sim = simulator(graph, [[-0.25, -0.5]])
        assert sim.step() == pytest.approx([skipped, 0])
        assert sim.step() == pytest.approx([0, 0.5])
    assert graph.complex_to_real().evaluate(-0.25, 0) == [skipped, 0, 0, 0]
    with pytest.raises(TypeError, match="retain_small_pivots"):
        JacobiPivot(retain_small_pivots=1)
    copied.threshold = 0
    assert copied.evaluate(-0.25) == (0, 0.25)
    for threshold in (True, -1, np.nan, np.inf, 1j):
        with pytest.raises(ValueError, match="threshold"):
            JacobiPivot(threshold=threshold)
    with pytest.raises(ValueError, match="complex"):
        pivot.evaluate(1j)


@pytest.mark.parametrize(("delta", "r"), [(3, 2), (-3, 2), (0.0, 1), (-0.0, 1)])
def test_jacobi_parameters(delta, r):
    operation = JacobiParameters()
    assert (operation.input_count, operation.output_count) == (2, 3)
    assert not operation.is_linear
    assert not operation.is_swappable
    c, s, shift = operation.evaluate_outputs([delta, r])
    assert c >= 0
    assert math.copysign(1, s) == math.copysign(1, delta)
    rotation = np.array([[c, s], [-s, c]])
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(2), atol=1e-15)
    matrix = np.array([[0, r], [r, delta]])
    np.testing.assert_allclose(
        rotation.T @ matrix @ rotation, np.diag([-shift, delta + shift]), atol=1e-15
    )
    assert operation.to_sfg().evaluate(delta, r) == pytest.approx((c, s, shift))


def test_jacobi_parameters_graph():
    delta, r = Input(), Input()
    op = JacobiParameters(
        delta,
        r,
        eps_safe=0.25,
        latency=8,
        latency_offsets={"out2": 5},
        execution_time=2,
    )
    copied = op.copy()
    assert copied.eps_safe == 0.25
    assert [port.latency_offset for port in copied.outputs] == [8, 8, 5]
    assert copied.execution_time == 2
    graph = SFG([delta, r], [Output(port) for port in op.outputs])
    expanded = graph.expand(JacobiParameters)
    assert not expanded.find_by_type(JacobiParameters)
    flat = graph.flatten(expand=True)
    assert not flat.find_by_type(JacobiParameters)
    assert len(expanded.find_by_type(ConstantSemiSelect)) == 2
    assert not flat.find_by_type(ConstantSemiSelect)
    assert len(flat.find_by_type(Select)) == 2
    for g in (graph, expanded, flat):
        assert g.evaluate(0, 0) == [1, 0, 0]
        assert g.evaluate(-1, 0.125) == [1, 0, 0]
        assert g.evaluate(0, 0.25) == pytest.approx([2**-0.5, 2**-0.5, 0.25])
    for simulator in (Simulation, FastSimulation):
        assert simulator(graph, [3, 2]).step() == pytest.approx(
            [2 / math.sqrt(5), 1 / math.sqrt(5), 1]
        )
    assert graph.complex_to_real().evaluate(3, 0, 2, 0) == pytest.approx(
        [2 / math.sqrt(5), 0, 1 / math.sqrt(5), 0, 1, 0]
    )


@pytest.mark.parametrize("scale", [1e-310, 8e307])
def test_jacobi_parameters_range(scale):
    op = JacobiParameters()
    for evaluate in (op.evaluate, op.to_sfg().evaluate):
        c, s, shift = evaluate(scale, scale)
        assert c * c + s * s == pytest.approx(1)
        assert s / c == pytest.approx((math.sqrt(5) - 1) / 2)
        assert shift / scale == pytest.approx(s / c)


def test_jacobi_pivot_params():
    delta, pivot = Input(), Input()
    op = JacobiPivotParams(
        delta, pivot, threshold=0.25, latency=8, latency_offsets={"out3": 2}
    )
    assert (op.input_count, op.output_count) == (2, 4)
    assert not op.is_linear
    assert not op.is_swappable
    copied = op.copy()
    assert copied.threshold == 0.25
    assert [port.latency_offset for port in copied.outputs] == [8, 8, 8, 2]
    graph = SFG([delta, pivot], [Output(port) for port in op.outputs])
    expanded = graph.expand(JacobiPivotParams)
    assert not expanded.find_by_type(JacobiPivotParams)
    for kind in (JacobiPivot, JacobiParameters, ConditionalNegation):
        assert len(expanded.find_by_type(kind)) == 1
    for d in (3.0, -3.0, 0.0, -0.0):
        for x in (0.0, -0.0, -0.125, 0.25, -0.25, 2.0, -2.0):
            result = graph.evaluate(d, x)
            assert expanded.evaluate(d, x) == pytest.approx(result)
            c, s, shift, retained = result
            assert retained == (x if abs(x) < op.threshold else 0)
            rotation = np.array([[c, s], [-s, c]])
            np.testing.assert_allclose(
                rotation.T @ [[0, x], [x, d]] @ rotation,
                [[-shift, retained], [retained, d + shift]],
                atol=1e-15,
            )
    for simulator in (Simulation, FastSimulation):
        sim = simulator(graph, [[3, 3], [-2, -0.125]])
        assert sim.step() == pytest.approx([2 / math.sqrt(5), -1 / math.sqrt(5), 1, 0])
        assert sim.step() == pytest.approx([1, 0, 0, -0.125])
    assert graph.complex_to_real().evaluate(3, 0, -0.125, 0) == [
        1,
        0,
        0,
        0,
        0,
        0,
        -0.125,
        0,
    ]
    with pytest.raises(ValueError, match="threshold"):
        JacobiPivotParams(threshold=-1)
    with pytest.raises(ValueError, match="complex"):
        op.evaluate(1, 1j)


def test_jacobi_parameters_invalid():
    for threshold in (True, -1, np.nan, np.inf):
        with pytest.raises(ValueError, match="eps_safe"):
            JacobiParameters(eps_safe=threshold)
    with pytest.raises(ValueError, match="nonnegative"):
        JacobiParameters().evaluate(2, -1)
    with pytest.raises(ValueError, match="complex"):
        JacobiParameters().evaluate(1j, 1)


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


@pytest.mark.parametrize(
    ("mode", "expected", "linear", "swappable"),
    [
        (AddSubMinMaxMode.ADD, -0.5, True, True),
        (AddSubMinMaxMode.SUB, -2.0, True, False),
        (AddSubMinMaxMode.MIN, -1.25, False, True),
        (AddSubMinMaxMode.MAX, 0.75, False, True),
    ],
)
def test_addsubminmax_modes(mode, expected, linear, swappable):
    a, b = Input(), Input()
    op = AddSubMinMax(mode, a, b)
    assert op.is_linear is linear
    assert op.is_swappable is swappable
    op.in0_scale, op.in1_scale, op.out0_scale = 1, 2, 1
    assert not op.is_swappable
    assert op.evaluate_output(0, [-5, 6]) == expected
    assert op.evaluate(apy.fx(-5, 4, 3), apy.fx(6, 4, 3)) == expected
    graph = SFG([a, b], [Output(op)])
    for simulator in (Simulation, FastSimulation):
        assert simulator(graph, [-5, 6]).step() == [expected]
        assert simulator(graph, [-5, 6], data_type=DataType((4, 3))).step() == [
            expected
        ]
    with pytest.raises(ValueError, match="complex"):
        FastSimulation(graph, [1, 2j]).step()
    with pytest.raises(NotImplementedError, match="complex"):
        graph.complex_to_real()


def test_addsubminmax_parameters():
    op = AddSubMinMax()
    assert op.mode is AddSubMinMaxMode.ADD
    assert "mul_j" not in op.params
    op.mode = "min"
    assert op.copy().mode is AddSubMinMaxMode.MIN
    with pytest.raises(ValueError, match="AddSubMinMaxMode"):
        op.mode = "invalid"
    for scale in ("in0_scale", "in1_scale", "out0_scale"):
        with pytest.raises(TypeError, match=scale):
            setattr(op, scale, 0.5)
        with pytest.raises(ValueError, match=scale):
            setattr(op, scale, -1)
    with pytest.raises(ValueError, match="complex"):
        op.evaluate(1, 2, data_type=DataType((4, 3), is_complex=True))


@pytest.mark.parametrize("mode", AddSubMinMaxMode)
@pytest.mark.parametrize(
    "value", [1 + 0j, np.complex64(2j), apy.fx(1j, 3, 2), apy.fp(1j, 5, 10)]
)
def test_addsubminmax_rejects_complex(mode, value):
    op = AddSubMinMax(mode)
    with pytest.raises(ValueError, match="complex"):
        op.evaluate(value, 1)
    with pytest.raises(ValueError, match="complex"):
        op.evaluate(1, value)


@pytest.mark.parametrize("cls", [Addition, Subtraction, AddSub])
def test_addsubminmax_rejects_mul_j(cls):
    a, b = Input(), Input()
    graph = SFG([a, b], [Output(cls(in0=a, in1=b, mul_j=True))])
    with pytest.raises(ValueError, match="mul_j=True"):
        graph.rewrite(AddSubMinMax, cls)


def test_addsubminmax_rewrite():
    a, b = Input(), Input()
    scales = {"in0_scale": 1, "in1_scale": 2, "out0_scale": 1}
    ops = [
        Addition(a, b, name="sum", **scales),
        Subtraction(a, b, name="difference", **scales),
        AddSub(True, a, b, name="plus", **scales),
        AddSub(False, a, b, name="minus", **scales),
        Min(a, b, name="minimum"),
        Max(a, b, name="maximum"),
    ]
    graph = SFG([a, b], [Output(op) for op in ops])
    result = graph.rewrite(AddSubMinMax, [Addition, Subtraction, AddSub, Min, Max])
    assert result.evaluate(8, -4) == graph.evaluate(8, -4)
    assert {op.name: op.mode for op in result.find_by_type(AddSubMinMax)} == {
        "sum": AddSubMinMaxMode.ADD,
        "difference": AddSubMinMaxMode.SUB,
        "plus": AddSubMinMaxMode.ADD,
        "minus": AddSubMinMaxMode.SUB,
        "minimum": AddSubMinMaxMode.MIN,
        "maximum": AddSubMinMaxMode.MAX,
    }
    specialized = result.rewrite(Addition, AddSubMinMax).rewrite(
        Subtraction, AddSubMinMax
    )
    assert len(specialized.find_by_type(AddSubMinMax)) == 2
    assert specialized.evaluate(-8, 4) == graph.evaluate(-8, 4)


def test_addsubminmax_integer_rewrite():
    a, b = Input(signal_type=SignalType.INTEGER), Input(signal_type=SignalType.INTEGER)
    op = AddSub(
        False,
        a,
        b,
        signal_type=SignalType.INTEGER,
        in1_scale=1,
        latency=3,
        latency_offsets={"in1": 1},
        execution_time=2,
    )
    graph = SFG([a, b], [Output(op)]).rewrite(AddSubMinMax, AddSub)
    (replacement,) = graph.find_by_type(AddSubMinMax)
    assert replacement.signal_type == SignalType.INTEGER
    assert replacement.latency_offsets == op.latency_offsets
    assert replacement.execution_time == op.execution_time
    assert Simulation(graph, [7, -3]).step() == [9]


def test_addsubminmax_propagation():
    a, b = Input(), Input()
    graph = SFG(
        [a, b],
        [
            Output(AddSubMinMax(AddSubMinMaxMode.ADD, a, Negation(b), in1_scale=2)),
            Output(AddSubMinMax(AddSubMinMaxMode.SUB, a, Constant(0))),
            Output(AddSubMinMax(AddSubMinMaxMode.MIN, a, Constant(0))),
        ],
    )
    result = graph.negation_propagation().constant_propagation()
    assert {op.mode for op in result.find_by_type(AddSubMinMax)} == {
        AddSubMinMaxMode.SUB,
        AddSubMinMaxMode.MIN,
    }
    assert result.evaluate(5, 8) == graph.evaluate(5, 8)
