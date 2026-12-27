"""Tests for conditional replacement operations and QR zero guards."""

import math

import apytypes as apy
import pytest

from b_asic import (
    ConditionalSwap,
    Constant,
    ConstantSelect,
    ConstantSemiSelect,
    FastSimulation,
    GreaterThan,
    OverflowMode,
    ReplaceZero,
    ReplaceZeroWithIndicator,
    SafeReciprocal,
    SafeReciprocalWithIndicator,
    Select,
    SignalType,
    Simulation,
    ops,
)
from b_asic.core_operations import CopySign
from b_asic.data_type import DataType
from b_asic.save_load_structure import sfg_to_python
from b_asic.sfg import SFG
from b_asic.sfg_generators import qr_decomposition, qr_matrix_inverse
from b_asic.sfg_generators._matrix_arithmetic import _MatrixArithmetic
from b_asic.sfg_generators.matrix_decomposition import _safe_norm_reciprocal
from b_asic.special_operations import Input, Output


@pytest.mark.parametrize("condition", [False, True])
def test_selector_branches(condition):
    p = Input(signal_type=SignalType.BOOLEAN)
    a, b = Input(), Input()
    swap = ConditionalSwap(p, a, b, name="exchange", latency=3, execution_time=1)
    branches = [
        ConstantSelect(0, 2j, p),
        ConstantSemiSelect(1j, p, a),
        ConstantSemiSelect(-2, p, b, constant_on_true=False),
        *swap.outputs,
    ]
    graph = SFG([p, a, b], [Output(port) for port in branches])
    x, y = 2 - 3j, 4 + 5j
    expected = [0, 1j, y, y, x] if condition else [2j, x, -2, x, y]
    assert graph.evaluate(condition, x, y) == expected
    assert graph.complex_to_real().evaluate(condition, 2, -3, 4, 5) == [
        part for value in expected for part in (value.real, value.imag)
    ]
    namespace = {}
    exec(sfg_to_python(graph), namespace)
    restored = namespace["sfg"]
    assert restored.evaluate(condition, x, y) == expected
    (exchange,) = restored.find_by_type(ConditionalSwap)
    assert exchange.name == "exchange"
    assert exchange.latency == 3
    assert exchange.execution_time == 1


def test_constant_select_only_has_control_input():
    condition = Input(signal_type=SignalType.BOOLEAN)
    select = ConstantSelect(3, -2, condition)
    assert select.input_count == 1
    graph = SFG([condition], [Output(select)])
    assert graph.evaluate_outputs([0]) == [-2]
    assert graph.evaluate_outputs([1]) == [3]


def test_expand_selectors_and_propagate_literals():
    p, x, y = Input(), Input(), Input()
    swap = ConditionalSwap(p, x, y)
    graph = SFG(
        [p, x, y],
        [
            Output(ConstantSelect(0, 2j, p, name="pair")),
            Output(ConstantSemiSelect(1j, p, x, name="yes")),
            Output(ConstantSemiSelect(-2, p, y, constant_on_true=False, name="no")),
            Output(swap.output(0)),
            Output(swap.output(1)),
        ],
    )
    expanded = graph.expand([ConstantSelect, ConstantSemiSelect, ConditionalSwap])
    assert not expanded.find_by_type(ConditionalSwap)
    assert not expanded.find_by_type(ConstantSelect)
    assert not expanded.find_by_type(ConstantSemiSelect)
    assert len(expanded.find_by_type(Constant)) == 4
    selects = expanded.find_by_type(Select)
    assert len(selects) == 5
    assert all(
        op.input(0).connected_source is expanded.input_operations[0].output(0)
        for op in selects
    )
    folded = expanded.constant_propagation(Select)
    assert not folded.find_by_type(Constant)
    assert len(folded.find_by_type(Select)) == 2
    (pair,) = folded.find_by_type(ConstantSelect)
    assert (pair.name, pair.value0, pair.value1) == ("pair", 0, 2j)
    assert {
        op.name: (op.value, op.constant_on_true)
        for op in folded.find_by_type(ConstantSemiSelect)
    } == {"yes": (1j, True), "no": (-2, False)}
    for condition in (False, True):
        args = [condition, 3 + 4j, -7j]
        assert expanded.evaluate_outputs(args) == graph.evaluate_outputs(args)
        assert folded.evaluate_outputs(args) == graph.evaluate_outputs(args)


@pytest.mark.parametrize("kind", [SignalType.INTEGER, SignalType.BOOLEAN])
def test_select_folding_preserves_data_type_and_shared_constant(kind):
    p, x = Input(), Input()
    one = Constant(1, signal_type=kind)
    graph = SFG(
        [p, x],
        [Output(Select(p, one, Constant(0))), Output(Select(p, x, one)), Output(one)],
    )
    folded = graph.constant_propagation()
    assert len(folded.find_by_type(Constant)) == 1
    assert len(folded.find_by_type(ConstantSelect)) == 1
    assert len(folded.find_by_type(ConstantSemiSelect)) == 1
    assert not folded.find_by_type(Select)
    for result in (folded, folded.expand()):
        assert result.port_types == graph.port_types
        assert result.evaluate_outputs([False, 0]) == [0, 1, 1]
        assert result.evaluate_outputs([True, 0]) == [1, 0, 1]


def test_select_folding_cascades_and_respects_decompose():
    p = Input()
    graph = SFG(
        [p],
        [
            Output(Select(p, Constant(3) + Constant(4), Constant(0))),
            Output(ConstantSemiSelect(0, p, Constant(7), constant_on_true=False)),
            Output(Select(Constant(False), Constant(3), Constant(5))),
        ],
    )
    folded = graph.constant_propagation()
    assert len(folded.find_by_type(ConstantSelect)) == 2
    assert not folded.find_by_type(ConstantSemiSelect)
    assert not folded.find_by_type(Select)
    assert folded.evaluate_outputs([False]) == [0, 0, 5]
    assert folded.evaluate_outputs([True]) == [7, 7, 5]
    retained = graph.constant_propagation(decompose=False)
    assert len(retained.find_by_type(Select)) == 1
    assert len(retained.find_by_type(ConstantSemiSelect)) == 1


def test_selector_types():
    p = Input(signal_type=SignalType.BOOLEAN)
    assert ConstantSelect(0, 1, p).port_types == (
        (SignalType.BOOLEAN,),
        (SignalType.ALGORITHM,),
    )
    with pytest.raises(TypeError, match="Incompatible signal types"):
        _ = ConstantSelect(1, 2, p, signal_type=SignalType.BOOLEAN).port_types
    with pytest.raises(TypeError, match="Incompatible signal types"):
        _ = ConstantSemiSelect(0.5, p, Input(signal_type=SignalType.INTEGER)).port_types
    with pytest.raises(TypeError, match="constant_on_true"):
        ConstantSemiSelect(constant_on_true=1)


@pytest.mark.parametrize(
    "factory", [Select, ConstantSelect, ConstantSemiSelect, ConditionalSwap]
)
def test_selector_control_is_boolean(factory):
    assert factory().input(0).signal_type is SignalType.BOOLEAN
    for kind in (SignalType.INTEGER, SignalType.ALGORITHM):
        with pytest.raises(TypeError, match="Incompatible signal types"):
            _ = factory(condition=Input(signal_type=kind)).port_types


@pytest.mark.parametrize("simulator", [Simulation, FastSimulation])
def test_selectors_finite_precision(simulator):
    p, x = Input(signal_type=SignalType.BOOLEAN), Input()
    constant = ConstantSelect(7, 0.49, p)
    semi = ConstantSemiSelect(-7, p, x, constant_on_true=False)
    swap = ConditionalSwap(p, constant, semi)
    graph = SFG([p, x], [Output(port) for port in swap.outputs])
    dt = DataType((3, 2), overflow_mode=OverflowMode.SATURATION)
    sim = simulator(graph, [[1, 0], [1.5, 2]], data_type=dt)
    assert sim.step() == [1.5, 3.75]
    assert sim.step() == [0.25, -4]


@pytest.mark.parametrize("simulator", [Simulation, FastSimulation])
@pytest.mark.parametrize("kind", [SignalType.BOOLEAN, SignalType.INTEGER])
def test_selector_logical_data(simulator, kind):
    p = Input(signal_type=SignalType.BOOLEAN)
    x = Input(signal_type=kind)
    high = 1 if kind == SignalType.BOOLEAN else 2**80 + 1
    c = ConstantSelect(high, 0, p, signal_type=kind)
    s = ConstantSemiSelect(high, p, x, constant_on_true=False)
    graph = SFG([p, x], [Output(port) for port in ConditionalSwap(p, c, s).outputs])
    # Neither a boolean one nor a wide integer fits the signed Q1.7 data path.
    sim = simulator(graph, [[1, 0], [0, 0]], data_type=DataType(8))
    assert sim.step() == [0, high]
    assert sim.step() == [0, high]


def test_selector_exports():
    a, b = Input(real_valued=True), Input(real_valued=True)
    p = GreaterThan(a, b)
    branches = [
        ConstantSelect(0, 2, p),
        ConstantSemiSelect(1, p, a),
        *ConditionalSwap(p, a, b).outputs,
    ]
    graph = SFG([a, b], [Output(port) for port in branches])
    assert graph.to_lean().count("if v0 then") == 4
    model = graph.to_sympy()
    x, y = model.inputs
    for left, right in [(2, 1), (-1, 3)]:
        assert list(model.outputs.subs({x: left, y: right})) == graph.evaluate(
            left, right
        )


@pytest.mark.parametrize("replacement", [0, 1, -3.25, 2 + 3j])
@pytest.mark.parametrize(
    "value", [0, 0.0, -0.0, 0j, 2, -4.5, 1e-300, 1j, -2 + 3j, float("inf")]
)
def test_values(replacement, value):
    assert ReplaceZero(replacement).evaluate(value) == (
        replacement if value == 0 else value
    )


def test_nan_is_not_zero():
    assert math.isnan(ReplaceZero(1).evaluate(float("nan")))


def test_nonfinite_replacement():
    source = Input()
    operation = ReplaceZero(float("inf"), source)
    assert operation.evaluate(0) == float("inf")
    assert operation.evaluate(3) == 3
    with pytest.raises(NotImplementedError, match="finite replacement"):
        SFG([source], [Output(operation)]).complex_to_real()


def test_real_valued_and_parameter():
    operation = ReplaceZero(2, real_valued=True)
    assert operation.evaluate(3j) == 2
    assert operation.evaluate(4 + 3j) == 4
    operation.value = -7
    assert operation.evaluate(0) == -7
    with pytest.raises(ValueError, match="real replacement"):
        operation.value = 1j


@pytest.mark.parametrize("value", [0, 1.5, -2.5])
def test_fixed_point(value):
    result = ReplaceZero(3.25).evaluate_output(
        0, [apy.fx(value, 4, 4)], data_type=DataType(wl=(4, 4))
    )
    assert isinstance(result, apy.APyFixed)
    assert float(result) == (3.25 if value == 0 else value)


def test_copy_and_serialization():
    source = Input()
    operation = ReplaceZero(
        3, source, name="guard", latency=2, execution_time=1, real_valued=True
    )
    assert operation.input_count == operation.output_count == 1
    assert not operation.is_linear
    assert ops.ReplaceZero is ReplaceZero
    copied = operation.copy()
    assert copied.value == 3
    assert copied.name == "guard"
    assert copied.latency == 2
    assert copied.execution_time == 1
    assert copied.real_valued is True
    graph = SFG([source], [Output(operation)])
    namespace = {}
    exec(sfg_to_python(graph), namespace)
    restored = next(value for value in namespace.values() if isinstance(value, SFG))
    assert restored.evaluate_outputs([0]) == [3]
    assert restored.evaluate_outputs([-2]) == [-2]


@pytest.mark.parametrize("real_valued", [None, True])
def test_complex_conversion(real_valued):
    source = Input()
    replacement = -2 if real_valued else -2 + 3j
    graph = SFG(
        [source], [Output(ReplaceZero(replacement, source, real_valued=real_valued))]
    )
    converted = graph.complex_to_real()
    if not real_valued:
        assert len(converted.find_by_type(ReplaceZeroWithIndicator)) == 2
    for value in (0j, 1j, 2, 2 - 3j, 1e-300 + 0j, float("inf") + 0j):
        expected = graph.evaluate_outputs([value])[0]
        assert converted.evaluate_outputs([value.real, value.imag]) == pytest.approx(
            [expected.real, expected.imag]
        )


@pytest.mark.parametrize("parts", [(float("nan"), 0), (0, float("nan"))])
def test_complex_conversion_preserves_nan_components(parts):
    source = Input()
    graph = SFG([source], [Output(ReplaceZero(2 + 3j, source))]).complex_to_real()
    result = graph.evaluate_outputs(parts)
    for actual, expected in zip(result, parts, strict=True):
        if math.isnan(expected):
            assert math.isnan(actual)
        else:
            assert actual == expected


@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
def test_qr_norm_guard_uses_safe_reciprocal(data_type, pe):
    arithmetic = _MatrixArithmetic(data_type, "four", pe)
    norm = arithmetic.input(0, 0, False)
    norm = arithmetic.real_part(norm)
    inverse, is_zero = _safe_norm_reciprocal(arithmetic, arithmetic.real_signal(norm))
    graph = arithmetic.graph(
        [
            arithmetic.output(0, 0, inverse, False),
            arithmetic.output(0, 0, is_zero, False),
        ],
        "guard",
    )
    assert len(graph.find_by_type(SafeReciprocalWithIndicator)) == 1
    assert not graph.find_by_type(CopySign)
    for value in (0, 1e-300, 0.5, 5):
        inputs = [value, 0] if data_type == "split" else [value]
        expected = [1 if value == 0 else 1 / value, int(value == 0)]
        if data_type == "split":
            expected = [expected[0], 0, expected[1], 0]
        assert graph.evaluate_outputs(inputs) == expected


@pytest.mark.parametrize("method", ["householder", "givens"])
@pytest.mark.parametrize("generator", [qr_matrix_inverse, qr_decomposition])
@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
def test_qr_graph_uses_norm_guards(generator, method, data_type):
    graph = generator(3, method=method, data_type=data_type)
    assert not graph.find_by_type(ReplaceZero)
    norm_guards = graph.find_by_type(SafeReciprocal)
    assert len(norm_guards) == (2 if method == "householder" else 0)
    assert all(guard.real_valued for guard in norm_guards)
    guards = graph.find_by_type(SafeReciprocalWithIndicator)
    assert bool(guards) == (method == "givens" or data_type != "real")
    assert all(guard.real_valued for guard in guards)
    # CopySign remains only for the actual Householder sign choice.
    real_householder = method == "householder" and data_type == "real"
    assert len(graph.find_by_type(CopySign)) == (2 if real_householder else 0)
