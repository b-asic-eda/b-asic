"""Symbolic graph equations and their linear-system representations."""

import builtins
import math
from fractions import Fraction

import apytypes as apy
import numpy as np
import pytest

from b_asic.comparison_operations import (
    Comparison,
    ComparisonType,
    Equal,
    GreaterThan,
    GreaterThanOrEqual,
    LessThan,
    LessThanOrEqual,
    NotEqual,
    ReplaceZero,
    Select,
)
from b_asic.core_operations import (
    MAD,
    MADS,
    Absolute,
    Addition,
    AddSub,
    Comparator,
    ComplexConjugate,
    Constant,
    ConstantGivensRotation,
    ConstantMultiplication,
    CopySign,
    Division,
    GivensRotation,
    Hypot,
    ImaginaryMultiplication,
    LeftShift,
    Max,
    Min,
    Negation,
    Reciprocal,
    ReciprocalHypot,
    ReciprocalSquareRoot,
    RightShift,
    Shift,
    SquareRoot,
    Subtraction,
)
from b_asic.fft_operations import R2Butterfly, Rotation
from b_asic.operation import AbstractOperation, Operation
from b_asic.sfg import SFG
from b_asic.signal_type import SignalType
from b_asic.simulation import Simulation
from b_asic.special_operations import Delay, Expansion, Input, Output
from b_asic.symbolic import StatefulSymbolicSFG, SymbolicSFG
from b_asic.utility_operations import ComplexToReal, DontCare, RealToComplex
from b_asic.wdf_operations import (
    ParallelFourPortAdaptor,
    ParallelThreePortAdaptor,
    ParallelTwoportAdaptor,
    ReflectionFreeParallelThreePortAdaptor,
    ReflectionFreeSeriesThreeportAdaptor,
    SeriesFourPortAdaptor,
    SeriesThreeportAdaptor,
    SeriesTwoportAdaptor,
    SymmetricTwoportAdaptor,
)

sp = pytest.importorskip("sympy")

WDF_ADAPTOR_CASES = [
    (SymmetricTwoportAdaptor, Fraction(1, 4)),
    (SeriesTwoportAdaptor, Fraction(1, 4)),
    (ParallelTwoportAdaptor, Fraction(1, 4)),
    (ReflectionFreeSeriesThreeportAdaptor, Fraction(1, 4)),
    (ReflectionFreeParallelThreePortAdaptor, Fraction(1, 4)),
    (SeriesThreeportAdaptor, (Fraction(1, 4), Fraction(1, 2))),
    (ParallelThreePortAdaptor, (Fraction(1, 4), Fraction(1, 2))),
    (SeriesFourPortAdaptor, (Fraction(1, 4), Fraction(1, 2), Fraction(7, 8))),
    (ParallelFourPortAdaptor, (Fraction(1, 4), Fraction(1, 2), Fraction(7, 8))),
]


def test_givens_rotation_coefficients():
    x, y, c, s = Input(), Input(), Input(), Input()
    rotation = GivensRotation(x, y, c, s)
    graph = SFG([x, y, c, s], [Output(port) for port in rotation.outputs])
    model = graph.to_sympy()
    a, b, cosine, sine = model.inputs
    assert model.outputs == sp.Matrix([cosine * a + sine * b, cosine * b - sine * a])

    x, y = Input(), Input()
    fixed = ConstantGivensRotation((3, 4), x, y, name="k")
    graph = SFG([x, y], [Output(port) for port in fixed.outputs])
    model = graph.to_sympy(coefficients="name")
    cosine, sine = sp.symbols("k_0 k_1")
    assert model.to_tf() == sp.Matrix([[cosine, sine], [-sine, cosine]])
    assert model.parameter_values == {cosine: 3, sine: 4}


@pytest.mark.parametrize(("adaptor_type", "stored_value"), WDF_ADAPTOR_CASES)
@pytest.mark.parametrize("policy", ["value", "name", "graph_id", "mapping"])
def test_wdf_adaptor_coefficient_policies(adaptor_type, stored_value, policy):
    adaptor = adaptor_type(stored_value, name="k")
    inputs = [Input() for _ in adaptor.inputs]
    for port, source in zip(adaptor.inputs, inputs, strict=True):
        port.connect(source)
    graph = SFG(inputs, [Output(port) for port in adaptor.outputs])
    graph_id = graph.find_by_type(adaptor_type)[0].graph_id
    stored = stored_value if isinstance(stored_value, tuple) else (stored_value,)
    suffixes = [f"_{i}" for i in range(len(stored))] if len(stored) > 1 else [""]
    keys = [f"{graph_id}{suffix}" for suffix in suffixes]
    k = sp.Symbol("custom_k")
    if policy == "mapping":
        setting = {keys[0]: 2 * k}
        coefficients = [2 * k, *map(sp.sympify, stored[1:])]
        values = {k: sp.Rational(1, 8)}
    else:
        setting = policy
        coefficients = [
            sp.sympify(value)
            if policy == "value"
            else sp.Symbol(f"k{suffix}" if policy == "name" else key)
            for value, suffix, key in zip(stored, suffixes, keys, strict=True)
        ]
        values = (
            {}
            if policy == "value"
            else dict(zip(coefficients, map(sp.sympify, stored), strict=True))
        )
    model = graph.to_sympy(coefficients=setting)
    assert model.parameters == dict(zip(keys, coefficients, strict=True))
    assert model.parameter_values == (values if policy in ("name", "graph_id") else {})
    k0 = coefficients[0]
    weights = sp.Matrix([*coefficients, 2 - sum(coefficients)])
    size = adaptor.output_count
    series = sp.eye(len(weights)) - weights * sp.ones(1, len(weights))
    expected = {
        SymmetricTwoportAdaptor: sp.Matrix([[-k0, 1 + k0], [1 - k0, k0]]),
        SeriesTwoportAdaptor: sp.Matrix([[1 - k0, -k0], [k0 - 2, k0 - 1]]),
        ParallelTwoportAdaptor: sp.Matrix([[k0 - 1, 2 - k0], [k0, 1 - k0]]),
        ReflectionFreeSeriesThreeportAdaptor: sp.Matrix(
            [[1 - k0, -k0, -k0], [-1, 0, -1], [k0 - 1, k0 - 1, k0]]
        ),
        ReflectionFreeParallelThreePortAdaptor: sp.Matrix(
            [[k0 - 1, 1, 1 - k0], [k0, 0, 1 - k0], [k0, 1, -k0]]
        ),
        SeriesThreeportAdaptor: series,
        ParallelThreePortAdaptor: -series.T,
        SeriesFourPortAdaptor: series,
        ParallelFourPortAdaptor: -series.T,
    }[adaptor_type]
    assert (model.to_tf() - expected).applyfunc(sp.simplify) == sp.zeros(size, size)
    assert (model.outputs - expected * model.inputs).applyfunc(sp.simplify) == sp.zeros(
        size, 1
    )
    numeric = model.to_ss().to_numeric(values)
    np.testing.assert_allclose(numeric.D, np.array(expected.subs(values), dtype=float))
    for samples in ((2, -3, 4, 5), (-1 + 2j, 3 - 4j, -2 - 3j, 1j), (0, 0, 0, 0)):
        samples = samples[:size]
        substitutions = {**values, **dict(zip(model.inputs, samples, strict=True))}
        result = np.array(model.outputs.subs(substitutions), dtype=complex).ravel()
        np.testing.assert_allclose(
            result, np.array(adaptor.evaluate(*samples), dtype=complex)
        )


@pytest.mark.parametrize(("adaptor_type", "stored_value"), WDF_ADAPTOR_CASES)
@pytest.mark.parametrize("special_value", [0, 1])
def test_wdf_coefficients_stay_symbolic_at_special_values(
    adaptor_type, stored_value, special_value
):
    value = special_value
    if isinstance(stored_value, tuple):
        value = (special_value, special_value, *([0] * (len(stored_value) - 2)))
    adaptor = adaptor_type(value, name="k")
    inputs = [Input() for _ in adaptor.inputs]
    for port, source in zip(adaptor.inputs, inputs, strict=True):
        port.connect(source)
    graph = SFG(inputs, [Output(port) for port in adaptor.outputs])
    model = graph.to_sympy(coefficients="name")
    stored = value if isinstance(value, tuple) else (value,)
    symbols = sp.symbols(f"k_0:{len(stored)}") if len(stored) > 1 else (sp.Symbol("k"),)
    assert set(symbols) <= model.free_symbols
    assert model.parameter_values == dict(zip(symbols, stored, strict=True))
    assert len(model.parameters) == len(symbols)
    numeric = graph.to_sympy(coefficients="value")
    assert (model.outputs.subs(model.parameter_values) - numeric.outputs).applyfunc(
        sp.simplify
    ) == sp.zeros(adaptor.output_count, 1)


@pytest.mark.parametrize(("adaptor_type", "stored_value"), WDF_ADAPTOR_CASES)
def test_nested_wdf_adaptor_preserves_coefficient_identity(adaptor_type, stored_value):
    adaptor = adaptor_type(stored_value)
    inputs = [Input() for _ in adaptor.inputs]
    for port, source in zip(adaptor.inputs, inputs, strict=True):
        port.connect(source)
    inner = SFG(inputs, [Output(port) for port in adaptor.outputs])
    outer_inputs = [Input() for _ in inputs]
    nested = inner(*outer_inputs)
    graph = SFG(outer_inputs, [Output(port) for port in reversed(nested.outputs)])
    model = graph.to_sympy(coefficients="graph_id")
    prefix = graph.find_by_type(SFG)[0].graph_id
    graph_id = f"{prefix}.{inner.find_by_type(adaptor_type)[0].graph_id}"
    stored = stored_value if isinstance(stored_value, tuple) else (stored_value,)
    keys = (
        [f"{graph_id}_{i}" for i in range(len(stored))]
        if len(stored) > 1
        else [graph_id]
    )
    assert model.parameters == {key: sp.Symbol(key) for key in keys}
    assert model.parameter_values == {
        sp.Symbol(key): sp.sympify(value)
        for key, value in zip(keys, stored, strict=True)
    }
    numeric = graph.to_sympy(coefficients="value")
    assert (model.outputs.subs(model.parameter_values) - numeric.outputs).applyfunc(
        sp.simplify
    ) == sp.zeros(adaptor.output_count, 1)
    custom = sp.Symbol("custom")
    mapped = graph.to_sympy(coefficients={keys[0]: custom})
    assert mapped.parameters[keys[0]] == custom
    assert mapped.parameter_values == {custom: sp.Rational(1, 4)}


@pytest.mark.parametrize(("adaptor_type", "stored_value"), WDF_ADAPTOR_CASES)
def test_wdf_feedback_retains_symbolic_state_space_and_transfer(
    adaptor_type, stored_value
):
    state = Delay()
    adaptor = adaptor_type(stored_value, name="k")
    inputs = [Input() for _ in range(adaptor.input_count - 1)]
    for port, source in zip(adaptor.inputs, [*inputs, state], strict=True):
        port.connect(source)
    state.input(0).connect(adaptor.outputs[-1])
    graph = SFG(inputs, [Output(port) for port in adaptor.outputs[:-1]])
    model = graph.to_sympy(coefficients="name")
    assert isinstance(model, StatefulSymbolicSFG)
    symbols = (
        sp.symbols(f"k_0:{len(stored_value)}")
        if isinstance(stored_value, tuple)
        else (sp.Symbol("k"),)
    )
    assert set(symbols) <= model.free_symbols
    assert set(symbols) <= model.to_tf().free_symbols
    numeric = model.to_ss().to_numeric()
    reference = graph.to_ss()
    for name in ("A", "B", "C", "D"):
        np.testing.assert_allclose(getattr(numeric, name), getattr(reference, name))


@pytest.mark.parametrize("magnitude", [0, 3, -3, Fraction(2, 3)])
@pytest.mark.parametrize("sign_source", [-2, 0, 2])
def test_symbolic_copy_sign_matches_numerical_sign_combinations(magnitude, sign_source):
    a, b = Input(real_valued=True), Input(real_valued=True)
    model = SFG([a, b], Output(CopySign(a, b))).to_sympy()
    x, y = model.inputs
    result = float(model.outputs[0].subs({x: magnitude, y: sign_source}))
    assert result == pytest.approx(math.copysign(magnitude, sign_source))
    if result:
        assert math.copysign(1, result) == math.copysign(1, sign_source)


def test_symbolic_hypot():
    a, b = Input(real_valued=True), Input(real_valued=True)
    model = SFG([a, b], [Output(Hypot(a, b)), Output(ReciprocalHypot(a, b))]).to_sympy()
    x, y = model.inputs
    assert model.outputs[0] == sp.sqrt(x**2 + y**2)
    assert model.outputs[1] == 1 / sp.sqrt(x**2 + y**2)


def test_copy_sign_exports_use_real_zero_convention():
    a, b = Input(real_valued=True), Input(real_valued=True)
    operation = CopySign(a, b)
    model = SFG([a, b], Output(operation)).to_sympy()
    x, y = model.inputs
    assert model.outputs[0] == sp.Piecewise((-sp.Abs(x), y < 0), (sp.Abs(x), True))
    assert model.outputs[0].subs({x: -3, y: -0.0}) == 3
    assert operation.evaluate(-3, -0.0) == -3
    assert math.copysign(1, operation.evaluate(0.0, -2)) == -1


@pytest.mark.parametrize("kind", ["copysign", "real_recsqrt", "complex_recsqrt"])
def test_new_export_hooks_work_after_complex_to_real(kind):
    if kind == "copysign":
        operation = CopySign()
        samples = [-3, 4, -2, 5]
    else:
        operation = ReciprocalSquareRoot(real_valued=kind == "real_recsqrt")
        samples = [4, 3]
    converted = operation.complex_to_real()
    model = converted.to_sympy()
    values = dict(zip(model.inputs, samples, strict=True))
    symbolic = [float(value.subs(values)) for value in model.outputs]
    assert symbolic == pytest.approx(converted.evaluate(*samples))
    assert "Real.sqrt" in converted.to_lean() or kind == "copysign"


def test_dontcare_exports_as_nan_without_evaluating_it(monkeypatch):
    def unexpected_evaluation(*args, **kwargs):
        raise AssertionError(
            "DontCare must not be evaluated during symbolic conversion"
        )

    monkeypatch.setattr(DontCare, "evaluate", unexpected_evaluation)
    model = SFG(outputs=Output(DontCare())).to_sympy()
    assert model.outputs[0] is sp.nan
    assert model.simplify().outputs[0] is sp.nan


@pytest.mark.parametrize("kind", ["mad", "mads", "select"])
def test_unused_dontcare_disappears_from_symbolic_expression(kind):
    a, b = Input(real_valued=True), Input(real_valued=True)
    if kind == "mad":
        value = MAD(a, b, DontCare(), do_add=False)
    elif kind == "mads":
        value = MADS(False, DontCare(), a, b, do_addsub=False)
    else:
        value = Select(Equal(a, a), a, DontCare())
    model = SFG([a, b], Output(value)).to_sympy()
    x, y = model.inputs
    expected = x if kind == "select" else -x * y if kind == "mads" else x * y
    assert model.outputs[0] == expected
    assert not model.has(sp.nan)


def test_complex_to_real_dontcare_retains_nan_placeholders():
    model = SFG(outputs=Output(DontCare())).complex_to_real().to_sympy()
    assert model.outputs.shape == (2, 1)
    assert all(value is sp.nan for value in model.outputs)


@pytest.mark.parametrize(
    ("predicate", "operation_type", "sympy_predicate"),
    [
        ("<", LessThan, sp.Lt),
        ("<=", LessThanOrEqual, sp.Le),
        (">", GreaterThan, sp.Gt),
        (">=", GreaterThanOrEqual, sp.Ge),
        ("==", Equal, sp.Eq),
        ("!=", NotEqual, sp.Ne),
    ],
)
def test_comparison_predicates_and_select(predicate, operation_type, sympy_predicate):
    for fixed in (False, True):
        a, b = Input(real_valued=True), Input(real_valued=True)
        comparison = operation_type(a, b) if fixed else Comparison(predicate, a, b)
        selected = Select(comparison, a + b, a - b)
        model = SFG([a, b], [Output(selected), Output(comparison)]).to_sympy()
        x, y = model.inputs
        condition = sympy_predicate(x, y)
        assert model.outputs[0] == sp.Piecewise((x + y, condition), (x - y, True))
        assert model.outputs[1] == sp.Piecewise((1, condition), (0, True))
        for left, right in ((-2, 1), (2, 2), (3, -1)):
            result = model.outputs.subs({x: left, y: right})
            decision = comparison.evaluate(left, right)
            assert result[0] == selected.evaluate(decision, left + right, left - right)
            assert result[1] == int(decision)


def test_select_with_comparison_subclass_and_nested_graph():
    class CustomComparison(LessThan):
        pass

    a, b = Input(real_valued=True), Input(real_valued=True)
    inner = SFG([a, b], Output(CustomComparison(a, b)))
    x, y = Input(real_valued=True), Input(real_valued=True)
    model = SFG([x, y], Output(Select(inner(x, y), x, y))).to_sympy()
    u, v = model.inputs
    assert model.outputs[0] == sp.Piecewise((u, u < v), (v, True))


def test_boolean_select_branches_and_arithmetic_consumers():
    a, b = Input(real_valued=True), Input(real_valued=True)
    condition = LessThan(a, b)
    chosen = Select(condition, Equal(a, b), GreaterThan(a, b))
    model = SFG([a, b], [Output(chosen), Output(2 * condition)]).to_sympy()
    x, y = model.inputs
    for left, right, expected in ((1, 2, (0, 2)), (2, 2, (0, 0)), (3, 2, (1, 0))):
        assert model.outputs.subs({x: left, y: right}) == sp.Matrix(expected)


@pytest.mark.parametrize(
    "comparison_type", [ComparisonType.EQUAL, ComparisonType.NOT_EQUAL]
)
def test_complex_equality_predicates(comparison_type):
    a, b = Input(), Input()
    operation = Comparison(comparison_type, a, b)
    model = SFG([a, b], Output(operation)).to_sympy()
    x, y = model.inputs
    for left, right in ((2 + 3j, 2 + 3j), (2 + 3j, 2 - 3j)):
        assert model.outputs[0].subs({x: left, y: right}) == int(
            operation.evaluate(left, right)
        )


@pytest.mark.parametrize("replacement", [0, 2, Fraction(2, 3), 2 + 3j])
def test_symbolic_replace_zero(replacement):
    u = Input()
    operation = ReplaceZero(replacement, u)
    model = SFG(u, Output(operation)).to_sympy()
    x = model.inputs[0]
    expected = sp.Piecewise((sp.sympify(replacement), sp.Eq(x, 0)), (x, True))
    assert model.outputs[0] == expected
    for sample in (0, -0.0, 2, -3, 1e-300, 3j):
        assert complex(model.outputs[0].subs(x, sample)) == pytest.approx(
            operation.evaluate(sample)
        )


def test_real_replace_zero_does_not_add_projections():
    u = Input()
    model = SFG(u, Output(ReplaceZero(2, u, real_valued=True))).to_sympy()
    assert not model.has(sp.re, sp.im)
    x = model.inputs[0]
    assert model.outputs[0] == sp.Piecewise((2, sp.Eq(x, 0)), (x, True))


def test_conditional_feedback_matches_simulation():
    u = Input(real_valued=True)
    delay = Delay(initial_value=-1)
    value = Select(LessThan(delay, Constant(0)), u, -u)
    delay.input(0).connect(value)
    graph = SFG(u, Output(value))
    model = graph.to_sympy()
    assert isinstance(model, StatefulSymbolicSFG)
    simulation = Simulation(graph, [(2, 3, 4, 5)])
    state = model.initial_state
    for sample in (2, 3, 4, 5):
        values = {model.inputs[0]: sample, model.states[0]: state[0]}
        assert float(model.outputs[0].subs(values)) == simulation.step()[0]
        state = model.next_state.subs(values, simultaneous=True)
    with pytest.raises(ValueError, match="must be affine"):
        model.to_ss()


def test_coefficient_policies_and_metadata():
    u = Input()
    graph = SFG(
        u,
        Output(
            ConstantMultiplication(2, u, name="gain")
            + Constant(Fraction(1, 3), name="bias")
        ),
    )
    numeric = graph.to_sympy()
    named = graph.to_sympy(coefficients="name")
    identified = graph.to_sympy(coefficients="graph_id")
    gain = graph.find_by_type(ConstantMultiplication)[0]
    bias = graph.find_by_type(Constant)[0]
    u0 = numeric.inputs[0]
    assert numeric.outputs[0] == 2 * u0 + sp.Rational(1, 3)
    assert named.outputs[0] == sp.Symbol("gain") * u0 + sp.Symbol("bias")
    assert identified.outputs[0] == sp.Symbol(gain.graph_id) * u0 + sp.Symbol(
        bias.graph_id
    )
    assert named.parameters[gain.graph_id] == sp.Symbol("gain")
    assert named.parameter_values == {
        sp.Symbol("gain"): 2,
        sp.Symbol("bias"): sp.Rational(1, 3),
    }
    assert named.outputs.subs(named.parameter_values) == numeric.outputs
    assert named.inputs.shape == (1, 1)
    assert not hasattr(named, "states")
    assert named.input_ids == tuple(op.graph_id for op in graph.input_operations)
    assert named.output_ids == tuple(op.graph_id for op in graph.output_operations)
    with pytest.raises(TypeError):
        named.outputs[0] = 0


def test_mixed_coefficients_and_explicit_expressions():
    u = Input()
    graph = SFG(u, Output(ConstantMultiplication(2, u) + Constant(3)))
    gain = graph.find_by_type(ConstantMultiplication)[0]
    a = sp.Symbol("a")
    model = graph.to_sympy(coefficients={gain.graph_id: 2 * a})
    assert model.outputs[0] == 2 * a * model.inputs[0] + 3
    assert not model.parameter_values
    with pytest.raises(ValueError, match="nonzero affine offsets"):
        model.to_ss().to_numeric({a: 1})

    u = Input()
    graph = SFG(u, Output(ConstantMultiplication(2, u)))
    gain = graph.find_by_type(ConstantMultiplication)[0]
    ss = graph.to_sympy(coefficients={gain.graph_id: 2 * a}).to_ss()
    with pytest.raises(ValueError, match="Unresolved coefficient"):
        ss.to_numeric()
    np.testing.assert_array_equal(ss.to_numeric({a: 3}).D, [[6]])


def test_duplicate_names_fallback_and_reserved_names():
    u = Input()
    graph = SFG(
        u,
        [
            Output(ConstantMultiplication(2, u, name="same")),
            Output(ConstantMultiplication(2, u, name="same")),
            Output(ConstantMultiplication(2, u, name="u0")),
            Output(ConstantMultiplication(2, u)),
        ],
    )
    model = graph.to_sympy(coefficients="name")
    assert len(set(model.parameters.values())) == 4
    assert not (set(model.inputs) & set(model.parameters.values()))
    unnamed = next(
        op for op in graph.find_by_type(ConstantMultiplication) if not op.name
    )
    assert model.parameters[unnamed.graph_id] == sp.Symbol(unnamed.graph_id)
    assert graph.to_sympy(coefficients="name").outputs == model.outputs


def test_explicit_parameter_sharing():
    u = Input()
    graph = SFG(u, Output(ConstantMultiplication(2, u) + ConstantMultiplication(2, u)))
    a = sp.Symbol("a")
    policy = {op.graph_id: a for op in graph.find_by_type(ConstantMultiplication)}
    model = graph.to_sympy(coefficients=policy)
    assert model.outputs[0] == 2 * a * model.inputs[0]
    assert model.parameter_values == {a: 2}
    graph.find_by_type(ConstantMultiplication)[0].value = 3
    with pytest.raises(ValueError, match="inconsistent stored values"):
        graph.to_sympy(coefficients=policy)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (3, sp.Integer(3)),
        (Fraction(2, 3), sp.Rational(2, 3)),
        (0.1, sp.Float(0.1)),
        (2 + 3j, sp.Float(2) + sp.Float(3) * sp.I),
        (apy.fx(0.5, 2, 4), sp.Rational(1, 2)),
        (apy.fp(0.5, 5, 10), sp.Rational(1, 2)),
        (apy.fx(0.5 + 0.25j, 2, 4), sp.Rational(1, 2) + sp.I / 4),
    ],
)
def test_numerical_values(value, expected):
    model = SFG(outputs=Output(Constant(value))).to_sympy()
    assert model.outputs[0] == expected


def test_symbolic_iir_state_space_and_transfer_function():
    u = Input()
    delay = Delay(initial_value=3)
    output = ConstantMultiplication(0.5, delay, name="a") + ConstantMultiplication(
        2, u, name="b"
    )
    delay.input(0).connect(output)
    graph = SFG(u, Output(output))
    before = graph.to_lean()
    model = graph.to_sympy(coefficients="name")
    assert isinstance(model, StatefulSymbolicSFG)
    a, b, z = sp.symbols("a b z")
    x, u = model.states[0], model.inputs[0]
    assert model.outputs[0] == a * x + b * u
    assert model.next_state == model.outputs
    assert model.initial_state == sp.Matrix([3])
    ss = model.to_ss()
    assert tuple(sp.Matrix([[v]]) for v in (a, b, a, b)) == (ss.A, ss.B, ss.C, ss.D)
    assert sp.cancel(model.to_tf()[0, 0] - b / (1 - a / z)) == 0
    assert sp.cancel(ss.zero_input_response()[0] - 3 * a * z / (z - a)) == 0
    numeric = ss.to_numeric()
    reference_graph = graph()
    reference_graph.find_by_type(Delay)[0].initial_value = 0
    reference = reference_graph.to_ss()
    for matrix in ("A", "B", "C", "D"):
        np.testing.assert_allclose(getattr(numeric, matrix), getattr(reference, matrix))
    np.testing.assert_array_equal(ss.to_numeric({a: 1}).A, [[1]])
    assert graph.to_lean() == before


def test_affine_offsets_and_zero_input_response():
    u = Input()
    delay = Delay(initial_value=2)
    delay.input(0).connect(delay + u + Constant(3))
    model = SFG(u, Output(delay + Constant(5))).to_sympy()
    ss = model.to_ss()
    assert ss.state_offset == sp.Matrix([3])
    assert ss.output_offset == sp.Matrix([5])
    z = sp.Symbol("z")
    assert model.to_tf() == sp.Matrix([[1 / (z - 1)]])
    # With no input: x[n] = 2 + 3*n and y[n] = 7 + 3*n.
    assert (
        sp.cancel(
            ss.zero_input_response()[0] - (7 * z / (z - 1) + 3 * z / (z - 1) ** 2)
        )
        == 0
    )
    with pytest.raises(ValueError, match="nonzero affine offsets"):
        ss.to_numeric()


def test_mimo_and_multiple_simultaneous_states():
    a, b = Input(), Input()
    first = Delay(a, initial_value=2)
    second = Delay(first + b, initial_value=4)
    model = SFG([b, a], [Output(second), Output(a + first)]).to_sympy()
    assert isinstance(model, StatefulSymbolicSFG)
    z = sp.Symbol("z")
    expected = sp.Matrix([[1 / z, 1 / z**2], [0, 1 + 1 / z]])
    assert (model.to_tf() - expected).applyfunc(sp.cancel) == sp.zeros(2, 2)
    state_symbols = dict(zip(model.state_ids, model.states, strict=True))
    graph = SFG([b, a], [Output(second), Output(a + first)])
    for delay in graph.find_by_type(Delay):
        source = delay.input(0).connected_source
        index = model.state_ids.index(delay.graph_id)
        if isinstance(source.operation, Input):
            assert model.next_state[index] == model.inputs[1]
        else:
            previous = next(
                op for op in graph.find_by_type(Delay) if op.graph_id != delay.graph_id
            )
            assert (
                model.next_state[index]
                == state_symbols[previous.graph_id] + model.inputs[0]
            )


def test_updates_match_numerical_evaluation():
    u = Input()
    delay = Delay(initial_value=2)
    value = ConstantMultiplication(Fraction(1, 2), delay) + u + Constant(1)
    delay.input(0).connect(value)
    graph = SFG(u, [Output(value), Output(delay)])
    model = graph.to_sympy(coefficients="graph_id")
    assert isinstance(model, StatefulSymbolicSFG)
    state = model.initial_state
    samples = (1, -3, 0, 5)
    simulation = Simulation(graph, [samples])
    for sample in samples:
        values = {**model.parameter_values, model.inputs[0]: sample}
        values.update(zip(model.states, state, strict=True))
        result = model.outputs.subs(values, simultaneous=True)
        reference = simulation.step()
        np.testing.assert_allclose(
            np.array(result, dtype=float).ravel(), np.array(reference, dtype=float)
        )
        state = model.next_state.subs(values, simultaneous=True)


def test_nested_graph_ids_and_feedback_across_interfaces():
    u = Input()
    inner = SFG(u, Output(ConstantMultiplication(2, u, name="gain")))
    outer_u = Input()
    graph = SFG(outer_u, [Output(inner(outer_u)), Output(inner(outer_u))])
    model = graph.to_sympy(coefficients="graph_id")
    assert len(model.parameters) == 2
    assert all(key.startswith("sfg") and ".cmul" in key for key in model.parameters)
    assert len(set(model.parameters.values())) == 2
    assert len(graph.find_by_type(SFG)) == 2

    inner_u = Input()
    inner = SFG(inner_u, Output(Delay(inner_u, initial_value=4)))
    block = inner()
    u = Input()
    value = u + block
    block.input(0).connect(value)
    model = SFG(u, Output(value)).to_sympy()
    assert isinstance(model, StatefulSymbolicSFG)
    assert model.state_ids == ("sfg0.t0",)
    assert model.next_state[0] == model.states[0] + model.inputs[0]
    assert model.initial_state[0] == 4
    z = sp.Symbol("z")
    assert model.to_tf() == sp.Matrix([[z / (z - 1)]])


def test_composite_expansion_keeps_generated_constants_numerical():
    class Composite(R2Butterfly):
        _sympy = Operation._sympy

        def evaluate(self, a, b, data_type=None):
            return tuple(SymmetricTwoportAdaptor(0.25, a, b).outputs)

    a, b = Input(), Input()
    operation = Composite(a, b)
    graph = SFG([a, b], [Output(operation.output(0)), Output(operation.output(1))])
    model = graph.to_sympy(coefficients="graph_id")
    assert not model.parameters
    np.testing.assert_allclose(
        np.array(model.to_tf(), dtype=float), [[-0.25, 1.25], [0.75, 0.25]]
    )


def test_stateful_multi_output_composite_expansion():
    class Composite(Negation):
        _sympy = Operation._sympy

        def __init__(self, source=None):
            AbstractOperation.__init__(
                self, input_count=1, output_count=2, input_sources=[source]
            )

        def to_sfg(self):
            u = Input()
            state = Delay(initial_value=7)
            state.input(0).connect(u + state)
            return SFG(u, [Output(state), Output(u - state)])

    u = Input()
    composite = Composite(u)
    model = SFG(
        u, [Output(composite.output(1)), Output(composite.output(0))]
    ).to_sympy()
    assert isinstance(model, StatefulSymbolicSFG)
    assert model.initial_state == sp.Matrix([7])
    assert model.next_state[0] == model.inputs[0] + model.states[0]
    assert model.outputs == sp.Matrix(
        [model.inputs[0] - model.states[0], model.states[0]]
    )


@pytest.mark.parametrize(
    ("build", "samples"),
    [
        (lambda a, b: -a, [3, 4]),
        (lambda a, b: a * b, [2 + 3j, 4 - 1j]),
        (lambda a, b: a / b, [2 + 3j, 4 - 1j]),
        (lambda a, b: Division(a, b, real_valued=True), [2, 4]),
        (
            lambda a, b: Addition(
                a, b, in0_scale=1, in1_scale=2, out0_scale=3, mul_j=True
            ),
            [2, 8],
        ),
        (
            lambda a, b: Subtraction(a, b, in0_scale=1, in1_scale=2, out0_scale=3),
            [2, 8],
        ),
        (lambda a, b: AddSub(False, a, b, in0_scale=1, mul_j=True), [2, 8]),
        (lambda a, b: SquareRoot(a), [3 + 4j, 1]),
        (lambda a, b: SquareRoot(a, real_valued=True), [4, 1]),
        (lambda a, b: Absolute(a), [3 + 4j, 1]),
        (lambda a, b: Absolute(a, real_valued=True), [-3, 1]),
        (lambda a, b: ComplexConjugate(a), [3 + 4j, 1]),
        (lambda a, b: ImaginaryMultiplication(a), [3 + 4j, 1]),
        (lambda a, b: Reciprocal(a), [3 + 4j, 1]),
        (lambda a, b: Reciprocal(a, real_valued=True), [3, 1]),
        (lambda a, b: ReciprocalSquareRoot(a), [3 + 4j, 1]),
        (lambda a, b: ReciprocalSquareRoot(a, real_valued=True), [4, 1]),
        (Min, [3, 4]),
        (Max, [3, 4]),
        (Comparator, [4, 3]),
        (R2Butterfly, [3 + 2j, 4 - 1j]),
        (lambda a, b: Rotation(8, 3, a), [3 + 2j, 1]),
        (lambda a, b: RightShift(2, a), [8, 1]),
        (lambda a, b: LeftShift(2, a), [8, 1]),
        (lambda a, b: Shift(-2, a), [8, 1]),
        (lambda a, b: MAD(a, b, a), [3, 4]),
        (lambda a, b: MAD(a, b, a, do_add=False), [3, 4]),
        (lambda a, b: MADS(False, a, b, a), [3, 4]),
        (lambda a, b: MADS(False, a, b, a, do_addsub=False), [3, 4]),
        (lambda a, b: ComplexToReal(a), [3 + 4j, 1]),
        (RealToComplex, [3, 4]),
    ],
)
def test_primitive_expressions_agree_with_numerical_operations(build, samples):
    a, b = Input(), Input()
    operation = build(a, b)
    graph = SFG([a, b], [Output(port) for port in operation.outputs])
    model = graph.to_sympy()
    values = dict(zip(model.inputs, samples, strict=True))
    result = np.array([complex(value.subs(values)) for value in model.outputs])
    expected = operation.evaluate(
        *(
            samples[0] if port.connected_source.operation is a else samples[1]
            for port in operation.inputs
        )
    )
    np.testing.assert_allclose(result, np.atleast_1d(expected))


def test_nonlinear_equations_remain_available():
    a, b = Input(), Input()
    model = SFG([a, b], Output(a * b)).to_sympy()
    assert model.outputs[0] == model.inputs[0] * model.inputs[1]
    for convert in (model.to_ss, model.to_tf):
        with pytest.raises(ValueError, match="must be affine"):
            convert()


def test_empty_stateless_autonomous_and_unused_interfaces():
    empty = SFG().to_sympy()
    assert empty.outputs.shape == (0, 1)
    assert empty.to_tf().shape == (0, 0)
    u, unused = Input(), Input()
    direct = SFG([u, unused], Output(u)).to_sympy()
    for model in (empty, direct):
        assert type(model) is SymbolicSFG
        for attribute in ("states", "next_state", "initial_state", "state_ids"):
            assert not hasattr(model, attribute)
            assert attribute not in repr(model)
    assert direct.to_tf() == sp.Matrix([[1, 0]])
    ss = direct.to_ss()
    assert ss.A.shape == (0, 0)
    assert ss.B.shape == (0, 2)
    assert ss.C.shape == (1, 0)
    np.testing.assert_array_equal(ss.to_numeric().D, [[1, 0]])
    constant = SFG(outputs=Output(Constant(3))).to_sympy().to_ss()
    assert constant.to_tf().shape == (1, 0)
    z = sp.Symbol("z")
    assert constant.zero_input_response() == sp.Matrix([3 * z / (z - 1)])
    state = Delay(initial_value=2)
    state.input(0).connect(state)
    autonomous = SFG(outputs=Output(state)).to_sympy().to_ss()
    assert autonomous.to_tf().shape == (1, 0)
    assert autonomous.zero_input_response() == sp.Matrix([2 * z / (z - 1)])


def test_custom_and_inherited_hooks():
    class Custom(Negation):
        def _sympy(self, inputs, output_index, context):
            return inputs[0] ** 3

    class Inherited(Addition):
        pass

    u = Input()
    model = SFG(u, Output(Custom(u))).to_sympy()
    assert model.outputs[0] == model.inputs[0] ** 3
    model = SFG(u, Output(Inherited(u, u))).to_sympy()
    assert model.outputs[0] == 2 * model.inputs[0]


@pytest.mark.parametrize("real_valued", [None, True])
def test_invalid_policies_and_transform_variables(real_valued):
    u = Input(real_valued=real_valued)
    graph = SFG(u, Output(ConstantMultiplication(2, u)))
    with pytest.raises(ValueError, match="coefficients must be"):
        graph.to_sympy(coefficients="invalid")
    with pytest.raises(ValueError, match="Unknown coefficient"):
        graph.to_sympy(coefficients={"missing": sp.Symbol("a")})
    gain_id = graph.find_by_type(ConstantMultiplication)[0].graph_id
    with pytest.raises(ValueError, match="input or state symbol"):
        graph.to_sympy(coefficients={gain_id: sp.Symbol("u0")})
    model = graph.to_sympy(coefficients={gain_id: sp.Symbol("z")})
    with pytest.raises(ValueError, match="transform variable also occurs"):
        model.to_tf()
    q = sp.Symbol("q")
    assert model.to_tf(z=q) == sp.Matrix([[sp.Symbol("z")]])
    with pytest.raises(TypeError, match="SymPy Symbol"):
        model.to_tf(z=1)


@pytest.mark.parametrize("real_valued", [None, False, True])
def test_input_symbols_respect_real_valued(real_valued):
    u = Input(real_valued=real_valued)
    model = SFG(u, Output(ComplexConjugate(u))).to_sympy()
    symbol = model.inputs[0]
    if real_valued:
        assert symbol.is_real is True
        assert model.outputs[0] == symbol
        assert model.to_tf() == sp.eye(1)
    else:
        # A potentially complex input is not assumed to be non-real.
        assert symbol.is_real is None
        assert model.outputs[0] == sp.conjugate(symbol)
        with pytest.raises(ValueError, match="must be affine"):
            model.to_tf()


@pytest.mark.parametrize("kind", [SignalType.BOOLEAN, SignalType.INTEGER])
def test_scalar_type_implies_real_symbols(kind):
    source = Input()
    delay = Delay(source, signal_type=kind)
    model = SFG(source, Output(delay)).to_sympy()
    assert model.inputs[0].is_real is True
    assert model.states[0].is_real is True


def test_mixed_input_assumptions_follow_interface_order():
    real = Input(real_valued=True)
    general = Input()
    model = SFG(
        [general, real],
        [Output(ComplexConjugate(real)), Output(ComplexConjugate(general))],
    ).to_sympy()
    assert model.inputs[0].is_real is None
    assert model.inputs[1].is_real is True
    assert model.outputs == sp.Matrix([model.inputs[1], sp.conjugate(model.inputs[0])])


def test_real_valued_operations_assume_real_operands_without_projections():
    a, b = Input(), Input()
    operations = [
        Division(a, b, real_valued=True),
        SquareRoot(a, real_valued=True),
        Absolute(a, real_valued=True),
        Reciprocal(a, real_valued=True),
        ReciprocalSquareRoot(a, real_valued=True),
        RealToComplex(a, b),
    ]
    model = SFG([a, b], [Output(op) for op in operations]).to_sympy()
    a, b = model.inputs
    assert model.outputs == sp.Matrix(
        [a / b, sp.sqrt(a), sp.Abs(a), 1 / a, 1 / sp.sqrt(a), a + sp.I * b]
    )


@pytest.mark.parametrize("real_valued", [None, True])
def test_explicit_complex_to_real_preserves_required_projections(real_valued):
    u = Input(real_valued=real_valued)
    split = ComplexToReal(u)
    model = SFG(u, [Output(port) for port in split.outputs]).to_sympy()
    symbol = model.inputs[0]
    expected = [symbol, 0] if real_valued else [sp.re(symbol), sp.im(symbol)]
    assert model.outputs == sp.Matrix(expected)


@pytest.mark.parametrize("real_input", [None, False, True])
@pytest.mark.parametrize("real_output", [None, False, True])
def test_complex_to_real_interfaces_and_symbol_assumptions(real_input, real_output):
    u = Input(real_valued=real_input)
    graph = SFG(u, Output(ImaginaryMultiplication(u), real_valued=real_output))
    converted = graph.complex_to_real()
    assert all(op.real_valued is True for op in converted.input_operations)
    assert all(op.real_valued is True for op in converted.output_operations)
    model = converted.to_sympy()
    assert all(symbol.is_real is True for symbol in model.inputs)
    assert all(sp.conjugate(expression) == expression for expression in model.outputs)
    assert graph.input_operations[0].real_valued is real_input
    assert graph.output_operations[0].real_valued is real_output


@pytest.fixture(params=["stateless", "stateful", "state_space"])
def transformable_result(request):
    a = sp.Symbol("a")
    u = Input(real_valued=True)
    state = (
        None if request.param == "stateless" else Delay(initial_value=Fraction(1, 3))
    )
    value = ConstantMultiplication(2, u if state is None else state) + Constant(3)
    if state is not None:
        value += u
        state.input(0).connect(value)
    graph = SFG(u, Output(value))
    gain_id = graph.find_by_type(ConstantMultiplication)[0].graph_id
    offset_id = graph.find_by_type(Constant)[0].graph_id
    model = graph.to_sympy(
        coefficients={gain_id: (a + 1) ** 2, offset_id: sp.sin(a) ** 2 + sp.cos(a) ** 2}
    )
    return model.to_ss() if request.param == "state_space" else model


def test_simplify_applies_to_symbolic_results_without_mutation(transformable_result):
    original = transformable_result
    assert original.has(sp.sin, sp.cos)
    simplified = original.simplify()
    assert type(simplified) is type(original)
    assert simplified is not original
    assert not simplified.has(sp.sin, sp.cos)
    assert original.has(sp.sin, sp.cos)
    assert sp.simplify(original) == simplified
    if isinstance(simplified, StatefulSymbolicSFG):
        assert not simplified.next_state.has(sp.sin, sp.cos)
        assert simplified.initial_state == original.initial_state
        assert simplified.state_ids == original.state_ids
    elif hasattr(simplified, "state_offset"):
        assert simplified.state_offset == sp.ones(1, 1)
        assert simplified.output_offset == sp.ones(1, 1)
    if isinstance(simplified, SymbolicSFG):
        assert simplified.input_ids == original.input_ids
        assert simplified.output_ids == original.output_ids


def test_replace_supports_patterns_and_mapping_on_results(transformable_result):
    original = transformable_result
    a = sp.Symbol("a")
    result, replacements = original.replace(sp.sin, sp.cos, map=True)
    assert type(result) is type(original)
    assert not result.has(sp.sin)
    assert result.has(sp.cos)
    assert replacements[sp.sin(a)] == sp.cos(a)
    assert original.replace(sp.sin, sp.cos) == result
    assert original.has(sp.sin)
    if isinstance(result, SymbolicSFG):
        assert 2 * sp.cos(a) ** 2 in result.parameters.values()


def test_replacements_preserve_matrix_dimensions(transformable_result):
    original = transformable_result
    replaced = original.replace(sp.Integer(1), sp.Integer(2))
    for name in (
        "inputs",
        "outputs",
        "states",
        "next_state",
        "initial_state",
        "A",
        "B",
        "C",
        "D",
    ):
        if hasattr(original, name):
            assert getattr(replaced, name).shape == getattr(original, name).shape


def test_result_numeric_evaluation_and_rewriting(transformable_result):
    original = transformable_result
    values = dict.fromkeys(original.free_symbols, sp.Rational(1, 3))
    evaluated = original.evalf(40, subs=values)
    assert type(evaluated) is type(original)
    assert not evaluated.free_symbols
    assert original.n(40, subs=values) == evaluated
    assert sp.N(original, 40, subs=values) == evaluated
    rewritten = original.rewrite(sp.exp)
    assert not rewritten.has(sp.sin, sp.cos)
    assert rewritten.has(sp.exp)
    assert original.atoms(sp.Symbol) == original.free_symbols


def test_substitution_updates_defaults_and_preserves_input_slots():
    u = Input(real_valued=True)
    graph = SFG(u, Output(ConstantMultiplication(2, u, name="a")))
    original = graph.to_sympy(coefficients="name")
    a, b = sp.symbols("a b")
    renamed = original.subs(a, b)
    assert renamed.outputs[0] == b * original.inputs[0]
    assert renamed.parameter_values == {b: 2}
    np.testing.assert_array_equal(renamed.to_ss().to_numeric().D, [[2]])
    fixed = original.subs({a: 5})
    assert fixed.outputs[0] == 5 * original.inputs[0]
    assert not fixed.parameter_values
    np.testing.assert_array_equal(fixed.to_ss().to_numeric().D, [[5]])
    assert original.xreplace({a: 5}) == fixed
    evaluated = original.subs({original.inputs[0]: 3})
    assert evaluated.inputs == original.inputs
    assert evaluated.outputs[0] == 3 * a
    assert evaluated.free_symbols == {a}
    assert not evaluated.has(original.inputs[0])
    assert original.parameter_values == {a: 2}


def test_input_and_state_renamings_follow_transformed_expressions():
    u = Input(real_valued=True)
    graph = SFG(u, Output(Delay(u, initial_value=2)))
    original = graph.to_sympy()
    assert isinstance(original, StatefulSymbolicSFG)
    u_new, x_new = sp.symbols("u_new x_new", real=True)
    renamed = original.subs({original.inputs[0]: u_new, original.states[0]: x_new})
    assert renamed.inputs == sp.Matrix([u_new])
    assert renamed.states == sp.Matrix([x_new])
    assert renamed.outputs == sp.Matrix([x_new])
    assert renamed.next_state == sp.Matrix([u_new])
    assert renamed.initial_state == original.initial_state
    assert renamed.state_ids == original.state_ids
    assert renamed.to_tf() == original.to_tf()


def test_transformed_shared_coefficients_drop_ambiguous_defaults():
    u = Input()
    graph = SFG(
        u,
        Output(
            ConstantMultiplication(2, u, name="a")
            + ConstantMultiplication(3, u, name="b")
        ),
    )
    a, b = sp.symbols("a b")
    transformed = graph.to_sympy(coefficients="name").subs(a, b)
    assert transformed.outputs[0] == 2 * b * transformed.inputs[0]
    assert b not in transformed.parameter_values
    with pytest.raises(ValueError, match="Unresolved coefficient"):
        transformed.to_ss().to_numeric()
    np.testing.assert_array_equal(transformed.to_ss().to_numeric({b: 4}).D, [[8]])


def test_algebraic_result_transformations_and_doit():
    u = Input()
    graph = SFG(u, Output(ConstantMultiplication(2, u)))
    graph_id = graph.find_by_type(ConstantMultiplication)[0].graph_id
    a = sp.Symbol("a")
    polynomial = graph.to_sympy(coefficients={graph_id: (a + 1) ** 2})
    assert polynomial.expand().parameters[graph_id] == a**2 + 2 * a + 1
    assert sp.expand(polynomial) == polynomial.expand()
    assert polynomial.expand().factor().parameters[graph_id] == (a + 1) ** 2
    rational = graph.to_sympy(coefficients={graph_id: (a**2 - 1) / (a - 1)})
    assert rational.cancel().parameters[graph_id] == a + 1
    fractions = graph.to_sympy(coefficients={graph_id: 1 / a + 1 / (a + 1)})
    assert fractions.together().parameters[graph_id] == (2 * a + 1) / (a * (a + 1))
    integral = graph.to_sympy(coefficients={graph_id: sp.Integral(a, (a, 0, 1))})
    assert integral.doit().outputs[0] == integral.inputs[0] / 2


def test_transformations_reach_initial_values_and_all_state_space_matrices():
    u = Input()
    original = SFG(u, Output(Delay(u, initial_value=2))).to_sympy()
    assert isinstance(original, StatefulSymbolicSFG)
    assert original.xreplace({sp.Integer(2): sp.Integer(3)}).initial_state == sp.Matrix(
        [3]
    )
    ss = original.to_ss()
    changed = ss.xreplace({sp.Integer(0): sp.Integer(4), sp.Integer(1): sp.Integer(5)})
    assert sp.Matrix([[4]]) == changed.A
    assert sp.Matrix([[5]]) == changed.B
    assert sp.Matrix([[5]]) == changed.C
    assert sp.Matrix([[4]]) == changed.D
    assert changed.state_offset == sp.Matrix([4])
    assert changed.output_offset == sp.Matrix([4])
    assert changed.initial_state == sp.Matrix([2])


def test_combinational_cycles_and_multirate():
    u = Input()
    graph = SFG(u, Output(u + u))
    add = graph.find_by_type(Addition)[0]
    add.input(0).signals[0].set_source(add.output(0))
    with pytest.raises(ValueError, match="combinational cycles"):
        graph.to_sympy()
    u = Input()
    graph = SFG(u, Output(Expansion(2, u)))
    with pytest.raises(ValueError, match="single-rate"):
        graph.to_sympy()
    assert graph.to_single_rate().sfg.to_sympy().to_tf().shape == (2, 1)


def test_unsupported_primitive():
    class Unsupported(Negation):
        _sympy = Operation._sympy

        def evaluate(self, a, data_type=None):
            raise TypeError("Numeric-only primitive")

    u = Input()
    with pytest.raises(NotImplementedError, match="Unsupported"):
        SFG(u, Output(Unsupported(u))).to_sympy()


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_nonfinite_values(value):
    with pytest.raises(ValueError, match="finite"):
        SFG(outputs=Output(Constant(value))).to_sympy()


def test_missing_optional_dependency(monkeypatch):
    original_import = builtins.__import__

    def without_sympy(name, *args, **kwargs):
        if name == "sympy":
            raise ImportError("SymPy is not installed")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_sympy)
    with pytest.raises(ImportError, match=r"b-asic\[symbolic\]"):
        SFG().to_sympy()
