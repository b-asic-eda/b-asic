"""Numerical and interface tests for adaptive filter graphs."""

import numpy as np
import pytest

from b_asic.comparison_operations import ConstantSemiSelect, Select
from b_asic.core_operations import ComplexConjugate, GivensRotation, Multiplication
from b_asic.fft_operations import R2Butterfly
from b_asic.sfg_generators import (
    frequency_domain_lms,
    lattice_lms,
    lattice_rls,
    lms,
    qrd_rls,
    rls,
)
from b_asic.signal_generator import ZeroPad
from b_asic.simulation import Simulation
from b_asic.special_arithmetic_operations import ConditionalNegation
from b_asic.special_operations import Delay
from b_asic.utility_operations import ComplexToReal, RealToComplex


@pytest.mark.parametrize("method", ["lms", "nlms"])
@pytest.mark.parametrize("taps", [1, 4])
@pytest.mark.parametrize("complex_data", [False, True])
def test_lms_reference(method, taps, complex_data):
    rng = np.random.default_rng(82)
    x = rng.normal(size=40)
    desired = rng.normal(size=40)
    weights = np.linspace(0.1, 0.4, taps)
    if complex_data:
        x = x + 1j * rng.normal(size=len(x))
        desired = desired + 1j * rng.normal(size=len(x))
        weights = weights + 0.2j
    initial_weights = weights.copy()
    history = np.zeros(taps, dtype=x.dtype)
    expected_y, expected_e = [], []
    for sample, target in zip(x, desired, strict=True):
        history[1:] = history[:-1]
        history[0] = sample
        y = np.dot(weights, history)
        error = target - y
        gain = 0.05
        if method == "nlms":
            gain /= 0.001 + np.vdot(history, history).real
        weights = weights + gain * error * history.conj()
        expected_y.append(y)
        expected_e.append(error)

    graph = lms(
        taps,
        0.05,
        update_method=method,
        initial_weights=initial_weights,
        epsilon=0.001,
        data_type="complex" if complex_data else "real",
    )
    sim = Simulation(graph, [ZeroPad(x), ZeroPad(desired)])
    sim.run_for(len(x))
    np.testing.assert_allclose(sim.results["out0"], expected_y, atol=1e-12)
    np.testing.assert_allclose(sim.results["out1"], expected_e, atol=1e-12)


def test_lms_custom_update():
    calls = []

    def leaky_lms(weights, samples, error, step_size):
        calls.append(len(weights))
        return [
            0.9 * w + step_size * error * ComplexConjugate(x)
            for w, x in zip(weights, samples, strict=True)
        ]

    graph = lms(1, 0.1, update_method=leaky_lms, initial_weights=[1])
    sim = Simulation(graph, [1, 2])
    sim.run_for(3)
    np.testing.assert_allclose(sim.results["out0"], [1, 1, 1])
    assert calls == [1]


def test_lms_custom_update_retains_independent_nodes():
    retained = []

    def hold(weights, samples, error, step_size):
        retained.extend(weights)
        return weights

    graph = lms(1, update_method=hold, initial_weights=[2])
    assert retained[0].operation is not graph.find_by_type(Delay)[0]
    assert Simulation(graph, [3, 0]).step() == [6, -6]


@pytest.mark.parametrize("method", ["lms", "nlms"])
def test_lms_zero_step_and_initial_weights(method):
    graph = lms(2, 0, update_method=method, initial_weights=[2, -1])
    sim = Simulation(graph, [ZeroPad([1, 2, 3, 0]), 0])
    sim.run_for(4)
    np.testing.assert_allclose(sim.results["out0"], [2, 3, 4, -3])


def test_lms_defaults_and_silence():
    graph = lms(3, update_method="nlms")
    assert graph.name == "Adaptive FIR filter"
    assert graph.input_count == graph.output_count == 2
    assert len(graph.find_by_type_name(Delay.type_name())) == 5
    sim = Simulation(graph, [0, 1])
    sim.run_for(5)
    np.testing.assert_array_equal(sim.results["out0"], np.zeros(5))
    np.testing.assert_array_equal(sim.results["out1"], np.ones(5))
    assert lms(1, name="custom").name == "custom"


def test_lms_converges():
    rng = np.random.default_rng(14)
    x = rng.normal(size=600)
    desired = np.convolve(x, [0.5, -0.25, 0.1])[: len(x)]
    sim = Simulation(lms(3, 0.05), [ZeroPad(x), ZeroPad(desired)])
    sim.run_for(len(x))
    np.testing.assert_allclose(sim.results["out0"][-20:], desired[-20:], atol=1e-9)


@pytest.mark.parametrize("taps", [0, -1])
def test_lms_invalid_taps(taps):
    with pytest.raises(ValueError, match="taps must be positive"):
        lms(taps)


@pytest.mark.parametrize("taps", [True, 1.5])
def test_lms_noninteger_taps(taps):
    with pytest.raises(TypeError, match="taps must be an integer"):
        lms(taps)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"step_size": -0.1}, "step_size"),
        ({"step_size": np.nan}, "step_size"),
        ({"step_size": np.inf}, "step_size"),
        ({"update_method": "unknown"}, "update_method"),
        ({"epsilon": 0}, "epsilon"),
        ({"epsilon": np.inf}, "epsilon"),
        ({"initial_weights": []}, "exactly taps"),
        ({"initial_weights": [np.nan]}, "finite values"),
        ({"update_method": lambda *args: []}, "exactly taps"),
    ],
)
def test_lms_invalid_arguments(kwargs, message):
    with pytest.raises(ValueError, match=message):
        lms(1, **kwargs)


def test_lms_invalid_custom_sources():
    with pytest.raises(TypeError, match="signal sources"):
        lms(1, update_method=lambda *args: [1])


def _check_outputs(graph, x, d, expected, block_size=1, *, data_type="real"):
    """Run one graph iteration per block and reconstruct the two streams."""
    streams = [v for data in (x, d) for v in data.reshape(-1, block_size).T]
    split = data_type == "split"
    if split:
        streams = [part for v in streams for part in (v.real, v.imag)]
        assert not graph.find_by_type(ComplexToReal)
        assert not graph.find_by_type(RealToComplex)
        assert not graph.find_by_type(ComplexConjugate)
    for port in (*graph.input_operations, *graph.output_operations):
        assert port.real_valued is (data_type != "complex")
    assert graph.input_count == graph.output_count == len(streams)
    sim = Simulation(graph, [ZeroPad(v) for v in streams])
    sim.run_for(len(x) // block_size)
    outputs = np.column_stack(
        [sim.results[f"out{i}"] for i in range(graph.output_count)]
    )
    if data_type != "complex":
        np.testing.assert_array_equal(outputs.imag, 0)
    if split:
        outputs = outputs[:, ::2] + 1j * outputs[:, 1::2]
    for actual, reference in zip(
        np.hsplit(outputs, 2), (expected, d - expected), strict=True
    ):
        actual = actual.ravel()
        np.testing.assert_allclose(actual, reference, rtol=1e-10, atol=1e-11)


@pytest.mark.parametrize("method", ["leaky", "sign_error", "sign_data", "sign_sign"])
def test_lms_variants(method):
    x = np.array([0, 1, -2, 0, 3, 0, -0.5, 1])
    d = np.array([0, 1, 2, -1, 0, 2, 1, 0])
    w = np.array([1.0, -0.25])
    graph = lms(2, 0.1, update_method=method, initial_weights=w, leakage=0.2)
    if method.startswith("sign"):
        # Only the FIR itself requires variable-by-variable multipliers.
        assert len(graph.find_by_type(Multiplication)) == 2
        assert not graph.find_by_type(Select)
    expected = []
    for i, target in enumerate(d):
        u = np.array([x[i], x[i - 1] if i else 0])
        expected.append(w @ u)
        error = target - expected[-1]
        if method in ("sign_error", "sign_sign"):
            error = np.sign(error)
        if method in ("sign_data", "sign_sign"):
            u = np.sign(u)
        if method == "leaky":
            w *= 0.98
        w += 0.1 * error * u
    _check_outputs(graph, x, d, expected)
    if method.startswith("sign"):
        expanded = graph.expand(ConditionalNegation)
        count = len(graph.find_by_type(ConditionalNegation))
        assert len(expanded.find_by_type(Select)) == count
        assert len(expanded.find_by_type(ConstantSemiSelect)) == count
        _check_outputs(expanded, x, d, expected)


def _signals(length, complex_data):
    rng = np.random.default_rng(132)
    data = rng.normal(size=(2, length))
    if complex_data:
        data = data + 1j * rng.normal(size=data.shape)
    data[0, :2] = 0
    return data


def _regressors(x, taps):
    return np.lib.stride_tricks.sliding_window_view(np.pad(x, (taps - 1, 0)), taps)[
        :, ::-1
    ]


def _custom_lms(weights, samples, error, step_size):
    # Return proposed weights, not increments. Non-unit retention exposes
    # callbacks that accidentally chain the proposals within a block.
    return [
        0.99 * w + step_size * error * ComplexConjugate(u)
        for w, u in zip(weights, samples, strict=True)
    ]


@pytest.mark.parametrize(
    ("generator", "block", "delay"),
    [
        (lms, 1, 0),
        (lms, 1, 2),
        (lms, 3, 0),
        (lms, 3, 2),
        (frequency_domain_lms, 3, 0),
        (frequency_domain_lms, 3, 2),
    ],
)
@pytest.mark.parametrize(
    ("method", "data_type"),
    [
        (method, data_type)
        for method in (
            "lms",
            "nlms",
            "leaky",
            "vss",
            "pnlms",
            "za_lms",
            "lmf",
            _custom_lms,
        )
        for data_type in ("real", "complex", "split")
    ]
    + [(method, "real") for method in ("sign_error", "sign_data", "sign_sign")],
)
def test_shared_lms_updates(generator, block, delay, method, data_type):
    """Compare every realization with a sample-wise NumPy reference."""
    lag = delay * block
    real = data_type == "real"
    x, d = _signals(24, not real)
    x *= 0.4
    d *= 0.5
    taps = 4
    w = np.array([0.1, -0.05, 0.02, -0.1], dtype=x.dtype)
    if not real:
        w += 0.1j
    mu = 0.02
    graph = generator(
        taps,
        step_size=mu,
        initial_weights=w,
        update_method=method,
        epsilon=0.025,
        leakage=0.2,
        vss_threshold=0.4,
        proportionate_floor=0.09,
        attraction=0.03,
        block_size=block,
        delay=delay,
        data_type=data_type,
    )
    if method in ("sign_error", "sign_data", "sign_sign"):
        assert graph.find_by_type(ConditionalNegation)
    if real and not callable(method):
        assert not graph.find_by_type(ComplexConjugate)
    u = _regressors(x, taps)
    expected = np.zeros_like(d)
    for start in range(0, len(x), block):
        delta = np.zeros_like(w)
        for n in range(start, start + block):
            expected[n] = w @ u[n]
            data = u[n - lag] if n >= lag else np.zeros_like(w)
            e = d[n - lag] - expected[n - lag] if n >= lag else 0
            correction = mu * e * data.conj()
            if method == "nlms":
                correction /= 0.025 + np.sum(abs(data) ** 2)
            elif method == "leaky":
                correction -= mu * 0.2 * w
            elif method == "sign_error":
                correction = mu * np.sign(e) * data
            elif method == "sign_data":
                correction = mu * e * np.sign(data)
            elif method == "sign_sign":
                correction = mu * np.sign(e) * np.sign(data)
            elif method == "vss":
                correction *= abs(e) ** 2 / (0.4 + abs(e) ** 2)
            elif method == "pnlms":
                gains = np.maximum(abs(w), 0.09)
                gains /= gains.sum()
                correction *= gains / (0.025 + gains @ abs(data) ** 2)
            elif method == "za_lms":
                correction -= mu * 0.03 * w / np.where(abs(w) <= 0.025, np.inf, abs(w))
            elif method == "lmf":
                correction *= abs(e) ** 2
            elif method is _custom_lms:
                correction -= 0.01 * w
            delta += correction
        w += delta
    _check_outputs(graph, x, d, expected, block, data_type=data_type)


@pytest.mark.parametrize("method", ["nlms", "pnlms", "za_lms", "vss", "lmf"])
def test_lms_zero_initialization_and_silence(method):
    sim = Simulation(lms(3, update_method=method), [ZeroPad([0, 0, 1, 1]), 1])
    sim.run_for(4)
    np.testing.assert_array_equal(sim.results["out0"][:3], [0, 0, 0])
    assert sim.results["out0"][3] > 0


@pytest.mark.parametrize("generator", [lms, frequency_domain_lms])
@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("update_method", "invalid"),
        ("epsilon", 0),
        ("leakage", -0.1),
        ("attraction", -0.1),
        ("vss_threshold", np.inf),
        ("proportionate_floor", 0),
    ],
)
def test_shared_lms_invalid_parameters(generator, key, value):
    with pytest.raises(ValueError, match=key):
        generator(2, block_size=1, **{key: value})


@pytest.mark.parametrize("delay", [0, 1, 5])
def test_lms_adaptation_delay(delay):
    x, d = _signals(32, True)
    w = np.array([0.3j, 0.1, -0.1])
    graph = lms(3, 0.02, delay=delay, initial_weights=w, data_type="complex")
    expected, gradients = [], []
    for target, u in zip(d, _regressors(x, 3), strict=True):
        expected.append(w @ u)
        gradients.append((target - expected[-1]) * u.conj())
        if len(gradients) > delay:
            w += 0.02 * gradients[-delay - 1]
    _check_outputs(graph, x, d, expected, data_type="complex")
    assert len(graph.find_by_type(Delay)) == 5 + 2 * delay


@pytest.mark.parametrize("generator", [lms, frequency_domain_lms])
@pytest.mark.parametrize(("taps", "size"), [(1, 1), (2, 5), (4, 4), (7, 2)])
@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
def test_block_filters(generator, taps, size, data_type):
    x, d = _signals(10 * size, data_type != "real")
    w = np.linspace(-0.2, 0.1, taps).astype(x.dtype)
    graph = generator(
        taps, step_size=0.01, block_size=size, initial_weights=w, data_type=data_type
    )
    if generator is frequency_domain_lms and taps + size > 2 and data_type != "split":
        assert graph.find_by_type(R2Butterfly)
    for ports, names in [
        (graph.input_operations, ("x", "d")),
        (graph.output_operations, ("y", "e")),
    ]:
        labels = [f"{v}[{i}]" for v in names for i in range(size)]
        if generator is lms and size == 1:
            labels = list(names)
        if data_type == "split":
            labels = [
                f"{label}_{part}" for label in labels for part in ("real", "imag")
            ]
        assert [op.name for op in ports] == labels
    expected = np.empty_like(x)
    u = _regressors(x, taps)
    for i in range(0, len(x), size):
        block = slice(i, i + size)
        expected[block] = u[block] @ w
        w += 0.01 * u[block].conj().T @ (d[block] - expected[block])
    _check_outputs(graph, x, d, expected, size, data_type=data_type)


def test_fft_zero_attraction_does_not_amplify_roundoff():
    # The first block leaves the last five taps exactly zero in real arithmetic.
    x, d = _signals(24, False)
    graphs = [
        generate(8, block_size=3, update_method="za_lms")
        for generate in (lms, frequency_domain_lms)
    ]
    signals = [v for stream in (x, d) for v in stream.reshape(-1, 3).T]
    results = []
    for graph in graphs:
        sim = Simulation(graph, [ZeroPad(v) for v in signals])
        sim.run_for(8)
        results.append(np.array([sim.results[f"out{i}"] for i in range(6)]))
    np.testing.assert_allclose(*results, atol=1e-12)


@pytest.mark.parametrize("generator", [rls, qrd_rls, lattice_rls])
@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
@pytest.mark.parametrize(("taps", "lam"), [(1, 0.99), (4, 1.0), (5, 0.92)])
def test_rls_against_weighted_least_squares(generator, data_type, taps, lam):
    complex_data = data_type != "real"
    x, d = _signals(32, complex_data)
    u = _regressors(x, taps)
    delta = 0.3
    prior = delta * np.ones(taps)
    initial = np.zeros(taps, dtype=x.dtype)
    kwargs = {}
    if generator is lattice_rls:
        prior /= lam ** np.arange(taps)
    else:
        initial[:] = 0.2 + 0.1j if complex_data else 0.2
        kwargs["initial_weights"] = initial
    graph = generator(taps, lam, delta=delta, data_type=data_type, **kwargs)
    if generator is qrd_rls and not complex_data:
        assert len(graph.find_by_type(GivensRotation)) == taps * (taps + 1) // 2
    # Refit using all earlier observations, independently of the recursions.
    expected = []
    for n, row in enumerate(u):
        scale = np.sqrt(lam ** np.arange(n - 1, -1, -1))
        ridge = np.sqrt(prior * lam**n)
        design = np.vstack((np.diag(ridge), scale[:, None] * u[:n]))
        targets = np.concatenate((ridge * initial, scale * d[:n]))
        expected.append(row @ np.linalg.lstsq(design, targets, rcond=None)[0])
    _check_outputs(graph, x, d, expected, data_type=data_type)


@pytest.mark.parametrize("taps", [1, 4])
@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
def test_lattice_lms(taps, data_type):
    x, d = _signals(32, data_type != "real")
    w, kf, kb, previous = np.zeros((4, taps), dtype=x.dtype)
    expected = []
    for sample, target in zip(x, d, strict=True):
        f = np.empty_like(w)
        b = np.empty_like(w)
        f[0] = b[0] = sample
        for i in range(1, taps):
            f[i] = f[i - 1] - kf[i] * previous[i - 1]
            b[i] = previous[i - 1] - kb[i] * f[i - 1]
        expected.append(w @ b)
        w += 0.03 * (target - np.cumsum(w * b)) * b.conj()
        kf[1:] += 0.02 * f[1:] * previous[:-1].conj()
        kb[1:] += 0.02 * b[1:] * f[:-1].conj()
        previous = b
    graph = lattice_lms(taps, 0.03, reflection_step_size=0.02, data_type=data_type)
    _check_outputs(graph, x, d, expected, data_type=data_type)


@pytest.mark.parametrize(
    "generator", [lms, frequency_domain_lms, rls, qrd_rls, lattice_lms, lattice_rls]
)
def test_filter_data_type(generator):
    kwargs = {"block_size": 1} if generator is frequency_domain_lms else {}
    graph = generator(2, **kwargs)
    assert all(
        port.real_valued for port in (*graph.input_operations, *graph.output_operations)
    )
    assert not graph.find_by_type(ComplexConjugate)
    with pytest.raises(ValueError, match="data_type"):
        generator(2, data_type="invalid", **kwargs)


@pytest.mark.parametrize("generator", [lms, frequency_domain_lms, rls, qrd_rls])
def test_real_initial_weights(generator):
    kwargs = {"block_size": 1} if generator is frequency_domain_lms else {}
    with pytest.raises(ValueError, match="initial_weights"):
        generator(2, initial_weights=[1j, 0], **kwargs)
    graph = generator(2, initial_weights=[1 + 0j, 0], **kwargs)
    assert all(np.isrealobj(delay.initial_value) for delay in graph.find_by_type(Delay))


@pytest.mark.parametrize("generator", [lms, frequency_domain_lms])
@pytest.mark.parametrize("method", ["sign_error", "sign_data", "sign_sign"])
@pytest.mark.parametrize("data_type", ["complex", "split"])
def test_sign_updates_require_real_data(generator, method, data_type):
    with pytest.raises(ValueError, match="data_type"):
        generator(2, block_size=2, update_method=method, data_type=data_type)


@pytest.mark.parametrize("generator", [rls, qrd_rls, lattice_rls])
@pytest.mark.parametrize(
    "kwargs",
    [
        {"forgetting_factor": 0},
        {"forgetting_factor": 1.1},
        {"forgetting_factor": np.nan},
        {"delta": 0},
        {"delta": np.inf},
    ],
)
def test_invalid_rls(generator, kwargs):
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        generator(2, **kwargs)


@pytest.mark.parametrize(
    ("generator", "kwargs", "parameter"),
    [
        (lms, {"leakage": -1}, "leakage"),
        (lms, {"delay": -1}, "delay"),
        (lms, {"delay": True}, "delay"),
        (frequency_domain_lms, {"block_size": 2, "delay": -1}, "delay"),
        (
            lms,
            {"update_method": "sign_sign", "initial_weights": [1j, 0]},
            "initial_weights",
        ),
        (lattice_lms, {"reflection_step_size": -1}, "reflection_step_size"),
        (lms, {"block_size": 0}, "block_size"),
        (frequency_domain_lms, {"block_size": 1.5}, "block_size"),
    ],
)
def test_invalid_filter_parameters(generator, kwargs, parameter):
    with pytest.raises((TypeError, ValueError), match=parameter):
        generator(2, **kwargs)
