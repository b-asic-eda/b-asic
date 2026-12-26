"""Discrete control generators checked against transfer functions and recurrences."""

from collections import defaultdict

import numpy as np
import pytest
from scipy.signal import cont2discrete, lfilter

import b_asic
from b_asic.core_operations import Addition, ConstantMultiplication
from b_asic.save_load_structure import sfg_to_python
from b_asic.sfg import SFG
from b_asic.sfg_generators import (
    lead_lag_controller,
    luenberger_observer,
    pd_controller,
    pi_controller,
    pid_controller,
    state_feedback_controller,
)
from b_asic.simulation import Simulation
from b_asic.special_operations import Delay, Input, MemoryRead, MemoryWrite, Output


def _simulate(graph, *inputs):
    simulation = Simulation(graph, list(inputs))
    simulation.run()
    return simulation.results["out0"]


@pytest.mark.parametrize(
    "integrator", ["forward_euler", "backward_euler", "trapezoidal"]
)
@pytest.mark.parametrize("derivative_filter", [0.0, 0.3])
@pytest.mark.parametrize("derivative_on_measurement", [False, True])
@pytest.mark.parametrize(
    ("kp", "ki", "kd"),
    [(2, 0, 0), (0, 0.4, 0), (0, 0, 0.2), (2, 0.4, 0.2), (0, 0, 0), (-1, -0.2, -0.1)],
)
def test_pid_against_independent_transfer_functions(
    integrator, derivative_filter, derivative_on_measurement, kp, ki, kd
):
    rng = np.random.default_rng(12)
    reference, measurement = rng.normal(size=(2, 32))
    Ts, weight, initial = 0.2, 0.7, 0.35
    error = reference - measurement
    coefficients = {
        "forward_euler": [0, ki * Ts],
        "backward_euler": [ki * Ts],
        "trapezoidal": [ki * Ts / 2, ki * Ts / 2],
    }[integrator]
    integral = lfilter(coefficients, [1, -1], error) + initial
    derivative_input = -measurement if derivative_on_measurement else error
    a = derivative_filter / (derivative_filter + Ts)
    b = kd / (derivative_filter + Ts)
    derivative = lfilter([b, -b], [1, -a], derivative_input)
    expected = kp * (weight * reference - measurement) + integral + derivative
    graph = pid_controller(
        kp,
        ki,
        kd,
        sample_time=Ts,
        integrator=integrator,
        derivative_filter=derivative_filter,
        derivative_on_measurement=derivative_on_measurement,
        setpoint_weight=weight,
        initial_integral=initial,
    )
    np.testing.assert_allclose(
        _simulate(graph, reference, measurement), expected, atol=1e-12
    )


@pytest.mark.parametrize(
    "limits", [None, (-1, 2), (None, 0.5), (-0.4, None), (None, None)]
)
def test_output_limits(limits):
    reference = np.linspace(-4, 4, 20)
    graph = pid_controller(2, output_limits=limits)
    expected = 2 * reference
    if limits is not None:
        lower, upper = limits
        expected = np.clip(
            expected,
            -np.inf if lower is None else lower,
            np.inf if upper is None else upper,
        )
    np.testing.assert_allclose(_simulate(graph, reference, np.zeros(20)), expected)


@pytest.mark.parametrize(
    "integrator", ["forward_euler", "backward_euler", "trapezoidal"]
)
def test_back_calculation_recovers_from_saturation(integrator):
    error = np.r_[np.full(20, 10.0), np.full(20, -1.0)]
    Ts, ki, Kaw = 0.1, 1, 10
    graph = pi_controller(
        0,
        ki,
        sample_time=Ts,
        integrator=integrator,
        output_limits=(-1, 1),
        anti_windup_gain=Kaw,
    )
    actual = _simulate(graph, error, np.zeros(len(error)))
    integral, tracking, previous_error = 0.0, 0.0, 0.0
    expected = []
    for value in error:
        integrated = {
            "forward_euler": previous_error,
            "backward_euler": value,
            "trapezoidal": (previous_error + value) / 2,
        }[integrator]
        integral += Ts * (ki * integrated + Kaw * tracking)
        command = np.clip(integral, -1, 1)
        expected.append(command)
        tracking, previous_error = command - integral, value
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    without_aw = _simulate(
        pi_controller(
            0, ki, sample_time=Ts, integrator=integrator, output_limits=(-1, 1)
        ),
        error,
        np.zeros(len(error)),
    )
    assert actual[22] < without_aw[22]


def test_derivative_measurement_avoids_setpoint_kick():
    reference = np.ones(8)
    measurement = np.zeros(8)
    measured = pd_controller(0, 1, sample_time=0.1)
    error_based = pd_controller(0, 1, sample_time=0.1, derivative_on_measurement=False)
    np.testing.assert_array_equal(
        _simulate(measured, reference, measurement), np.zeros(8)
    )
    np.testing.assert_array_equal(
        _simulate(error_based, reference, measurement), [10, 0, 0, 0, 0, 0, 0, 0]
    )


@pytest.mark.parametrize(
    ("generator", "options", "pid_options"),
    [
        (pi_controller, {"kp": 1.5, "ki": 0.3}, {"kp": 1.5, "ki": 0.3}),
        (pd_controller, {"kp": 1.5, "kd": 0.3}, {"kp": 1.5, "kd": 0.3}),
    ],
)
def test_pi_pd_match_pid(generator, options, pid_options):
    reference = np.linspace(-1, 1, 20)
    measurement = np.sin(reference)
    actual = _simulate(generator(**options), reference, measurement)
    expected = _simulate(pid_controller(**pid_options), reference, measurement)
    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize(
    ("ki", "kd", "Tf", "method", "count"),
    [
        (0, 0, 0, "backward_euler", 0),
        (1, 0, 0, "backward_euler", 1),
        (1, 0, 0, "forward_euler", 2),
        (1, 0, 0, "trapezoidal", 2),
        (0, 1, 0, "backward_euler", 1),
        (0, 1, 0.2, "backward_euler", 2),
    ],
)
def test_disabled_pid_terms_add_no_state(ki, kd, Tf, method, count):
    graph = pid_controller(1, ki, kd, derivative_filter=Tf, integrator=method)
    assert len(graph.find_by_type(Delay)) == count
    assert all(
        port.signals for operation in graph.operations for port in operation.outputs
    )


@pytest.mark.parametrize("method", ["bilinear", "backward_euler"])
@pytest.mark.parametrize(
    ("gain", "Tz", "Tp"), [(2, 0, 0.7), (1.5, 0.2, 0.8), (-0.7, 1.2, 0.3), (1, 1, 1)]
)
def test_lead_lag_matches_discretized_transfer_function(method, gain, Tz, Tp):
    Ts = 0.05
    b, a, _ = cont2discrete(
        ([gain * Tz, gain] if Tz else [gain], [Tp, 1]),
        Ts,
        method="bilinear" if method == "bilinear" else "backward_diff",
    )
    samples = np.random.default_rng(13).normal(size=40)
    graph = lead_lag_controller(gain, Tz, Tp, sample_time=Ts, method=method)
    np.testing.assert_allclose(
        _simulate(graph, samples), lfilter(b.ravel(), a, samples), atol=1e-12
    )


def test_pi_composes_with_plant_and_closes_feedback_loop():
    # Plant y[k+1]=0.9*y[k]+0.1*u[k]; backward-Euler PI C(z)=1.1-0.8*z^-1
    # divided by 1-z^-1. The independently derived closed-loop transfer is
    # (0.11*z^-1-0.08*z^-2)/(1-1.79*z^-1+0.82*z^-2).
    reference = Input(name="r")
    plant = Delay(name="plant")
    controller = pi_controller(0.8, 0.3)
    controller.input(0).connect(reference)
    controller.input(1).connect(plant)
    plant.input(0).connect(
        Addition(
            ConstantMultiplication(0.9, plant), ConstantMultiplication(0.1, controller)
        )
    )
    graph = SFG([reference], [Output(plant)])
    actual = _simulate(graph, np.ones(200))
    expected = lfilter([0, 0.11, -0.08], [1, -1.79, 0.82], np.ones(200))
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    assert abs(actual[-1] - 1) < 1e-7


def test_filtered_anti_windup_pid_serialization():
    graph = pid_controller(
        2,
        0.7,
        0.2,
        sample_time=0.1,
        derivative_filter=0.3,
        output_limits=(-1, 1),
        anti_windup_gain=2,
    )
    namespace = {}
    exec(sfg_to_python(graph), namespace)
    restored = namespace["prop"]["name"]
    reference = np.r_[np.full(20, 5), np.zeros(20)]
    measurement = np.sin(np.arange(40) / 10)
    np.testing.assert_allclose(
        _simulate(graph, reference, measurement),
        _simulate(restored, reference, measurement),
    )


def _evaluate(graph, groups):
    values = []
    for op in graph.input_operations:
        label, indices = str(op.name).rstrip("]").split("[")
        values.append(
            np.asarray(groups[label])[tuple(int(i) for i in indices.split(","))]
        )
    outputs = defaultdict(list)
    for op, value in zip(
        graph.output_operations, graph.evaluate_outputs(values), strict=True
    ):
        outputs[str(op.name).split("[")[0]].append(value)
    return {name: np.asarray(value) for name, value in outputs.items()}


@pytest.mark.parametrize(("N", "M"), [(1, 1), (2, 3), (3, 2)])
@pytest.mark.parametrize("reference", [False, True])
@pytest.mark.parametrize("mem", [False, True])
def test_state_feedback(N, M, reference, mem):
    rng = np.random.default_rng(14)
    x, K, r = rng.normal(size=N), rng.normal(size=(M, N)), rng.normal(size=M)
    graph = state_feedback_controller(N, M, reference=reference, mem=mem)
    result = _evaluate(graph, {"x": x, "K": K, "r": r})
    np.testing.assert_allclose(result["u"], (r if reference else 0) - K @ x, atol=1e-12)
    assert not graph.find_by_type(Delay)


@pytest.mark.parametrize(("N", "M", "U"), [(1, 1, 1), (2, 1, 2), (3, 2, 1)])
@pytest.mark.parametrize("mem", [False, True])
def test_observer_dynamics(N, M, U, mem):
    rng = np.random.default_rng(15)
    A, B = rng.normal(size=(N, N)) / N, rng.normal(size=(N, U))
    C, L = rng.normal(size=(M, N)), rng.normal(size=(N, M)) / (N * M)
    x, estimate = rng.normal(size=N), rng.normal(size=N)
    graph = luenberger_observer(N, M, U, mem=mem)
    for _ in range(8):
        control = rng.normal(size=U)
        data = {
            "A": A,
            "B": B,
            "C": C,
            "L": L,
            "x_hat": estimate,
            "u": control,
            "y": C @ x,
        }
        result = _evaluate(graph, data)
        np.testing.assert_allclose(result["y_hat"], C @ estimate, atol=1e-12)
        next_x = A @ x + B @ control
        np.testing.assert_allclose(
            next_x - result["x_hat_next"], (A - L @ C) @ (x - estimate), atol=1e-11
        )
        x, estimate = next_x, result["x_hat_next"]


@pytest.mark.parametrize(
    "generator", [pid_controller, pi_controller, pd_controller, lead_lag_controller]
)
def test_stateful_exports_and_serialization(generator):
    assert getattr(b_asic, generator.__name__) is generator
    graph = generator(name="custom")
    namespace = {}
    exec(sfg_to_python(graph), namespace)
    restored = namespace["prop"]["name"]
    assert graph.name == restored.name == "custom"
    samples = [np.linspace(0, 1, 15)]
    if graph.input_count == 2:
        samples.append(np.zeros(15))
        assert [str(op.name) for op in graph.input_operations] == ["r", "y"]
    np.testing.assert_allclose(
        _simulate(graph, *samples), _simulate(restored, *samples)
    )


@pytest.mark.parametrize("generator", [state_feedback_controller, luenberger_observer])
def test_state_space_exports_memory_and_serialization(generator):
    assert getattr(b_asic, generator.__name__) is generator
    graph = generator(2, mem=True)
    for operations, cls in (
        (graph.input_operations, MemoryRead),
        (graph.output_operations, MemoryWrite),
    ):
        addresses = defaultdict(list)
        for op in operations:
            assert isinstance(op, cls)
            assert op.real_valued
            assert str(op.name).split("[")[0] == op.memory_name
            addresses[op.memory_name].append(op.address)
        assert all(group == list(range(len(group))) for group in addresses.values())
    namespace = {}
    exec(sfg_to_python(graph), namespace)
    restored = namespace["prop"]["name"]
    values = np.linspace(-1, 1, graph.input_count)
    np.testing.assert_allclose(
        graph.evaluate_outputs(values), restored.evaluate_outputs(values)
    )


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("kp", np.inf),
        ("ki", np.nan),
        ("sample_time", 0),
        ("sample_time", -1),
        ("derivative_filter", -0.1),
        ("anti_windup_gain", -1),
        ("integrator", "unknown"),
        ("initial_integral", np.nan),
        ("output_limits", (1, 1)),
        ("output_limits", (2, -1)),
        ("output_limits", (0, np.inf)),
        ("output_limits", (0,)),
    ],
)
def test_invalid_pid_configuration(parameter, value):
    with pytest.raises(ValueError, match=parameter):
        pid_controller(**{parameter: value})


@pytest.mark.parametrize(
    "options",
    [
        {"anti_windup_gain": 1},
        {"ki": 1, "anti_windup_gain": 1},
        {"anti_windup_gain": 1, "output_limits": (-1, 1)},
    ],
)
def test_anti_windup_requires_integrator_and_limits(options):
    with pytest.raises(ValueError, match="requires nonzero ki and an output limit"):
        pid_controller(**options)


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("sample_time", 0),
        ("pole_time_constant", 0),
        ("zero_time_constant", -1),
        ("gain", np.inf),
        ("method", "unknown"),
    ],
)
def test_invalid_lead_lag(parameter, value):
    with pytest.raises(ValueError, match=parameter):
        lead_lag_controller(**{parameter: value})


@pytest.mark.parametrize("generator", [state_feedback_controller, luenberger_observer])
@pytest.mark.parametrize("size", [0, -1, True, 1.5, None])
def test_invalid_state_dimension(generator, size):
    error = ValueError if type(size) is int else TypeError
    with pytest.raises(error, match="must be"):
        generator(size)


@pytest.mark.parametrize("generator", [state_feedback_controller, luenberger_observer])
@pytest.mark.parametrize("size", [0, -1, True, 1.5])
def test_invalid_output_dimension(generator, size):
    error = ValueError if type(size) is int else TypeError
    with pytest.raises(error, match="must be"):
        generator(2, size)


def test_invalid_observer_input_dimension():
    with pytest.raises(ValueError, match="U must be positive"):
        luenberger_observer(2, U=0)


@pytest.mark.parametrize(
    ("parameter", "value"), [("kd", 1j), ("kp", True), ("setpoint_weight", "1")]
)
def test_invalid_pid_types(parameter, value):
    with pytest.raises(TypeError, match=parameter):
        pid_controller(**{parameter: value})
