"""Kalman kernels checked against Gaussian conditioning and full trajectories."""

from collections import defaultdict

import numpy as np
import pytest

import b_asic
from b_asic.core_operations import MADS, AddSub, Reciprocal
from b_asic.save_load_structure import sfg_to_python
from b_asic.sfg_generators import (
    extended_kalman_filter,
    information_filter,
    kalman_filter,
    rts_smoother,
    sequential_kalman_filter,
    steady_state_kalman_filter,
)
from b_asic.special_operations import Delay, MemoryRead, MemoryWrite

FILTERS = (kalman_filter, sequential_kalman_filter, extended_kalman_filter)
GENERATORS = (*FILTERS, information_filter, steady_state_kalman_filter, rts_smoother)


def _packed(matrix):
    return np.asarray(matrix)[np.tril_indices(len(matrix))]


def _symmetric(values, size):
    matrix = np.zeros((size, size))
    matrix[np.tril_indices(size)] = values
    return matrix + np.tril(matrix, -1).T


def _evaluate(graph, groups):
    """Supply groups in port order and collect outputs by their public names."""
    values = []
    for op in graph.input_operations:
        label, indices = str(op.name).rstrip("]").split("[")
        index = tuple(int(i) for i in indices.split(","))
        values.append(np.asarray(groups[label])[index])
    result = defaultdict(list)
    for op, value in zip(
        graph.output_operations, graph.evaluate_outputs(values), strict=True
    ):
        result[str(op.name).split("[")[0]].append(value)
    return {name: np.asarray(values) for name, values in result.items()}


def _model(N, M, seed=42):
    rng = np.random.default_rng(seed)

    def spd(size):
        matrix = rng.normal(size=(size, size))
        return matrix @ matrix.T + np.eye(size)

    return {
        "x": rng.normal(size=N),
        "P": spd(N),
        "F": rng.normal(size=(N, N)) / N,
        "H": rng.normal(size=(M, N)),
        "Q": spd(N) / 10,
        "R": spd(M),
        "z": rng.normal(size=M),
    }


def _reference(data):
    """Condition the joint Gaussian of predicted state and observation."""
    x, P, F, H, Q, R, z = (data[key] for key in ("x", "P", "F", "H", "Q", "R", "z"))
    xp = F @ x
    Pp = F @ P @ F.T + Q
    cross = Pp @ H.T
    gain = np.linalg.solve(H @ cross + R, cross.T).T
    return xp + gain @ (z - H @ xp), Pp - gain @ cross.T, xp, Pp, P @ F.T


@pytest.mark.parametrize("generator", FILTERS)
@pytest.mark.parametrize(("N", "M"), [(1, 1), (2, 1), (2, 3), (3, 2)])
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
@pytest.mark.parametrize("method", ["joseph", "simple"])
def test_covariance_filters(generator, N, M, pe, method):
    data = _model(N, M)
    if generator is sequential_kalman_filter:
        data["R"] = np.diag(np.diag(data["R"]))
    x, P, xp, Pp, C = _reference(data)
    inputs = data.copy()
    if generator is extended_kalman_filter:
        inputs["f"], inputs["h"] = xp, data["H"] @ xp
    elif generator is sequential_kalman_filter:
        inputs["R"] = np.diag(data["R"])
    graph = generator(N, M, covariance_update=method, smoother=True, pe=pe)
    result = _evaluate(graph, inputs)
    for key, expected in {
        "x_new": x,
        "P_new": _packed(P),
        "x_pred": xp,
        "P_pred": _packed(Pp),
        "C": C.ravel(),
    }.items():
        np.testing.assert_allclose(result[key], expected, atol=1e-11, rtol=1e-11)
    assert not graph.find_by_type(Delay)
    if pe == "mads":
        assert graph.find_by_type(MADS)
    elif pe == "addsub":
        assert graph.find_by_type(AddSub)


@pytest.mark.parametrize(("N", "M"), [(1, 1), (2, 1), (2, 3), (3, 2)])
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
@pytest.mark.parametrize("smoother", [False, True])
def test_information_filter(N, M, pe, smoother):
    data = _model(N, M)
    # Neither F nor Q needs to be invertible.
    if N > 1:
        data["F"][0] = 0
        data["Q"][-1] = 0
        data["Q"][:, -1] = 0
    x, P, xp, Pp, C = _reference(data)
    Y = np.linalg.inv(data["P"])
    graph = information_filter(N, M, pe=pe, smoother=smoother)
    result = _evaluate(graph, dict(data, Y=Y, y=Y @ data["x"]))
    expected_precision = np.linalg.inv(P)
    np.testing.assert_allclose(result["y_new"], expected_precision @ x, atol=1e-10)
    np.testing.assert_allclose(result["Y_new"], _packed(expected_precision), atol=1e-10)
    if smoother:
        for key, expected in {
            "x_new": x,
            "P_new": _packed(P),
            "x_pred": xp,
            "P_pred": _packed(Pp),
            "C": C.ravel(),
        }.items():
            np.testing.assert_allclose(result[key], expected, atol=1e-10)
    else:
        assert set(result) == {"y_new", "Y_new"}


@pytest.mark.parametrize("method", ["joseph", "simple"])
def test_extended_nonlinear_model(method):
    # f(x)=x^2, h(x)=sin(x); evaluate H at the predicted mean, not the old mean.
    old_x, old_P, Q, R, z = 0.7, 0.4, 0.05, 0.2, 0.9
    xp = old_x**2
    F, H = 2 * old_x, np.cos(xp)
    Pp = F**2 * old_P + Q
    gain = Pp * H / (H**2 * Pp + R)
    expected_x = xp + gain * (z - np.sin(xp))
    expected_P = Pp - gain * H * Pp
    graph = extended_kalman_filter(1, covariance_update=method)
    result = _evaluate(
        graph,
        {
            "f": [xp],
            "P": [[old_P]],
            "F": [[F]],
            "H": [[H]],
            "Q": [[Q]],
            "R": [[R]],
            "z": [z],
            "h": [np.sin(xp)],
        },
    )
    np.testing.assert_allclose(result["x_new"], [expected_x])
    np.testing.assert_allclose(result["P_new"], [expected_P])


@pytest.mark.parametrize(("N", "M"), [(1, 1), (2, 1), (2, 3)])
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
def test_fixed_gain_filter(N, M, pe):
    data = _model(N, M)
    rng = np.random.default_rng(19)
    K = rng.normal(size=(N, M))
    graph = steady_state_kalman_filter(N, M, pe=pe)
    result = _evaluate(graph, dict(data, K=K))
    xp = data["F"] @ data["x"]
    expected = xp + K @ (data["z"] - data["H"] @ xp)
    np.testing.assert_allclose(result["x_new"], expected, atol=1e-12)
    assert graph.output_count == N
    assert not graph.find_by_type(Reciprocal)


@pytest.mark.parametrize("generator", GENERATORS)
@pytest.mark.parametrize("N", [1, 2])
def test_exports_memory_and_layout(generator, N):
    assert getattr(b_asic, generator.__name__) is generator
    options = (
        {}
        if generator in (steady_state_kalman_filter, rts_smoother)
        else {"smoother": True}
    )
    regular = generator(N, name="custom", **options)
    memory = generator(N, mem=True, name="custom", **options)
    assert regular.name == memory.name == "custom"
    for operations, cls in (
        (memory.input_operations, MemoryRead),
        (memory.output_operations, MemoryWrite),
    ):
        addresses = defaultdict(list)
        for op in operations:
            assert isinstance(op, cls)
            assert op.real_valued
            label = str(op.name).split("[")[0]
            assert op.memory_name == label
            addresses[label].append(op.address)
        for group in addresses.values():
            assert group == list(range(len(group)))
    assert [op.name for op in regular.input_operations] == [
        op.name for op in memory.input_operations
    ]
    assert [op.name for op in regular.output_operations] == [
        op.name for op in memory.output_operations
    ]
    data = _model(N, N)
    data.update(
        y=data["x"],
        Y=data["P"],
        f=data["x"],
        h=data["z"],
        K=data["F"],
        x_pred=data["x"],
        P_pred=data["P"],
        C=data["F"],
        x_next=data["z"],
        P_next=data["Q"],
    )
    if generator is sequential_kalman_filter:
        data["R"] = np.diag(data["R"])
    first, second = _evaluate(regular, data), _evaluate(memory, data)
    for key in first:
        np.testing.assert_allclose(first[key], second[key])
    if options:
        assert [str(op.name) for op in memory.output_operations][-N * N :] == [
            f"C[{i},{j}]" for i in range(N) for j in range(N)
        ]

    # Generated graphs remain ordinary serializable scalar-operation SFGs.
    namespace = {}
    exec(sfg_to_python(memory), namespace)
    restored = namespace["prop"]["name"]
    for key, value in _evaluate(restored, data).items():
        np.testing.assert_allclose(value, second[key])


@pytest.mark.parametrize("generator", FILTERS)
def test_minimal_outputs_and_public_input_order(generator):
    N, M = 2, 3
    graph = generator(N, M)
    state = "f" if generator is extended_kalman_filter else "x"
    expected_inputs = [f"{state}[{i}]" for i in range(N)]
    for group, rows, cols, packed in (
        ("P", N, N, True),
        ("F", N, N, False),
        ("H", M, N, False),
        ("Q", N, N, True),
        ("R", M, M, True),
    ):
        if group == "R" and generator is sequential_kalman_filter:
            expected_inputs += [f"R[{i}]" for i in range(M)]
        else:
            expected_inputs += [
                f"{group}[{i},{j}]"
                for i in range(rows)
                for j in range(i + 1 if packed else cols)
            ]
    expected_inputs += [f"z[{i}]" for i in range(M)]
    if generator is extended_kalman_filter:
        expected_inputs += [f"h[{i}]" for i in range(M)]
    assert [str(op.name) for op in graph.input_operations] == expected_inputs
    assert [str(op.name) for op in graph.output_operations] == [
        "x_new[0]",
        "x_new[1]",
        "P_new[0,0]",
        "P_new[1,0]",
        "P_new[1,1]",
    ]


@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
def test_multistep_filter_and_rts_against_joint_conditioning(pe):
    N, M, steps = 2, 1, 6
    data = _model(N, M)
    data["F"] = np.array([[1, 0.3], [0, 0.9]])
    measurements = np.array([[0.2], [-0.7], [0.6], [1.3], [0.8], [0.4]])
    graph = kalman_filter(N, M, pe=pe, smoother=True)
    backward = rts_smoother(N, pe=pe)

    # Construct the unconditional joint trajectory Gaussian independently.
    joint_P = np.zeros((steps * N, steps * N))
    means = []
    mean, variance = data["x"], data["P"]
    for k in range(steps):
        mean = data["F"] @ mean
        variance = data["F"] @ variance @ data["F"].T + data["Q"]
        means.extend(mean)
        here = slice(k * N, (k + 1) * N)
        joint_P[here, here] = variance
        if k:
            previous = slice((k - 1) * N, k * N)
            joint_P[here, : k * N] = data["F"] @ joint_P[previous, : k * N]
            joint_P[: k * N, here] = joint_P[here, : k * N].T
    observation = np.kron(np.eye(steps), data["H"])
    noise = np.kron(np.eye(steps), data["R"])
    obs_cov = observation @ joint_P @ observation.T + noise
    cross = joint_P @ observation.T
    gain = np.linalg.solve(obs_cov, cross.T).T
    expected_x = np.asarray(means) + gain @ (measurements.ravel() - observation @ means)
    expected_P = joint_P - gain @ cross.T

    forward = []
    x, P = data["x"], data["P"]
    for k, measurement in enumerate(measurements):
        result = _evaluate(graph, dict(data, x=x, P=P, z=measurement))
        forward.append(result)
        x, P = result["x_new"], _symmetric(result["P_new"], N)
        # Filtering equals conditioning on only the observation prefix.
        prefix_gain = np.linalg.solve(
            obs_cov[: k + 1, : k + 1], cross[k * N : (k + 1) * N, : k + 1].T
        ).T
        prefix_x = np.asarray(means[k * N : (k + 1) * N]) + prefix_gain @ (
            measurements[: k + 1].ravel() - observation[: k + 1] @ means
        )
        np.testing.assert_allclose(x, prefix_x, atol=1e-11)

    smoothed = [None] * steps
    smoothed[-1] = (x, P)
    for k in range(steps - 2, -1, -1):
        following = forward[k + 1]
        result = _evaluate(
            backward,
            {
                "x": forward[k]["x_new"],
                "P": _symmetric(forward[k]["P_new"], N),
                "x_pred": following["x_pred"],
                "P_pred": _symmetric(following["P_pred"], N),
                "C": following["C"].reshape(N, N),
                "x_next": x,
                "P_next": P,
            },
        )
        x, P = result["x_smooth"], _symmetric(result["P_smooth"], N)
        smoothed[k] = (x, P)
    for k, (x, P) in enumerate(smoothed):
        here = slice(k * N, (k + 1) * N)
        np.testing.assert_allclose(x, expected_x[here], atol=1e-11)
        np.testing.assert_allclose(P, expected_P[here, here], atol=1e-11)


@pytest.mark.parametrize("generator", GENERATORS)
@pytest.mark.parametrize("size", [0, -1, True, 2.5, "2", None])
def test_invalid_state_dimension(generator, size):
    error = ValueError if type(size) is int else TypeError
    with pytest.raises(error, match="must be"):
        generator(size)


@pytest.mark.parametrize("generator", GENERATORS[:-1])
@pytest.mark.parametrize("size", [0, -1, True, 2.5, "2"])
def test_invalid_measurement_dimension(generator, size):
    error = ValueError if type(size) is int else TypeError
    with pytest.raises(error, match="must be"):
        generator(2, size)


@pytest.mark.parametrize("generator", GENERATORS)
def test_invalid_arithmetic(generator):
    with pytest.raises(ValueError, match="pe must be"):
        generator(2, pe="unknown")


@pytest.mark.parametrize("generator", FILTERS)
def test_invalid_covariance_update(generator):
    with pytest.raises(ValueError, match="covariance_update must be"):
        generator(2, covariance_update="unknown")
