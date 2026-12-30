"""Fixed-schedule LU factorization and inversion of general matrices."""

import numpy as np
import pytest

from b_asic.comparison_operations import GreaterThan
from b_asic.sfg_generators import lu_decomposition, lu_matrix_inverse
from b_asic.special_arithmetic_operations import (
    SafeReciprocal,
    SafeReciprocalWithIndicator,
)


def _pack(values, data_type):
    if data_type == "split":
        return np.column_stack((values.real.ravel(), values.imag.ravel())).ravel()
    return values.ravel()


@pytest.mark.parametrize("pivoting", ["tournament", "index", "none"])
@pytest.mark.parametrize("mem", [False, True])
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
@pytest.mark.parametrize(
    ("data_type", "method"),
    [
        ("real", "four"),
        ("complex", "four"),
        ("split", "four"),
        ("split", "three"),
        ("split", "threealt"),
    ],
)
def test_lu(pivoting, mem, pe, data_type, method):
    n = 5
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(n, n)) + 6 * np.eye(n)
    if data_type != "real":
        matrix = matrix + 1j * rng.normal(size=(n, n))
    if pivoting != "none":
        # The last row wins first. Later exchanges must also move earlier L entries.
        matrix = np.roll(matrix, -1, axis=0)
        matrix[0, 0] = 0

    options = {
        "pivoting": pivoting,
        "mem": mem,
        "pe": pe,
        "data_type": data_type,
        "multiplication_method": method,
        "singular_output": True,
    }
    inputs = _pack(matrix, data_type)
    factors = lu_decomposition(n, **options)
    result = np.asarray(factors.evaluate_outputs(inputs))
    assert result[-1] == 0
    p = result[-n - 1 : -1].real
    np.testing.assert_array_equal(np.sort(p), np.arange(n))
    if pivoting == "none":
        np.testing.assert_array_equal(p, np.arange(n))
    else:
        assert p[0] == n - 1
    packed = result[: -n - 1]
    if data_type == "split":
        packed = packed[::2] + 1j * packed[1::2]
    lower = np.zeros_like(matrix)
    upper = np.zeros_like(matrix)
    lower[np.tril_indices(n)], upper[np.triu_indices(n)] = np.split(packed, 2)
    np.testing.assert_array_equal(np.diag(lower), np.ones(n))
    np.testing.assert_allclose(lower @ upper, matrix[p.astype(int)], atol=1e-12)
    if pivoting != "none":
        assert np.max(np.abs(np.tril(lower, -1))) <= 1 + 1e-12

    inverse = lu_matrix_inverse(n, **options)
    actual = inverse.evaluate_outputs(inputs)
    assert actual[-1] == 0
    np.testing.assert_allclose(
        actual[:-1], _pack(np.linalg.inv(matrix), data_type), atol=1e-12
    )
    for graph in (factors, inverse):
        graph.validate_signal_types()
        assert graph.output_operations[-1].real_valued
        assert len(graph.find_by_type(GreaterThan)) == (
            0 if pivoting == "none" else n * (n - 1) // 2
        )
        counts = graph.operation_counter()
        if pe == "mads":
            assert "mul" not in counts
        if pe == "addsub":
            assert "add" not in counts
            assert "sub" not in counts
    if mem:
        size = n * (n + 1) // 2 * (2 if data_type == "split" else 1)
        assert [(op.memory_name, op.address) for op in factors.output_operations] == [
            (name, i)
            for name, count in (("L", size), ("U", size), ("p", n), ("singular", 1))
            for i in range(count)
        ]
        for graph, name in ((factors, "A"), (inverse, "")):
            assert [(op.memory_name, op.address) for op in graph.input_operations] == [
                (name, i) for i in range(len(inputs))
            ]
        assert [op.address for op in inverse.output_operations] == list(
            range(len(inputs) + 1)
        )


@pytest.mark.parametrize("mode", ["eqs", "eqs_left", "mult"])
@pytest.mark.parametrize("pivoting", ["tournament", "index"])
def test_lu_permutation_replay_and_ties(pivoting, mode):
    # The first tournament also exchanges two nonwinning rows. A single
    # swap or a self-inverse permutation would not test reverse replay.
    matrix = np.array([[1.0, 0, 1, 0], [-4, 0, 0, 1], [2, 1, 0, 0], [5, 0, 0, 0]])
    graph = lu_decomposition(4, pivoting=pivoting)
    assert graph.evaluate_outputs(matrix.ravel())[-4:] == [3, 2, 0, 1]
    inverse = lu_matrix_inverse(4, pivoting=pivoting, mode=mode)
    np.testing.assert_allclose(
        inverse.evaluate_outputs(matrix.ravel()),
        np.linalg.inv(matrix).ravel(),
        atol=1e-14,
    )
    matrix[1, 0] = -5
    assert graph.evaluate_outputs(matrix.ravel())[-4] == 1
    assert len(graph.find_by_type(SafeReciprocal)) == 3
    assert len(inverse.find_by_type(SafeReciprocal)) == 4


@pytest.mark.parametrize(
    "options",
    [
        {"mode": "eqs", "upper_method": "substitution"},
        {"mode": "eqs", "upper_method": "recursive", "upper_merge_method": "DB"},
        {"mode": "eqs_left", "lower_method": "backward"},
        {"mode": "eqs_left", "lower_method": "hybrid", "lower_hybrid_split": 3},
        {"mode": "mult"},
        {"mode": "mult", "lower_method": "backward", "upper_method": "backward"},
        {
            "mode": "mult",
            "lower_method": "recursive",
            "lower_merge_method": "BA",
            "upper_method": "hybrid",
            "upper_merge_method": "d",
            "upper_hybrid_split": 4,
        },
        {
            "mode": "mult",
            "lower_method": "hybrid",
            "lower_merge_method": "D",
            "lower_hybrid_split": 4,
            "upper_method": "recursive",
            "upper_merge_method": "B",
        },
    ],
)
@pytest.mark.parametrize(
    ("data_type", "pe", "pivoting"),
    [
        ("real", None, "none"),
        ("complex", "addsub", "index"),
        ("split", "mads", "tournament"),
    ],
)
def test_lu_inverse_methods(options, data_type, pe, pivoting):
    n = 5
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(n, n)) + 6 * np.eye(n)
    if data_type != "real":
        matrix = matrix + 1j * rng.normal(size=(n, n))
    if pivoting != "none":
        matrix = np.roll(matrix, -1, axis=0)
    graph = lu_matrix_inverse(
        n,
        **options,
        pivoting=pivoting,
        data_type=data_type,
        multiplication_method="three",
        pe=pe,
        mem=True,
        singular_output=True,
    )
    graph.validate_signal_types()
    result = graph.evaluate_outputs(_pack(matrix, data_type))
    assert result[-1] == 0
    np.testing.assert_allclose(
        result[:-1], _pack(np.linalg.inv(matrix), data_type), atol=1e-12
    )
    failed = graph.evaluate_outputs(_pack(np.zeros_like(matrix), data_type))
    assert failed[-1] == 1
    assert np.isfinite(failed).all()


def test_lu_inverse_dependencies():
    def profile(**options):
        graph = lu_matrix_inverse(8, **options)
        assert len(graph.find_by_type(SafeReciprocal)) == 8
        # No multiplications by structural zeros or the unit diagonal of L.
        assert graph.operation_counter()["mul"] == 504
        return [len(step) for step in graph.get_precedence_list()]

    original = profile()
    assert original == profile(mode="eqs", upper_method="backward")
    product = profile(mode="mult")
    assert len(product) < len(original)
    for side in ("lower", "upper"):
        assert profile(mode="mult", **{f"{side}_method": "backward"}) != product
        hybrid = {"mode": "mult", f"{side}_method": "hybrid"}
        assert profile(**hybrid, **{f"{side}_hybrid_split": 1}) == product
        assert profile(**hybrid, **{f"{side}_hybrid_split": 8}) == profile(
            mode="mult", **{f"{side}_method": "recursive"}
        )


@pytest.mark.parametrize("generator", [lu_decomposition, lu_matrix_inverse])
@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
@pytest.mark.parametrize("pivoting", ["tournament", "index", "none"])
def test_lu_guarded_pivots(generator, data_type, pivoting):
    graph = generator(2, pivoting=pivoting, data_type=data_type, singular_output=True)
    for matrix, failed in [
        (np.array([[0, 1], [1, 0]]), pivoting == "none"),
        (np.array([[0, 1], [0, 1]]), True),
        (np.ones((2, 2)), True),
        (np.eye(2), False),
    ]:
        outputs = graph.evaluate_outputs(_pack(matrix, data_type))
        assert np.isfinite(outputs).all()
        assert outputs[-1] == int(failed)


@pytest.mark.parametrize("mode", ["eqs", "eqs_left", "mult"])
@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
def test_lu_scalar(data_type, mode):
    factors = lu_decomposition(1, data_type=data_type, singular_output=True)
    inverse = lu_matrix_inverse(1, mode=mode, data_type=data_type, singular_output=True)
    assert not factors.find_by_type(SafeReciprocalWithIndicator)
    assert len(inverse.find_by_type(SafeReciprocalWithIndicator)) == 1
    for scale in (1e-200, 1e200, 0):
        matrix = np.array([[-scale if data_type == "real" else (1 + 2j) * scale]])
        inputs = _pack(matrix, data_type)
        assert factors.evaluate_outputs(inputs)[-2:] == [0, int(scale == 0)]
        result = inverse.evaluate_outputs(inputs)
        assert result[-1] == int(scale == 0)
        if scale:
            np.testing.assert_allclose(
                result[:-1], _pack(1 / matrix, data_type), atol=0
            )


@pytest.mark.parametrize("generator", [lu_decomposition, lu_matrix_inverse])
def test_invalid_lu_options(generator):
    with pytest.raises(ValueError, match="pivoting"):
        generator(3, pivoting="unknown")
    with pytest.raises(TypeError, match="singular_output"):
        generator(3, singular_output=1)
    with pytest.raises(ValueError, match="pe"):
        generator(3, pe="givens")


def test_invalid_lu_inverse_options():
    with pytest.raises(ValueError, match="mode"):
        lu_matrix_inverse(3, mode="unknown")
    with pytest.raises(ValueError, match="lower_method"):
        lu_matrix_inverse(3, mode="eqs", lower_method="recursive")
    with pytest.raises(ValueError, match="upper_method"):
        lu_matrix_inverse(3, mode="eqs_left", upper_method="substitution")
    for side in ("lower", "upper"):
        method = f"{side}_method"
        with pytest.raises(ValueError, match=method):
            lu_matrix_inverse(3, mode="mult", **{method: "unknown"})
        with pytest.raises(TypeError, match=method):
            lu_matrix_inverse(3, mode="mult", **{method: 1})
        with pytest.raises(ValueError, match="hybrid_split"):
            lu_matrix_inverse(
                3, mode="mult", **{method: "hybrid", f"{side}_hybrid_split": 4}
            )
        with pytest.raises(ValueError, match="merge_method"):
            lu_matrix_inverse(3, mode="mult", **{f"{side}_merge_method": "A"})
