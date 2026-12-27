"""QR column permutations, parallel elimination and modified rotations."""

import numpy as np
import pytest

from b_asic.comparison_operations import GreaterThan
from b_asic.core_operations import (
    GivensRotation,
    Hypot,
    ReciprocalSquareRoot,
    SquareRoot,
)
from b_asic.sfg_generators import (
    qr_decomposition,
    qr_matrix_inverse,
    schur_matrix_inverse,
)
from b_asic.sfg_generators.matrix_decomposition import _givens_pairs
from b_asic.special_arithmetic_operations import SafeReciprocalWithIndicator

_METHODS = ("householder", "givens", "tree_givens", "fast_givens")


def _pack(values, data_type):
    if data_type == "split":
        return np.column_stack((values.real.ravel(), values.imag.ravel())).ravel()
    return values.ravel()


def _factors(graph, matrix, data_type, pivoting):
    n = len(matrix)
    values = np.asarray(graph.evaluate_outputs(_pack(matrix, data_type)))
    if pivoting == "none":
        p = np.arange(n)
    else:
        p = values[-n:].real
        np.testing.assert_array_equal(np.sort(p), np.arange(n))
        p = p.astype(int)
        values = values[:-n]
    if data_type == "split":
        values = values[::2] + 1j * values[1::2]
    q = values[: n * n].reshape(n, n)
    r = np.zeros(matrix.shape, dtype=values.dtype)
    r[np.triu_indices(n)] = values[n * n :]
    np.testing.assert_allclose(q.conj().T @ q, np.eye(n), atol=1e-12)
    np.testing.assert_allclose(q @ r, matrix[:, p], atol=1e-12, rtol=1e-12)
    if pivoting != "none":
        for k in range(n):
            # The winning residual norm must dominate every remaining column.
            assert abs(r[k, k]) + 1e-12 >= np.max(np.linalg.norm(r[k:, k:], axis=0))
    return p


@pytest.mark.parametrize("method", _METHODS)
@pytest.mark.parametrize("pivoting", ["index", "tournament"])
@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
def test_column_pivots(method, pivoting, data_type):
    n = 5
    graph = qr_decomposition(
        n, method=method, pivoting=pivoting, data_type=data_type, pe="mads", mem=True
    )
    graph.validate_signal_types()
    for i, port in enumerate(graph.output_operations[-n:]):
        assert port.name == f"p[{i}]"
        assert port.memory_name == "p"
        assert port.address == i
        assert port.real_valued
    if method != "fast_givens":
        assert len(graph.find_by_type(GreaterThan)) == n * (n - 1) // 2

    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(n, n))
    if data_type != "real":
        matrix = matrix + 1j * rng.normal(size=(n, n))
    _factors(graph, matrix, data_type, pivoting)
    # Equal trailing norms must keep the first current column. The second
    # pivot depends on the residual, not the original column lengths.
    matrix = np.diag([1.0, 5.0, 4.0, 5.0, 2.0])
    matrix[:, 0] = [1.0, 4.0, 0.0, 0.0, 0.0]
    p = _factors(graph, matrix, data_type, pivoting)
    np.testing.assert_array_equal(p, [1, 3, 2, 4, 0])
    _factors(graph, np.zeros_like(matrix), data_type, pivoting)


@pytest.mark.parametrize("mode", ["eqs", "mult", "implicitq", "implicitq_eqs"])
@pytest.mark.parametrize(
    ("method", "pivoting", "pe"),
    [
        ("tree_givens", "none", "givens"),
        ("fast_givens", "none", None),
        ("householder", "index", "mads"),
        ("householder", "tournament", None),
        ("givens", "index", "givens"),
        ("givens", "tournament", "addsub"),
        ("tree_givens", "tournament", "givens"),
        ("fast_givens", "index", "mads"),
        ("fast_givens", "tournament", "addsub"),
    ],
)
@pytest.mark.parametrize(
    ("structure", "data_type", "product"),
    [
        ("general", "real", "four"),
        ("hermitian", "complex", "four"),
        ("symmetric", "split", "three"),
        ("general", "split", "threealt"),
    ],
)
def test_qr_variant_inverse(method, pivoting, pe, mode, structure, data_type, product):
    n = 3
    graph = qr_matrix_inverse(
        n,
        method=method,
        pivoting=pivoting,
        pe=pe,
        mode=mode,
        structure=structure,
        data_type=data_type,
        multiplication_method=product,
        mem=True,
    )
    graph.validate_signal_types()
    if method == "fast_givens":
        for op in (Hypot, SquareRoot, ReciprocalSquareRoot):
            assert not graph.find_by_type(op)
    if method == "tree_givens":
        assert graph.find_by_type(GivensRotation)
        assert len(graph.find_by_type(SafeReciprocalWithIndicator)) == 1
    matrix = np.array([[1.0, 0.1, 0.2], [0.3, 5.0, 0.2], [0.4, 0.5, 3.0]])
    if data_type != "real":
        matrix = matrix + 1j * np.array([[1, 1, 0], [1, -2, 0], [0, 1, 1]])
    if structure != "general":
        matrix = matrix + (matrix.conj().T if structure == "hermitian" else matrix.T)
    indices = np.tril_indices(n) if structure != "general" else np.s_[:, :]
    inputs = _pack(matrix[indices], data_type)
    assert graph.input_count == graph.output_count == len(inputs)
    np.testing.assert_allclose(
        graph.evaluate_outputs(inputs),
        _pack(np.linalg.inv(matrix)[indices], data_type),
        atol=1e-12,
    )


def test_tree_schedule():
    assert list(_givens_pairs(0, 8, tree=True)) == [
        (0, 1, False),
        (2, 3, False),
        (4, 5, False),
        (6, 7, False),
        (0, 2, False),
        (4, 6, False),
        (0, 4, True),
    ]
    assert list(_givens_pairs(2, 7, tree=True)) == [
        (2, 3, False),
        (4, 5, False),
        (2, 4, False),
        (2, 6, True),
    ]
    options = {"structure": "general", "mode": "implicitq", "pe": "givens"}
    sequential = qr_matrix_inverse(8, method="givens", **options)
    tree = qr_matrix_inverse(8, method="tree_givens", **options)
    assert len(tree.find_by_type(Hypot)) == len(sequential.find_by_type(Hypot)) == 28
    assert len(tree.get_precedence_list()) < len(sequential.get_precedence_list())


@pytest.mark.parametrize("method", ["tree_givens", "fast_givens"])
def test_unpivoted_givens_singular_pairs_and_scaling(method):
    graph = qr_decomposition(4, method=method)
    if method == "fast_givens":
        assert len(graph.find_by_type(ReciprocalSquareRoot)) == 4
        assert not graph.find_by_type(Hypot)
    for matrix in (np.eye(4)[::-1], np.zeros((4, 4)), np.ones((4, 4))):
        _factors(graph, matrix, "real", "none")
    inverse = qr_matrix_inverse(4, structure="general", method=method)
    for scale in (1e-200, 1e200):
        matrix = np.eye(4)[::-1] * scale
        np.testing.assert_allclose(
            inverse.evaluate_outputs(matrix.ravel()),
            np.linalg.inv(matrix).ravel(),
            atol=0,
        )


@pytest.mark.parametrize("method", _METHODS)
def test_pivoted_qr_leaf_and_scalar(method):
    graph = schur_matrix_inverse(
        4,
        structure="general",
        leaf_method="qr",
        leaf_options={"method": method, "pivoting": "index", "mode": "implicitq"},
    )
    matrix = np.arange(16.0).reshape(4, 4) + np.diag([1.0, 8.0, 2.0, 9.0])
    np.testing.assert_allclose(
        graph.evaluate_outputs(matrix.ravel()),
        np.linalg.inv(matrix).ravel(),
        atol=1e-12,
    )
    scalar = qr_decomposition(1, method=method, pivoting="tournament")
    assert scalar.evaluate_outputs([3.0]) == [1, 3, 0]


@pytest.mark.parametrize("generator", [qr_decomposition, qr_matrix_inverse])
def test_invalid_qr_variant(generator):
    with pytest.raises(ValueError, match="pivoting"):
        generator(3, pivoting="unknown")
    with pytest.raises(ValueError, match="Fast Givens"):
        generator(3, method="fast_givens", pe="givens")
