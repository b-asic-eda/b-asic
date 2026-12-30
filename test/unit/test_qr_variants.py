"""QR column permutations, rotation variants, Cholesky QR and Gram-Schmidt."""

import numpy as np
import pytest

from b_asic.comparison_operations import GreaterThan
from b_asic.core_operations import (
    GivensRotation,
    Hypot,
    Reciprocal,
    ReciprocalSquareRoot,
    SquareRoot,
)
from b_asic.sfg_generators import (
    qr_decomposition,
    qr_matrix_inverse,
    schur_matrix_inverse,
)
from b_asic.sfg_generators.matrix_decomposition import _givens_pairs
from b_asic.special_arithmetic_operations import (
    SafeReciprocal,
    SafeReciprocalWithIndicator,
)

_METHODS = ("householder", "givens", "tree_givens", "fast_givens")
_CHOLESKY_METHODS = ("cholesky", "cholesky2")
_GS_METHODS = ("cgs", "cgs2", "mgs", "mgs2")


def _pack(values, data_type):
    if data_type == "split":
        return np.column_stack((values.real.ravel(), values.imag.ravel())).ravel()
    return values.ravel()


def _factors(graph, matrix, data_type, pivoting, *, complete=False):
    m, n = matrix.shape
    columns = m if complete else min(m, n)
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
    q = values[: m * columns].reshape(m, columns)
    r = np.zeros((columns, n), dtype=values.dtype)
    r[np.triu_indices(columns, m=n)] = values[m * columns :]
    np.testing.assert_allclose(q.conj().T @ q, np.eye(columns), atol=1e-12)
    np.testing.assert_allclose(q @ r, matrix[:, p], atol=1e-12, rtol=1e-12)
    if pivoting != "none":
        for k in range(min(m, n)):
            # The winning residual norm must dominate every remaining column.
            assert abs(r[k, k]) + 1e-12 >= np.max(np.linalg.norm(r[k:, k:], axis=0))
    return p


@pytest.mark.parametrize("method", _CHOLESKY_METHODS)
@pytest.mark.parametrize(("m", "n"), [(1, 1), (4, 1), (3, 3), (6, 3)])
@pytest.mark.parametrize(
    ("data_type", "pe", "product"),
    [
        ("real", None, "four"),
        ("complex", "mads", "four"),
        ("split", "addsub", "three"),
        ("split", "mads", "threealt"),
    ],
)
def test_cholesky_qr_factors(method, m, n, data_type, pe, product):
    kwargs = {
        "method": method,
        "pe": pe,
        "data_type": data_type,
        "multiplication_method": product,
        "mem": True,
    }
    graph = qr_decomposition(m, n, mode="complete" if m == n else "reduced", **kwargs)
    r_only = qr_decomposition(m, n, mode="r", **kwargs)
    for g in (graph, r_only):
        g.validate_signal_types()
        assert len(g.find_by_type(ReciprocalSquareRoot)) == n * (
            1 if method == "cholesky" else 2
        )
        assert not g.find_by_type(Reciprocal)
        if pe == "mads":
            assert "mul" not in g.operation_counter()
    assert all(port.memory_name == "R" for port in r_only.output_operations)
    assert len(r_only.operations) < len(graph.operations)
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(m, n)) + 3 * np.eye(m, n)
    if data_type != "real":
        matrix = matrix + 1j * rng.normal(size=(m, n))
    _factors(graph, matrix, data_type, "none")
    inputs = _pack(matrix, data_type)
    r = np.linalg.cholesky(matrix.conj().T @ matrix).conj().T
    expected = _pack(r[np.triu_indices(n)], data_type)
    np.testing.assert_allclose(r_only.evaluate_outputs(inputs), expected, atol=1e-12)
    np.testing.assert_allclose(
        graph.evaluate_outputs(inputs)[-len(expected) :], expected, atol=1e-12
    )


def test_cholesky_qr_second_pass_recovers_orthogonality():
    matrix = np.array([[1.0, 1.0], [1.0, 1.00001], [1.0, 0.99999]])
    errors = []
    for method in _CHOLESKY_METHODS:
        graph = qr_decomposition(3, 2, method=method)
        values = np.asarray(graph.evaluate_outputs(matrix.ravel()))
        q = values[:6].reshape(3, 2)
        r = np.zeros((2, 2))
        r[np.triu_indices(2)] = values[6:]
        np.testing.assert_allclose(q @ r, matrix, rtol=1e-13)
        errors.append(np.linalg.norm(q.T @ q - np.eye(2)))
    assert errors[1] < 1e-13
    assert errors[1] < errors[0] * 1e-4


@pytest.mark.parametrize("method", _CHOLESKY_METHODS)
def test_cholesky_qr_options_and_schur_leaf(method):
    with pytest.raises(ValueError, match="M >= N"):
        qr_decomposition(2, 3, method=method)
    with pytest.raises(ValueError, match="square"):
        qr_decomposition(3, 2, method=method, mode="complete")
    for generator in (qr_decomposition, qr_matrix_inverse):
        with pytest.raises(ValueError, match="pivoting"):
            generator(3, method=method, pivoting="index")
        with pytest.raises(ValueError, match="pe must be"):
            generator(3, method=method, pe="givens")
    for mode in ("implicitq", "implicitq_eqs"):
        with pytest.raises(ValueError, match="mode"):
            qr_matrix_inverse(3, method=method, mode=mode)
        with pytest.raises(ValueError, match="mode"):
            schur_matrix_inverse(
                4, leaf_method="qr", leaf_options={"method": method, "mode": mode}
            )
    graph = schur_matrix_inverse(
        4, structure="general", leaf_method="qr", leaf_options={"method": method}
    )
    matrix = np.eye(4) + np.arange(16.0).reshape(4, 4) / 30
    np.testing.assert_allclose(
        graph.evaluate_outputs(matrix.ravel()),
        np.linalg.inv(matrix).ravel(),
        atol=1e-12,
    )


@pytest.mark.parametrize("method", _METHODS + _GS_METHODS)
@pytest.mark.parametrize(("m", "n"), [(5, 3), (3, 5), (4, 1), (1, 4), (3, 3)])
@pytest.mark.parametrize(
    ("data_type", "pivoting", "pe"),
    [
        ("real", "none", None),
        ("complex", "index", "addsub"),
        ("split", "tournament", "mads"),
    ],
)
def test_rectangular_qr_modes(method, m, n, data_type, pivoting, pe):
    options = {
        "method": method,
        "data_type": data_type,
        "pivoting": pivoting,
        "pe": pe,
        "mem": True,
    }
    reduced = qr_decomposition(m, n, **options)
    complete = qr_decomposition(m, n, mode="complete", **options)
    r_only = qr_decomposition(m, n, mode="r", **options)
    k = min(m, n)
    parts = 2 if data_type == "split" else 1
    packed = parts * (k * n - k * (k - 1) // 2)
    for graph, columns in [(reduced, k), (complete, m), (r_only, 0)]:
        graph.validate_signal_types()
        assert [(op.memory_name, op.address) for op in graph.input_operations] == [
            ("A", i) for i in range(parts * m * n)
        ]
        assert [(op.memory_name, op.address) for op in graph.output_operations] == [
            ("Q", i) for i in range(parts * m * columns)
        ] + [("R", i) for i in range(packed)] + [
            ("p", i) for i in range(n if pivoting != "none" else 0)
        ]
    if m > n:
        assert (
            len(r_only.operations) < len(reduced.operations) < len(complete.operations)
        )

    rng = np.random.default_rng(42)
    sample = rng.normal(size=(m, n))
    if data_type != "real":
        sample = sample + 1j * rng.normal(size=(m, n))
    if method in _GS_METHODS:
        # Complete QR must not assume a particular coordinate is independent.
        samples = [sample, np.eye(m, n), np.eye(m, n)[::-1]]
        for graph in (reduced, complete, r_only):
            assert all(port.signals for op in graph.operations for port in op.outputs)
        assert len(r_only.find_by_type(SafeReciprocal)) == min(m, n - 1)
    else:
        samples = [sample, np.zeros_like(sample), np.ones_like(sample)]
    for matrix in samples:
        _factors(reduced, matrix, data_type, pivoting)
        _factors(complete, matrix, data_type, pivoting, complete=True)
        inputs = _pack(matrix, data_type)
        expected = reduced.evaluate_outputs(inputs)[parts * m * k :]
        np.testing.assert_allclose(
            r_only.evaluate_outputs(inputs), expected, atol=1e-12
        )
        np.testing.assert_allclose(
            complete.evaluate_outputs(inputs)[parts * m * m :], expected, atol=1e-12
        )


@pytest.mark.parametrize("method", _METHODS + _GS_METHODS)
@pytest.mark.parametrize("pivoting", ["index", "tournament"])
def test_wide_qr_last_pivot_uses_magnitude(method, pivoting):
    graph = qr_decomposition(2, 4, method=method, pivoting=pivoting)
    matrix = np.array([[10.0, 0.0, 0.0, 0.0], [0.0, 1.0, -8.0, 2.0]])
    p = _factors(graph, matrix, "real", pivoting)
    np.testing.assert_array_equal(p[:2], [0, 2])


@pytest.mark.parametrize("method", ["givens", "tree_givens"])
def test_thin_qr_givens_pe(method):
    graph = qr_decomposition(5, 2, method=method, pe="givens", data_type="split")
    assert graph.find_by_type(GivensRotation)
    matrix = np.arange(10.0).reshape(5, 2) + 1j
    _factors(graph, matrix, "split", "none")


def test_qr_dimensions():
    square = qr_decomposition(M=3, name="square")
    assert square.input_count == 9
    assert square.name == "square"
    assert qr_decomposition(M=3, N=2).input_count == 6
    with pytest.raises(TypeError, match=r"missing .*'M'"):
        qr_decomposition()
    with pytest.raises(TypeError, match=r"missing .*'M'"):
        qr_decomposition(N=3)
    with pytest.raises(TypeError, match="N must be an integer"):
        qr_decomposition(3, "square")
    with pytest.raises(ValueError, match="M must be positive"):
        qr_decomposition(0, 2)
    with pytest.raises(ValueError, match="N must be positive"):
        qr_decomposition(2, 0)
    with pytest.raises(ValueError, match="mode"):
        qr_decomposition(2, 3, mode="unknown")


@pytest.mark.parametrize("method", _METHODS + _GS_METHODS)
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
    if method not in _GS_METHODS:
        _factors(graph, np.zeros_like(matrix), data_type, pivoting)


def test_gram_schmidt_reorthogonalization():
    # Nearly parallel columns expose the difference between projecting the
    # original column (CGS) and projecting the updated residual (MGS).
    matrix = np.vstack((np.ones(4), 1e-6 * np.eye(4)))
    errors = {}
    for method in _GS_METHODS:
        graph = qr_decomposition(5, 4, method=method)
        values = np.asarray(graph.evaluate_outputs(matrix.ravel()))
        q = values[:20].reshape(5, 4)
        r = np.zeros((4, 4))
        r[np.triu_indices(4)] = values[20:]
        np.testing.assert_allclose(q @ r, matrix, atol=1e-14)
        errors[method] = np.linalg.norm(q.T @ q - np.eye(4))
    assert errors["cgs"] > errors["mgs"] > 1e-13
    assert max(errors["cgs2"], errors["mgs2"]) < 1e-13


@pytest.mark.parametrize("method", _GS_METHODS)
def test_gram_schmidt_scaling_and_options(method):
    graph = qr_decomposition(3, 2, method=method)
    for scale in (1e-200, 1e200):
        matrix = np.array([[3.0, 1.0], [4.0, 2.0], [0.0, 1.0]]) * scale
        values = np.asarray(graph.evaluate_outputs(matrix.ravel()))
        q = values[:6].reshape(3, 2)
        r = np.zeros((2, 2))
        r[np.triu_indices(2)] = values[6:]
        np.testing.assert_allclose(q @ (r / scale), matrix / scale, atol=1e-12)
        np.testing.assert_allclose(q.T @ q, np.eye(2), atol=1e-12)
    assert np.isfinite(graph.evaluate_outputs(np.zeros(6))).all()
    with pytest.raises(ValueError, match="pe must be"):
        qr_decomposition(3, method=method, pe="givens")
    for mode in ("implicitq", "implicitq_eqs"):
        with pytest.raises(ValueError, match="mode"):
            qr_matrix_inverse(3, method=method, mode=mode)
        with pytest.raises(ValueError, match="mode"):
            schur_matrix_inverse(
                4, leaf_method="qr", leaf_options={"method": method, "mode": mode}
            )


@pytest.mark.parametrize(
    ("method", "pivoting", "pe", "mode"),
    [
        (method, pivoting, pe, mode)
        for mode in ("eqs", "mult", "implicitq", "implicitq_eqs")
        for method, pivoting, pe in [
            ("tree_givens", "none", "givens"),
            ("fast_givens", "none", None),
            ("householder", "index", "mads"),
            ("householder", "tournament", None),
            ("givens", "index", "givens"),
            ("givens", "tournament", "addsub"),
            ("tree_givens", "tournament", "givens"),
            ("fast_givens", "index", "mads"),
            ("fast_givens", "tournament", "addsub"),
        ]
    ]
    + [
        (method, "none", "mads", mode)
        for method in _CHOLESKY_METHODS
        for mode in ("eqs", "mult")
    ]
    + [
        (method, pivoting, "mads", mode)
        for method in _GS_METHODS
        for pivoting in ("none", "index", "tournament")
        for mode in ("eqs", "mult")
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
    if method in _GS_METHODS:
        assert len(graph.find_by_type(Reciprocal)) == n
        assert not graph.find_by_type(SafeReciprocal)
    if method in _CHOLESKY_METHODS:
        assert not graph.find_by_type(Reciprocal)
        assert len(graph.find_by_type(ReciprocalSquareRoot)) == n * (
            1 if method == "cholesky" else 2
        )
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


@pytest.mark.parametrize(
    "options",
    [
        {"upper_method": "substitution"},
        {"upper_method": "backward"},
        {"upper_method": "recursive", "upper_merge_method": "DB"},
        {"upper_method": "hybrid", "upper_hybrid_split": 3, "upper_merge_method": "B"},
    ],
)
@pytest.mark.parametrize(
    ("mode", "method", "structure", "data_type", "pivoting", "pe"),
    [
        ("mult", "cholesky2", "general", "real", "none", None),
        ("mult", "mgs", "symmetric", "complex", "index", "addsub"),
        ("implicitq", "householder", "hermitian", "split", "none", "mads"),
        ("implicitq", "tree_givens", "general", "complex", "tournament", "givens"),
    ],
)
def test_qr_upper_inverse(options, mode, method, structure, data_type, pivoting, pe):
    n = 5
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(n, n)) + 6 * np.eye(n)
    if data_type != "real":
        matrix = matrix + 1j * rng.normal(size=(n, n))
    if structure != "general":
        matrix += matrix.conj().T if structure == "hermitian" else matrix.T
    indices = np.tril_indices(n) if structure != "general" else np.s_[:, :]
    graph = qr_matrix_inverse(
        n,
        mode=mode,
        method=method,
        structure=structure,
        data_type=data_type,
        pivoting=pivoting,
        pe=pe,
        **options,
    )
    graph.validate_signal_types()
    np.testing.assert_allclose(
        graph.evaluate_outputs(_pack(matrix[indices], data_type)),
        _pack(np.linalg.inv(matrix)[indices], data_type),
        atol=1e-12,
    )


@pytest.mark.parametrize("mode", ["mult", "implicitq"])
def test_qr_upper_dependencies(mode):
    n = 6

    def profile(**options):
        graph = qr_matrix_inverse(n, structure="general", mode=mode, **options)
        # One reciprocal per reflector and one per diagonal entry of R.
        assert len(graph.find_by_type(Reciprocal)) == 2 * n - 1
        return tuple(len(step) for step in graph.get_precedence_list())

    backward = profile(upper_method="backward")
    assert profile() == backward
    substitution = profile(upper_method="substitution")
    recursive = profile(upper_method="recursive")
    assert len({backward, substitution, recursive}) == 3
    assert profile(upper_method="hybrid", upper_hybrid_split=1) == substitution
    assert profile(upper_method="hybrid", upper_hybrid_split=n) == recursive
    assert profile(upper_method="recursive", upper_merge_method="D") != recursive


@pytest.mark.parametrize("mode", ["eqs", "implicitq_eqs"])
@pytest.mark.parametrize(
    "options",
    [
        {"upper_method": "backward"},
        {"upper_hybrid_split": 2},
        {"upper_merge_method": "A"},
    ],
)
def test_qr_solve_rejects_upper_options(mode, options):
    with pytest.raises(ValueError, match="not used"):
        qr_matrix_inverse(3, mode=mode, **options)


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"upper_method": "unknown"}, "upper_method"),
        ({"upper_method": "hybrid", "upper_hybrid_split": 4}, "hybrid_split"),
        ({"upper_method": "recursive", "upper_hybrid_split": 2}, "hybrid_split"),
        ({"upper_method": "recursive", "upper_merge_method": "C"}, "merge_method"),
        ({"upper_method": "substitution", "upper_merge_method": "A"}, "merge_method"),
    ],
)
def test_invalid_qr_upper_options(options, error):
    with pytest.raises(ValueError, match=error):
        qr_matrix_inverse(3, mode="mult", **options)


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


@pytest.mark.parametrize("method", _METHODS + _GS_METHODS)
def test_pivoted_qr_leaf_and_scalar(method):
    graph = schur_matrix_inverse(
        4,
        structure="general",
        leaf_method="qr",
        leaf_options={
            "method": method,
            "pivoting": "index",
            "mode": "eqs" if method in _GS_METHODS else "implicitq",
        },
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
