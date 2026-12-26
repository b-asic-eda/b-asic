"""Structured inverse algorithms, arithmetic selection, and compact interfaces."""

from functools import partial

import numpy as np
import pytest
from scipy.linalg import toeplitz

from b_asic.core_operations import Reciprocal
from b_asic.sfg_generators import (
    bidiagonal_matrix_inverse,
    hankel_matrix_inverse,
    toeplitz_matrix_inverse,
    triangular_matrix_inverse,
    tridiagonal_matrix_inverse,
    vandermonde_matrix_inverse,
)
from b_asic.special_operations import Input, MemoryRead, MemoryWrite, Output

_recursive_triangular = partial(triangular_matrix_inverse, method="recursive")
_hybrid_triangular = partial(triangular_matrix_inverse, method="hybrid")


def _check(graph, inputs, expected, data_type, pe, mem):
    inputs = np.asarray(inputs)
    if data_type == "split":
        inputs = np.column_stack((inputs.real, inputs.imag)).ravel()
    actual = np.asarray(graph.evaluate_outputs(inputs))
    if data_type == "split":
        actual = actual[::2] + 1j * actual[1::2]
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-9)
    counts = graph.operation_counter()
    assert "div" not in counts
    if pe == "mads":
        assert "mul" not in counts
    if pe == "addsub":
        assert "add" not in counts
        assert "sub" not in counts
    assert all(op.real_valued for op in graph.find_by_type(Reciprocal))
    for operations, cls in (
        (graph.input_operations, MemoryRead if mem else Input),
        (graph.output_operations, MemoryWrite if mem else Output),
    ):
        for index, op in enumerate(operations):
            assert type(op) is cls
            if data_type in ("real", "split"):
                assert op.real_valued
            if mem:
                assert op.address == index
                assert op.memory_name == ""


@pytest.mark.parametrize("size", [1, 2, 5])
@pytest.mark.parametrize("method", ["levinson", "qr"])
@pytest.mark.parametrize("structure", ["general", "symmetric", "hermitian"])
@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
@pytest.mark.parametrize("mem", [False, True])
def test_toeplitz(size, method, structure, data_type, pe, mem):
    rng = np.random.default_rng(651)
    c, r = rng.normal(size=(2, size))
    if data_type != "real":
        c = c + 1j * rng.normal(size=size)
        r = r + 1j * rng.normal(size=size)
    c[0] += 4 * size
    if structure == "hermitian":
        c[0] = c[0].real
        r = c.conj()
    elif structure == "symmetric":
        r = c
    matrix = toeplitz(c, r)
    inputs = np.concatenate((c, r[1:])) if structure == "general" else c
    inverse = np.linalg.inv(matrix)
    expected = (
        inverse.ravel() if structure == "general" else inverse[np.tril_indices(size)]
    )
    graph = toeplitz_matrix_inverse(
        size, method=method, structure=structure, data_type=data_type, pe=pe, mem=mem
    )
    _check(graph, inputs, expected, data_type, pe, mem)


@pytest.mark.parametrize("size", [1, 2, 5])
@pytest.mark.parametrize("method", ["lagrange", "newton"])
@pytest.mark.parametrize("increasing", [False, True])
@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
@pytest.mark.parametrize("mem", [False, True])
def test_vandermonde(size, method, increasing, data_type, pe, mem):
    nodes = np.linspace(-0.8, 0.9, size)
    if data_type != "real":
        nodes = nodes + 1j * np.linspace(0.4, -0.2, size) ** 2
    expected = np.linalg.inv(np.vander(nodes, increasing=increasing)).ravel()
    graph = vandermonde_matrix_inverse(
        size, method=method, increasing=increasing, data_type=data_type, pe=pe, mem=mem
    )
    _check(graph, nodes, expected, data_type, pe, mem)


@pytest.mark.parametrize(
    "generator", [toeplitz_matrix_inverse, vandermonde_matrix_inverse]
)
@pytest.mark.parametrize(
    "kwargs",
    [
        {"N": 0},
        {"N": -1},
        {"pe": "other"},
        {"method": "other"},
        {"data_type": "other"},
        {"multiplication_method": "other"},
    ],
)
def test_invalid_arguments(generator, kwargs):
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        generator(**({"N": 3} | kwargs))


def test_invalid_structure_and_order():
    with pytest.raises(ValueError, match="structure"):
        toeplitz_matrix_inverse(3, structure="other")
    with pytest.raises(TypeError, match="increasing"):
        vandermonde_matrix_inverse(3, increasing="other")


def test_toeplitz_zero_leading_minor():
    graph = toeplitz_matrix_inverse(2, method="qr")
    _check(graph, [0, 2, 3], [0, 0.5, 1 / 3, 0], "real", None, False)


@pytest.mark.parametrize("method", ["levinson", "qr"])
def test_toeplitz_indefinite(method):
    inputs = [1, 2, 0.5, -3, 0.25]
    matrix = toeplitz(inputs[:3], [inputs[0], *inputs[3:]])
    graph = toeplitz_matrix_inverse(3, method=method)
    _check(graph, inputs, np.linalg.inv(matrix).ravel(), "real", None, False)


@pytest.mark.parametrize("structure", ["general", "symmetric", "hermitian"])
@pytest.mark.parametrize("mem", [False, True])
def test_toeplitz_complex_interface_flags(structure, mem):
    graph = toeplitz_matrix_inverse(
        3, data_type="complex", structure=structure, mem=mem
    )
    expected_inputs = [False] * (5 if structure == "general" else 3)
    if structure == "hermitian":
        expected_inputs[0] = True
    assert [op.real_valued for op in graph.input_operations] == expected_inputs
    assert [op.real_valued for op in graph.output_operations] == [
        structure == "hermitian" and i == j
        for i in range(3)
        for j in range(3 if structure == "general" else i + 1)
    ]


@pytest.mark.parametrize(
    "generator", [toeplitz_matrix_inverse, vandermonde_matrix_inverse]
)
@pytest.mark.parametrize("multiplication_method", ["four", "three", "threealt"])
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
def test_split_methods(generator, multiplication_method, pe):
    kwargs = {
        "data_type": "split",
        "pe": pe,
        "multiplication_method": multiplication_method,
    }
    if generator is toeplitz_matrix_inverse:
        inputs = [4 + 1j, 0.2 - 0.4j, -0.1j, 0.3 + 0.1j, 0.2j]
        matrix = toeplitz(inputs[:3], [inputs[0], *inputs[3:]])
    else:
        inputs = [-0.8 + 0.2j, 0.1 - 0.3j, 0.9 + 0.1j]
        matrix = np.vander(inputs, increasing=True)
    graph = generator(3, name="Special inverse", **kwargs)
    assert graph.name == "Special inverse"
    _check(graph, inputs, np.linalg.inv(matrix).ravel(), "split", pe, False)


@pytest.mark.parametrize("size", [1, 4])
@pytest.mark.parametrize("method", ["levinson", "qr"])
@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
@pytest.mark.parametrize("mem", [False, True])
def test_hankel(size, method, data_type, pe, mem):
    rng = np.random.default_rng(734)
    entries = rng.normal(size=2 * size - 1)
    if data_type != "real":
        entries = entries + 1j * rng.normal(size=len(entries))
    # The reversed matrix is diagonally dominant, while H itself is indefinite.
    entries[size - 1] += 4 * size
    indices = np.add.outer(np.arange(size), np.arange(size))
    matrix = entries[indices]
    graph = hankel_matrix_inverse(
        size, method=method, data_type=data_type, pe=pe, mem=mem
    )
    _check(
        graph, entries, np.linalg.inv(matrix)[np.tril_indices(size)], data_type, pe, mem
    )


@pytest.mark.parametrize("size", [1, 2, 5])
@pytest.mark.parametrize("structure", ["general", "symmetric", "hermitian"])
@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
def test_tridiagonal(size, structure, data_type, pe):
    rng = np.random.default_rng(876)
    diagonal = rng.normal(size=size) + 5
    lower, upper = rng.normal(size=(2, size - 1))
    if data_type != "real":
        if structure != "hermitian":
            diagonal = diagonal + 1j * rng.normal(size=size)
        lower = lower + 1j * rng.normal(size=size - 1)
        upper = upper + 1j * rng.normal(size=size - 1)
    if structure != "general":
        upper = lower.conj() if structure == "hermitian" else lower
    matrix = np.diag(diagonal) + np.diag(lower, -1) + np.diag(upper, 1)
    inputs = np.concatenate(
        (diagonal, lower, upper) if structure == "general" else (diagonal, lower)
    )
    inverse = np.linalg.inv(matrix)
    expected = (
        inverse.ravel() if structure == "general" else inverse[np.tril_indices(size)]
    )
    graph = tridiagonal_matrix_inverse(
        size, structure=structure, data_type=data_type, pe=pe
    )
    _check(graph, inputs, expected, data_type, pe, False)


@pytest.mark.parametrize(
    ("generator", "size"),
    [
        (bidiagonal_matrix_inverse, 1),
        (bidiagonal_matrix_inverse, 4),
        (triangular_matrix_inverse, 1),
        (triangular_matrix_inverse, 4),
        (_recursive_triangular, 1),
        (_recursive_triangular, 4),
        (_recursive_triangular, 7),
        (partial(_recursive_triangular, merge_method="B"), 5),
        (partial(_recursive_triangular, merge_method="D"), 5),
        (partial(_hybrid_triangular, hybrid_split=5, merge_method="BD"), 6),
        (_hybrid_triangular, 1),
        (_hybrid_triangular, 7),
    ],
)
@pytest.mark.parametrize("lower", [False, True])
@pytest.mark.parametrize("unit_diagonal", [False, True])
@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
def test_triangular(generator, size, lower, unit_diagonal, data_type, pe):
    rng = np.random.default_rng(942)
    matrix = rng.normal(size=(size, size))
    if data_type != "real":
        matrix = matrix + 1j * rng.normal(size=matrix.shape)
    matrix = np.tril(matrix) if lower else np.triu(matrix)
    matrix[np.diag_indices(size)] = 1 if unit_diagonal else np.diag(matrix) + 4
    indices = np.tril_indices(size) if lower else np.triu_indices(size)
    if generator is bidiagonal_matrix_inverse:
        adjacent = np.diag(matrix, -1 if lower else 1)
        matrix = np.diag(np.diag(matrix)) + np.diag(adjacent, -1 if lower else 1)
        inputs = np.concatenate(([] if unit_diagonal else np.diag(matrix), adjacent))
    else:
        mask = (
            indices[0] != indices[1]
            if unit_diagonal
            else np.full(len(indices[0]), True)
        )
        inputs = matrix[indices][mask]
    graph = generator(
        size, lower=lower, unit_diagonal=unit_diagonal, data_type=data_type, pe=pe
    )
    _check(graph, inputs, np.linalg.inv(matrix)[indices], data_type, pe, False)
    if unit_diagonal:
        assert not graph.find_by_type(Reciprocal)


def test_recursive_triangular_depth():
    default = triangular_matrix_inverse(8)
    substitution = triangular_matrix_inverse(8, method="substitution")
    recursive = triangular_matrix_inverse(8, method="recursive")
    assert default.operation_counter() == substitution.operation_counter()
    depth = len(substitution.get_precedence_list())
    assert len(default.get_precedence_list()) == depth
    assert len(recursive.get_precedence_list()) < depth
    for graph in (substitution, recursive):
        assert graph.operation_counter()["mul"] == 112
        assert len(graph.find_by_type(Reciprocal)) == 8


@pytest.mark.parametrize("plan", ["A", "B", "D", "BA", "db", "AD"])
def test_recursive_merge_dependencies(plan):
    graph = triangular_matrix_inverse(8, method="recursive", merge_method=plan)

    # A product does not depend on other entries in its own off-diagonal
    # block. B reads earlier rows of that block, D reads later columns.
    def depends_on(i, j, row, col):
        def source(r, c):
            output = graph.output_operations[r * (r + 1) // 2 + c]
            return output.input(0).connected_source.operation

        target = source(row, col)
        pending = [source(i, j)]
        seen = set()
        while pending:
            op = pending.pop()
            if op is target:
                return True
            if op not in seen:
                seen.add(op)
                pending.extend(op.preceding_operations)
        return False

    for start, mid, method in [(0, 4, plan[0]), (0, 2, plan[-1]), (4, 6, plan[-1])]:
        assert depends_on(mid + 1, start, mid, start) == (method.upper() == "B")
        assert depends_on(mid, start, mid, start + 1) == (method.upper() == "D")


def test_triangular_invalid_method():
    with pytest.raises(ValueError, match="method"):
        triangular_matrix_inverse(3, method="bidiagonal")
    with pytest.raises(TypeError, match="method"):
        triangular_matrix_inverse(3, method=None)


@pytest.mark.parametrize(
    "generator",
    [
        hankel_matrix_inverse,
        tridiagonal_matrix_inverse,
        bidiagonal_matrix_inverse,
        triangular_matrix_inverse,
    ],
)
@pytest.mark.parametrize(
    "kwargs",
    [
        {"N": 0},
        {"N": -1},
        {"pe": "other"},
        {"data_type": "other"},
        {"multiplication_method": "other"},
    ],
)
def test_additional_invalid_arguments(generator, kwargs):
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        generator(**({"N": 3} | kwargs))


@pytest.mark.parametrize(
    "generator", [bidiagonal_matrix_inverse, triangular_matrix_inverse]
)
@pytest.mark.parametrize("kwargs", [{"lower": 1}, {"unit_diagonal": "yes"}])
def test_invalid_triangular_options(generator, kwargs):
    with pytest.raises(TypeError, match=next(iter(kwargs))):
        generator(3, **kwargs)


def test_invalid_hankel_and_tridiagonal_options():
    with pytest.raises(ValueError, match="method"):
        hankel_matrix_inverse(3, method="other")
    with pytest.raises(ValueError, match="structure"):
        tridiagonal_matrix_inverse(3, structure="other")


@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
def test_tridiagonal_zero_leading_minors(data_type, pe):
    matrix = np.array([[0, 2, 0], [3, 0, 4], [0, 5, 6]])
    inputs = [0, 0, 6, 3, 5, 2, 4]
    graph = tridiagonal_matrix_inverse(3, data_type=data_type, pe=pe)
    _check(graph, inputs, np.linalg.inv(matrix).ravel(), data_type, pe, False)


@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
def test_tridiagonal_zero_off_diagonals(data_type, pe):
    matrix = np.array([[2, 2, 0, 0], [0, -3, 0, 0], [0, 1, 4, -1], [0, 0, 0, 5]])
    inputs = [2, -3, 4, 5, 0, 1, 0, 2, 0, -1]
    graph = tridiagonal_matrix_inverse(4, data_type=data_type, pe=pe)
    _check(graph, inputs, np.linalg.inv(matrix).ravel(), data_type, pe, False)


def test_hankel_qr_zero_reversed_leading_minor():
    # H is the identity, while H*J has a zero first pivot.
    graph = hankel_matrix_inverse(2, method="qr")
    _check(graph, [1, 0, 1], [1, 0, 1], "real", None, False)


@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
@pytest.mark.parametrize("method", ["levinson", "qr"])
def test_hankel_zero_original_leading_minor(data_type, method):
    # H has a zero first pivot, but its reversal is nonsingular at every stage.
    graph = hankel_matrix_inverse(2, method=method, data_type=data_type)
    _check(graph, [0, 2, 3], [-0.75, 0.5, 0], data_type, None, False)


@pytest.mark.parametrize(
    "generator",
    [
        hankel_matrix_inverse,
        tridiagonal_matrix_inverse,
        bidiagonal_matrix_inverse,
        triangular_matrix_inverse,
        _recursive_triangular,
        _hybrid_triangular,
    ],
)
@pytest.mark.parametrize("multiplication_method", ["four", "three", "threealt"])
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
def test_additional_split_methods_and_memory(generator, multiplication_method, pe):
    entries = [4 + 0.4j, 0.2 - 0.3j, 0.1 + 0.2j, 0.5 + 0.1j, 3 - 0.2j]
    kwargs = {
        "data_type": "split",
        "multiplication_method": multiplication_method,
        "pe": pe,
        "mem": True,
        "name": "Structured inverse",
    }
    if generator is hankel_matrix_inverse:
        entries[2] += 12
        matrix = np.asarray(entries)[np.add.outer(np.arange(3), np.arange(3))]
        expected = np.linalg.inv(matrix)[np.tril_indices(3)]
    elif generator is tridiagonal_matrix_inverse:
        entries += [0.3 - 0.2j, 0.4 + 0.5j]
        matrix = (
            np.diag(entries[:3]) + np.diag(entries[3:5], -1) + np.diag(entries[5:], 1)
        )
        expected = np.linalg.inv(matrix).ravel()
    elif generator is bidiagonal_matrix_inverse:
        matrix = np.diag(entries[:3]) + np.diag(entries[3:], -1)
        expected = np.linalg.inv(matrix)[np.tril_indices(3)]
    else:
        entries += [2 - 0.5j]
        matrix = np.zeros((3, 3), dtype=complex)
        matrix[np.tril_indices(3)] = entries
        expected = np.linalg.inv(matrix)[np.tril_indices(3)]
    graph = generator(3, **kwargs)
    assert graph.name == "Structured inverse"
    _check(graph, entries, expected, "split", pe, True)


@pytest.mark.parametrize(
    "generator",
    [
        bidiagonal_matrix_inverse,
        triangular_matrix_inverse,
        _recursive_triangular,
        _hybrid_triangular,
    ],
)
@pytest.mark.parametrize("lower", [False, True])
@pytest.mark.parametrize("unit_diagonal", [False, True])
@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
def test_triangular_memory(generator, lower, unit_diagonal, data_type):
    size = 3
    matrix = np.array([[3, 0, 0], [0.5, 4, 0], [0, -0.25, 2]])
    if data_type != "real":
        matrix = matrix.astype(complex)
        matrix[1, 0] += 0.3j
        matrix[2, 1] += 0.1j
        matrix[0, 0] += 0.2j
    if unit_diagonal:
        matrix[np.diag_indices(size)] = 1
    if not lower:
        matrix = matrix.T
    indices = np.tril_indices(size) if lower else np.triu_indices(size)
    if generator is bidiagonal_matrix_inverse:
        inputs = np.concatenate(
            (
                [] if unit_diagonal else np.diag(matrix),
                np.diag(matrix, -1 if lower else 1),
            )
        )
    else:
        mask = (
            indices[0] != indices[1]
            if unit_diagonal
            else np.full(len(indices[0]), True)
        )
        inputs = matrix[indices][mask]
    graph = generator(
        size, lower=lower, unit_diagonal=unit_diagonal, data_type=data_type, mem=True
    )
    _check(graph, inputs, np.linalg.inv(matrix)[indices], data_type, None, True)
    if data_type == "complex":
        assert not any(op.real_valued for op in graph.input_operations)
        assert [op.real_valued for op in graph.output_operations] == [
            unit_diagonal and i == j for i, j in zip(*indices, strict=True)
        ]


@pytest.mark.parametrize("structure", ["general", "symmetric", "hermitian"])
@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
def test_tridiagonal_memory(structure, data_type):
    diagonal = np.array([3, -4, 2], dtype=complex if data_type != "real" else float)
    lower = np.array([0.5, -0.25], dtype=diagonal.dtype)
    upper = np.array([-0.3, 0.2], dtype=diagonal.dtype)
    if data_type != "real":
        lower += 0.2j
        upper += 0.1j
        if structure != "hermitian":
            diagonal += 0.4j
    if structure != "general":
        upper = lower.conj() if structure == "hermitian" else lower
    matrix = np.diag(diagonal) + np.diag(lower, -1) + np.diag(upper, 1)
    inputs = np.concatenate(
        (diagonal, lower, upper) if structure == "general" else (diagonal, lower)
    )
    inverse = np.linalg.inv(matrix)
    expected = (
        inverse.ravel() if structure == "general" else inverse[np.tril_indices(3)]
    )
    graph = tridiagonal_matrix_inverse(
        3, structure=structure, data_type=data_type, mem=True
    )
    _check(graph, inputs, expected, data_type, None, True)
    if data_type == "complex":
        assert [op.real_valued for op in graph.input_operations] == [
            structure == "hermitian" and i < 3 for i in range(len(inputs))
        ]
        assert [op.real_valued for op in graph.output_operations] == [
            structure == "hermitian" and i == j
            for i in range(3)
            for j in range(3 if structure == "general" else i + 1)
        ]


@pytest.mark.parametrize(
    "generator", [bidiagonal_matrix_inverse, triangular_matrix_inverse]
)
@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
def test_unit_scalar_memory(generator, data_type):
    graph = generator(1, unit_diagonal=True, data_type=data_type, mem=True)
    assert not graph.input_operations
    assert not graph.find_by_type(Reciprocal)
    _check(graph, [], [1], data_type, None, True)


@pytest.mark.parametrize("lower", [False, True])
def test_bidiagonal_disconnected_blocks(lower):
    matrix = np.diag([2, 3, 4, 5]) + np.diag([0, -1, 0], -1)
    if not lower:
        matrix = matrix.T
    indices = np.tril_indices(4) if lower else np.triu_indices(4)
    graph = bidiagonal_matrix_inverse(4, lower=lower)
    _check(
        graph,
        [2, 3, 4, 5, 0, -1, 0],
        np.linalg.inv(matrix)[indices],
        "real",
        None,
        False,
    )
