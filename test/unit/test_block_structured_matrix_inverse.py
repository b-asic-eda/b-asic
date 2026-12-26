"""Ordered block algorithms and their compact scalar interfaces."""

import numpy as np
import pytest

from b_asic.core_operations import Reciprocal, ReciprocalSquareRoot
from b_asic.sfg_generators import (
    block_toeplitz_matrix_inverse,
    block_tridiagonal_matrix_inverse,
)
from b_asic.special_operations import Input, MemoryRead, MemoryWrite, Output

GENERATORS = [block_toeplitz_matrix_inverse, block_tridiagonal_matrix_inverse]


def _problem(generator, count, block_size, structure, data_type):
    rng = np.random.default_rng(763)
    b, m = block_size, count
    complex_data = data_type != "real"

    def values():
        result = rng.normal(size=(b, b))
        return result + 1j * rng.normal(size=(b, b)) if complex_data else result

    def transpose(matrix):
        return matrix.conj().T if structure == "hermitian" else matrix.T

    def diagonal():
        result = values()
        if structure != "general":
            result += transpose(result).copy()
        return result + 4 * b * m * np.eye(b)

    specifications = []
    if generator is block_toeplitz_matrix_inverse:
        column = [diagonal()] + [values() for _ in range(m - 1)]
        row = [column[0]] + [
            values() if structure == "general" else transpose(column[i])
            for i in range(1, m)
        ]
        blocks = [
            [column[i - j] if i >= j else row[j - i] for j in range(m)]
            for i in range(m)
        ]
        specifications += [(f"C[{i}]", block, i == 0) for i, block in enumerate(column)]
        if structure == "general":
            specifications += [(f"R[{i}]", row[i], False) for i in range(1, m)]
    else:
        diag = [diagonal() for _ in range(m)]
        lower = [values() for _ in range(m - 1)]
        upper = [
            values() if structure == "general" else transpose(block) for block in lower
        ]
        blocks = [
            [
                diag[i]
                if i == j
                else lower[j]
                if i == j + 1
                else upper[i]
                if j == i + 1
                else np.zeros((b, b))
                for j in range(m)
            ]
            for i in range(m)
        ]
        specifications += [(f"D[{i}]", block, True) for i, block in enumerate(diag)]
        specifications += [(f"L[{i}]", block, False) for i, block in enumerate(lower)]
        if structure == "general":
            specifications += [
                (f"U[{i}]", block, False) for i, block in enumerate(upper)
            ]
    interfaces = [
        (
            f"{name}[{i},{j}]",
            block[i, j],
            data_type == "real" or (structure == "hermitian" and diagonal and i == j),
        )
        for name, block, diagonal in specifications
        for i in range(b)
        for j in range(i + 1 if diagonal and structure != "general" else b)
    ]
    return np.block(blocks), interfaces


def _check(graph, matrix, interfaces, structure, data_type, pe=None, mem=False):
    n = len(matrix)
    inputs = np.asarray([entry[1] for entry in interfaces])
    indices = (
        np.indices((n, n)).reshape(2, -1)
        if structure == "general"
        else np.tril_indices(n)
    )
    expected = np.linalg.inv(matrix)[tuple(indices)]
    if data_type == "split":
        inputs = np.column_stack((inputs.real, inputs.imag)).ravel()
    actual = np.asarray(graph.evaluate_outputs(inputs))
    if data_type == "split":
        actual = actual[::2] + 1j * actual[1::2]
    np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=1e-9)
    counts = graph.operation_counter()
    assert "div" not in counts
    assert "sqrt" not in counts
    if pe == "mads":
        assert "mul" not in counts
    if pe == "addsub":
        assert "add" not in counts
        assert "sub" not in counts
    assert all(
        op.real_valued
        for cls in (Reciprocal, ReciprocalSquareRoot)
        for op in graph.find_by_type(cls)
    )
    components = 2 if data_type == "split" else 1
    assert len(graph.input_operations) == components * len(interfaces)
    assert len(graph.output_operations) == components * len(expected)
    for k, (name, _, real) in enumerate(interfaces):
        for part in range(components):
            address = components * k + part
            op = graph.input_operations[address]
            assert type(op) is (MemoryRead if mem else Input)
            assert op.real_valued == (data_type == "split" or real)
            assert op.name == (
                f"{name}_{('real', 'imag')[part]}" if components == 2 else name
            )
            if mem:
                assert op.address == address
                assert op.memory_name == ""
    for k, (i, j) in enumerate(zip(*indices, strict=True)):
        real = data_type in ("real", "split") or (structure == "hermitian" and i == j)
        for part in range(components):
            address = components * k + part
            op = graph.output_operations[address]
            assert type(op) is (MemoryWrite if mem else Output)
            assert op.real_valued == real
            name = f"res[{i},{j}]"
            assert op.name == (
                f"{name}_{('real', 'imag')[part]}" if components == 2 else name
            )
            if mem:
                assert op.address == address
                assert op.memory_name == ""


@pytest.mark.parametrize("generator", GENERATORS)
@pytest.mark.parametrize("structure", ["general", "symmetric", "hermitian"])
@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
def test_block_algorithms(generator, structure, data_type, pe):
    matrix, interfaces = _problem(generator, 3, 2, structure, data_type)
    graph = generator(6, structure=structure, data_type=data_type, pe=pe)
    _check(graph, matrix, interfaces, structure, data_type, pe)


@pytest.mark.parametrize("generator", GENERATORS)
@pytest.mark.parametrize(("count", "block_size"), [(1, 1), (3, 1), (1, 2), (2, 3)])
@pytest.mark.parametrize("structure", ["general", "hermitian"])
def test_dimensions(generator, count, block_size, structure):
    matrix, interfaces = _problem(generator, count, block_size, structure, "complex")
    graph = generator(
        count * block_size,
        block_size=block_size,
        structure=structure,
        data_type="complex",
    )
    _check(graph, matrix, interfaces, structure, "complex")


@pytest.mark.parametrize("generator", GENERATORS)
@pytest.mark.parametrize("structure", ["general", "symmetric", "hermitian"])
@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
def test_memory(generator, structure, data_type):
    matrix, interfaces = _problem(generator, 2, 2, structure, data_type)
    graph = generator(
        4, structure=structure, data_type=data_type, mem=True, name="Block inverse"
    )
    assert graph.name == "Block inverse"
    _check(graph, matrix, interfaces, structure, data_type, mem=True)


@pytest.mark.parametrize("generator", GENERATORS)
@pytest.mark.parametrize("structure", ["general", "symmetric", "hermitian"])
@pytest.mark.parametrize("multiplication_method", ["four", "three", "threealt"])
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
def test_split_products(generator, structure, multiplication_method, pe):
    matrix, interfaces = _problem(generator, 2, 2, structure, "split")
    graph = generator(
        4,
        structure=structure,
        data_type="split",
        pe=pe,
        multiplication_method=multiplication_method,
        leaf_method="analytical",
    )
    _check(graph, matrix, interfaces, structure, "split", pe)


@pytest.mark.parametrize("generator", GENERATORS)
@pytest.mark.parametrize("method", ["householder", "givens"])
@pytest.mark.parametrize("mode", ["eqs", "mult", "implicitq", "implicitq_eqs"])
@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
def test_qr_leaf_options(generator, method, mode, data_type):
    matrix, interfaces = _problem(generator, 2, 2, "general", data_type)
    options = {"method": method, "mode": mode}
    graph = generator(4, data_type=data_type, leaf_options=options, pe="mads")
    assert options == {"method": method, "mode": mode}
    _check(graph, matrix, interfaces, "general", data_type, "mads")


@pytest.mark.parametrize("generator", GENERATORS)
@pytest.mark.parametrize("method", ["analytical", "ldlt", "cholesky"])
@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
def test_hermitian_leaf_methods(generator, method, data_type, pe):
    matrix, interfaces = _problem(generator, 3, 2, "hermitian", data_type)
    graph = generator(
        6, structure="hermitian", data_type=data_type, leaf_method=method, pe=pe
    )
    _check(graph, matrix, interfaces, "hermitian", data_type, pe)


@pytest.mark.parametrize("generator", GENERATORS)
@pytest.mark.parametrize("mode", ["eqs", "mult", "recursive", "hybrid"])
@pytest.mark.parametrize("structure", ["symmetric", "hermitian"])
@pytest.mark.parametrize("method", ["ldlt", "cholesky"])
def test_factorization_modes(generator, mode, structure, method):
    data_type = "real" if method == "cholesky" and structure == "symmetric" else "split"
    matrix, interfaces = _problem(generator, 2, 3, structure, data_type)
    graph = generator(
        6,
        block_size=3,
        structure=structure,
        data_type=data_type,
        leaf_method=method,
        leaf_options={"mode": mode},
    )
    _check(graph, matrix, interfaces, structure, data_type)


@pytest.mark.parametrize("generator", GENERATORS)
@pytest.mark.parametrize(
    "kwargs",
    [
        {"N": 0},
        {"N": 5},
        {"block_size": 0},
        {"block_size": 8},
        {"structure": "unknown"},
        {"pe": "unknown"},
        {"data_type": "unknown"},
        {"multiplication_method": "unknown"},
        {"leaf_method": "unknown"},
        {"leaf_options": {"mode": "unknown"}},
        {"leaf_options": {"method": "unknown"}},
        {"leaf_options": {"mem": True}},
        {"leaf_method": "analytical", "block_size": 4},
        {"leaf_method": "analytical", "leaf_options": {"mode": "eqs"}},
        {"leaf_method": "ldlt"},
        {"leaf_method": "cholesky"},
        {"leaf_method": "cholesky", "structure": "symmetric", "data_type": "complex"},
    ],
)
def test_invalid_options(generator, kwargs):
    with pytest.raises(ValueError, match=r"must|require|Unsupported"):
        generator(**({"N": 4} | kwargs))


@pytest.mark.parametrize("generator", GENERATORS)
@pytest.mark.parametrize("method", ["analytical", "qr"])
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
def test_zero_scalar_pivot_inside_block(generator, method, pe):
    matrix, interfaces = _problem(generator, 2, 2, "general", "split")
    label = "C[0][0,0]" if generator is block_toeplitz_matrix_inverse else "D[0][0,0]"
    interfaces = [
        (name, 0 if name == label else value, real) for name, value, real in interfaces
    ]
    matrix[0, 0] = 0
    if generator is block_toeplitz_matrix_inverse:
        matrix[2, 2] = 0
    graph = generator(4, data_type="split", leaf_method=method, pe=pe)
    _check(graph, matrix, interfaces, "general", "split", pe)


@pytest.mark.parametrize("generator", GENERATORS)
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
def test_zero_off_diagonal_blocks(generator, pe):
    matrix, interfaces = _problem(generator, 3, 2, "general", "complex")
    if generator is block_toeplitz_matrix_inverse:
        prefixes = ("C[1]",)
        matrix[2:4, :2] = 0
        matrix[4:, 2:4] = 0
    else:
        prefixes = ("L[0]", "U[1]")
        matrix[2:4, :2] = 0
        matrix[2:4, 4:] = 0
    interfaces = [
        (name, 0 if name.startswith(prefixes) else value, real)
        for name, value, real in interfaces
    ]
    graph = generator(6, data_type="complex", leaf_method="analytical", pe=pe)
    _check(graph, matrix, interfaces, "general", "complex", pe)


@pytest.mark.parametrize("generator", GENERATORS)
@pytest.mark.parametrize(
    "kwargs", [{"block_size": True}, {"block_size": 1.5}, {"leaf_options": []}]
)
def test_invalid_option_types(generator, kwargs):
    with pytest.raises(TypeError):
        generator(4, **kwargs)
