"""Factor reconstruction, arithmetic choices, and decomposition interfaces."""

import numpy as np
import pytest

from b_asic.comparison_operations import Select
from b_asic.core_operations import Constant, ConstantMultiplication
from b_asic.sfg_generators import (
    cholesky_decomposition,
    eigenvalue_decomposition,
    ldlt_decomposition,
    qr_decomposition,
)
from b_asic.special_operations import Input, MemoryRead, MemoryWrite, Output


@pytest.mark.parametrize("generator", [cholesky_decomposition, ldlt_decomposition])
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
@pytest.mark.parametrize("mem", [False, True])
@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
@pytest.mark.parametrize("method", ["four", "three", "threealt"])
@pytest.mark.parametrize("size", [1, 3])
def test_hermitian_factors(generator, pe, mem, data_type, method, size):
    graph = generator(
        size,
        name="factor test",
        pe=pe,
        mem=mem,
        data_type=data_type,
        multiplication_method=method,
    )
    assert graph.name == "factor test"
    rng = np.random.default_rng(45)
    factor = rng.normal(size=(size, size))
    if data_type != "real":
        factor = factor + 1j * rng.normal(size=(size, size))
    matrix = factor @ factor.conj().T + np.eye(size)
    rows, cols = np.tril_indices(size)
    values = matrix[rows, cols]
    split = data_type == "split"
    components = 2 if split else 1
    if split:
        values = np.column_stack((values.real, values.imag)).ravel()
        # Hermitian diagonal imaginary inputs are deliberately unused.
        values[2 * np.flatnonzero(rows == cols) + 1] = 17

    result = np.asarray(graph.evaluate_outputs(values))
    if split:
        assert np.all(result[1::2][np.flatnonzero(rows == cols)] == 0)
        result = result[::2] + 1j * result[1::2]
    length = len(rows)
    lower = np.zeros((size, size), dtype=result.dtype)
    lower[rows, cols] = result[:length]
    if generator is cholesky_decomposition:
        np.testing.assert_allclose(lower, np.linalg.cholesky(matrix), atol=1e-12)
        reconstructed = lower @ lower.conj().T
    else:
        np.testing.assert_allclose(np.diag(lower), 1, atol=1e-12)
        diagonal = result[length:]
        np.testing.assert_allclose(diagonal.imag, 0, atol=1e-12)
        reconstructed = lower @ np.diag(diagonal) @ lower.conj().T
    np.testing.assert_allclose(reconstructed, matrix, rtol=1e-11, atol=1e-12)
    assert len(graph.input_operations) == length * components
    assert (
        len(graph.output_operations)
        == (length + (size if generator is ldlt_decomposition else 0)) * components
    )
    for index, read in enumerate(graph.input_operations):
        assert type(read) is (MemoryRead if mem else Input)
        if mem:
            assert read.address == index
            assert read.memory_name == ""
    expected_entries = [
        (f"L[{i},{j}]", "L", address, i == j)
        for address, (i, j) in enumerate(zip(rows, cols, strict=True))
    ]
    if generator is ldlt_decomposition:
        expected_entries += [(f"D[{i}]", "D", i, True) for i in range(size)]
    for entry, (name, memory, address, diagonal) in enumerate(expected_entries):
        for part in range(components):
            write = graph.output_operations[components * entry + part]
            assert type(write) is (MemoryWrite if mem else Output)
            suffix = ("_real", "_imag")[part] if split else ""
            assert write.name == name + suffix
            assert write.real_valued is (data_type != "complex" or bool(diagonal))
            if mem:
                assert write.memory_name == memory
                assert write.address == components * address + part
    _assert_arithmetic(graph, pe)


@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
def test_ldlt_indefinite(pe, data_type):
    lower = np.array([[1, 0, 0], [2, 1, 0], [-3, 2, 1]], dtype=complex)
    if data_type != "real":
        lower[1, 0] += 1j
    diagonal = np.array([2, -3, 4])
    matrix = lower @ np.diag(diagonal) @ lower.conj().T
    values = matrix[np.tril_indices(3)]
    if data_type == "real":
        values = values.real
    if data_type == "split":
        values = np.column_stack((values.real, values.imag)).ravel()
    result = np.asarray(
        ldlt_decomposition(3, pe=pe, data_type=data_type).evaluate_outputs(values)
    )
    if data_type == "split":
        result = result[::2] + 1j * result[1::2]
    np.testing.assert_allclose(result[:6], lower[np.tril_indices(3)], atol=1e-12)
    np.testing.assert_allclose(result[6:], diagonal, atol=1e-12)


@pytest.mark.parametrize("method", ["householder", "givens"])
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
@pytest.mark.parametrize("mem", [False, True])
@pytest.mark.parametrize("size", [1, 3, 4])
def test_qr_factors_and_layout(method, pe, mem, size):
    graph = qr_decomposition(size, method=method, pe=pe, mem=mem, name="QR factors")
    assert graph.name == "QR factors"
    rng = np.random.default_rng(34)
    random = rng.normal(size=(size, size))
    rank_deficient = random.copy()
    rank_deficient[:, -1] = rank_deficient[:, 0]
    rows, cols = np.triu_indices(size)
    for matrix in (random, rank_deficient, np.zeros((size, size)), np.eye(size)[::-1]):
        result = np.asarray(graph.evaluate_outputs(matrix.ravel()))
        q = result[: size * size].reshape(size, size)
        r = np.zeros((size, size))
        r[rows, cols] = result[size * size :]
        np.testing.assert_allclose(q @ r, matrix, atol=1e-12)
        np.testing.assert_allclose(q.T @ q, np.eye(size), atol=1e-12)
    assert len(graph.input_operations) == size * size
    for address, read in enumerate(graph.input_operations):
        assert type(read) is (MemoryRead if mem else Input)
        assert read.name == f"A[{address // size},{address % size}]"
        assert read.real_valued
        if mem:
            assert read.memory_name == "A"
            assert read.address == address
    expected_entries = [
        ("Q", i, j, i * size + j) for i in range(size) for j in range(size)
    ] + [
        ("R", i, j, index) for index, (i, j) in enumerate(zip(rows, cols, strict=True))
    ]
    assert len(graph.output_operations) == len(expected_entries)
    for write, (factor, i, j, address) in zip(
        graph.output_operations, expected_entries, strict=True
    ):
        assert type(write) is (MemoryWrite if mem else Output)
        assert write.name == f"{factor}[{i},{j}]"
        assert write.real_valued
        if mem:
            assert write.address == address
            assert write.memory_name == factor
    _assert_arithmetic(graph, pe)


@pytest.mark.parametrize(
    ("data_type", "pe", "method"),
    [
        ("real", None, "four"),
        ("real", "addsub", "four"),
        ("real", "mads", "four"),
        ("split", None, "four"),
        ("split", "addsub", "three"),
        ("split", "mads", "threealt"),
    ],
)
def test_jacobi_eigenpairs(data_type, pe, method):
    n = 4
    split = data_type == "split"
    graph = eigenvalue_decomposition(
        n, data_type=data_type, pe=pe, multiplication_method=method
    )
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(n, n))
    if split:
        matrix = matrix + 1j * rng.normal(size=(n, n))
    matrix = matrix + matrix.conj().T
    rows, cols = np.tril_indices(n)
    inputs = matrix[rows, cols]
    if split:
        inputs = np.column_stack((inputs.real, inputs.imag)).ravel()
        inputs[2 * np.flatnonzero(rows == cols) + 1] = 17
    result = np.asarray(graph.evaluate_outputs(inputs))
    assert np.isrealobj(result)
    values, vectors = result[:n], result[n:]
    if split:
        vectors = vectors[::2] + 1j * vectors[1::2]
    vectors = vectors.reshape(n, n)
    np.testing.assert_allclose(np.sort(values), np.linalg.eigvalsh(matrix), atol=1e-12)
    np.testing.assert_allclose(matrix @ vectors, vectors * values, atol=1e-12)
    np.testing.assert_allclose(vectors.conj().T @ vectors, np.eye(n), atol=1e-12)
    counts = graph.operation_counter()
    assert counts["hypot"] == (3 if split else 2) * 6 * n * (n - 1) // 2
    for constant in graph.find_by_type(Constant):
        if constant.value == 0:
            assert all(
                isinstance(signal.destination.operation, (Select, Output))
                for signal in constant.output(0).signals
            )
        elif constant.value == 1:
            assert constant.output(0).signal_count == 1
    assert not {"conj", "r2c", "c2r", "imul"} & counts.keys()
    assert all(port.signals for op in graph.operations for port in op.outputs)
    _assert_arithmetic(graph, pe)


@pytest.mark.parametrize("data_type", ["real", "split"])
@pytest.mark.parametrize("mem", [False, True])
@pytest.mark.parametrize("n", [1, 2, 4])
def test_jacobi_eigenvalues_only(data_type, mem, n):
    kwargs = {"sweeps": 2, "data_type": data_type, "mem": mem}
    full = eigenvalue_decomposition(n, **kwargs)
    graph = eigenvalue_decomposition(n, eigenvalues_only=True, **kwargs)
    inputs = np.random.default_rng(42).normal(size=full.input_count)
    np.testing.assert_array_equal(
        graph.evaluate_outputs(inputs), full.evaluate_outputs(inputs)[:n]
    )
    assert graph.output_count == n
    for i, output in enumerate(graph.output_operations):
        assert output.name == f"D[{i}]"
        assert output.real_valued
        if mem:
            assert output.memory_name == "D"
            assert output.address == i
    assert all(port.signals for op in graph.operations for port in op.outputs)
    if n > 1:
        assert graph.operation_counter()["mul"] < full.operation_counter()["mul"]


@pytest.mark.parametrize("data_type", ["real", "split"])
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
def test_jacobi_eigenvalues_only_single_pair(data_type, pe):
    kwargs = {"data_type": data_type, "pe": pe, "eigenvalues_only": True}
    graph = eigenvalue_decomposition(2, **kwargs)
    single = eigenvalue_decomposition(2, sweeps=1, **kwargs)
    assert graph.operation_counter() == single.operation_counter()


@pytest.mark.parametrize("data_type", ["real", "split"])
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
def test_jacobi_pivot_doubling(data_type, pe):
    kwargs = {"sweeps": 1, "data_type": data_type, "pe": pe, "eigenvalues_only": True}
    graph = eigenvalue_decomposition(3, **kwargs)
    added = eigenvalue_decomposition(3, double_with_addition=True, **kwargs)
    scales = graph.find_by_type(ConstantMultiplication)
    assert len(scales) == 3  # One per pair.
    assert all(scale.value == 2 for scale in scales)
    assert not added.find_by_type(ConstantMultiplication)
    op = "addsub" if pe == "addsub" else "add"
    assert added.operation_counter()[op] == graph.operation_counter()[op] + len(scales)
    inputs = np.random.default_rng(42).normal(size=graph.input_count)
    np.testing.assert_array_equal(
        added.evaluate_outputs(inputs), graph.evaluate_outputs(inputs)
    )


@pytest.mark.parametrize(("data_type", "products"), [("real", 4), ("split", 7)])
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
def test_jacobi_first_rotation_uses_coefficients_directly(data_type, products, pe):
    graph = eigenvalue_decomposition(2, sweeps=1, data_type=data_type, pe=pe)
    counts = graph.operation_counter()
    # Only the rotation setup and diagonal shift require products. Rotating
    # the identity just wires the coefficients (with one sign change).
    assert counts["mul"] + counts["mads"] == products


@pytest.mark.parametrize("data_type", ["real", "split"])
@pytest.mark.parametrize("first_pivot", [-2, 0.125])
def test_jacobi_single_sweep(data_type, first_pivot):
    # The (0,2) rotation must use the updated (1,0) from the first rotation,
    # including when that rotation was skipped rather than zeroing the pivot.
    kwargs = {"sweeps": 1, "eps_safe": 0.25, "data_type": data_type}
    graph = eigenvalue_decomposition(3, **kwargs)
    matrix = np.array([[1, first_pivot, -3], [first_pivot, 4, 2], [-3, 2, 5]], float)
    if data_type == "split":
        matrix = matrix + 1j * np.array([[0, 0, 2], [0, 0, -1], [-2, 1, 0]])
    inputs = matrix[np.tril_indices(3)]
    if data_type == "split":
        inputs = np.column_stack((inputs.real, inputs.imag)).ravel()
    result = np.asarray(graph.evaluate_outputs(inputs))
    vectors = result[3:]
    if data_type == "split":
        vectors = vectors[::2] + 1j * vectors[1::2]
    vectors = vectors.reshape(3, 3)
    rotated = vectors.conj().T @ matrix @ vectors
    np.testing.assert_allclose(np.diag(rotated), result[:3], atol=1e-12)
    values = eigenvalue_decomposition(3, eigenvalues_only=True, **kwargs)
    np.testing.assert_array_equal(values.evaluate_outputs(inputs), result[:3])
    assert abs(rotated[1, 2]) < 1e-12
    assert abs(rotated[0, 1]) > 1e-3


@pytest.mark.parametrize("data_type", ["real", "split"])
def test_jacobi_threshold_and_equal_diagonals(data_type):
    split = data_type == "split"
    graph = eigenvalue_decomposition(2, sweeps=1, eps_safe=0.5, data_type=data_type)
    for magnitude in [0, 0.25, 0.5]:
        pivot = -1j * magnitude if split else -magnitude
        inputs = [2, 0, 0, -magnitude, 2, 0] if split else [2, pivot, 2]
        result = np.asarray(graph.evaluate_outputs(inputs))
        values, vectors = result[:2], result[2:]
        if split:
            vectors = vectors[::2] + 1j * vectors[1::2]
        vectors = vectors.reshape(2, 2)
        if magnitude < 0.5:
            np.testing.assert_array_equal(values, [2, 2])
            np.testing.assert_array_equal(vectors, np.eye(2))
        else:
            matrix = np.array([[2, -pivot if split else pivot], [pivot, 2]])
            np.testing.assert_allclose(matrix @ vectors, vectors * values)
            np.testing.assert_allclose(np.sort(values), [1.5, 2.5])


@pytest.mark.parametrize("data_type", ["real", "split"])
def test_jacobi_scalar_and_memory_layout(data_type):
    graph = eigenvalue_decomposition(1, name="scalar", mem=True, data_type=data_type)
    split = data_type == "split"
    assert graph.name == "scalar"
    assert graph.evaluate_outputs([-2, 7] if split else [-2]) == (
        [-2, 1, 0] if split else [-2, 1]
    )
    for address, read in enumerate(graph.input_operations):
        assert isinstance(read, MemoryRead)
        assert read.memory_name == ""
        assert read.address == address
    expected = [("D[0]", "D", 0)]
    if split:
        expected.extend([("V[0,0]_real", "V", 0), ("V[0,0]_imag", "V", 1)])
    else:
        expected.append(("V[0,0]", "V", 0))
    for write, entry in zip(graph.output_operations, expected, strict=True):
        assert isinstance(write, MemoryWrite)
        assert (write.name, write.memory_name, write.address) == entry


@pytest.mark.parametrize("sweeps", [0, -1, 1.5, True])
def test_jacobi_invalid_sweeps(sweeps):
    with pytest.raises(ValueError, match="sweeps"):
        eigenvalue_decomposition(2, sweeps=sweeps)


@pytest.mark.parametrize("eps_safe", [0, -1, np.inf, np.nan, True, 1j])
def test_jacobi_invalid_threshold(eps_safe):
    with pytest.raises(ValueError, match="eps_safe"):
        eigenvalue_decomposition(2, eps_safe=eps_safe)


def test_jacobi_rejects_native_complex():
    with pytest.raises(ValueError, match="data_type"):
        eigenvalue_decomposition(2, data_type="complex")


def _assert_arithmetic(graph, pe):
    counts = graph.operation_counter()
    assert "div" not in counts
    assert "sqrt" not in counts
    if pe == "mads":
        assert "mul" not in counts
    if pe == "addsub":
        assert "add" not in counts
        assert "sub" not in counts


@pytest.mark.parametrize(
    "generator",
    [
        cholesky_decomposition,
        ldlt_decomposition,
        qr_decomposition,
        eigenvalue_decomposition,
    ],
)
@pytest.mark.parametrize("size", [0, -1, 1.5, True])
def test_invalid_size(generator, size):
    with pytest.raises(ValueError, match="positive integer"):
        generator(size)


@pytest.mark.parametrize(
    "generator",
    [
        cholesky_decomposition,
        ldlt_decomposition,
        qr_decomposition,
        eigenvalue_decomposition,
    ],
)
def test_invalid_pe(generator):
    with pytest.raises(ValueError, match="pe must be"):
        generator(2, pe="unknown")


@pytest.mark.parametrize("generator", [cholesky_decomposition, ldlt_decomposition])
@pytest.mark.parametrize(
    "kwargs", [{"data_type": "unknown"}, {"multiplication_method": "unknown"}]
)
def test_invalid_arithmetic(generator, kwargs):
    with pytest.raises(ValueError, match="must be"):
        generator(2, **kwargs)


def test_invalid_qr_method():
    with pytest.raises(ValueError, match="method must be"):
        qr_decomposition(2, method="unknown")
