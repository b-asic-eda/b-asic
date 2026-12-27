"""Factor reconstruction, arithmetic choices, and decomposition interfaces."""

from itertools import combinations

import numpy as np
import pytest

from b_asic.boolean_operations import And
from b_asic.comparison_operations import ConditionalSwap, ConstantSemiSelect, Select
from b_asic.core_operations import (
    Absolute,
    Constant,
    ConstantMultiplication,
    CopySign,
    GivensRotation,
)
from b_asic.sfg_generators import (
    cholesky_decomposition,
    eigenvalue_decomposition,
    ldlt_decomposition,
    qr_decomposition,
    singular_value_decomposition,
    tridiagonal_eigenvalue_decomposition,
    tridiagonalization,
)
from b_asic.sfg_generators.matrix_decomposition import _jacobi_rounds
from b_asic.special_arithmetic_operations import (
    ConditionalNegation,
    JacobiParameters,
    JacobiPivot,
    JacobiPivotParams,
)
from b_asic.special_operations import Input, MemoryRead, MemoryWrite, Output
from b_asic.utility_operations import Sink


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
def test_complex_qr_magnitudes(method):
    graph = qr_decomposition(2, method=method, data_type="complex")
    counts = graph.operation_counter()
    assert counts["abs"] == 2
    assert counts["hypot"] == 1
    assert not counts["c2r"]

    converted = graph.complex_to_real(Absolute)
    counts = converted.operation_counter()
    assert counts["c2r"] == 2
    assert counts["hypot"] == 3
    assert not counts["abs"]
    assert not counts["r2c"]
    values = [3 + 4j, 1j, -2j, 5]
    np.testing.assert_allclose(
        converted.evaluate_outputs(values), graph.evaluate_outputs(values), atol=1e-14
    )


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
def test_jacobi_values_only(data_type, mem, n):
    kwargs = {"sweeps": 2, "data_type": data_type, "mem": mem}
    full = eigenvalue_decomposition(n, **kwargs)
    graph = eigenvalue_decomposition(n, values_only=True, **kwargs)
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
def test_jacobi_values_only_single_pair(data_type, pe):
    kwargs = {"data_type": data_type, "pe": pe, "values_only": True}
    graph = eigenvalue_decomposition(2, **kwargs)
    single = eigenvalue_decomposition(2, sweeps=1, **kwargs)
    assert graph.operation_counter() == single.operation_counter()


@pytest.mark.parametrize("data_type", ["real", "split"])
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
def test_jacobi_pivot_doubling(data_type, pe):
    kwargs = {"sweeps": 1, "data_type": data_type, "pe": pe, "values_only": True}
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


@pytest.mark.parametrize(("data_type", "products"), [("real", 3), ("split", 7)])
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
def test_jacobi_first_rotation_uses_coefficients_directly(data_type, products, pe):
    graph = eigenvalue_decomposition(2, sweeps=1, data_type=data_type, pe=pe)
    counts = graph.operation_counter()
    # Only the rotation setup and diagonal shift require products. Rotating
    # the identity just wires the coefficients (with one sign change).
    assert counts["mul"] + counts["mads"] == products
    assert counts["condneg"] == (1 if data_type == "real" else 0)


def test_jacobi_givens_keeps_identity_inputs_and_unused_outputs():
    evd = eigenvalue_decomposition(2, sweeps=1, pe="givens")
    rotations = evd.find_by_type(GivensRotation)
    assert sorted(
        tuple(port.connected_source.operation.value for port in op.inputs[:2])
        for op in rotations
    ) == [(0, 1), (1, 0)]
    simplified = evd.constant_propagation()
    assert not simplified.find_by_type(GivensRotation)
    np.testing.assert_allclose(simplified.evaluate(1, -2, 4), evd.evaluate(1, -2, 4))

    svd = singular_value_decomposition(
        2, method="jacobi_two_sided", pe="givens", values_only=True
    )
    rotations = svd.find_by_type(GivensRotation)
    # Two angle combinations, two right updates and two left updates.
    assert len(rotations) == 6
    unused = [
        port
        for op in rotations
        for port in op.outputs
        if isinstance(port.signals[0].destination.operation, Sink)
    ]
    assert len(unused) == 2
    simplified = svd.sink_propagation()
    assert len(simplified.find_by_type(GivensRotation)) == 4
    expanded = svd.expand(GivensRotation)
    assert not expanded.find_by_type(GivensRotation)
    data = [1, -2, 3, 4]
    for graph in (simplified, expanded):
        np.testing.assert_allclose(
            graph.evaluate_outputs(data), svd.evaluate_outputs(data)
        )


@pytest.mark.parametrize(
    "generator", [eigenvalue_decomposition, singular_value_decomposition]
)
@pytest.mark.parametrize(
    "method", ["jacobi_one_sided", "jacobi_one_sided_tracked", "jacobi_two_sided"]
)
@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
@pytest.mark.parametrize("values_only", [False, True])
def test_jacobi_givens(generator, method, data_type, values_only):
    kwargs = {
        "method": method,
        "data_type": data_type,
        "sweeps": 1,
        "ordering": "systolic",
        "values_only": values_only,
        "retain_small_pivots": False,
        "use_jacobi_pivot_params": True,
    }
    graph = generator(3, pe="givens", **kwargs)
    reference = generator(3, **kwargs)
    assert graph.find_by_type(GivensRotation)
    assert not reference.find_by_type(GivensRotation)
    assert all(port.signals for op in graph.operations for port in op.outputs)
    rng = np.random.default_rng(42)
    inputs = rng.normal(size=graph.input_count)
    if data_type == "complex":
        inputs = inputs + 1j * rng.normal(size=graph.input_count)
    for data in (np.zeros_like(inputs), inputs):
        np.testing.assert_allclose(
            graph.evaluate_outputs(data), reference.evaluate_outputs(data), atol=1e-12
        )


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
def test_conditional_negation_in_decompositions(fused, pe):
    kwargs = {"use_jacobi_parameters": fused, "pe": pe}
    for graph, expected in (
        (eigenvalue_decomposition(3, sweeps=1, **kwargs), 3),
        (singular_value_decomposition(3, sweeps=1, **kwargs), 3),
        (singular_value_decomposition(2, method="jacobi_two_sided", **kwargs), 6),
        (tridiagonal_eigenvalue_decomposition(4, iterations=2, **kwargs), 4),
    ):
        assert len(graph.find_by_type(ConditionalNegation)) == expected
        assert all(
            not isinstance(op.input(0).connected_source.operation, Constant)
            for op in graph.find_by_type(CopySign)
        )
        expanded = graph.expand(ConditionalNegation)
        assert not expanded.find_by_type(ConditionalNegation)
        data = np.random.default_rng(42).normal(size=graph.input_count)
        np.testing.assert_array_equal(
            expanded.evaluate_outputs(data), graph.evaluate_outputs(data)
        )


@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
@pytest.mark.parametrize(
    ("first_pivot", "imag"), [(-2, 0), (0.125, 0), (-0.125, 0.125)]
)
@pytest.mark.parametrize("use_pivot", [False, True])
def test_jacobi_single_sweep(data_type, first_pivot, imag, use_pivot):
    # The (0,2) rotation must use the updated (1,0) from the first rotation,
    # including when that rotation was skipped rather than zeroing the pivot.
    kwargs = {
        "sweeps": 1,
        "eps_safe": 0.25,
        "data_type": data_type,
        "use_jacobi_pivot": use_pivot,
    }
    graph = eigenvalue_decomposition(3, **kwargs)
    matrix = np.array([[1, first_pivot, -3], [first_pivot, 4, 2], [-3, 2, 5]], float)
    if data_type == "complex":
        assert sum(not op.real_valued for op in graph.find_by_type(Absolute)) == 3
    if data_type != "real":
        matrix = matrix + 1j * np.array([[0, imag, 2], [-imag, 0, -1], [-2, 1, 0]])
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
    values = eigenvalue_decomposition(3, values_only=True, **kwargs)
    np.testing.assert_array_equal(values.evaluate_outputs(inputs), result[:3])
    assert abs(rotated[1, 2]) < 1e-12
    assert abs(rotated[0, 1]) > 1e-3


@pytest.mark.parametrize(
    "generator", [eigenvalue_decomposition, singular_value_decomposition]
)
@pytest.mark.parametrize("data_type", ["real", "split"])
@pytest.mark.parametrize("use_pivot", [False, True])
@pytest.mark.parametrize("fused", [False, True])
def test_discard_small_pivots(generator, data_type, use_pivot, fused):
    # The first pivot is skipped; the remaining two are active. Dropping
    # that pivot should match starting with the corresponding entries zero.
    matrix = np.array([[1, -0.125, -3], [-0.125, 4, 2], [-3, 2, 5]], float)
    if data_type == "split":
        matrix = matrix + 1j * np.array([[0, 0.1, 2], [-0.1, 0, -1], [-2, 1, 0]])

    def samples():
        if generator is eigenvalue_decomposition:
            return matrix[np.tril_indices(3)].view(float)
        return matrix.ravel().view(float)

    kwargs = {
        "method": "jacobi_two_sided",
        "sweeps": 1,
        "eps_safe": 0.25,
        "data_type": data_type,
        "use_jacobi_pivot": use_pivot,
        "use_jacobi_parameters": fused,
    }
    original = generator(3, **kwargs)
    graph = generator(3, retain_small_pivots=False, **kwargs)
    assert len(graph.operations) < len(original.operations)
    assert all(port.signals for op in graph.operations for port in op.outputs)
    if use_pivot:
        pivots = graph.find_by_type(JacobiPivot)
        assert pivots
        assert all(not pivot.retain_small_pivots for pivot in pivots)
    result = graph.evaluate_outputs(samples())
    assert not np.allclose(result, original.evaluate_outputs(samples()))
    matrix[0, 1] = matrix[1, 0] = 0
    np.testing.assert_allclose(result, original.evaluate_outputs(samples()), atol=1e-12)


@pytest.mark.parametrize("data_type", ["real", "split"])
@pytest.mark.parametrize("use_pivot", [False, True])
@pytest.mark.parametrize("fused", [False, True])
def test_unconditional_jacobi_pivot(data_type, use_pivot, fused):
    kwargs = {
        "sweeps": 1,
        "eps_safe": 0.5,
        "data_type": data_type,
        "use_jacobi_pivot": use_pivot,
        "use_jacobi_parameters": fused,
    }
    graph = eigenvalue_decomposition(2, check_pivot_threshold=False, **kwargs)
    if use_pivot:
        assert [op.threshold for op in graph.find_by_type(JacobiPivot)] == [0]
        graph = graph.expand(JacobiPivot)
    assert not graph.find_by_type(Select)
    for magnitude in (0, 1e-310, 0.125):
        data = (
            [2, -magnitude, 2] if data_type == "real" else [2, 0, 0, -magnitude, 2, 0]
        )
        result = graph.evaluate_outputs(data)
        assert np.isfinite(result).all()
        np.testing.assert_allclose(result[:2], [2 - magnitude, 2 + magnitude])
        assert result[2] == pytest.approx(1 if not magnitude else 2**-0.5)


@pytest.mark.parametrize("method", ["jacobi_one_sided", "jacobi_two_sided"])
@pytest.mark.parametrize("data_type", ["real", "split"])
@pytest.mark.parametrize("use_pivot", [False, True])
def test_svd_without_pivot_cutoff(method, data_type, use_pivot):
    kwargs = {
        "method": method,
        "sweeps": 1,
        "data_type": data_type,
        "use_jacobi_pivot": use_pivot,
        "check_pivot_threshold": False,
        "eps_safe": 0.5,
    }
    graph = singular_value_decomposition(2, **kwargs)
    matrix = np.array([[1.0, 0.125], [0, 1]])
    if data_type == "split":
        matrix = matrix.astype(complex)
        matrix[0, 1] *= 1j
    result = graph.evaluate_outputs(matrix.ravel().view(float))
    np.testing.assert_allclose(
        sorted(result[:2]), sorted(np.linalg.svd(matrix, compute_uv=False))
    )
    assert np.isfinite(graph.evaluate_outputs(np.zeros(graph.input_count))).all()
    if method == "jacobi_one_sided":
        # Bypassing the pivot test must not change the U normalization guard.
        matrix[:] = np.diag([0.25, 1.0])
        result = graph.evaluate_outputs(matrix.ravel().view(float))
        u = np.asarray(result[2:]).view(matrix.dtype)[:4].reshape(2, 2)
        np.testing.assert_array_equal(u[:, 0], [0, 0])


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
    error = ValueError if type(sweeps) is int else TypeError
    with pytest.raises(error, match="sweeps"):
        eigenvalue_decomposition(2, sweeps=sweeps)


@pytest.mark.parametrize("eps_safe", [0, -1, np.inf, np.nan, True, 1j])
def test_jacobi_invalid_threshold(eps_safe):
    error = TypeError if isinstance(eps_safe, (bool, complex)) else ValueError
    with pytest.raises(error, match="eps_safe"):
        eigenvalue_decomposition(2, eps_safe=eps_safe)


@pytest.mark.parametrize(
    "generator", [eigenvalue_decomposition, singular_value_decomposition]
)
@pytest.mark.parametrize(
    "method", ["jacobi_one_sided", "jacobi_one_sided_tracked", "jacobi_two_sided"]
)
def test_native_and_split_jacobi_agree(generator, method):
    kwargs = {
        "method": method,
        "ordering": "systolic",
        "sweeps": 1,
        "eps_safe": 0.25,
        "use_jacobi_pivot": True,
        "use_jacobi_parameters": True,
        "pe": "addsub",
    }
    matrix = np.array([[3, 0.1j, 1 + 2j], [-0.1j, 2, 1j], [1 - 2j, -1j, 5]])
    inputs = (
        matrix[np.tril_indices(3)]
        if generator is eigenvalue_decomposition
        else matrix.ravel()
    )
    native = generator(3, data_type="complex", **kwargs)
    split = generator(3, data_type="split", **kwargs)
    result = native.evaluate_outputs(inputs)
    converted = native.complex_to_real(Absolute)
    np.testing.assert_allclose(converted.evaluate_outputs(inputs), result, atol=1e-12)
    expected = np.asarray(split.evaluate_outputs(inputs.view(float)))
    np.testing.assert_allclose(result[:3], expected[:3], atol=1e-12)
    np.testing.assert_allclose(result[3:], expected[3:].view(complex), atol=1e-12)
    only = generator(3, data_type="complex", values_only=True, **kwargs)
    np.testing.assert_allclose(only.evaluate_outputs(inputs), result[:3], atol=1e-12)
    assert all(port.signals for op in only.operations for port in op.outputs)


def _evaluate_svd(graph, matrix):
    m, n = matrix.shape
    inputs = matrix.ravel()
    split = graph.input_count == 2 * m * n
    if split:
        inputs = np.column_stack((inputs.real, inputs.imag)).ravel()
    result = graph.evaluate_outputs(inputs)
    sigma, factors = np.asarray(result[:n]), np.asarray(result[n:])
    assert np.isrealobj(sigma)
    if split:
        assert np.isrealobj(factors)
        factors = factors[::2] + 1j * factors[1::2]
    return sigma, factors[: m * n].reshape(m, n), factors[m * n :].reshape(n, n)


def test_wide_svd_dimension_keywords():
    matrix = np.array([[3.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    sigma, u, v = _evaluate_svd(singular_value_decomposition(M=2, N=3), matrix)
    np.testing.assert_allclose((u * sigma) @ v.T, matrix)


@pytest.mark.parametrize(
    "method", ["jacobi_one_sided", "jacobi_one_sided_tracked", "jacobi_two_sided"]
)
@pytest.mark.parametrize(
    ("data_type", "pe", "multiplication"),
    [
        ("real", None, "four"),
        ("real", "addsub", "four"),
        ("real", "mads", "four"),
        ("complex", None, "four"),
        ("complex", "mads", "four"),
        ("split", None, "four"),
        ("split", "addsub", "three"),
        ("split", "mads", "threealt"),
    ],
)
def test_jacobi_svd(method, data_type, pe, multiplication):
    m, n = (3, 3) if method == "jacobi_two_sided" else (5, 3)
    graph = singular_value_decomposition(
        m,
        n,
        method=method,
        data_type=data_type,
        pe=pe,
        multiplication_method=multiplication,
        double_with_addition=True,
    )
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(m, n))
    if data_type != "real":
        matrix = matrix + 1j * rng.normal(size=(m, n))
    sigma, u, v = _evaluate_svd(graph, matrix)
    np.testing.assert_allclose(
        np.sort(sigma)[::-1], np.linalg.svd(matrix, compute_uv=False)
    )
    np.testing.assert_allclose((u * sigma) @ v.conj().T, matrix, atol=1e-12)
    np.testing.assert_allclose(u.conj().T @ u, np.eye(n), atol=1e-12)
    np.testing.assert_allclose(v.conj().T @ v, np.eye(n), atol=1e-12)
    counts = graph.operation_counter()
    assert counts["sqrt"] == (n if method == "jacobi_one_sided_tracked" else 0)
    assert not {"div", "imul", "cmul"} & counts.keys()
    if data_type == "complex":
        assert counts["conj"]
        assert graph.input_count == m * n
        assert graph.output_count == n + m * n + n * n
        assert not any(op.real_valued for op in graph.input_operations)
        assert not any(op.real_valued for op in graph.output_operations[n:])
    else:
        assert not {"conj", "r2c", "c2r"} & counts.keys()
    assert all(port.signals for op in graph.operations for port in op.outputs)
    if pe == "mads":
        assert "mul" not in counts
    if pe == "addsub":
        assert "add" not in counts
        assert "sub" not in counts


@pytest.mark.parametrize(
    "method", ["jacobi_one_sided", "jacobi_one_sided_tracked", "jacobi_two_sided"]
)
@pytest.mark.parametrize("data_type", ["real", "split"])
@pytest.mark.parametrize(
    ("n", "mem", "pe"), [(1, False, None), (2, True, "addsub"), (3, True, "mads")]
)
def test_svd_values_only(method, data_type, n, mem, pe):
    m = n if method == "jacobi_two_sided" else n + 1
    kwargs = {
        "method": method,
        "data_type": data_type,
        "multiplication_method": "threealt" if n == 2 else "four",
        "sweeps": 2,
        "mem": mem,
        "pe": pe,
    }
    full = singular_value_decomposition(m, n, **kwargs)
    graph = singular_value_decomposition(m, n, values_only=True, **kwargs)
    inputs = np.random.default_rng(42).normal(size=full.input_count)
    np.testing.assert_array_equal(
        graph.evaluate_outputs(inputs), full.evaluate_outputs(inputs)[:n]
    )
    assert graph.output_count == n
    for j, output in enumerate(graph.output_operations):
        assert output.name == f"sigma[{j}]"
        assert output.real_valued
        if mem:
            assert output.memory_name == "sigma"
            assert output.address == j
    assert all(port.signals for op in graph.operations for port in op.outputs)
    products = "mads" if pe == "mads" else "mul"
    if method == "jacobi_two_sided" and data_type == "real" and n <= 2:
        # The first rotation wires the identity directly. Only the sign
        # corrections on U are saved, not any multiplications.
        assert graph.operation_counter()[products] == full.operation_counter()[products]
        assert (
            full.operation_counter()["condneg"] - graph.operation_counter()["condneg"]
            == n * n
        )
    else:
        assert graph.operation_counter()[products] < full.operation_counter()[products]
    if n == 2 and method == "jacobi_two_sided":
        kwargs["sweeps"] = 1
        single = singular_value_decomposition(m, n, values_only=True, **kwargs)
        assert graph.operation_counter() == single.operation_counter()


@pytest.mark.parametrize(
    "method", ["jacobi_one_sided", "jacobi_one_sided_tracked", "jacobi_two_sided"]
)
@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
def test_svd_memory_and_zero_guard(method, data_type):
    graph = singular_value_decomposition(
        2, method=method, data_type=data_type, mem=True, name="SVD", eps_safe=0.5
    )
    assert graph.name == "SVD"
    split = data_type == "split"
    suffixes = ("_real", "_imag") if split else ("",)
    ports = [
        (f"{factor}[{i},{j}]{suffix}", factor, address)
        for factor in ("A", "U", "V")
        for address, (i, j, suffix) in enumerate(
            (i, j, suffix) for i in range(2) for j in range(2) for suffix in suffixes
        )
    ]
    size = 4 * len(suffixes)
    assert graph.input_count == size
    ports[size:size] = [(f"sigma[{i}]", "sigma", i) for i in range(2)]
    for op, entry in zip(
        [*graph.input_operations, *graph.output_operations], ports, strict=True
    ):
        assert isinstance(op, MemoryRead if entry[1] == "A" else MemoryWrite)
        assert op.real_valued == (data_type != "complex" or entry[1] == "sigma")
        assert (op.name, op.memory_name, op.address) == entry

    for magnitude in (0, 0.25, 0.5):
        matrix = np.diag([magnitude * (1j if data_type != "real" else -1), 2])
        sigma, u, v = _evaluate_svd(graph, matrix)
        np.testing.assert_array_equal(sigma, [magnitude, 2])
        np.testing.assert_array_equal(v, np.eye(2))
        if magnitude < 0.5 and method != "jacobi_two_sided":
            np.testing.assert_array_equal(u[:, 0], 0)
        else:
            np.testing.assert_allclose(u * sigma, matrix)
            np.testing.assert_allclose(u.conj().T @ u, np.eye(2))


@pytest.mark.parametrize("method", ["jacobi_one_sided", "jacobi_one_sided_tracked"])
@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
def test_one_sided_pivot_guard_and_rank_deficiency(method, data_type):
    graph = singular_value_decomposition(
        3, 2, method=method, data_type=data_type, sweeps=1, eps_safe=0.5
    )
    phase = 1j if data_type != "real" else -1
    for magnitude in (0.25, 0.5, 1):
        matrix = np.array([[1.0, phase * magnitude], [0, 0], [0, 0]])
        sigma, u, v = _evaluate_svd(graph, matrix)
        if magnitude < 0.5:
            np.testing.assert_array_equal(v, np.eye(2))
        else:
            np.testing.assert_allclose(
                np.sort(sigma), [0, np.hypot(1, magnitude)], atol=1e-8
            )
            np.testing.assert_array_equal(u[:, np.argmin(sigma)], 0)
            np.testing.assert_allclose((u * sigma) @ v.conj().T, matrix, atol=1e-12)


@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
def test_two_sided_svd_degenerate_blocks(data_type):
    graph = singular_value_decomposition(
        2, method="jacobi_two_sided", data_type=data_type, sweeps=1, eps_safe=0.5
    )
    if data_type != "real":
        # The block and Gram-pivot tests feed one tangent selector.
        (enable,) = graph.find_by_type(And)
        assert any(
            op.input(0).connected_source is enable.output(0)
            for op in graph.find_by_type(ConstantSemiSelect)
        )
    for matrix in (
        np.zeros((2, 2)),
        np.array([[0, 0.5], [0, 0]]),
        np.array([[1.0, 2], [2, -1]]),
        np.array([[1.0, 2], [-2, 1]]),
        np.array([[-3.0, 1], [4, -5]]),
    ):
        if data_type != "real":
            matrix = matrix * np.array([1j, -1])
        sigma, u, v = _evaluate_svd(graph, matrix)
        np.testing.assert_allclose((u * sigma) @ v.conj().T, matrix, atol=1e-12)
        np.testing.assert_allclose(u.conj().T @ u, np.eye(2), atol=1e-12)
        np.testing.assert_allclose(v.conj().T @ v, np.eye(2), atol=1e-12)


@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
@pytest.mark.parametrize(
    "method",
    [
        "jacobi_one_sided",
        "jacobi_one_sided_tracked",
        "block_power",
        "jacobi_two_sided",
        "divide_and_conquer",
    ],
)
def test_evd_methods(data_type, method):
    n = 3
    rng = np.random.default_rng(84)
    basis = rng.normal(size=(n, n))
    if data_type != "real":
        basis = basis + 1j * rng.normal(size=(n, n))
    q, _ = np.linalg.qr(basis)
    matrix = (q * [16, 4, 1]) @ q.conj().T
    shift = 2 if method == "block_power" else 0
    inputs = matrix[np.tril_indices(n)]
    if data_type == "split":
        inputs = np.column_stack((inputs.real, inputs.imag)).ravel()
        inputs[[1, 5, 11]] = 17
    elif data_type == "complex":
        inputs[[0, 2, 5]] += 17j
    kwargs = {
        "method": method,
        "data_type": data_type,
        "shift": shift,
        "mem": True,
        "pe": "mads",
    }
    graph = eigenvalue_decomposition(n, **kwargs)
    result = graph.evaluate_outputs(inputs)
    d, v = np.asarray(result[:n]), np.asarray(result[n:])
    assert np.isrealobj(d)
    if data_type == "split":
        v = v[::2] + 1j * v[1::2]
    v = v.reshape(n, n)
    np.testing.assert_allclose(np.sort(d), np.array([1, 4, 16]) - shift, atol=1e-12)
    np.testing.assert_allclose(matrix @ v, v * (d + shift), atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(v.conj().T @ v, np.eye(n), atol=1e-12)
    only = eigenvalue_decomposition(n, values_only=True, **kwargs)
    np.testing.assert_array_equal(only.evaluate_outputs(inputs), d)
    assert [op.memory_name for op in only.output_operations] == ["D"] * n
    for g in (only, graph):
        assert all(port.signals for op in g.operations for port in op.outputs)
        assert not {"mul", "div"} & g.operation_counter().keys()
        if data_type != "complex":
            assert not {"conj", "r2c", "c2r"} & g.operation_counter().keys()


@pytest.mark.parametrize(
    ("n", "data_type"),
    [(1, "real"), (2, "split"), (5, "real"), (4, "split"), (4, "complex")],
)
def test_tridiagonal_eigenpairs(n, data_type):
    split = data_type == "split"
    kwargs = {"data_type": data_type, "pe": "addsub", "mem": True, "iterations": 10}
    graph = tridiagonal_eigenvalue_decomposition(n, **kwargs)
    only = tridiagonal_eigenvalue_decomposition(n, values_only=True, **kwargs)
    diagonal = np.arange(n) - 2.0
    lower = np.arange(1, n) * (-1.0) ** np.arange(n - 1)
    if data_type != "real":
        lower = lower + 1j * lower[::-1]
    matrix = np.diag(diagonal) + np.diag(lower, -1) + np.diag(lower.conj(), 1)
    inputs = np.r_[diagonal, lower]
    if split:
        inputs = inputs.view(float)
        inputs[1 : 2 * n : 2] = 17
    assert graph.input_count == (2 * n - 1) * (2 if split else 1)
    assert [op.address for op in graph.input_operations] == list(range(len(inputs)))
    result = np.asarray(graph.evaluate_outputs(inputs))
    d = result[:n]
    v = (result[n:].view(complex) if split else result[n:]).reshape(n, n)
    np.testing.assert_allclose(np.sort(d), np.linalg.eigvalsh(matrix), atol=1e-12)
    np.testing.assert_allclose(matrix @ v, v * d, atol=1e-12)
    np.testing.assert_allclose(v.conj().T @ v, np.eye(n), atol=1e-12)
    np.testing.assert_array_equal(only.evaluate_outputs(inputs), d)
    assert [op.memory_name for op in only.output_operations] == ["D"] * n
    assert len(only.operations) < len(graph.operations)
    for g in (graph, only):
        counts = g.operation_counter()
        assert not {"div", "add", "sub", "conj", "r2c"} & counts.keys()
        if data_type != "complex":
            assert "c2r" not in counts
        assert all(port.signals for op in g.operations for port in op.outputs)


@pytest.mark.parametrize("ordering", ["lexicographic", "round_robin", "systolic"])
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 8, 9])
def test_jacobi_rounds(ordering, n):
    rounds = list(_jacobi_rounds(n, ordering))
    pairs = [pair for stage in rounds for pair in stage]
    expected = list(combinations(range(n), 2))
    assert sorted(pairs) == expected
    for stage in rounds:
        assert len({index for pair in stage for index in pair}) == 2 * len(stage)
    if ordering == "lexicographic":
        assert pairs == expected
    elif ordering == "round_robin" and n > 1:
        assert len(rounds) == n - 1 + n % 2
        assert all(len(stage) == n // 2 for stage in rounds)
    elif ordering == "systolic" and n > 2:
        assert len(rounds) == n
        slots = list(range(n))
        for stage in rounds:
            for p, q in stage:
                i = slots.index(p)
                assert slots[i + 1] == q
                slots[i], slots[i + 1] = q, p
        assert slots == list(reversed(range(n)))


@pytest.mark.parametrize(
    "generator", [eigenvalue_decomposition, singular_value_decomposition]
)
def test_parallel_jacobi_precedence(generator):
    # Check that the generated graph actually exposes the independent pivots.
    default = generator(6, sweeps=1)
    depths = {
        order: len(generator(6, sweeps=1, ordering=order).get_precedence_list())
        for order in ("lexicographic", "round_robin", "systolic")
    }
    assert len(default.get_precedence_list()) == depths["lexicographic"]
    assert depths["round_robin"] < depths["systolic"] < depths["lexicographic"]


@pytest.mark.parametrize("ordering", ["round_robin", "systolic"])
@pytest.mark.parametrize(
    "method", ["jacobi_one_sided", "jacobi_one_sided_tracked", "jacobi_two_sided"]
)
@pytest.mark.parametrize(("n", "data_type"), [(5, "real"), (4, "split")])
def test_parallel_jacobi(ordering, method, n, data_type):
    split = data_type == "split"
    kwargs = {
        "ordering": ordering,
        "method": method,
        "data_type": data_type,
        "pe": "mads",
    }
    rng = np.random.default_rng(42)
    m = n if method == "jacobi_two_sided" else n + 1
    matrix = rng.normal(size=(m, n))
    if split:
        matrix = matrix + 1j * rng.normal(size=(m, n))
    hermitian = matrix.conj().T @ matrix + np.eye(n)
    if method == "jacobi_two_sided":
        hermitian -= 5 * np.eye(n)
    packed = hermitian[np.tril_indices(n)].view(float)
    evd = eigenvalue_decomposition(n, **kwargs)
    result = np.asarray(evd.evaluate_outputs(packed))
    d = result[:n]
    v = result[n:].view(complex if split else float).reshape(n, n)
    np.testing.assert_allclose(hermitian @ v, v * d, atol=1e-11)
    np.testing.assert_allclose(v.conj().T @ v, np.eye(n), atol=1e-11)

    svd = singular_value_decomposition(m, n, **kwargs)
    sigma, u, v = _evaluate_svd(svd, matrix)
    np.testing.assert_allclose((u * sigma) @ v.conj().T, matrix, atol=1e-11)
    np.testing.assert_allclose(u.conj().T @ u, np.eye(n), atol=1e-11)
    np.testing.assert_allclose(v.conj().T @ v, np.eye(n), atol=1e-11)
    for graph, only, inputs, values in [
        (evd, eigenvalue_decomposition(n, values_only=True, **kwargs), packed, d),
        (
            svd,
            singular_value_decomposition(m, n, values_only=True, **kwargs),
            matrix.ravel().view(float),
            sigma,
        ),
    ]:
        np.testing.assert_array_equal(only.evaluate_outputs(inputs), values)
        for g in (graph, only):
            assert all(port.signals for op in g.operations for port in op.outputs)


@pytest.mark.parametrize("method", ["householder", "givens"])
@pytest.mark.parametrize(
    ("data_type", "pe"),
    [("real", None), ("complex", "mads"), ("split", "mads"), ("split", "addsub")],
)
@pytest.mark.parametrize("n", [1, 2, 5])
def test_tridiagonalization(method, data_type, pe, n):
    split = data_type == "split"
    kwargs = {"method": method, "data_type": data_type, "pe": pe, "mem": True}
    graph = tridiagonalization(n, **kwargs)
    only = tridiagonalization(n, form_q=False, **kwargs)
    width = 2 if split else 1
    assert only.output_count == width * (2 * n - 1)
    assert [(op.memory_name, op.address) for op in graph.output_operations] == [
        (name, i)
        for name, count in (("T", 2 * n - 1), ("Q", n * n))
        for i in range(width * count)
    ]
    rng = np.random.default_rng(42)
    a = rng.normal(size=(n, n))
    if data_type != "real":
        a = a + 1j * rng.normal(size=(n, n))
    for matrix in (a + a.conj().T, np.eye(n, dtype=a.dtype)):
        inputs = matrix[np.tril_indices(n)]
        if split:
            inputs = inputs.view(float)
        result = np.asarray(graph.evaluate_outputs(inputs))
        np.testing.assert_array_equal(
            only.evaluate_outputs(inputs), result[: only.output_count]
        )
        if split:
            result = result.view(complex)
        d, lower = result[:n], result[n : 2 * n - 1]
        q = result[2 * n - 1 :].reshape(n, n)
        t = np.diag(d) + np.diag(lower, -1) + np.diag(lower.conj(), 1)
        np.testing.assert_allclose(q @ t @ q.conj().T, matrix, atol=1e-12)
        np.testing.assert_allclose(q.conj().T @ q, np.eye(n), atol=1e-12)
    for g in (graph, only):
        _assert_arithmetic(g, pe)
        assert all(port.signals for op in g.operations for port in op.outputs)


@pytest.mark.parametrize(
    "generator", [eigenvalue_decomposition, singular_value_decomposition]
)
@pytest.mark.parametrize(
    "method", ["jacobi_one_sided", "jacobi_one_sided_tracked", "jacobi_two_sided"]
)
@pytest.mark.parametrize(
    ("data_type", "values_only"), [("real", True), ("split", False)]
)
def test_fused_jacobi(generator, method, data_type, values_only):
    kwargs = {
        "method": method,
        "ordering": "round_robin",
        "data_type": data_type,
        "values_only": values_only,
        "pe": "mads",
        "eps_safe": 0.25,
        "sweeps": 1,
    }
    original = generator(3, **kwargs)
    graph = generator(3, use_jacobi_parameters=True, **kwargs)
    assert not original.find_by_type(JacobiParameters)
    two_angles = (
        generator is singular_value_decomposition
        and method == "jacobi_two_sided"
        and data_type == "real"
    )
    assert len(graph.find_by_type(JacobiParameters)) == (6 if two_angles else 3)
    assert all(port.signals for op in graph.operations for port in op.outputs)
    assert "mul" not in graph.operation_counter()
    rng = np.random.default_rng(42)
    for data in (np.zeros(graph.input_count), rng.normal(size=graph.input_count)):
        np.testing.assert_allclose(
            graph.evaluate_outputs(data), original.evaluate_outputs(data), atol=1e-12
        )


@pytest.mark.parametrize(
    "generator", [eigenvalue_decomposition, singular_value_decomposition]
)
@pytest.mark.parametrize(
    "method", ["jacobi_one_sided", "jacobi_one_sided_tracked", "jacobi_two_sided"]
)
@pytest.mark.parametrize("data_type", ["real", "split"])
@pytest.mark.parametrize("fused", [False, True])
def test_jacobi_pivot_graph(generator, method, data_type, fused):
    kwargs = {
        "method": method,
        "data_type": data_type,
        "use_jacobi_parameters": fused,
        "eps_safe": 0.5,
        "sweeps": 1,
        "ordering": "systolic",
        "pe": "addsub",
    }
    original = generator(3, **kwargs)
    graph = generator(3, use_jacobi_pivot=True, **kwargs)
    assert not original.find_by_type(JacobiPivot)
    pivots = graph.find_by_type(JacobiPivot)
    assert len(pivots) >= 3
    assert sum(op.threshold == 0.5 for op in pivots) == (
        6
        if generator is singular_value_decomposition and method == "jacobi_two_sided"
        else 3
    )
    assert all(port.signals for op in graph.operations for port in op.outputs)
    rng = np.random.default_rng(42)
    for data in (np.zeros(graph.input_count), rng.normal(size=graph.input_count)):
        np.testing.assert_allclose(
            graph.evaluate_outputs(data), original.evaluate_outputs(data), atol=1e-12
        )


@pytest.mark.parametrize(
    "generator", [eigenvalue_decomposition, singular_value_decomposition]
)
@pytest.mark.parametrize(
    "method", ["jacobi_one_sided", "jacobi_one_sided_tracked", "jacobi_two_sided"]
)
@pytest.mark.parametrize("data_type", ["real", "split"])
def test_combined_jacobi_pivot_params(generator, method, data_type):
    kwargs = {
        "method": method,
        "data_type": data_type,
        "sweeps": 1,
        "eps_safe": 0.5,
        "pe": "mads",
        "ordering": "round_robin",
    }
    graph = generator(3, use_jacobi_pivot_params=True, **kwargs)
    separate = generator(3, use_jacobi_pivot=True, use_jacobi_parameters=True, **kwargs)
    assert not separate.find_by_type(JacobiPivotParams)
    assert not graph.find_by_type(JacobiParameters)
    assert not graph.find_by_type(JacobiPivot)
    assert all(port.signals for op in graph.operations for port in op.outputs)
    pivots = graph.find_by_type(JacobiPivotParams)
    two_sided_svd = (
        generator is singular_value_decomposition and method == "jacobi_two_sided"
    )
    assert len(pivots) == (6 if two_sided_svd and data_type == "real" else 3)
    assert all(op.threshold == (0 if two_sided_svd else 0.5) for op in pivots)
    retained_used = [
        not isinstance(op.output(3).signals[0].destination.operation, Sink)
        for op in pivots
    ]
    assert any(retained_used) == (
        generator is eigenvalue_decomposition and method == "jacobi_two_sided"
    )
    assert not all(retained_used)
    if not two_sided_svd:
        assert not graph.find_by_type(ConditionalNegation)
    expanded = graph.expand(JacobiPivotParams)
    rng = np.random.default_rng(42)
    for data in (np.zeros(graph.input_count), rng.normal(size=graph.input_count)):
        result = graph.evaluate_outputs(data)
        np.testing.assert_allclose(result, separate.evaluate_outputs(data), atol=1e-12)
        np.testing.assert_allclose(result, expanded.evaluate_outputs(data), atol=1e-12)


@pytest.mark.parametrize(
    "options", [{"check_pivot_threshold": False}, {"retain_small_pivots": False}]
)
def test_combined_jacobi_unused_retained_output(options):
    kwargs = {"sweeps": 1, "eps_safe": 0.25, "values_only": True, **options}
    graph = eigenvalue_decomposition(3, use_jacobi_pivot_params=True, **kwargs)
    for op in graph.find_by_type(JacobiPivotParams):
        assert isinstance(op.output(3).signals[0].destination.operation, Sink)
    data = [1, -0.125, 4, -3, 2, 5]
    expected = eigenvalue_decomposition(3, **kwargs).evaluate_outputs(data)
    np.testing.assert_allclose(graph.evaluate_outputs(data), expected, atol=1e-12)


@pytest.mark.parametrize("values_only", [False, True])
def test_combined_jacobi_tridiagonal_leaf(values_only):
    graph = tridiagonal_eigenvalue_decomposition(
        2, values_only=values_only, use_jacobi_pivot_params=True
    )
    (op,) = graph.find_by_type(JacobiPivotParams)
    assert op.threshold == 0
    assert not graph.find_by_type(ConditionalNegation)
    assert [
        isinstance(port.signals[0].destination.operation, Sink) for port in op.outputs
    ] == [values_only, values_only, False, True]
    inputs = [1, 4, -2]
    expected = tridiagonal_eigenvalue_decomposition(2, values_only=values_only)
    np.testing.assert_allclose(
        graph.evaluate_outputs(inputs), expected.evaluate_outputs(inputs), atol=1e-15
    )


@pytest.mark.parametrize("data_type", ["real", "split"])
@pytest.mark.parametrize("use_pivot", [False, True])
def test_fused_jacobi_pivot_guard(data_type, use_pivot):
    kwargs = {"use_jacobi_parameters": True, "data_type": data_type, "eps_safe": 0.5}
    graph = eigenvalue_decomposition(2, sweeps=1, use_jacobi_pivot=use_pivot, **kwargs)
    for magnitude in [0, 0.25, 0.5]:
        inputs = (
            [2, 0, 0, -magnitude, 2, 0] if data_type == "split" else [2, -magnitude, 2]
        )
        result = graph.evaluate_outputs(inputs)
        np.testing.assert_allclose(
            result[:2], [2, 2] if magnitude < 0.5 else [1.5, 2.5]
        )
        np.testing.assert_allclose(
            graph.expand(JacobiParameters).evaluate_outputs(inputs), result
        )


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("use_pivot", [False, True])
def test_fused_divide_and_conquer_leaves(dense, use_pivot):
    kwargs = {
        "use_jacobi_parameters": True,
        "values_only": True,
        "use_jacobi_pivot": use_pivot,
    }
    graph = (
        eigenvalue_decomposition(2, method="divide_and_conquer", **kwargs)
        if dense
        else tridiagonal_eigenvalue_decomposition(2, **kwargs)
    )
    assert len(graph.find_by_type(JacobiParameters)) == 1
    assert [op.threshold for op in graph.find_by_type(JacobiPivot)] == (
        [0] if use_pivot else []
    )
    inputs = [1, -2, 4] if dense else [1, 4, -2]
    np.testing.assert_allclose(graph.evaluate_outputs(inputs), [0, 5], atol=1e-15)
    assert all(port.signals for op in graph.operations for port in op.outputs)


def test_tridiagonal_deflation():
    graph = tridiagonal_eigenvalue_decomposition(4, iterations=10)
    assert graph.find_by_type(ConditionalSwap)
    assert graph.find_by_type(ConstantSemiSelect)
    for diagonal, lower in [
        ([0, 0, 0, 0], [0, 0, 0]),
        ([3, -1, 3, -1], [2, 0, 2]),  # two identical disconnected blocks
        ([0, 0, 0, 0], [1, -2, 1]),  # two coincident pairs of child poles
        ([2, 2, 2, 2], [0, -1, 0]),  # zero boundary components
        ([3, 0, 1, -2], [1e-9, -1, 2]),  # root extremely close to a pole
    ]:
        matrix = np.diag(diagonal) + np.diag(lower, 1) + np.diag(lower, -1)
        with np.errstate(all="raise"):
            result = np.asarray(graph.evaluate_outputs(np.r_[diagonal, lower]))
        d, v = result[:4], result[4:].reshape(4, 4)
        np.testing.assert_allclose(matrix @ v, v * d, atol=1e-12)
        np.testing.assert_allclose(v.T @ v, np.eye(4), atol=1e-12)


@pytest.mark.parametrize("data_type", ["real", "split"])
def test_dense_divide_and_conquer(data_type):
    n = 5
    split = data_type == "split"
    graph = eigenvalue_decomposition(
        n, method="divide_and_conquer", iterations=10, data_type=data_type
    )
    rng = np.random.default_rng(42)
    a = rng.normal(size=(n, n))
    if split:
        a = a + 1j * rng.normal(size=(n, n))
    for matrix in (a + a.conj().T, np.ones_like(a)):
        with np.errstate(all="raise"):
            result = np.asarray(
                graph.evaluate_outputs(matrix[np.tril_indices(n)].view(float))
            )
        d = result[:n]
        v = result[n:].view(complex if split else float).reshape(n, n)
        np.testing.assert_allclose(matrix @ v, v * d, atol=1e-12)
        np.testing.assert_allclose(v.conj().T @ v, np.eye(n), atol=1e-12)


@pytest.mark.parametrize("data_type", ["real", "split"])
def test_block_power_one_iteration(data_type):
    matrix = np.array([[3.0, -1], [-1, 2]])
    if data_type == "split":
        matrix = matrix + 1j * np.array([[0, 1], [-1, 0]])
    graph = eigenvalue_decomposition(
        2, method="block_power", iterations=1, data_type=data_type, pe="addsub"
    )
    result = np.asarray(graph.evaluate_outputs(matrix[np.tril_indices(2)].view(float)))
    v = result[2:]
    if data_type == "split":
        v = v[::2] + 1j * v[1::2]
    expected = matrix @ np.linalg.inv(
        np.linalg.cholesky(matrix.conj().T @ matrix).conj().T
    )
    np.testing.assert_allclose(v.reshape(2, 2), expected, atol=1e-12)
    np.testing.assert_allclose(
        result[:2], np.diag(expected.conj().T @ matrix @ expected)
    )
    assert graph.operation_counter()["recsqrt"] == 2
    _assert_arithmetic(graph, "addsub")


@pytest.mark.parametrize(
    ("generator", "kwargs", "message"),
    [
        (singular_value_decomposition, {"N": 0}, "N must be positive"),
        (
            singular_value_decomposition,
            {"method": "jacobi_two_sided", "N": 1},
            "square",
        ),
        (
            singular_value_decomposition,
            {"method": "jacobi_one_sided_tracked", "N": 3},
            "M >= N",
        ),
        (singular_value_decomposition, {"method": "invalid"}, "method"),
        (singular_value_decomposition, {"sweeps": 0}, "sweeps"),
        (singular_value_decomposition, {"eps_safe": np.inf}, "eps_safe"),
        (singular_value_decomposition, {"data_type": "invalid"}, "data_type"),
        (eigenvalue_decomposition, {"data_type": "invalid"}, "data_type"),
        (tridiagonal_eigenvalue_decomposition, {"data_type": "invalid"}, "data_type"),
        (eigenvalue_decomposition, {"method": "invalid"}, "method"),
        (
            eigenvalue_decomposition,
            {"method": "block_power", "use_jacobi_pivot": True},
            "use_jacobi_pivot",
        ),
        (
            eigenvalue_decomposition,
            {"method": "block_power", "use_jacobi_parameters": True},
            "use_jacobi_parameters",
        ),
        (eigenvalue_decomposition, {"ordering": "invalid"}, "ordering"),
        (singular_value_decomposition, {"ordering": "invalid"}, "ordering"),
        (
            eigenvalue_decomposition,
            {"method": "block_power", "ordering": "systolic"},
            "ordering",
        ),
        (
            eigenvalue_decomposition,
            {"method": "divide_and_conquer", "ordering": "round_robin"},
            "ordering",
        ),
        (tridiagonalization, {"method": "invalid"}, "method"),
        (tridiagonalization, {"data_type": "invalid"}, "data_type"),
        (tridiagonal_eigenvalue_decomposition, {"eps_safe": 0}, "eps_safe"),
        (
            eigenvalue_decomposition,
            {"method": "divide_and_conquer", "iterations": 0},
            "iterations",
        ),
        (
            eigenvalue_decomposition,
            {"method": "divide_and_conquer", "shift": 1},
            "shift",
        ),
        (
            eigenvalue_decomposition,
            {"method": "block_power", "iterations": 0},
            "iterations",
        ),
        (eigenvalue_decomposition, {"method": "block_power", "shift": np.nan}, "shift"),
    ],
)
def test_decomposition_method_arguments(generator, kwargs, message):
    with pytest.raises(ValueError, match=message):
        generator(2, **kwargs)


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
        singular_value_decomposition,
    ],
)
@pytest.mark.parametrize("size", [0, -1, 1.5, True])
def test_invalid_size(generator, size):
    error = ValueError if type(size) is int else TypeError
    with pytest.raises(error, match="must be"):
        generator(size)


@pytest.mark.parametrize(
    "generator",
    [
        cholesky_decomposition,
        ldlt_decomposition,
        qr_decomposition,
        eigenvalue_decomposition,
        singular_value_decomposition,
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


def test_invalid_iteration_type():
    with pytest.raises(TypeError, match="iterations"):
        tridiagonal_eigenvalue_decomposition(2, iterations=True)
