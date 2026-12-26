"""Memory layouts and numerical results for matrix inverse generators."""

import numpy as np
import pytest

from b_asic.core_operations import (
    ComplexConjugate,
    Constant,
    Multiplication,
    Reciprocal,
    ReciprocalSquareRoot,
)
from b_asic.sfg_generators import (
    analytical_block_matrix_inverse,
    block_cholesky_matrix_inverse,
    block_ldlt_matrix_inverse,
    cholesky_matrix_inverse,
    ldlt_matrix_inverse,
    tile_ldlt_matrix_inverse,
    triangular_matrix_inverse,
)
from b_asic.special_operations import Input, MemoryRead, MemoryWrite, Output
from b_asic.utility_operations import ComplexToReal, RealToComplex, Sink

_GENERATORS_AND_MODES = [
    (generator, mode)
    for generator in (
        ldlt_matrix_inverse,
        cholesky_matrix_inverse,
        block_ldlt_matrix_inverse,
        block_cholesky_matrix_inverse,
        tile_ldlt_matrix_inverse,
        analytical_block_matrix_inverse,
    )
    for mode in (
        ("top", "bot", "mid")
        if generator is analytical_block_matrix_inverse
        else ("eqs", "mult")
    )
] + [
    (generator, mode)
    for generator in (ldlt_matrix_inverse, cholesky_matrix_inverse)
    for mode in ("recursive", "hybrid")
]


_RECURSIVE_GENERATORS = [
    (triangular_matrix_inverse, "method"),
    (ldlt_matrix_inverse, "mode"),
    (cholesky_matrix_inverse, "mode"),
]


@pytest.mark.parametrize(("generator", "selector"), _RECURSIVE_GENERATORS)
def test_hybrid_split(generator, selector):
    size = 7
    lower = np.tril_indices(size)
    factor = np.random.default_rng(42).standard_normal((size, size))
    matrix = factor @ factor.T + np.eye(size)
    if generator is triangular_matrix_inverse:
        matrix = np.tril(matrix)
    expected = np.linalg.inv(matrix)[lower]

    def profile(graph):
        np.testing.assert_allclose(
            graph.evaluate_outputs(matrix[lower]), expected, atol=1e-12
        )
        return [len(step) for step in graph.get_precedence_list()]

    options = {selector: "hybrid"}
    profiles = [
        profile(generator(size, **options, hybrid_split=k)) for k in range(1, size + 1)
    ]
    assert profiles[0] != profiles[-1]
    assert profile(generator(size, **options)) == profiles[size // 2 - 1]
    assert profile(generator(size, **{selector: "recursive"})) == profiles[-1]
    for invalid in (0, -1, size + 1):
        with pytest.raises(ValueError, match="hybrid_split"):
            generator(size, **options, hybrid_split=invalid)
    for invalid in (True, 1.5, "2"):
        with pytest.raises(TypeError, match="hybrid_split"):
            generator(size, **options, hybrid_split=invalid)
    with pytest.raises(ValueError, match="hybrid_split"):
        generator(size, hybrid_split=2)


@pytest.mark.parametrize(("generator", "selector"), _RECURSIVE_GENERATORS)
def test_recursive_merge_options(generator, selector):
    options = {selector: "recursive"}
    for invalid in ("", "C", "BAZ"):
        with pytest.raises(ValueError, match="merge_method"):
            generator(4, **options, merge_method=invalid)
    with pytest.raises(TypeError, match="merge_method"):
        generator(4, **options, merge_method=1)
    with pytest.raises(ValueError, match="merge_method"):
        generator(4, merge_method="B")

    def counts(plan):
        graph = generator(8, **options, merge_method=plan)
        counts = graph.operation_counter().copy()
        # A solve replaces some additions by subtractions, not extra work.
        counts["add"] += counts.pop("sub", 0)
        return counts

    default = counts(None)
    for plan in ("A", "B", "D", "BA", "ADB"):
        assert counts(plan) == default


@pytest.mark.parametrize("generator", [ldlt_matrix_inverse, cholesky_matrix_inverse])
@pytest.mark.parametrize("mode", ["recursive", "hybrid"])
@pytest.mark.parametrize("plan", ["B", "D", "BA", "DB"])
@pytest.mark.parametrize(
    ("data_type", "pe"), [("real", None), ("complex", "addsub"), ("split", "mads")]
)
def test_factor_merge_values(generator, mode, plan, data_type, pe):
    n = 7
    rng = np.random.default_rng(42)
    factor = rng.normal(size=(n, n))
    if data_type != "real":
        factor = factor + 1j * rng.normal(size=(n, n))
    matrix = factor @ factor.conj().T + np.eye(n)
    lower = np.tril_indices(n)
    inputs = matrix[lower]
    if data_type == "split":
        inputs = np.column_stack((inputs.real, inputs.imag)).ravel()
    graph = generator(
        n,
        mode=mode,
        merge_method=plan,
        hybrid_split=5 if mode == "hybrid" else None,
        data_type=data_type,
        pe=pe,
        mem=True,
    )
    actual = np.asarray(graph.evaluate_outputs(inputs))
    if data_type == "split":
        actual = actual[::2] + 1j * actual[1::2]
    np.testing.assert_allclose(actual, np.linalg.inv(matrix)[lower], atol=1e-12)


@pytest.mark.parametrize("generator", [ldlt_matrix_inverse, cholesky_matrix_inverse])
def test_recursive_factor_inverse_work_and_depth(generator):
    mult = generator(8, mode="mult")
    recursive = generator(8, mode="recursive")
    # Reuse the factorization's diagonal normalization, not new reciprocals.
    assert recursive.operation_counter() == mult.operation_counter()
    eqs = generator(8, mode="eqs")
    assert len(recursive.get_precedence_list()) < len(eqs.get_precedence_list())
    forward = generator(8, mode="recursive", merge_method="B")
    assert len(forward.get_precedence_list()) < len(recursive.get_precedence_list())
    # Long dot products combine independent MADS pairs with a balanced sum.
    assert generator(8, mode="recursive", pe="mads").operation_counter()["add"] > 0


@pytest.mark.parametrize(
    "generator",
    [
        block_ldlt_matrix_inverse,
        block_cholesky_matrix_inverse,
        tile_ldlt_matrix_inverse,
    ],
)
def test_block_and_tile_inverse_reject_recursive_mode(generator):
    with pytest.raises(ValueError, match="mode"):
        generator(4, mode="recursive")


@pytest.mark.parametrize(("generator", "mode"), _GENERATORS_AND_MODES)
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
@pytest.mark.parametrize("mem", [False, True])
@pytest.mark.parametrize("data_type", ["real", "complex"])
@pytest.mark.parametrize("size", [2, 4, 6])
def test_matrix_inverse_memory_layout_and_values(
    generator, mode, pe, mem, data_type, size
):
    graph = generator(size, mode=mode, pe=pe, mem=mem, data_type=data_type)
    assert all(op.real_valued is True for op in graph.find_by_type(Reciprocal))
    assert bool(graph.operation_counter().get("conj", 0)) == (data_type == "complex")
    rows, cols = np.tril_indices(size)
    assert len(graph.input_operations) == len(rows)
    assert len(graph.output_operations) == len(rows)
    for address, (row, col) in enumerate(zip(rows, cols, strict=True)):
        read = graph.input_operations[address]
        write = graph.output_operations[address]
        assert type(read) is (MemoryRead if mem else Input)
        assert type(write) is (MemoryWrite if mem else Output)
        assert read.name == f"A[{row},{col}]"
        assert write.name == f"res[{row},{col}]"
        assert read.real_valued is (data_type == "real" or bool(row == col))
        assert write.real_valued is (data_type == "real" or bool(row == col))
        if mem:
            assert read.address == write.address == address
            assert read.memory_name == write.memory_name == ""

    rng = np.random.default_rng(42)
    factor = rng.normal(size=(size, size))
    if data_type == "complex":
        factor = factor + 1j * rng.normal(size=(size, size))
    matrix = factor @ factor.conj().T + np.eye(size)
    actual = graph.evaluate_outputs(matrix[rows, cols])
    expected = np.linalg.inv(matrix)[rows, cols]
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize(("generator", "mode"), _GENERATORS_AND_MODES)
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
@pytest.mark.parametrize("mem", [False, True])
@pytest.mark.parametrize("method", ["four", "three", "threealt"])
@pytest.mark.parametrize("size", [2, 4, 6])
def test_matrix_inverse_split_layout_and_values(generator, mode, pe, mem, method, size):
    graph = generator(
        size,
        mode=mode,
        pe=pe,
        mem=mem,
        data_type="split",
        multiplication_method=method,
    )
    assert not graph.find_by_type(ComplexConjugate)
    assert not graph.find_by_type(ComplexToReal)
    assert not graph.find_by_type(RealToComplex)
    for operation_type in (Reciprocal, ReciprocalSquareRoot):
        assert all(op.real_valued for op in graph.find_by_type(operation_type))
    rows, cols = np.tril_indices(size)
    assert len(graph.input_operations) == len(graph.output_operations) == 2 * len(rows)
    for packed, (row, col) in enumerate(zip(rows, cols, strict=True)):
        for index, part in enumerate(("real", "imag")):
            address = 2 * packed + index
            read = graph.input_operations[address]
            write = graph.output_operations[address]
            assert type(read) is (MemoryRead if mem else Input)
            assert type(write) is (MemoryWrite if mem else Output)
            assert read.name == f"A[{row},{col}]_{part}"
            assert write.name == f"res[{row},{col}]_{part}"
            assert read.real_valued is write.real_valued is True
            if mem:
                assert read.address == write.address == address
                assert read.memory_name == write.memory_name == ""
            if row == col and part == "imag":
                assert all(
                    isinstance(signal.destination.operation, Sink)
                    for signal in read.output(0).signals
                )
                source = write.input(0).connected_source.operation
                assert isinstance(source, Constant)
                assert source.value == 0

    rng = np.random.default_rng(42)
    factor = rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))
    matrix = factor @ factor.conj().T + np.eye(size)
    packed_input = matrix[rows, cols]
    inputs = np.column_stack((packed_input.real, packed_input.imag))
    # Hermitian diagonal entries are real, regardless of the unused input port.
    inputs[rows == cols, 1] = rng.normal(size=size)
    actual = graph.evaluate_outputs(inputs.ravel())
    expected = np.linalg.inv(matrix)[rows, cols]
    expected = np.column_stack((expected.real, expected.imag)).ravel()
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize(("generator", "mode"), _GENERATORS_AND_MODES)
@pytest.mark.parametrize("method", ["four", "three", "threealt"])
def test_matrix_inverse_split_avoids_redundant_products(generator, mode, method):
    direct = generator(4, mode=mode, data_type="split", multiplication_method=method)
    converted = generator(4, mode=mode, data_type="complex").complex_to_real(
        multiplication_method=method
    )
    assert len(direct.find_by_type(Multiplication)) < len(
        converted.find_by_type(Multiplication)
    )


@pytest.mark.parametrize(
    "generator", [cholesky_matrix_inverse, block_cholesky_matrix_inverse]
)
@pytest.mark.parametrize("mode", ["eqs", "mult"])
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
@pytest.mark.parametrize("method", ["three", "threealt"])
def test_cholesky_two_by_two_uses_real_diagonal_products(generator, mode, pe, method):
    # Every complex-complex product in this size contributes only a real part.
    reference = generator(2, mode=mode, pe=pe, data_type="split")
    graph = generator(
        2, mode=mode, pe=pe, data_type="split", multiplication_method=method
    )
    assert graph.operation_counter() == reference.operation_counter()


@pytest.mark.parametrize(("generator", "mode"), _GENERATORS_AND_MODES)
@pytest.mark.parametrize("mem", [False, True])
def test_real_matrix_conversion_ignores_all_imaginary_inputs(generator, mode, mem):
    graph = generator(2, mode=mode, mem=mem, data_type="real").complex_to_real()
    assert all(operation.real_valued for operation in graph.input_operations)
    assert all(operation.real_valued for operation in graph.output_operations)
    actual = graph.evaluate_outputs([4, 23, 1, -17, 3, 11])
    inverse = np.linalg.inv([[4, 1], [1, 3]])[np.tril_indices(2)]
    expected = np.column_stack((inverse, np.zeros(3))).ravel()
    np.testing.assert_allclose(actual, expected, atol=1e-12)


@pytest.mark.parametrize(("generator", "mode"), _GENERATORS_AND_MODES)
@pytest.mark.parametrize(
    ("argument", "value"),
    [
        ("data_type", "invalid"),
        ("data_type", True),
        ("multiplication_method", "invalid"),
    ],
)
def test_matrix_inverse_rejects_unknown_arithmetic(generator, mode, argument, value):
    error = ValueError if isinstance(value, str) else TypeError
    with pytest.raises(error, match=argument):
        generator(2, mode=mode, **{argument: value})


@pytest.mark.parametrize(
    ("generator", "mode"),
    [
        pair
        for pair in _GENERATORS_AND_MODES
        if pair[0]
        in (
            ldlt_matrix_inverse,
            cholesky_matrix_inverse,
            analytical_block_matrix_inverse,
        )
    ],
)
@pytest.mark.parametrize("method", ["four", "three", "threealt"])
@pytest.mark.parametrize("size", [1, 3, 5])
def test_matrix_inverse_split_odd_dimensions(generator, mode, method, size):
    graph = generator(
        size, mode=mode, pe="mads", data_type="split", multiplication_method=method
    )
    rng = np.random.default_rng(123)
    factor = rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))
    matrix = factor @ factor.conj().T + np.eye(size)
    lower = np.tril_indices(size)
    packed = matrix[lower]
    actual = np.asarray(
        graph.evaluate_outputs(np.column_stack((packed.real, packed.imag)).ravel())
    )
    np.testing.assert_allclose(
        actual[0::2] + 1j * actual[1::2], np.linalg.inv(matrix)[lower], atol=1e-12
    )
