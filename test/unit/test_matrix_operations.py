"""Tests for matrix multiplication SFG generators."""

from copy import deepcopy

import numpy as np
import pytest

from b_asic.core_operations import MADS, Addition, Constant, Multiplication, Subtraction
from b_asic.sfg_generators import (
    gram_matrix,
    matrix_multiplication,
    strassen_matrix_multiplication,
)
from b_asic.special_operations import Input, MemoryRead, MemoryWrite, Output


@pytest.mark.parametrize(("m", "n"), [(1, 1), (2, 4), (5, 3)])
@pytest.mark.parametrize("packed", [False, True])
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
def test_gram_matrix(m, n, packed, mem, pe, data_type, method):
    graph = gram_matrix(
        m,
        n,
        packed=packed,
        mem=mem,
        pe=pe,
        data_type=data_type,
        multiplication_method=method,
    )
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(m, n))
    if data_type != "real":
        matrix = matrix + 1j * rng.normal(size=(m, n))
    inputs = matrix.ravel()
    expected = matrix.conj().T @ matrix
    expected = expected[np.tril_indices(n)] if packed else expected.ravel()
    if data_type == "split":
        inputs = np.column_stack((inputs.real, inputs.imag)).ravel()
        expected = np.column_stack((expected.real, expected.imag)).ravel()
    assert graph.input_count == len(inputs)
    assert graph.output_count == len(expected)
    graph.validate_signal_types()
    np.testing.assert_allclose(graph.evaluate_outputs(inputs), expected, atol=1e-12)

    # Full output must not compute the opposite triangle a second time.
    products = n * (n + 1) // 2
    if data_type == "split":
        products = 2 * n + (4 if method == "four" else 3) * n * (n - 1) // 2
    assert (
        len(graph.find_by_type(MADS if pe == "mads" else Multiplication))
        == m * products
    )
    if pe == "mads":
        assert not graph.find_by_type(Multiplication)
    if pe == "addsub":
        assert not graph.find_by_type(Addition)
        assert not graph.find_by_type(Subtraction)

    for ports, prefix, indices, cls in (
        (graph.input_operations, "A", np.ndindex(m, n), MemoryRead if mem else Input),
        (
            graph.output_operations,
            "G",
            zip(*np.tril_indices(n), strict=True) if packed else np.ndindex(n, n),
            MemoryWrite if mem else Output,
        ),
    ):
        suffixes = ("_real", "_imag") if data_type == "split" else ("",)
        names = [
            f"{prefix}[{i},{j}]{suffix}" for i, j in indices for suffix in suffixes
        ]
        for address, (port, name) in enumerate(zip(ports, names, strict=True)):
            assert type(port) is cls
            assert port.name == name
            if mem:
                assert port.memory_name == prefix
                assert port.address == address


def test_gram_matrix_defaults_and_validation():
    graph = gram_matrix(2)
    assert graph.name == "Gram matrix"
    assert graph.evaluate_outputs([1, 2, 3, 4]) == [10, 14, 20]
    assert gram_matrix(2, 3, "custom").name == "custom"
    with pytest.raises(ValueError, match="M must be positive"):
        gram_matrix(0)
    with pytest.raises(TypeError, match="N must be an integer"):
        gram_matrix(2, True)
    with pytest.raises(TypeError, match="packed"):
        gram_matrix(2, packed=1)
    with pytest.raises(ValueError, match="pe"):
        gram_matrix(2, pe="givens")


@pytest.mark.parametrize(
    "generator", [matrix_multiplication, strassen_matrix_multiplication]
)
@pytest.mark.parametrize("dimensions", [{}, {"N": None, "P": None}, {"N": 2}, {"P": 2}])
@pytest.mark.parametrize("mem", [False, True])
def test_optional_dimensions(generator, dimensions, mem):
    m = 3
    n = dimensions.get("N") or m
    p = dimensions.get("P") or m
    graph = generator(M=m, **dimensions, mem=mem)
    assert graph.input_count == m * n + n * p
    assert graph.output_count == m * p
    a = np.arange(m * n).reshape(m, n)
    b = np.arange(n * p).reshape(n, p)
    np.testing.assert_allclose(
        graph.evaluate_outputs([*a.ravel(), *b.ravel()]), (a @ b).ravel()
    )


@pytest.mark.parametrize(
    "generator", [matrix_multiplication, strassen_matrix_multiplication]
)
def test_options_are_keyword_only(generator):
    assert generator(2, 2, 2, "product").name == "product"
    with pytest.raises(TypeError, match="positional"):
        generator(2, 2, 2, "product", {})


@pytest.mark.parametrize(
    "generator", [matrix_multiplication, strassen_matrix_multiplication]
)
@pytest.mark.parametrize(("m", "n", "p"), [(1, 1, 1), (2, 4, 2), (3, 5, 2)])
@pytest.mark.parametrize("mem", [False, True])
def test_matrix_memory_layout_and_values(generator, m, n, p, mem):
    graph = generator(m, n, p, mem=mem)
    assert len(graph.input_operations) == m * n + n * p
    assert len(graph.output_operations) == m * p
    for memory_name, rows, cols, operations, operation_type in (
        ("A", m, n, graph.input_operations[: m * n], MemoryRead if mem else Input),
        ("B", n, p, graph.input_operations[m * n :], MemoryRead if mem else Input),
        ("C", m, p, graph.output_operations, MemoryWrite if mem else Output),
    ):
        for i in range(rows):
            for j in range(cols):
                operation = operations[i * cols + j]
                assert type(operation) is operation_type
                assert operation.name == f"{memory_name}[{i},{j}]"
                if mem:
                    assert operation.address == i * cols + j
                    assert operation.memory_name == memory_name
    a = np.arange(m * n).reshape(m, n) + 1j
    b = np.arange(n * p).reshape(n, p) - 2j
    actual = graph.evaluate_outputs([*a.ravel(), *b.ravel()])
    np.testing.assert_allclose(np.array(actual).reshape(m, p), a @ b)


@pytest.mark.parametrize(
    ("m", "n", "p"),
    [
        (1, 1, 1),
        (2, 2, 2),
        (4, 4, 4),
        (8, 8, 8),
        (2, 4, 8),
        (8, 2, 4),
        (3, 3, 3),
        (3, 5, 2),
        (2, 3, 5),
        (5, 2, 3),
        (1, 5, 3),
        (5, 3, 1),
        (3, 1, 5),
    ],
)
@pytest.mark.parametrize("complex_values", [False, True])
def test_strassen_matches_numpy(m, n, p, complex_values):
    sfg = strassen_matrix_multiplication(m, n, p)
    assert all(port.signals for op in sfg.operations for port in op.outputs)
    for product in sfg.find_by_type(Multiplication):
        assert all(
            not isinstance(port.connected_source.operation, Constant)
            for port in product.inputs
        )
    assert sfg.input_count == m * n + n * p
    assert sfg.output_count == m * p
    rng = np.random.default_rng(42)
    for _ in range(3):
        a = rng.integers(-5, 6, size=(m, n))
        b = rng.integers(-5, 6, size=(n, p))
        if complex_values:
            a = a + 1j * rng.integers(-5, 6, size=a.shape)
            b = b + 1j * rng.integers(-5, 6, size=b.shape)
        inputs = [*a.ravel().tolist(), *b.ravel().tolist()]
        actual = np.array(sfg.evaluate_outputs(inputs)).reshape(m, p)
        np.testing.assert_allclose(actual, a @ b)


@pytest.mark.parametrize("size", [1, 2, 4, 8])
def test_strassen_operation_counts(size):
    sfg = strassen_matrix_multiplication(size, size, size)
    levels = size.bit_length() - 1
    assert len(sfg.find_by_type(Multiplication)) == 7**levels
    assert len(sfg.find_by_type(Addition)) + len(sfg.find_by_type(Subtraction)) == (
        6 * (7**levels - 4**levels)
    )
    assert not sfg.find_by_type(Constant)


def test_strassen_omits_padded_products():
    graph = strassen_matrix_multiplication(1, 5, 3)
    assert len(graph.find_by_type(Multiplication)) == 5 * 3


def test_strassen_rectangular_seven_block_products():
    sfg = strassen_matrix_multiplication(2, 4, 8)
    assert len(sfg.find_by_type(Multiplication)) == 7 * (1 * 2 * 4)


def test_strassen_indexed_port_names():
    m, n, p = 3, 2, 4
    sfg = strassen_matrix_multiplication(m, n, p, name="product")
    assert sfg.name == "product"
    assert [op.name for op in sfg.input_operations] == [
        f"A[{i},{j}]" for i in range(m) for j in range(n)
    ] + [f"B[{i},{j}]" for i in range(n) for j in range(p)]
    assert [op.name for op in sfg.output_operations] == [
        f"C[{i},{j}]" for i in range(m) for j in range(p)
    ]
    assert (
        strassen_matrix_multiplication(1, 1, 1).name == "Strassen matrix-multiplication"
    )


@pytest.mark.parametrize("separate_sub_properties", [False, True])
def test_strassen_operator_properties(separate_sub_properties):
    mult_properties = {"latency": 5, "execution_time": 2}
    add_properties = {
        "latency_offsets": {"in0": 1, "in1": 0, "out0": 3},
        "execution_time": 1,
    }
    sub_properties = {"latency": 4, "execution_time": 2}
    original_properties = deepcopy((mult_properties, add_properties, sub_properties))
    sfg = strassen_matrix_multiplication(
        3,
        3,
        3,
        mult_properties=mult_properties,
        add_properties=add_properties,
        sub_properties=sub_properties if separate_sub_properties else None,
    )
    for operation_type, properties in (
        (Multiplication, mult_properties),
        (Addition, add_properties),
        (Subtraction, sub_properties if separate_sub_properties else add_properties),
    ):
        operations = sfg.find_by_type(operation_type)
        assert operations
        expected_offsets = properties.get("latency_offsets") or {
            "in0": 0,
            "in1": 0,
            "out0": properties["latency"],
        }
        for operation in operations:
            assert operation.latency_offsets == expected_offsets
            assert operation.execution_time == properties["execution_time"]
    assert (mult_properties, add_properties, sub_properties) == original_properties


@pytest.mark.parametrize("dimension", range(3))
@pytest.mark.parametrize("value", [0, -1])
@pytest.mark.parametrize(
    "generator", [matrix_multiplication, strassen_matrix_multiplication]
)
def test_nonpositive_dimensions(generator, dimension, value):
    dimensions = [2, 2, 2]
    dimensions[dimension] = value
    with pytest.raises(ValueError, match="must be positive"):
        generator(*dimensions)


@pytest.mark.parametrize("dimension", range(3))
@pytest.mark.parametrize("value", [2.5, "2", True])
@pytest.mark.parametrize(
    "generator", [matrix_multiplication, strassen_matrix_multiplication]
)
def test_noninteger_dimensions(generator, dimension, value):
    dimensions = [2, 2, 2]
    dimensions[dimension] = value
    with pytest.raises(TypeError, match="must be an integer"):
        generator(*dimensions)


@pytest.mark.parametrize(
    "generator", [matrix_multiplication, strassen_matrix_multiplication]
)
def test_requires_m(generator):
    with pytest.raises(TypeError, match="M must be an integer"):
        generator(None)
