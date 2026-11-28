"""Structured inverse algorithms, arithmetic selection, and compact interfaces."""

import numpy as np
import pytest
from scipy.linalg import toeplitz

from b_asic.core_operations import Reciprocal
from b_asic.sfg_generators import toeplitz_matrix_inverse, vandermonde_matrix_inverse
from b_asic.special_operations import Input, MemoryRead, MemoryWrite, Output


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
        {"N": True},
        {"N": 1.5},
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
    with pytest.raises(ValueError, match="increasing"):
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
