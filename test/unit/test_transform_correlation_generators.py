"""Numerical and structural checks for transform and correlation generators."""

import numpy as np
import pytest
from scipy.linalg import hadamard

import b_asic
from b_asic.core_operations import ComplexConjugate, Multiplication
from b_asic.fft_operations import R2Butterfly
from b_asic.sfg_generators import (
    auto_correlation,
    cross_correlation,
    walsh_hadamard_transform,
)
from b_asic.special_operations import MemoryRead, MemoryWrite


@pytest.mark.parametrize("points", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("complex_input", [False, True])
def test_walsh_hadamard_reference(points, normalize, complex_input):
    rng = np.random.default_rng(24)
    x = rng.standard_normal(points)
    if complex_input:
        x = x + 1j * rng.standard_normal(points)
    graph = walsh_hadamard_transform(points, normalize=normalize)
    expected = hadamard(points) @ x
    if normalize:
        expected /= np.sqrt(points)
    actual = graph.evaluate_outputs(x)
    np.testing.assert_allclose(actual, expected, atol=1e-13)
    np.testing.assert_allclose(
        graph.evaluate_outputs(actual), x if normalize else points * x, atol=1e-13
    )
    assert (
        len(graph.find_by_type(R2Butterfly)) == points * (points.bit_length() - 1) // 2
    )


def _evaluate_correlation(graph, samples, data_type):
    for port in (*graph.input_operations, *graph.output_operations):
        assert port.real_valued is (data_type != "complex")
    assert bool(graph.find_by_type(ComplexConjugate)) == (data_type == "complex")
    if data_type != "split":
        return graph.evaluate_outputs(samples)
    values = [part for sample in samples for part in (sample.real, sample.imag)]
    result = np.asarray(graph.evaluate_outputs(values))
    np.testing.assert_array_equal(result.imag, 0)
    return result[::2] + 1j * result[1::2]


@pytest.mark.parametrize(("nx", "ny"), [(1, 1), (1, 4), (4, 1), (2, 3), (5, 2), (4, 4)])
@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
def test_cross_correlation_reference(nx, ny, data_type):
    rng = np.random.default_rng(25)
    x, y = rng.standard_normal(nx), rng.standard_normal(ny)
    if data_type != "real":
        x = x + 1j * rng.standard_normal(nx)
        y = y + 1j * rng.standard_normal(ny)
    graph = cross_correlation(nx, ny, data_type=data_type)
    result = _evaluate_correlation(graph, [*x, *y], data_type)
    np.testing.assert_allclose(result, np.correlate(x, y, "full"), atol=1e-13)
    suffixes = ("_real", "_imag") if data_type == "split" else ("",)
    assert graph.input_count == len(suffixes) * (nx + ny)
    assert graph.output_count == len(suffixes) * (nx + ny - 1)
    assert len(graph.find_by_type(Multiplication)) == nx * ny * len(suffixes) ** 2
    assert [str(op.name) for op in graph.output_operations] == [
        f"r[{lag}]{suffix}" for lag in range(1 - ny, nx) for suffix in suffixes
    ]


@pytest.mark.parametrize("points", [1, 2, 3, 4, 7])
@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
def test_auto_correlation_reference(points, data_type):
    rng = np.random.default_rng(26)
    x = rng.standard_normal(points)
    if data_type != "real":
        x = x + 1j * rng.standard_normal(points)
    graph = auto_correlation(points, data_type=data_type)
    result = _evaluate_correlation(graph, x, data_type)
    np.testing.assert_allclose(result, np.correlate(x, x, "full"), atol=1e-13)
    np.testing.assert_allclose(result, np.conjugate(result[::-1]), atol=1e-13)
    np.testing.assert_allclose(result[points - 1], np.vdot(x, x), atol=1e-13)
    width = 2 if data_type == "split" else 1
    assert graph.input_count == width * points
    assert graph.output_count == width * (2 * points - 1)
    # Split zero-lag products use two squares; all other products use four multipliers.
    products = 2 * points**2 if data_type == "split" else points * (points + 1) // 2
    assert len(graph.find_by_type(Multiplication)) == products
    cross = cross_correlation(points, data_type=data_type)
    np.testing.assert_allclose(
        _evaluate_correlation(cross, [*x, *x], data_type), result, atol=1e-13
    )


@pytest.mark.parametrize("generator", [auto_correlation, cross_correlation])
def test_correlation_data_type(generator):
    graph = generator(3)
    assert not graph.find_by_type(ComplexConjugate)
    assert all(
        port.real_valued for port in (*graph.input_operations, *graph.output_operations)
    )
    with pytest.raises(ValueError, match="data_type"):
        generator(3, data_type="invalid")


@pytest.mark.parametrize(
    ("generator", "kwargs"),
    [(walsh_hadamard_transform, {})]
    + [
        (generator, {"data_type": data_type})
        for generator in (auto_correlation, cross_correlation)
        for data_type in ("real", "complex", "split")
    ],
)
def test_public_exports_and_memory_ports(generator, kwargs):
    assert getattr(b_asic, generator.__name__) is generator
    regular = generator(4, **kwargs)
    memory = generator(4, mem=True, **kwargs)
    if kwargs.get("data_type") == "split":
        blocks = ("x", "y") if generator is cross_correlation else ("x",)
        assert [op.name for op in memory.input_operations] == [
            f"{block}[{i}]_{part}"
            for block in blocks
            for i in range(4)
            for part in ("real", "imag")
        ]
        assert [op.name for op in memory.output_operations] == [
            f"r[{lag}]_{part}" for lag in range(-3, 4) for part in ("real", "imag")
        ]
    assert all(isinstance(op, MemoryRead) for op in memory.input_operations)
    assert all(isinstance(op, MemoryWrite) for op in memory.output_operations)
    assert [op.address for op in memory.input_operations] == list(
        range(memory.input_count)
    )
    assert [op.address for op in memory.output_operations] == list(
        range(memory.output_count)
    )
    values = list(range(1, memory.input_count + 1))
    np.testing.assert_allclose(
        memory.evaluate_outputs(values), regular.evaluate_outputs(values)
    )


@pytest.mark.parametrize(
    "generator", [walsh_hadamard_transform, auto_correlation, cross_correlation]
)
@pytest.mark.parametrize("points", [0, -1, -8])
def test_nonpositive_points(generator, points):
    with pytest.raises(ValueError, match="positive"):
        generator(points)


@pytest.mark.parametrize(
    "generator", [walsh_hadamard_transform, auto_correlation, cross_correlation]
)
@pytest.mark.parametrize("points", [True, 2.5, "4", None])
def test_noninteger_points(generator, points):
    with pytest.raises(TypeError, match="integer"):
        generator(points)


@pytest.mark.parametrize("points", [3, 5, 6])
def test_walsh_hadamard_non_power_of_two(points):
    with pytest.raises(ValueError, match="power of two"):
        walsh_hadamard_transform(points)


@pytest.mark.parametrize("points_y", [0, -2, True, 2.5, "3"])
def test_cross_correlation_invalid_second_size(points_y):
    with pytest.raises((TypeError, ValueError), match="points_y"):
        cross_correlation(3, points_y)
