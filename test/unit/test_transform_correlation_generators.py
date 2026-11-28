"""Numerical and structural checks for transform and correlation generators."""

import numpy as np
import pytest
from scipy.linalg import hadamard

import b_asic
from b_asic.core_operations import Multiplication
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


@pytest.mark.parametrize(("nx", "ny"), [(1, 1), (1, 4), (4, 1), (2, 3), (5, 2), (4, 4)])
@pytest.mark.parametrize("complex_input", [False, True])
def test_cross_correlation_reference(nx, ny, complex_input):
    rng = np.random.default_rng(25)
    x, y = rng.standard_normal(nx), rng.standard_normal(ny)
    if complex_input:
        x = x + 1j * rng.standard_normal(nx)
        y = y + 1j * rng.standard_normal(ny)
    graph = cross_correlation(nx, ny)
    np.testing.assert_allclose(
        graph.evaluate_outputs([*x, *y]), np.correlate(x, y, "full"), atol=1e-13
    )
    assert graph.input_count == nx + ny
    assert graph.output_count == nx + ny - 1
    assert len(graph.find_by_type(Multiplication)) == nx * ny
    assert [str(op.name) for op in graph.output_operations] == [
        f"r[{lag}]" for lag in range(1 - ny, nx)
    ]


@pytest.mark.parametrize("points", [1, 2, 3, 4, 7])
@pytest.mark.parametrize("complex_input", [False, True])
def test_auto_correlation_reference(points, complex_input):
    rng = np.random.default_rng(26)
    x = rng.standard_normal(points)
    if complex_input:
        x = x + 1j * rng.standard_normal(points)
    graph = auto_correlation(points)
    result = graph.evaluate_outputs(x)
    np.testing.assert_allclose(result, np.correlate(x, x, "full"), atol=1e-13)
    np.testing.assert_allclose(result, np.conjugate(result[::-1]), atol=1e-13)
    np.testing.assert_allclose(result[points - 1], np.vdot(x, x), atol=1e-13)
    assert graph.input_count == points
    assert graph.output_count == 2 * points - 1
    assert len(graph.find_by_type(Multiplication)) == points * (points + 1) // 2
    np.testing.assert_allclose(
        cross_correlation(points).evaluate_outputs([*x, *x]), result, atol=1e-13
    )


@pytest.mark.parametrize(
    "generator", [walsh_hadamard_transform, auto_correlation, cross_correlation]
)
def test_public_exports_and_memory_ports(generator):
    assert getattr(b_asic, generator.__name__) is generator
    regular = generator(4)
    memory = generator(4, mem=True)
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
