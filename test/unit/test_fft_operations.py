"""B-ASIC test suite for fft operations."""

import numpy as np
import pytest

from b_asic.core_operations import ConstantMultiplication
from b_asic.fft_operations import (
    R2Butterfly,
    R2DIFButterfly,
    R2DITButterfly,
    R2TFButterfly,
    R3Winograd,
    R4Butterfly,
    R5Winograd,
    R7Winograd,
    Rotation,
)
from b_asic.sfg import SFG
from b_asic.special_operations import Input, Output


@pytest.mark.parametrize(
    ("operation_type", "parameters"),
    [
        (R2DIFButterfly, {"resolution": 8, "position": 3}),
        (R2DITButterfly, {"resolution": 8, "position": 3}),
        (R2TFButterfly, {"resolution": 8, "position0": 1, "position1": 3}),
    ],
)
def test_copy_twiddle_parameters(operation_type, parameters):
    original = operation_type(**parameters)
    copied = original.copy()
    assert copied.params == parameters
    for index in range(original.output_count):
        assert copied.evaluate_output(index, [2, 3]) == original.evaluate_output(
            index, [2, 3]
        )


class TestR2Butterfly:
    """Tests for the R2Butterfly class."""

    def test_positive(self):
        test_operation = R2Butterfly()
        assert test_operation.evaluate_output(0, [2, 3]) == 5
        assert test_operation.evaluate_output(1, [2, 3]) == -1

    def test_negative(self):
        test_operation = R2Butterfly()
        assert test_operation.evaluate_output(0, [-2, -3]) == -5
        assert test_operation.evaluate_output(1, [-2, -3]) == 1

    def test_complex(self):
        test_operation = R2Butterfly()
        assert test_operation.evaluate_output(0, [2 + 1j, 3 - 2j]) == 5 - 1j
        assert test_operation.evaluate_output(1, [2 + 1j, 3 - 2j]) == -1 + 3j


class TestRotation:
    @pytest.mark.parametrize(
        ("position", "expected"), [(0, 1), (2, -1j), (4, -1), (-2, 1j), (10, -1j)]
    )
    def test_quarter_turns(self, position, expected):
        rotation = Rotation(8, position)
        assert rotation.value == expected
        assert rotation.evaluate_output(0, [2 + 3j]) == expected * (2 + 3j)

    def test_parameters(self):
        rotation = Rotation(resolution=7, position=3)
        assert rotation.value == pytest.approx(np.exp(-6j * np.pi / 7))
        copy = rotation.copy()
        assert copy.params == {"resolution": 7, "position": 3}
        copy.resolution = 4
        copy.position = 1
        assert copy.value == -1j
        assert rotation.position == 3
        assert rotation.resolution == 7

    @pytest.mark.parametrize("resolution", [0, -4])
    def test_invalid_resolution(self, resolution):
        with pytest.raises(ValueError, match="positive"):
            Rotation(resolution, 1)

    @pytest.mark.parametrize(("resolution", "position"), [(4.5, 1), (4, 1.5)])
    def test_non_integer_parameters(self, resolution, position):
        with pytest.raises(TypeError):
            Rotation(resolution, position)


@pytest.mark.parametrize(
    ("butterfly", "positions"),
    [
        (R2DIFButterfly(8, 3), [3]),
        (R2DITButterfly(8, 3), [3]),
        (R2TFButterfly(8, 1, 3), [1, 3]),
    ],
)
def test_flatten_rotated_butterfly(butterfly, positions):
    a, b = Input(), Input()
    butterfly.input(0).connect(a)
    butterfly.input(1).connect(b)
    graph = SFG([a, b], [Output(port) for port in butterfly.outputs])
    flat = graph.flatten(expand=True)
    assert not flat.find_by_type(type(butterfly))
    assert not flat.find_by_type(ConstantMultiplication)
    assert sorted(
        (op.resolution, op.position) for op in flat.find_by_type(Rotation)
    ) == [(8, k) for k in positions]
    x, y = 2 + 1j, 3 - 2j
    w = np.exp(-2j * np.pi * 3 / 8)
    if isinstance(butterfly, R2DIFButterfly):
        expected = [x + y, w * (x - y)]
    elif isinstance(butterfly, R2DITButterfly):
        expected = [x + w * y, x - w * y]
    else:
        expected = [np.exp(-2j * np.pi / 8) * (x + y), w * (x - y)]
    for sfg in (graph, flat, flat.rewrite(ConstantMultiplication, Rotation)):
        np.testing.assert_allclose(sfg.evaluate_outputs([x, y]), expected)


def test_copy_with_shared_output_port():
    operation = R2DIFButterfly(
        resolution=8,
        position=2,
        latency_offsets={"in0": 0, "in1": 0, "out0": 1, "out1": 3},
        execution_time=1,
    )
    operation.set_port_mapping({"out0": 0, "out1": 0})
    copied = operation.copy()
    assert copied.w == operation.w
    assert copied.latency_offsets == operation.latency_offsets
    assert copied.port_mapping == operation.port_mapping
    assert copied.execution_time == operation.execution_time
    assert copied.evaluate_output(1, [2, 3]) == 1j


class TestR4Butterfly:
    """Tests for the R4Butterfly class."""

    def test_positive(self):
        input_sequence = [11, 21, 35, 193]
        expected = np.fft.fft(input_sequence)
        test_operation = R4Butterfly()
        for i, exp in enumerate(expected):
            assert test_operation.evaluate_output(i, input_sequence) == exp

    def test_negative(self):
        input_sequence = [-51, -92, -3, -401]
        expected = np.fft.fft(input_sequence)
        test_operation = R4Butterfly()
        for i, exp in enumerate(expected):
            assert test_operation.evaluate_output(i, input_sequence) == exp

    def test_complex(self):
        input_sequence = [(1.1 - 4.3j), (7.3 - 4.9j), (-6.2 - 2.6j), (8.2 + 123.3j)]
        expected = np.fft.fft(input_sequence)
        test_operation = R4Butterfly()
        for i, exp in enumerate(expected):
            assert test_operation.evaluate_output(i, input_sequence) == exp


class TestR3Winograd:
    """Tests for the R3Winograd class."""

    def test_positive(self):
        input_sequence = [11, 21, 35]
        expected = np.fft.fft(input_sequence)
        test_operation = R3Winograd()
        for i, exp in enumerate(expected):
            assert np.allclose(test_operation.evaluate_output(i, input_sequence), exp)

    def test_negative(self):
        input_sequence = [-51, -92, -3]
        expected = np.fft.fft(input_sequence)
        test_operation = R3Winograd()
        for i, exp in enumerate(expected):
            assert np.allclose(test_operation.evaluate_output(i, input_sequence), exp)

    def test_complex(self):
        input_sequence = [(1.1 - 4.3j), (7.3 - 4.9j), (-6.2 - 2.6j)]
        expected = np.fft.fft(input_sequence)
        test_operation = R3Winograd()
        for i, exp in enumerate(expected):
            assert np.allclose(test_operation.evaluate_output(i, input_sequence), exp)


class TestR5Winograd:
    """Tests for the R5Winograd class."""

    def test_positive(self):
        input_sequence = [11, 21, 35, 102, 7]
        expected = np.fft.fft(input_sequence)
        test_operation = R5Winograd()
        for i, exp in enumerate(expected):
            assert np.allclose(test_operation.evaluate_output(i, input_sequence), exp)

    def test_negative(self):
        input_sequence = [-51, -92, -3, -194, -0]
        expected = np.fft.fft(input_sequence)
        test_operation = R5Winograd()
        for i, exp in enumerate(expected):
            assert np.allclose(test_operation.evaluate_output(i, input_sequence), exp)

    def test_complex(self):
        input_sequence = [
            (1.1 - 4.3j),
            (7.3 - 4.9j),
            (-6.2 - 2.6j),
            (-10.4 + 5.6j),
            (-2.0 - 43.7j),
        ]
        expected = np.fft.fft(input_sequence)
        test_operation = R5Winograd()
        for i, exp in enumerate(expected):
            assert np.allclose(test_operation.evaluate_output(i, input_sequence), exp)


class TestR7Winograd:
    """Tests for the R7Winograd class."""

    def test_positive(self):
        input_sequence = [4, 245, 3, 568, 2, 1002, 14]
        expected = np.fft.fft(input_sequence)
        test_operation = R7Winograd()
        for i, exp in enumerate(expected):
            assert np.allclose(test_operation.evaluate_output(i, input_sequence), exp)

    def test_negative(self):
        input_sequence = [-43, -2, -356, -975, -1111, -5, -5.4]
        expected = np.fft.fft(input_sequence)
        test_operation = R7Winograd()
        for i, exp in enumerate(expected):
            assert np.allclose(test_operation.evaluate_output(i, input_sequence), exp)

    def test_complex(self):
        input_sequence = [
            (2.2 + 9.3j),
            (24.2 + 1.98j),
            (7.7 + 3.3j),
            (-13.5 - 154.6j),
            (5.4 + 3.5j),
            (2.21 + 1.4j),
            (0.5 + 0.1j),
        ]
        expected = np.fft.fft(input_sequence)
        test_operation = R7Winograd()
        for i, exp in enumerate(expected):
            assert np.allclose(test_operation.evaluate_output(i, input_sequence), exp)
