"""Fixed-routing Gauss-Jordan inversion of general matrices."""

import numpy as np
import pytest

from b_asic.boolean_operations import And, AndNot, Or
from b_asic.comparison_operations import (
    ConditionalSwap,
    ConstantSelect,
    ConstantSemiSelect,
    Equal,
    GreaterThan,
    Select,
)
from b_asic.sfg_generators import gauss_jordan_matrix_inverse
from b_asic.sfg_generators._matrix_arithmetic import _MatrixArithmetic
from b_asic.sfg_generators.matrix_inversion import _gauss_jordan_pivot
from b_asic.signal_type import SignalType
from b_asic.special_arithmetic_operations import (
    SafeReciprocal,
    SafeReciprocalWithIndicator,
)
from b_asic.special_operations import Input, MemoryRead, MemoryWrite, Output
from b_asic.utility_operations import Sink


def _pack(matrix, data_type):
    values = matrix.ravel()
    if data_type == "split":
        return np.column_stack((values.real, values.imag)).ravel()
    return values


@pytest.mark.parametrize("pivoting", ["tournament", "index", "none"])
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
@pytest.mark.parametrize("mem", [False, True])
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
def test_general_inverse(pivoting, pe, mem, data_type, method):
    n = 5
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(n, n)) + 6 * np.eye(n)
    if data_type != "real":
        matrix = matrix + 1j * rng.normal(size=(n, n))
    if pivoting != "none":
        # Force the unpaired last row to win the first round, then pivot again.
        matrix = np.roll(matrix, -1, axis=0)
        matrix[0, 0] = 0
    graph = gauss_jordan_matrix_inverse(
        n,
        pivoting=pivoting,
        singular_output=True,
        pe=pe,
        mem=mem,
        data_type=data_type,
        multiplication_method=method,
    )
    inputs = _pack(matrix, data_type)
    actual = graph.evaluate_outputs(inputs)
    assert actual[-1] == 0
    np.testing.assert_allclose(
        actual[:-1], _pack(np.linalg.inv(matrix), data_type), atol=1e-12, rtol=1e-10
    )
    assert graph.input_count == len(inputs)
    assert graph.output_count == len(inputs) + 1
    assert graph.output_operations[-1].name == "singular"
    assert graph.output_operations[-1].real_valued
    for ports, cls in (
        (graph.input_operations, MemoryRead if mem else Input),
        (graph.output_operations, MemoryWrite if mem else Output),
    ):
        for address, op in enumerate(ports):
            assert type(op) is cls
            if mem:
                assert op.address == address
                assert op.memory_name == ""
    counts = graph.operation_counter()
    if pe == "mads":
        assert "mul" not in counts
    if pe == "addsub":
        assert "add" not in counts
        assert "sub" not in counts


@pytest.mark.parametrize(
    ("pivoting", "expected"),
    [("tournament", [3, 0, 1, 2, 4]), ("index", [3, 1, 2, 0, 4])],
)
def test_pivot_routing_and_ties(pivoting, expected):
    # Inspect the row permutation itself: the final inverse would hide it.
    a = _MatrixArithmetic("real", "four", None)
    rows = [[a.input(i, 0, False), a.constant(i)] for i in range(5)]
    routed, _ = _gauss_jordan_pivot(rows, pivoting, a)
    graph = a.graph(
        [
            a.output(i, j, x, False)
            for i, row in enumerate(routed)
            for j, x in enumerate(row)
        ],
        "Pivot",
    )
    values = np.array([1, -4, 2, 5, -5])
    actual = np.asarray(graph.evaluate_outputs(values)).reshape(5, 2)
    np.testing.assert_array_equal(actual[:, 1], expected)
    np.testing.assert_array_equal(actual[:, 0], values[expected])


@pytest.mark.parametrize("n", [2, 3, 5, 9])
def test_index_pivot_reuses_final_comparison_for_unpaired_row(n):
    a = _MatrixArithmetic("real", "four", None)
    rows = [[a.input(i, 0, False)] for i in range(n)]
    routed, _ = _gauss_jordan_pivot(rows, "index", a)
    pivot, last = routed[0][0], routed[-1][0]
    control = pivot.input(0).connected_source
    assert isinstance(control.operation, GreaterThan)
    assert last.input(0).connected_source is control
    assert last.input(1).connected_source is rows[0][0].output(0)
    assert last.input(2).connected_source is rows[-1][0].output(0)
    graph = a.graph(
        [a.output(i, 0, row[0], False) for i, row in enumerate(routed)], "Pivot"
    )
    assert not graph.find_by_type(Equal)
    if n == 2:
        assert not graph.find_by_type(ConstantSelect)

    # A tie must leave the last row alone, even if an earlier row beats row 0.
    for final in (0, -(n - 1), -n):
        values = [*range(1, n), final]
        winner = max(range(n), key=lambda i: abs(values[i]))
        expected = values.copy()
        expected[0], expected[winner] = values[winner], values[0]
        assert graph.evaluate_outputs(values) == expected


@pytest.mark.parametrize("n", range(2, 10))
def test_index_pivot_routes_only_the_winner(n):
    a = _MatrixArithmetic("real", "four", None)
    rows = [[a.input(i, 0, False)] for i in range(n)]
    routed, _ = _gauss_jordan_pivot(rows, "index", a)
    graph = a.graph(
        [a.output(i, 0, row[0], False) for i, row in enumerate(routed)], "Pivot"
    )
    assert SignalType.INTEGER not in graph.validate_signal_types().values()
    assert sum(len(graph.find_by_type(gate)) for gate in (And, AndNot, Or)) == max(
        0, 2 * n - 5
    )
    for winner in range(n):
        values = list(range(n))
        values[winner] = -n
        expected = values.copy()
        expected[0], expected[winner] = values[winner], values[0]
        assert graph.evaluate_outputs(values) == expected


@pytest.mark.parametrize("pivoting", ["tournament", "index", "none"])
def test_static_pivot_network(pivoting):
    n = 5
    graph = gauss_jordan_matrix_inverse(n, pivoting=pivoting)
    comparisons = n * (n - 1) // 2
    assert len(graph.find_by_type(SafeReciprocal)) == n
    assert not graph.find_by_type(SafeReciprocalWithIndicator)
    assert not graph.find_by_type(Sink)
    assert bool(graph.find_by_type(ConditionalSwap)) == (pivoting == "tournament")
    for selector in (ConstantSelect, ConstantSemiSelect):
        assert bool(graph.find_by_type(selector)) == (pivoting != "none")
    assert len(graph.find_by_type(GreaterThan)) == (
        0 if pivoting == "none" else comparisons
    )
    assert not graph.find_by_type(Equal)
    assert SignalType.INTEGER not in graph.validate_signal_types().values()
    assert bool(graph.find_by_type(AndNot)) == (pivoting == "index")
    assert bool(graph.find_by_type(Select)) == (pivoting != "none")
    for matrix in (np.eye(n), np.fliplr(np.eye(n))):
        if pivoting == "none" and matrix[0, 0] == 0:
            continue
        np.testing.assert_array_equal(
            graph.evaluate_outputs(matrix.ravel()), matrix.ravel()
        )


@pytest.mark.parametrize("pivoting", ["tournament", "index", "none"])
@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
def test_guarded_pivots(pivoting, data_type):
    graph = gauss_jordan_matrix_inverse(
        2, pivoting=pivoting, singular_output=True, data_type=data_type
    )
    assert len(graph.find_by_type(SafeReciprocalWithIndicator)) == 2
    for matrix, failed in [
        (np.array([[0, 1], [1, 0]]), pivoting == "none"),
        (np.array([[0, 1], [0, 1]]), True),
        (np.array([[1, 1], [1, 1]]), True),
        (np.eye(2), False),
    ]:
        actual = graph.evaluate_outputs(_pack(matrix, data_type))
        assert np.isfinite(actual).all()
        assert actual[-1] == int(failed)
        if not failed:
            np.testing.assert_allclose(
                actual[:-1], _pack(np.linalg.inv(matrix), data_type)
            )


@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
def test_scalar_inverse(data_type):
    graph = gauss_jordan_matrix_inverse(1, data_type=data_type)
    for scale in (1e-200, 1e200):
        matrix = np.array([[-scale if data_type == "real" else (1 + 2j) * scale]])
        np.testing.assert_allclose(
            graph.evaluate_outputs(_pack(matrix, data_type)),
            _pack(1 / matrix, data_type),
            rtol=1e-12,
            atol=0,
        )


def test_invalid_pivot_options():
    with pytest.raises(ValueError, match="pivoting"):
        gauss_jordan_matrix_inverse(3, pivoting="unknown")
    with pytest.raises(TypeError, match="pivoting"):
        gauss_jordan_matrix_inverse(3, pivoting=None)
    with pytest.raises(TypeError, match="singular_output"):
        gauss_jordan_matrix_inverse(3, singular_output=1)
