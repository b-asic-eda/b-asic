"""Numerical and structural checks for QR-based inversion."""

import math

import numpy as np
import pytest

from b_asic.core_operations import (
    MADS,
    Addition,
    Constant,
    CopySign,
    GivensRotation,
    Hypot,
    Multiplication,
    Reciprocal,
    SquareRoot,
)
from b_asic.sfg import SFG
from b_asic.sfg_generators import (
    qr_decomposition,
    qr_matrix_inverse,
    triangular_matrix_inverse,
    tridiagonalization,
)
from b_asic.sfg_generators._matrix_arithmetic import _MatrixArithmetic
from b_asic.sfg_generators.matrix_decomposition import _qr_decomposition, _qr_rotate
from b_asic.special_arithmetic_operations import SafeReciprocalWithIndicator
from b_asic.special_operations import Input, MemoryRead, MemoryWrite, Output


@pytest.mark.parametrize("mode", ["eqs", "mult", "implicitq", "implicitq_eqs"])
@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
@pytest.mark.parametrize(
    ("method", "pe"), [("householder", None), ("givens", None), ("givens", "givens")]
)
def test_qr_norm_range_and_rotation_pe(mode, data_type, method, pe):
    graph = qr_matrix_inverse(3, mode=mode, method=method, pe=pe, data_type=data_type)
    assert graph.find_by_type(Hypot)
    assert bool(graph.find_by_type(GivensRotation)) == (pe == "givens")
    if data_type == "real":
        assert len(graph.find_by_type(Hypot)) == 3
        if pe == "givens":
            # Of nine updates after five trailing-matrix rotations, one
            # vanishes for identity columns, but not for the triangular inverse.
            expected_rotations = 14 if mode == "implicitq" else 13
            assert len(graph.find_by_type(GivensRotation)) == expected_rotations
    matrix = np.array([[3.0, 2.0, -1.0], [2.0, 4.0, 0.0], [-1.0, 0.0, 2.0]])
    if data_type != "real":
        matrix = matrix + 1j * np.array([[0, 1, -1], [-1, 0, 1], [1, -1, 0]])
    indices = np.tril_indices(3)
    expected = np.linalg.inv(matrix)[indices]
    for scale in (1e-200, 1e200):
        values = matrix[indices] * scale
        if data_type == "split":
            values = np.column_stack((values.real, values.imag)).ravel()
        result = np.asarray(graph.evaluate_outputs(values))
        if data_type == "split":
            result = result[::2] + 1j * result[1::2]
        np.testing.assert_allclose(result * scale, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("mode", ["eqs", "mult", "implicitq", "implicitq_eqs"])
@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
def test_qr_inverse_skips_zero_rotations(mode, data_type):
    graph = qr_matrix_inverse(5, pe="givens", mode=mode, data_type=data_type)
    for rotation in graph.find_by_type(GivensRotation):
        sources = (port.connected_source.operation for port in rotation.inputs[:2])
        assert not all(isinstance(op, Constant) and op.value == 0 for op in sources)


@pytest.mark.parametrize("generator", [qr_decomposition, qr_matrix_inverse])
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
def test_givens_lowering_skips_identity_products(generator, pe):
    dedicated = generator(4, pe="givens")
    lowered = generator(4, method="givens", pe=pe).operation_counter()
    # Each nonconstant data input of a rotation needs two products.
    inputs = sum(
        not isinstance(port.connected_source.operation, Constant)
        for rotation in dedicated.find_by_type(GivensRotation)
        for port in rotation.inputs[:2]
    )
    assert (
        lowered["mul"] + lowered["mads"]
        == len(dedicated.find_by_type(Multiplication)) + 2 * inputs
    )


def _assert_no_identity_products(graph):
    for op in graph.operations:
        if isinstance(op, (Multiplication, MADS)):
            for port in op.inputs[-2:]:
                source = port.connected_source.operation
                assert not isinstance(source, Constant) or source.value not in (0, 1)


@pytest.mark.parametrize(
    "method", ["householder", "givens", "tree_givens", "fast_givens"]
)
@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
def test_qr_skips_identity_products(method, data_type, pe):
    options = {"method": method, "data_type": data_type, "pe": pe}
    _assert_no_identity_products(qr_decomposition(3, **options))
    _assert_no_identity_products(qr_decomposition(4, 2, **options))
    for mode in ("implicitq", "implicitq_eqs"):
        _assert_no_identity_products(qr_matrix_inverse(3, mode=mode, **options))


@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
def test_other_matrix_generators_skip_identity_products(pe):
    _assert_no_identity_products(tridiagonalization(4, method="householder", pe=pe))
    _assert_no_identity_products(
        triangular_matrix_inverse(4, unit_diagonal=True, pe=pe)
    )


@pytest.mark.parametrize("pe", [None, "addsub", "mads", "givens"])
@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
def test_givens_zero_pair_survives_lowering(pe, data_type):
    a = _MatrixArithmetic(data_type, "four", pe)
    x = a.constant(0)
    y = a.from_components(Constant(-0.0).output(0))
    c, s = a.constant(1), a.constant(0)
    u, v = _qr_rotate(a, x, y, c, s)
    assert u is x
    assert v is y


@pytest.mark.parametrize("imaginary", [False, True])
def test_split_givens_skips_zero_component_pair(imaginary):
    a = _MatrixArithmetic("split", "four", "givens")
    inputs = [Input(), Input()]
    x, y = [
        a.from_components(Constant(0), part)
        if imaginary
        else a.from_components(part, Constant(0))
        for part in inputs
    ]
    c = a.from_components(Constant(2), Constant(3))
    s = a.from_components(Constant(4), Constant(5))
    u, v = _qr_rotate(a, x, y, c, s)
    graph = SFG(inputs, [Output(p) for z in (u, v) for p in a.components(z)])
    assert len(graph.find_by_type(GivensRotation)) == 2
    # c*x + s*y, conj(c)*y - conj(s)*x for x=1, y=2, optionally times j.
    expected = [-13, 10, 1, 0] if imaginary else [10, 13, 0, -1]
    assert graph.evaluate(1, 2) == expected


@pytest.mark.parametrize("generator", [qr_decomposition, qr_matrix_inverse])
def test_givens_pe_selects_method_and_handles_zero_pairs(generator):
    graph = generator(3, pe="givens", mem=True)
    assert graph.find_by_type(GivensRotation)
    assert not graph.find_by_type(CopySign)
    matrix = np.eye(3)[[1, 0, 2]]
    values = (
        matrix.ravel() if generator is qr_decomposition else matrix[np.tril_indices(3)]
    )
    reference = generator(3, method="givens", mem=True)
    np.testing.assert_allclose(
        graph.evaluate_outputs(values), reference.evaluate_outputs(values)
    )
    with pytest.raises(ValueError, match="Householder"):
        generator(3, method="householder", pe="givens")


@pytest.mark.parametrize("mode", ["eqs", "mult", "implicitq", "implicitq_eqs"])
@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
def test_givens_inverse_shares_final_pivot_reciprocals(mode, data_type):
    graph = qr_matrix_inverse(4, pe="givens", mode=mode, data_type=data_type)
    # Six rotations supply the first three pivot inverses. Only the last
    # diagonal entry needs a separate reciprocal.
    assert len(graph.find_by_type(Reciprocal)) == 4
    assert len(graph.find_by_type(SafeReciprocalWithIndicator)) == 3

    # The first two rotations encounter (0, 0) before a nonzero first pivot.
    matrix = np.array([[0, 2, 0, 0], [2, 1, 1, 0], [0, 1, 3, 2], [0, 0, 2, 4.0]])
    indices = np.tril_indices(4)
    values = matrix[indices]
    if data_type == "split":
        values = np.column_stack((values, np.zeros_like(values))).ravel()
    result = np.asarray(graph.evaluate_outputs(values))
    if data_type == "split":
        result = result[::2] + 1j * result[1::2]
    np.testing.assert_allclose(result, np.linalg.inv(matrix)[indices], atol=1e-12)


def test_givens_decomposition_guards_all_rotations():
    graph = qr_decomposition(4, pe="givens")
    assert len(graph.find_by_type(SafeReciprocalWithIndicator)) == 6
    result = graph.evaluate_outputs(np.zeros(16))
    np.testing.assert_array_equal(np.reshape(result[:16], (4, 4)), np.eye(4))
    np.testing.assert_array_equal(result[16:], np.zeros(10))


def test_expand_only_hypot_in_qr_inverse():
    graph = qr_matrix_inverse(3, pe="givens")
    expanded = graph.expand(Hypot)
    assert not expanded.find_by_type(Hypot)
    assert len(graph.find_by_type(Hypot)) == 3
    assert len(expanded.find_by_type(GivensRotation)) == 13
    for kind, count in [(Multiplication, 6), (Addition, 3), (SquareRoot, 3)]:
        assert len(expanded.find_by_type(kind)) == len(graph.find_by_type(kind)) + count
    assert all(op.real_valued for op in expanded.find_by_type(SquareRoot))
    values = [3.0, 2.0, 4.0, -1.0, 0.0, 2.0]
    np.testing.assert_allclose(
        expanded.evaluate_outputs(values), graph.evaluate_outputs(values)
    )


@pytest.mark.parametrize("mode", ["eqs", "mult", "implicitq", "implicitq_eqs"])
@pytest.mark.parametrize(
    ("method", "pe"), [("householder", "mads"), ("givens", "addsub"), (None, "givens")]
)
@pytest.mark.parametrize(
    ("data_type", "product"),
    [
        ("real", "four"),
        ("complex", "four"),
        ("split", "four"),
        ("split", "three"),
        ("split", "threealt"),
    ],
)
@pytest.mark.parametrize("mem", [False, True])
def test_general_qr_inverse(mode, method, pe, data_type, product, mem):
    matrix = np.array([[0.0, 2.0, 1.0], [1.0, -1.0, 4.0], [0.0, 3.0, 2.0]])
    if data_type != "real":
        matrix = matrix + 1j * np.array([[1, 0, 3], [2, -2, 0], [1, 1, 4]])
    graph = qr_matrix_inverse(
        3,
        structure="general",
        method=method,
        mode=mode,
        pe=pe,
        data_type=data_type,
        multiplication_method=product,
        mem=mem,
        name="Full QR",
    )
    assert graph.name == "Full QR"
    values = matrix.ravel()
    if data_type == "split":
        values = np.column_stack((values.real, values.imag)).ravel()
    assert graph.input_count == graph.output_count == len(values)
    for address, (read, write) in enumerate(
        zip(graph.input_operations, graph.output_operations, strict=True)
    ):
        index, component = divmod(address, 2 if data_type == "split" else 1)
        i, j = divmod(index, 3)
        suffix = ("_real", "_imag")[component] if data_type == "split" else ""
        assert read.name == f"A[{i},{j}]{suffix}"
        assert write.name == f"res[{i},{j}]{suffix}"
        assert read.real_valued == write.real_valued == (data_type != "complex")
        if mem:
            assert read.address == write.address == address
            assert read.memory_name == write.memory_name == ""
    result = np.asarray(graph.evaluate_outputs(values))
    if data_type == "split":
        result = result[::2] + 1j * result[1::2]
    np.testing.assert_allclose(result.reshape(3, 3), np.linalg.inv(matrix), atol=1e-12)


@pytest.mark.parametrize("structure", ["general", "symmetric"])
@pytest.mark.parametrize("data_type", ["complex", "split"])
def test_qr_complex_scalar(structure, data_type):
    graph = qr_matrix_inverse(1, structure=structure, data_type=data_type)
    if data_type == "complex":
        np.testing.assert_allclose(graph.evaluate_outputs([1 + 2j]), [0.2 - 0.4j])
    else:
        np.testing.assert_allclose(graph.evaluate_outputs([1, 2]), [0.2, -0.4])


@pytest.mark.parametrize("data_type", ["complex", "split"])
def test_qr_packed_complex_symmetry(data_type):
    matrix = np.array([[2 + 1j, 1 - 2j], [1 - 2j, 3 - 1j]])
    indices = np.tril_indices(2)
    values = matrix[indices]
    if data_type == "split":
        values = np.column_stack((values.real, values.imag)).ravel()
    graph = qr_matrix_inverse(2, structure="symmetric", data_type=data_type)
    result = np.asarray(graph.evaluate_outputs(values))
    if data_type == "split":
        result = result[::2] + 1j * result[1::2]
    np.testing.assert_allclose(result, np.linalg.inv(matrix)[indices], atol=1e-12)


@pytest.mark.parametrize("method", ["householder", "givens"])
@pytest.mark.parametrize("mode", ["eqs", "mult", "implicitq", "implicitq_eqs"])
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
@pytest.mark.parametrize("mem", [False, True])
@pytest.mark.parametrize("size", [1, 2, 3, 5])
def test_qr_inverse_values_and_layout(method, mode, pe, mem, size):
    graph = qr_matrix_inverse(
        size, mode=mode, method=method, pe=pe, mem=mem, name="QR test"
    )
    assert graph.name == "QR test"
    rows, cols = np.tril_indices(size)
    for index, (row, col) in enumerate(zip(rows, cols, strict=True)):
        read, write = graph.input_operations[index], graph.output_operations[index]
        assert type(read) is (MemoryRead if mem else Input)
        assert type(write) is (MemoryWrite if mem else Output)
        assert read.name == f"A[{row},{col}]"
        assert write.name == f"res[{row},{col}]"
        assert read.real_valued
        assert write.real_valued
        if mem:
            assert read.address == write.address == index
            assert read.memory_name == write.memory_name == ""

    rng = np.random.default_rng(2026)
    matrix = rng.normal(size=(size, size))
    matrix = matrix + matrix.T
    # QR inversion also works for indefinite matrices and negative pivots.
    matrix += np.diag(np.arange(1, size + 1) * (-1.0) ** np.arange(size))
    actual = graph.evaluate_outputs(matrix[rows, cols])
    np.testing.assert_allclose(
        actual, np.linalg.inv(matrix)[rows, cols], rtol=1e-10, atol=1e-12
    )
    counts = graph.operation_counter()
    assert "div" not in counts
    assert "sqrt" not in counts
    if pe == "mads":
        assert "mul" not in counts
    if pe == "addsub":
        assert "add" not in counts
        assert "sub" not in counts


@pytest.mark.parametrize("method", ["householder", "givens"])
@pytest.mark.parametrize("mode", ["eqs", "mult", "implicitq", "implicitq_eqs"])
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
@pytest.mark.parametrize(
    "matrix",
    [
        np.eye(4),
        -np.eye(4),
        np.eye(4)[::-1],
        np.diag([1.0, -2.0, 3.0, -4.0]),
        np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 2.0]]),
        np.array([[1.0, 1e-10], [1e-10, -2.0]]),
    ],
)
def test_sparse_inputs_and_small_householder_tails(method, mode, pe, matrix):
    rows, cols = np.tril_indices(len(matrix))
    graph = qr_matrix_inverse(len(matrix), method=method, mode=mode, pe=pe)
    np.testing.assert_allclose(
        graph.evaluate_outputs(matrix[rows, cols]),
        np.linalg.inv(matrix)[rows, cols],
        rtol=1e-10,
        atol=1e-12,
    )


@pytest.mark.parametrize("method", ["householder", "givens"])
@pytest.mark.parametrize("pe", [None, "addsub", "mads"])
def test_qr_factors(method, pe):
    size = 4
    arithmetic = _MatrixArithmetic("real", "four", pe)
    inputs = [Input(real_valued=True) for _ in range(size * size)]
    matrix_sources = [inputs[i * size : (i + 1) * size] for i in range(size)]
    r, qt = _qr_decomposition(matrix_sources, arithmetic, method)
    graph = SFG(
        inputs, [Output(value) for matrix in (r, qt) for row in matrix for value in row]
    )
    rng = np.random.default_rng(42)
    for matrix in (rng.normal(size=(size, size)), np.zeros((size, size))):
        result = np.asarray(graph.evaluate_outputs(matrix.ravel()))
        r_result, qt_result = result.reshape(2, size, size)
        np.testing.assert_allclose(qt_result.T @ r_result, matrix, atol=1e-12)
        np.testing.assert_allclose(qt_result.T @ qt_result, np.eye(size), atol=1e-12)
        np.testing.assert_allclose(np.tril(r_result, -1), 0, atol=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"N": 0},
        {"N": -1},
        {"N": 2, "method": "unknown"},
        {"N": 2, "pe": "unknown"},
        {"N": 2, "mode": "unknown"},
        {"N": 2, "structure": "unknown"},
    ],
)
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError, match="must be"):
        qr_matrix_inverse(**kwargs)


@pytest.mark.parametrize("method", ["householder", "givens"])
@pytest.mark.parametrize("mode", ["eqs", "mult", "implicitq", "implicitq_eqs"])
def test_implicit_mode_does_not_form_q(monkeypatch, method, mode):
    from b_asic.sfg_generators import matrix_inversion

    factorization = matrix_inversion._qr_factorization
    calls = []

    def record_factorization(*args, **kwargs):
        result = factorization(*args, **kwargs)
        calls.append((kwargs["form_q"], result[1], result[2]))
        return result

    monkeypatch.setattr(matrix_inversion, "_qr_factorization", record_factorization)
    qr_matrix_inverse(4, method=method, mode=mode)
    assert len(calls) == 1
    form_q, qt, transformations = calls[0]
    implicit = mode in ("implicitq", "implicitq_eqs")
    assert form_q is (not implicit)
    assert (qt is None) is implicit
    assert bool(transformations) is implicit


@pytest.mark.parametrize("method", ["householder", "givens"])
@pytest.mark.parametrize("data_type", ["real", "complex", "split"])
def test_implicit_eqs_processes_columns_without_inverting_r(
    monkeypatch, method, data_type
):
    from b_asic.sfg_generators import matrix_inversion

    apply_left = matrix_inversion._qr_apply_left
    right_hand_sides = []

    def record_apply_left(vector, *args):
        right_hand_sides.append(vector)
        return apply_left(vector, *args)

    def reject_triangular_inverse(*args):
        pytest.fail("implicitq_eqs must not construct R inverse")

    monkeypatch.setattr(matrix_inversion, "_qr_apply_left", record_apply_left)
    monkeypatch.setattr(
        matrix_inversion, "_qr_upper_inverse", reject_triangular_inverse
    )
    graph = qr_matrix_inverse(
        3, method=method, data_type=data_type, mode="implicitq_eqs"
    )
    assert len(right_hand_sides) == 3
    for j, vector in enumerate(right_hand_sides):
        for i, value in enumerate(vector):
            source = value.re.source if data_type == "split" else value
            assert source.value == int(i == j)
    # Pivot reciprocals are shared across columns, as in the default solver.
    default_graph = qr_matrix_inverse(3, method=method, data_type=data_type)
    assert graph.operation_counter().get(
        "rec", 0
    ) == default_graph.operation_counter().get("rec", 0)


@pytest.mark.parametrize("method", ["householder", "givens"])
def test_modes_have_different_operation_graphs(method):
    graphs = [
        qr_matrix_inverse(4, method=method, mode=mode)
        for mode in ("eqs", "mult", "implicitq")
    ]
    counts = [tuple(sorted(graph.operation_counter().items())) for graph in graphs]
    assert len(set(counts)) == 3
    assert (
        qr_matrix_inverse(4, method=method).operation_counter()
        == graphs[0].operation_counter()
    )


@pytest.mark.parametrize("magnitude", [-3.0, 3.0, -0.0, 0.0])
@pytest.mark.parametrize("sign", [-2.0, 2.0, -0.0, 0.0])
def test_copy_sign(magnitude, sign):
    operation = CopySign()
    result = operation.evaluate(magnitude, sign)
    assert result == math.copysign(magnitude, sign)
    assert math.copysign(1, result) == math.copysign(1, sign)
    assert not operation.is_swappable


def test_copy_sign_graph_copy_and_conversion():
    inputs = [Input(), Input()]
    operation = CopySign(*inputs, name="sign", latency=3, execution_time=1)
    graph = SFG(inputs, [Output(operation)])
    assert graph.evaluate_outputs([-3, -2]) == [-3]
    assert graph().evaluate_outputs([-3, 2]) == [3]
    converted = graph.complex_to_real()
    assert converted.evaluate_outputs([-3, 0, -2, 0]) == [-3, 0]
    copied = operation.copy()
    assert copied.name == "sign"
    assert copied.latency == 3
    assert copied.execution_time == 1


@pytest.mark.parametrize("inputs", [(1j, 1), (1, 1j)])
def test_copy_sign_rejects_complex(inputs):
    with pytest.raises(ValueError, match="does not support complex"):
        CopySign().evaluate(*inputs)
