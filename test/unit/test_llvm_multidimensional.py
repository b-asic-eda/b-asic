"""Logical array coordinates and physical LLVM storage order."""

import shutil

import numpy as np
import pytest

from b_asic import (
    Delay,
    LLVMArray,
    MemoryRead,
    MemoryWrite,
    Simulation,
    analyze_llvm,
    c_to_sfg,
    llvm_to_sfg,
)

pytest.importorskip("llvmlite.binding")


@pytest.mark.parametrize(
    ("layout", "address"), [("row-major", 14), ("column-major", 13)]
)
def test_logical_coordinates(layout, address):
    array = LLVMArray("input", shape=(2, 3, 4), layout=layout)
    assert array.size == 24
    assert array.flat_index(1, 0, 2) == address
    assert array.coordinates(address) == (1, 0, 2)
    for i in range(array.size):
        assert array.flat_index(*array.coordinates(i)) == i
    with pytest.raises(IndexError):
        array.flat_index(1, 3, 0)
    with pytest.raises(IndexError):
        array.flat_index(1, 0)
    with pytest.raises(IndexError):
        array.coordinates(-1)
    with pytest.raises(IndexError):
        array.coordinates(array.size)


def test_flat_size_and_shape_agree():
    assert LLVMArray("input", 6) == LLVMArray("input", shape=(6,))
    assert LLVMArray("input", 6, shape=[2, 3]).shape == (2, 3)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"shape": ()},
        {"shape": 2},
        {"shape": (2, False)},
        {"shape": (2, 0)},
        {"shape": (-2, -3)},
        {"shape": (2, 1.5)},
        {"shape": (2, 3), "size": 5},
        {"shape": (2, 3), "layout": "diagonal"},
        {"shape": (2, 3), "initial_values": [[1, 2], [3, 4], [5, 6]]},
        {"shape": (2, 3), "initial_values": [[1], [2, 3]]},
        {"shape": (2, 2), "initial_values": [[1, None], [2, 3]]},
    ],
)
def test_invalid_configurations(kwargs):
    with pytest.raises(ValueError, match=r"Array (size|shape|layout|initial_values)"):
        LLVMArray("state", **kwargs)


@pytest.mark.parametrize("interface", ["memory", "stream"])
@pytest.mark.parametrize(
    ("layout", "labels"),
    [
        ("row-major", ["[0][0]", "[0][1]", "[0][2]", "[1][0]", "[1][1]", "[1][2]"]),
        ("column-major", ["[0][0]", "[1][0]", "[0][1]", "[1][1]", "[0][2]", "[1][2]"]),
    ],
)
def test_physical_addresses_and_logical_labels(layout, labels, interface):
    ir = """
define void @copy(ptr %src, ptr %dst) {
  %p = getelementptr [2 x [3 x float]], ptr %src, i64 0, i64 1, i64 0
  %v = load float, ptr %p
  %q = getelementptr i8, ptr %dst, i64 4
  store float %v, ptr %q
  ret void
}
"""
    arrays = {
        name: LLVMArray(role, shape=(2, 3), layout=layout, interface=interface)
        for name, role in (("src", "input"), ("dst", "output"))
    }
    report = analyze_llvm(ir, arrays=arrays, infer_arrays=True)
    assert report.arrays == arrays
    assert report.inputs[0].type == "float[2][3]"
    assert report.outputs[0].indices == (1,)
    assert layout in str(report)
    graph = llvm_to_sfg(ir, arrays=report.arrays)
    assert [op.name for op in graph.input_operations] == [
        "src" + label for label in labels
    ]
    assert graph.output_operations[0].name == "dst" + labels[1]
    assert graph.evaluate(*range(6)) == 3
    if interface == "memory":
        assert [op.address for op in graph.input_operations] == list(range(6))
        assert graph.output_operations[0].address == 1
    else:
        assert not graph.find_by_type(MemoryRead)
        assert not graph.find_by_type(MemoryWrite)


def test_column_major_coefficients_and_block_copy():
    ir = """
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
define void @copy(ptr %table, ptr %dst) {
  call void @llvm.memcpy.p0.p0.i64(ptr %dst, ptr %table, i64 48, i1 false)
  ret void
}
"""
    values = np.array([[1, 2, 3], [4, 5, 6]])
    table = LLVMArray(
        "constant",
        shape=values.shape,
        layout="column-major",
        element_type="double",
        initial_values=values,
    )
    assert table.initial_values == (1, 4, 2, 5, 3, 6)
    assert table == LLVMArray(
        "constant",
        shape=(2, 3),
        layout="column-major",
        element_type="double",
        initial_values=[1, 4, 2, 5, 3, 6],
    )
    graph = llvm_to_sfg(ir, arrays={"table": table}, infer_arrays=True)
    assert graph.input_count == 0
    assert graph.evaluate() == [1, 4, 2, 5, 3, 6]


def test_column_major_state():
    graph = llvm_to_sfg(
        """
define float @history(float %x, ptr %s) {
  %p = getelementptr float, ptr %s, i64 1
  %old = load float, ptr %p
  store float %x, ptr %p
  ret float %old
}
""",
        arrays={
            "s": LLVMArray(
                "state",
                shape=(2, 3),
                layout="column-major",
                initial_values=[[1, 2, 3], [4, 5, 6]],
            )
        },
    )
    assert [op.name for op in graph.find_by_type(Delay)] == ["s[1][0]"]
    simulation = Simulation(graph, [[7.0, 8.0]])
    assert [simulation.step()[0] for _ in range(2)] == [4.0, 7.0]


def test_infer_global_shapes_and_sparse_indices():
    ir = """
@coeff = constant [2 x [3 x float]] [[3 x float] zeroinitializer, [3 x float] [float 1.0, float 2.0, float 3.0]]
@dst = external global [3 x [2 x float]]
define void @copy() {
  %v = load float, ptr getelementptr ([2 x [3 x float]], ptr @coeff, i64 0, i64 1, i64 1)
  store float %v, ptr getelementptr ([3 x [2 x float]], ptr @dst, i64 0, i64 2, i64 0)
  ret void
}
"""
    report = analyze_llvm(ir, infer_arrays=True)
    assert report.inferred_arrays["@coeff"].shape == (2, 3)
    assert report.inferred_arrays["@dst"].shape == (3, 2)
    assert report.constants[0].indices == report.outputs[0].indices == (4,)
    graph = llvm_to_sfg(ir, arrays=report.arrays)
    assert graph.output_operations[0].name == "@dst[2][0]"
    assert graph.evaluate() == 2.0


@pytest.mark.parametrize(
    ("gep", "shape"),
    [
        ("[2 x [3 x float]], ptr %a, i64 0, i64 1, i64 2", (2, 3)),
        ("[3 x float], ptr %a, i64 1, i64 2", (2, 3)),
        ("[3 x float], ptr %a, i64 1, i64 0", (4,)),
        ("float, ptr %a, i64 5", (6,)),
    ],
)
def test_pointer_inference_keeps_complete_blocks(gep, shape):
    ir = f"""
define float @get(ptr %a) {{
  %p = getelementptr {gep}
  %v = load float, ptr %p
  ret float %v
}}
"""
    report = analyze_llvm(ir, infer_arrays=True)
    assert report.inferred_arrays["a"].shape == shape
    assert report.inferred_arrays["a"].layout == "row-major"


def test_whole_matrix_load_and_store_preserve_dimensions():
    ir = """
define void @copy(ptr %src, ptr %dst) {
  %m = load [2 x [3 x double]], ptr %src
  store [2 x [3 x double]] %m, ptr %dst
  ret void
}
"""
    report = analyze_llvm(ir, infer_arrays=True)
    assert report.inferred_arrays == {
        "src": LLVMArray("input", shape=(2, 3), element_type="double"),
        "dst": LLVMArray("output", shape=(2, 3), element_type="double"),
    }
    assert llvm_to_sfg(ir, arrays=report.arrays).evaluate(*range(6)) == list(range(6))


def test_conflicting_pointer_strides_stay_flat():
    ir = """
define float @get(ptr %a) {
  %p = getelementptr [2 x float], ptr %a, i64 1, i64 0
  %q = getelementptr [3 x float], ptr %a, i64 1, i64 2
  %x = load float, ptr %p
  %y = load float, ptr %q
  %r = fadd float %x, %y
  ret float %r
}
"""
    report = analyze_llvm(ir, infer_arrays=True)
    assert report.inferred_arrays["a"].shape == (6,)
    assert llvm_to_sfg(ir, infer_arrays=True).evaluate(*range(6)) == 7


def test_matrix_source_locations(tmp_path):
    clang = shutil.which("clang")
    if not clang:
        pytest.skip("Clang is not installed")
    path = tmp_path / "matrix.c"
    path.write_text(
        "void kernel(const double a[2][3], double dst[2][3]) {\n"
        "    dst[1][0] = a[0][2];\n}\n",
        encoding="utf-8",
    )
    locations = {}
    graph = c_to_sfg(
        path,
        clang=clang,
        source_map=locations,
        arrays={
            "a": LLVMArray("input", shape=(2, 3), element_type="double"),
            "dst": LLVMArray("output", shape=(2, 3), element_type="double"),
        },
    )
    output = graph.output_operations[0]
    assert output.name == "dst[1][0]"
    assert output.address == 3
    assert locations[output.graph_id].line == 2
    assert graph.evaluate(*range(6)) == 2
