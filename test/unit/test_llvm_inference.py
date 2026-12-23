"""Default LLVM pointer I/O and initialized global/static state inference."""

import shutil

import pytest

from b_asic import (
    Constant,
    Delay,
    LLVMArray,
    LLVMImportWarning,
    MemoryRead,
    MemoryWrite,
    Simulation,
    UnsupportedLLVMError,
    analyze_llvm,
    c_to_sfg,
    cpp_to_sfg,
    llvm_file_to_sfg,
    llvm_to_sfg,
)

pytest.importorskip("llvmlite.binding")


@pytest.mark.parametrize("precision", ["float", "double"])
def test_inferred_pointer_io(precision):
    graph = llvm_to_sfg(
        f"""
define void @scale(ptr %src, ptr %dst) {{
  %p = getelementptr {precision}, ptr %src, i64 2
  %x = load {precision}, ptr %p
  %y = fmul {precision} %x, 2.0
  store {precision} %y, ptr %dst
  ret void
}}
""",
        infer_arrays=True,
    )
    assert graph.input_count == 3
    assert graph.evaluate(1.0, 2.0, 3.0) == 6.0
    assert all(isinstance(op, MemoryRead) for op in graph.input_operations)
    assert not graph.find_by_type(Delay)


def test_inferred_inout_is_not_persistent():
    graph = llvm_to_sfg(
        """
define void @increment(ptr %data) {
  %old = load float, ptr %data
  %new = fadd float %old, 1.0
  store float %new, ptr %data
  ret void
}
""",
        infer_arrays=True,
    )
    simulation = Simulation(graph, [2.0])
    assert [simulation.step()[0] for _ in range(3)] == [3.0, 3.0, 3.0]


@pytest.mark.parametrize(
    ("type_text", "initializer", "expected"),
    [
        ("float", "1.5", 1.5),
        ("double", "0x3FF8000000000000", 1.5),
        ("[2 x float]", "[float 1.0, float 2.0]", 1.0),
        (
            "[2 x [2 x float]]",
            "[[2 x float] [float 1.0, float 2.0], [2 x float] [float 3.0, float 4.0]]",
            1.0,
        ),
        ("[2 x float]", "zeroinitializer", 0.0),
    ],
)
def test_global_initializers(type_text, initializer, expected):
    precision = "double" if type_text == "double" else "float"
    graph = llvm_to_sfg(
        f"""
@s = global {type_text} {initializer}
define {precision} @get() {{
  %v = load {precision}, ptr @s
  ret {precision} %v
}}
""",
        infer_arrays=True,
    )
    simulation = Simulation(graph)
    assert [simulation.step()[0] for _ in range(3)] == [expected] * 3
    assert len(graph.find_by_type(Delay)) == 1


def test_inference_combines_global_state_and_pointer_io():
    graph = llvm_to_sfg(
        """
@history = global float 1.5
define void @accumulate(ptr %src, ptr %dst) {
  %x = load float, ptr %src
  %old = load float, ptr @history
  %sum = fadd float %x, %old
  store float %sum, ptr @history
  store float %sum, ptr %dst
  ret void
}
""",
        infer_arrays=True,
    )
    simulation = Simulation(graph, [2.0])
    assert [simulation.step()[0] for _ in range(3)] == [3.5, 5.5, 7.5]
    assert graph.input_count == graph.output_count == 1


@pytest.mark.parametrize("infer_arrays", [False, True])
def test_immutable_globals_are_internal_constants(infer_arrays):
    ir = """
@gain = internal constant double 1.5
@"filter taps" = private unnamed_addr constant [3 x double] [double 1.0, double 2.0, double 3.0], align 16
@unused = constant float undef
define double @filter(double %x) {
  %g = load double, ptr @gain
  %a = load double, ptr getelementptr ([3 x double], ptr @"filter taps", i64 0, i64 2)
  %b = load double, ptr getelementptr ([3 x double], ptr @"filter taps", i64 0, i64 2)
  %v = fmul double %x, %g
  %u = fadd double %v, %a
  %r = fadd double %u, %b
  ret double %r
}
"""
    report = analyze_llvm(ir, infer_arrays=infer_arrays)
    assert report.supported
    assert not report.state
    assert [port.name for port in report.inputs] == ["x"]
    assert [group.name for group in report.constants] == ["@filter taps", "@gain"]
    assert report.constants[0].indices == (2,)
    assert report.constants[0].count == 1
    assert report.estimated_graph_size == 7
    assert "Constants:" in str(report)
    assert report.inferred_arrays == {
        "@gain": LLVMArray("constant", 1, initial_values=[1.5], element_type="double"),
        "@filter taps": LLVMArray(
            "constant", 3, initial_values=[1, 2, 3], element_type="double"
        ),
    }
    graph = llvm_to_sfg(ir, infer_arrays=infer_arrays)
    assert graph.evaluate(4.0) == 12.0
    assert sorted(op.value for op in graph.find_by_type(Constant)) == [1.5, 3.0]
    assert not graph.find_by_type(Delay)


def test_nested_constant_table_with_zero_rows():
    ir = """
@coeff = constant [2 x [2 x float]] [[2 x float] zeroinitializer, [2 x float] [float 1.0, float 2.0]], align 16
define [2 x [2 x float]] @read() {
  %v = load [2 x [2 x float]], ptr @coeff
  ret [2 x [2 x float]] %v
}
"""
    graph = llvm_to_sfg(ir)
    assert graph.evaluate() == [0.0, 0.0, 1.0, 2.0]
    assert not graph.find_by_type(Delay)


def test_unknown_constant_requires_explicit_values():
    ir = """
@coeff = constant [2 x float] [float 1.0, float poison]
define float @read() {
  %v = load float, ptr @coeff
  ret float %v
}
"""
    assert "Cannot infer constant" in str(analyze_llvm(ir))
    graph = llvm_to_sfg(
        ir, arrays={"@coeff": LLVMArray("constant", 2, initial_values=[3, 4])}
    )
    assert graph.evaluate() == 3.0


def test_storage_lifetimes_in_one_kernel():
    ir = """
@coeff = constant [2 x float] [float 3.0, float 2.0]
@history = internal global float 1.0
define void @filter(ptr %src, ptr %dst) {
  %tmp = alloca float
  %x = load float, ptr %src
  %g = load float, ptr getelementptr ([2 x float], ptr @coeff, i64 0, i64 1)
  %v = fmul float %x, %g
  store float %v, ptr %tmp
  %old = load float, ptr @history
  %product = load float, ptr %tmp
  %sum = fadd float %old, %product
  store float %sum, ptr @history
  store float %sum, ptr %dst
  ret void
}
"""
    graph = llvm_to_sfg(ir, infer_arrays=True)
    assert graph.input_count == graph.output_count == 1
    assert isinstance(graph.input_operations[0], MemoryRead)
    assert isinstance(graph.output_operations[0], MemoryWrite)
    assert len(graph.find_by_type(Delay)) == 1
    assert [op.value for op in graph.find_by_type(Constant)] == [2.0]
    simulation = Simulation(graph, [[1.0, 3.0, -2.0]])
    assert [simulation.step()[0] for _ in range(3)] == [3.0, 9.0, 5.0]


def test_explicit_coefficients_as_memcpy_source():
    ir = """
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
define void @copy(ptr %coeff, ptr %dst) {
  call void @llvm.memcpy.p0.p0.i64(ptr %dst, ptr %coeff, i64 8, i1 false)
  ret void
}
"""
    arrays = {"coeff": LLVMArray("constant", 2, initial_values=[0.25, 0.75])}
    report = analyze_llvm(ir, arrays=arrays, infer_arrays=True)
    assert report.inferred_arrays == {"dst": LLVMArray("output", 2)}
    assert report.constants[0].name == "coeff"
    graph = llvm_to_sfg(ir, arrays=report.arrays)
    assert graph.input_count == 0
    assert graph.evaluate() == [0.25, 0.75]
    assert len(graph.find_by_type(Constant)) == 2
    assert not graph.find_by_type(Delay)


def test_specialize_c_coefficients(tmp_path):
    clang = shutil.which("clang")
    if clang is None:
        pytest.skip("Clang is not installed")
    path = tmp_path / "filter.c"
    path.write_text(
        "float filter(float x, const float *coeff) {\n"
        "    return coeff[0] * x + coeff[1];\n"
        "}\n",
        encoding="utf-8",
    )
    external = c_to_sfg(path, clang=clang, infer_arrays=True)
    graph = c_to_sfg(
        path,
        clang=clang,
        infer_arrays=True,
        arrays={"coeff": LLVMArray("constant", 2, initial_values=[0.25, 0.75])},
    )
    assert external.input_count == 3
    assert graph.input_count == 1
    assert graph.evaluate(5.0) == external.evaluate(5.0, 0.25, 0.75) == 2.0
    assert not graph.find_by_type(MemoryRead)
    assert not graph.find_by_type(Delay)


def test_external_constant_needs_an_input_or_explicit_values():
    ir = """
@gain = external constant float
define float @read() {
  %v = load float, ptr @gain
  ret float %v
}
"""
    graph = llvm_to_sfg(ir, infer_arrays=True)
    assert isinstance(graph.input_operations[0], MemoryRead)
    assert graph.evaluate(3.0) == 3.0
    specialized = llvm_to_sfg(
        ir, arrays={"@gain": LLVMArray("constant", 1, initial_values=[2.5])}
    )
    assert specialized.evaluate() == 2.5


@pytest.mark.parametrize("values", [None, [], [1.0, 2.0]])
def test_explicit_constants_require_complete_values(values):
    with pytest.raises(ValueError, match="initial_values"):
        LLVMArray("constant", 1, initial_values=values)


@pytest.mark.parametrize(
    "write",
    [
        "store float 1.0, ptr @gain",
        "call void @llvm.memset.p0.i64(ptr @gain, i8 0, i64 4, i1 false)",
        "call void @llvm.memcpy.p0.p0.i64(ptr @gain, ptr @src, i64 4, i1 false)",
    ],
)
def test_constant_storage_rejects_writes(write):
    ir = f"""
@gain = constant float 2.0
@src = constant float 0.0
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
define float @bad() {{
  {write}
  ret float 0.0
}}
"""
    assert "Cannot write constant array" in str(analyze_llvm(ir))


def test_explicit_mapping_overrides_inference():
    graph = llvm_to_sfg(
        """
@history = global float 1.5
define float @accumulate(ptr %src) {
  %x = load float, ptr %src
  %old = load float, ptr @history
  %sum = fadd float %x, %old
  store float %sum, ptr @history
  ret float %sum
}
""",
        infer_arrays=True,
        arrays={
            "src": LLVMArray("input", 2, interface="stream"),
            "@history": LLVMArray("state", 1, initial_values=[10.0]),
        },
    )
    assert graph.input_count == 2
    assert not any(isinstance(op, MemoryRead) for op in graph.input_operations)
    simulation = Simulation(graph, [2.0, 99.0])
    assert [simulation.step()[0] for _ in range(2)] == [12.0, 14.0]


def test_external_globals_infer_io():
    graph = llvm_to_sfg(
        """
@src = external global float
@dst = external global float
define void @copy() {
  %x = load float, ptr @src
  store float %x, ptr @dst
  ret void
}
""",
        infer_arrays=True,
    )
    assert graph.evaluate(3.0) == 3.0
    assert not graph.find_by_type(Delay)


@pytest.mark.parametrize("initializer", ["undef", "poison"])
def test_unknown_global_reset_is_not_guessed(initializer):
    with (
        pytest.warns(LLVMImportWarning) as caught,
        pytest.raises(UnsupportedLLVMError),
    ):
        llvm_to_sfg(
            f"@s = global float {initializer}\ndefine float @f() {{ %v = load float, ptr @s\nret float %v }}",
            infer_arrays=True,
        )
    inference, validation = caught
    assert "Cannot infer state" in str(inference.message)
    assert "Unconfigured or unsupported array pointer: @s" in str(validation.message)


def test_unused_pointer_needs_explicit_extent():
    with (
        pytest.warns(LLVMImportWarning) as caught,
        pytest.raises(UnsupportedLLVMError),
    ):
        llvm_to_sfg("define float @f(ptr %unused) { ret float 0.0 }", infer_arrays=True)
    inference, validation = caught
    assert "Cannot infer" in str(inference.message)
    assert "Unsupported argument ptr %unused" in str(validation.message)


def test_inference_is_opt_in():
    with pytest.warns(LLVMImportWarning), pytest.raises(UnsupportedLLVMError):
        llvm_to_sfg(
            "@s = global float 1.0\ndefine float @f() { %v = load float, ptr @s\nret float %v }"
        )


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("cpp", [False, True])
def test_c_if_with_inferred_static_or_global_state(tmp_path, local, cpp):
    clang = shutil.which("clang")
    if clang is None:
        pytest.skip("Clang is not installed")
    path = tmp_path / ("inferred.cpp" if cpp else "inferred.c")
    path.write_text(
        ("" if local else "float history = 1.5f;\n")
        + ('extern "C" ' if cpp else "")
        + "float kernel(float x) {\n"
        + ("static float history = 1.5f;\n" if local else "")
        + "if (x > 0.0f) history += x; return history; }\n",
        encoding="utf-8",
    )
    importer = cpp_to_sfg if cpp else c_to_sfg
    graph = importer(path, clang=clang, infer_arrays=True)
    simulation = Simulation(graph, [[2.0, -1.0, 3.0]])
    assert [simulation.step()[0] for _ in range(3)] == [3.5, 3.5, 6.5]


def test_file_inference(tmp_path):
    path = tmp_path / "inferred.ll"
    path.write_text(
        "@s = global float 2.0\ndefine float @f() { %v = load float, ptr @s\nret float %v }",
        encoding="utf-8",
    )
    assert llvm_file_to_sfg(path, infer_arrays=True).evaluate() == 2.0


def test_inferred_state_array_constant_gep():
    graph = llvm_to_sfg(
        """
@s = global [2 x float] [float 1.0, float 2.0]
define float @previous(float %x) {
  %old = load float, ptr getelementptr ([2 x float], ptr @s, i64 0, i64 1)
  store float %x, ptr getelementptr ([2 x float], ptr @s, i64 0, i64 1)
  ret float %old
}
""",
        infer_arrays=True,
    )
    simulation = Simulation(graph, [[3.0, 4.0, 5.0]])
    assert [simulation.step()[0] for _ in range(3)] == [2.0, 3.0, 4.0]


@pytest.mark.parametrize(
    "body",
    [
        "%p = getelementptr float, ptr %src, i64 %index\n%v = load float, ptr %p\nret float %v",
        "%a = load float, ptr %src\n%b = load double, ptr %src\nret float %a",
    ],
)
def test_ambiguous_pointer_inference_is_rejected(body):
    # The integer argument is unsupported as well; no partial graph is returned.
    with pytest.warns(LLVMImportWarning), pytest.raises(UnsupportedLLVMError):
        llvm_to_sfg(
            f"define float @bad(ptr %src, i64 %index) {{ {body} }}", infer_arrays=True
        )
