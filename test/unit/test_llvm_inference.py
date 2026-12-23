"""Default LLVM pointer I/O and initialized global/static state inference."""

import shutil

import pytest

from b_asic import (
    Delay,
    LLVMArray,
    LLVMImportWarning,
    MemoryRead,
    Simulation,
    UnsupportedLLVMError,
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
