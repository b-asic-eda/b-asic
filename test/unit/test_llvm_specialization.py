"""Scalar specialization before LLVM normalization and interface inference."""

import shutil

import pytest

from b_asic import (
    LLVMArray,
    analyze_llvm,
    c_to_sfg,
    cpp_to_sfg,
    list_llvm_functions,
    llvm_file_to_sfg,
    llvm_to_sfg,
    rust_to_sfg,
)

pytest.importorskip("llvmlite.binding")


@pytest.mark.parametrize(("cpp", "length"), [(False, 16), (True, 3)])
def test_specialize_fir(tmp_path, cpp, length):
    clang = shutil.which("clang")
    if not clang:
        pytest.skip("Clang is not installed")
    path = tmp_path / ("fir.cpp" if cpp else "fir.c")
    path.write_text(
        ('extern "C" ' if cpp else "")
        + """
double fir(const double *x, const double *h, int length) {
    double sum = 0.0;
    for (int i = 0; i < length; i++)
        sum += x[i] * h[i];
    return sum;
}
""",
        encoding="utf-8",
    )
    saved = tmp_path / "fir.ll"
    importer = cpp_to_sfg if cpp else c_to_sfg
    locations = {}
    graph = importer(
        path,
        "fir",
        clang=clang,
        specialize={"length": length},
        infer_arrays=True,
        save_ir=saved,
        source_map=locations,
    )
    assert graph.input_count == 2 * length
    assert graph.evaluate(*range(length), *([2.0] * length)) == length * (length - 1)
    assert locations
    ir = saved.read_text(encoding="utf-8")
    assert list_llvm_functions(ir)["fir"] == "double (ptr, ptr, i32)"
    report = analyze_llvm(ir, "fir", specialize={"length": length}, infer_arrays=True)
    assert report.supported
    assert report.functions == list_llvm_functions(ir)
    assert report.specialize == {"length": length}
    assert f"length={length}" in str(report)
    assert [(p.name, p.count) for p in report.inputs] == [("x", length), ("h", length)]
    assert report.basic_block_count == 1
    # Reuse the same compiler output with another bound and fixed coefficients.
    shorter = llvm_file_to_sfg(
        saved,
        "fir",
        specialize={"length": 2},
        infer_arrays=True,
        arrays={
            "h": LLVMArray("constant", 2, initial_values=[2, 3], element_type="double")
        },
    )
    assert shorter.input_count == 2
    assert shorter.evaluate(4.0, 5.0) == 23.0


def test_rust_specialization(tmp_path):
    rustc = shutil.which("rustc")
    if not rustc:
        pytest.skip("rustc is not installed")
    path = tmp_path / "scale.rs"
    path.write_text(
        '#[unsafe(no_mangle)]\npub extern "C" fn scale(x: f64, gain: f64) -> f64 { x * gain }',
        encoding="utf-8",
    )
    graph = rust_to_sfg(path, "scale", rustc=rustc, specialize={"gain": 1.5})
    assert graph.input_count == 1
    assert graph.evaluate(3.0) == 4.5


def test_bind_before_control_flow_and_array_inference():
    ir = """
define float @lookup(i1 %enabled, ptr %src, i32 %index) {
  br i1 %enabled, label %read, label %unsupported
read:
  %i = mul i32 %index, 2
  %p = getelementptr float, ptr %src, i32 %i
  %value = load float, ptr %p
  ret float %value
unsupported:
  %bad = call float @external()
  ret float %bad
}
declare float @external()
"""
    assert not analyze_llvm(ir, infer_arrays=True).supported
    graph = llvm_to_sfg(ir, specialize={"enabled": True, "index": 1}, infer_arrays=True)
    assert graph.input_count == 3
    assert graph.evaluate(1.0, 2.0, 3.0) == 3.0
    report = analyze_llvm(ir, specialize={"enabled": False}, infer_arrays=True)
    assert not report.supported
    assert "call" in report.unsupported_instructions


def test_computed_coefficient_index():
    ir = """
@coeff = constant [4 x float] [float 1.0, float 2.0, float 3.0, float 4.0]
define float @lookup(i32 %index) {
  %v = mul i32 %index, 2
  %p = getelementptr float, ptr @coeff, i32 %v
  %x = load float, ptr %p
  ret float %x
}
"""
    assert llvm_to_sfg(ir, specialize={"index": 1}).evaluate() == 3.0


def test_numbered_parameters_keep_original_positions():
    ir = """
define void @write(i32, float, ptr) {
  %4 = getelementptr float, ptr %2, i32 %0
  store float %1, ptr %4
  ret void
}
"""
    graph = llvm_to_sfg(
        ir, specialize={"arg0": 3}, arrays={"arg2": LLVMArray("output", 4)}
    )
    assert graph.input_operations[0].name == "arg1"
    assert graph.output_operations[0].name == "arg2[3]"
    assert graph.evaluate(5.0) == 5.0


def test_binding_is_scoped_to_the_selected_definition():
    ir = """
define double @other(double %gain) { ret double %gain }
define double @"scale this"(double %"gain value", double %b_asic.bound.0., double %gain) {
  %v = fmul double %"gain value", %b_asic.bound.0.
  %y = fadd double %v, %gain
  ret double %y
}
"""
    graph = llvm_to_sfg(ir, "scale this", specialize={"gain value": 2.5})
    assert [op.name for op in graph.input_operations] == ["b_asic.bound.0.", "gain"]
    assert graph.evaluate(4.0, 3.0) == 13.0
    assert llvm_to_sfg(ir, "other", specialize={"gain": 0.125}).evaluate() == 0.125


def test_binding_preserves_global_override_and_wire_casts():
    ir = """
@gain = constant double 3.0
define double @apply(double %x) {
  %g = load double, ptr @gain
  %a = fptrunc double %x to float
  %b = fpext float %a to double
  %v = fmul double %b, %g
  ret double %v
}
"""
    graph = llvm_to_sfg(
        ir,
        specialize={"x": 1.00000000001},
        arrays={"@gain": LLVMArray("input", 1, element_type="double")},
    )
    assert graph.evaluate(4.0) == 4.00000000004


@pytest.mark.parametrize(
    ("typ", "value", "expected"),
    [
        ("float", 0.1, 0.10000000149011612),
        ("double", -1.25, -1.25),
        ("i1", False, False),
        ("i8", 255, -1),
        ("i64", -(2**63), -(2**63)),
    ],
)
def test_bind_only_argument(typ, value, expected):
    ir = f"define {typ} @identity({typ} %x) {{ ret {typ} %x }}"
    graph = llvm_to_sfg(ir, specialize={"x": value})
    assert graph.input_count == 0
    assert graph.evaluate() == expected


@pytest.mark.parametrize(
    ("bindings", "error", "match"),
    [
        (["n"], TypeError, "mapping"),
        ({"missing": 0}, ValueError, "Unknown LLVM argument"),
        ({"src": 0}, ValueError, "LLVMArray"),
        ({"n": 2.0}, TypeError, "integer"),
        ({"n": 256}, ValueError, "does not fit"),
        ({"n": -129}, ValueError, "does not fit"),
        ({"enabled": 2}, ValueError, "boolean"),
        ({"x": "1.0"}, TypeError, "number"),
        ({"x": 1e100}, ValueError, "does not fit"),
    ],
)
def test_invalid_specialization(bindings, error, match):
    ir = "define float @f(ptr %src, i8 %n, i1 %enabled, float %x) { ret float %x }"
    for importer in (llvm_to_sfg, analyze_llvm):
        with pytest.raises(error, match=match):
            importer(ir, specialize=bindings)
