"""Fixed-vector scalarization through the shared LLVM importer."""

import shutil

import pytest

from b_asic import (
    Addition,
    LLVMArray,
    Multiplication,
    analyze_llvm,
    c_to_sfg,
    llvm_to_sfg,
)

pytest.importorskip("llvmlite.binding")


def test_arithmetic_lanes_and_cost():
    ir = """
define <3 x float> @kernel(<3 x float> %x, <3 x float> %y) {
  %prod = fmul <3 x float> %x, %y
  %sum = fadd <3 x float> %prod, %x
  ret <3 x float> %sum
}
"""
    report = analyze_llvm(ir)
    assert report.supported
    assert report.estimated_graph_size == 15
    assert [port.count for port in report.inputs] == [3, 3]
    assert report.outputs[0].count == 3
    graph = llvm_to_sfg(ir)
    assert graph.evaluate(1, 2, 3, 4, 5, 6) == [5, 12, 21]
    assert len(graph.find_by_type(Addition)) == 3
    assert len(graph.find_by_type(Multiplication)) == 3
    assert sorted(op.name for op in graph.find_by_type(Addition)) == [
        "sum[0]",
        "sum[1]",
        "sum[2]",
    ]


def test_load_compute_store_with_coefficients():
    ir = """
define void @kernel(ptr %x, ptr %coeff, ptr %out) {
  %a = load <2 x float>, ptr %x
  %b = load <2 x float>, ptr %coeff
  %c = fdiv <2 x float> %a, %b
  %d = fneg <2 x float> %c
  %e = fsub <2 x float> %d, <float 1.0, float 2.0>
  store <2 x float> %e, ptr %out
  ret void
}
"""
    graph = llvm_to_sfg(
        ir,
        arrays={"coeff": LLVMArray("constant", 2, initial_values=[2, 4])},
        infer_arrays=True,
    )
    assert graph.input_count == graph.output_count == 2
    assert graph.evaluate(6, 8) == [-4, -4]


def test_vector_global_and_gep_use_abi_stride():
    ir = """
target datalayout = "e-v96:128"
@coeff = constant <3 x float> <float 1.0, float 2.0, float 3.0>
define <3 x float> @kernel(ptr %x) {
  %p = getelementptr <3 x float>, ptr %x, i64 1
  %a = load <3 x float>, ptr %p
  %b = load <3 x float>, ptr @coeff
  %r = fmul <3 x float> %a, %b
  ret <3 x float> %r
}
"""
    graph = llvm_to_sfg(ir, infer_arrays=True)
    assert graph.input_count == 7
    assert graph.evaluate(0, 0, 0, 99, 2, 3, 4) == [2, 6, 12]


def test_dense_array_of_vectors():
    ir = """
@table = constant [2 x <2 x float>] [<2 x float> zeroinitializer, <2 x float> <float 2.0, float 3.0>]
define <2 x float> @kernel() {
  %a = load [2 x <2 x float>], ptr @table
  %b = extractvalue [2 x <2 x float>] %a, 1
  ret <2 x float> %b
}
"""
    assert llvm_to_sfg(ir).evaluate() == [2, 3]
    padded = 'target datalayout = "e-v64:128"\n' + ir
    assert not analyze_llvm(padded).supported


def test_vector_casts_comparison_logic_and_selects():
    graph = llvm_to_sfg("""
define <2 x double> @choose(<2 x double> %x, <2 x i1> %mask, i1 %enabled) {
  %a = fptrunc <2 x double> %x to <2 x float>
  %b = fpext <2 x float> %a to <2 x double>
  %positive = fcmp ogt <2 x double> %b, zeroinitializer
  %use = xor <2 x i1> %positive, %mask
  %v = select <2 x i1> %use, <2 x double> %b, <2 x double> zeroinitializer
  %r = select i1 %enabled, <2 x double> %v, <2 x double> %x
  ret <2 x double> %r
}
""")
    assert graph.evaluate(1.00000000001, -2, False, False, True) == [1.00000000001, 0]
    assert graph.evaluate(2, -3, True, True, True) == [0, -3]
    assert graph.evaluate(2, -3, True, False, False) == [2, -3]


def test_vector_integer_operations():
    graph = llvm_to_sfg("""
define <2 x i32> @kernel(<2 x i32> %a, <2 x i32> %b) {
  %test = icmp ugt <2 x i32> %a, %b
  %sum = add <2 x i32> %a, %b
  %diff = sub <2 x i32> %a, %b
  %v = select <2 x i1> %test, <2 x i32> %sum, <2 x i32> %diff
  ret <2 x i32> %v
}
""")
    assert graph.evaluate(-1, 2, 7, -4) == [6, 6]
    assert graph.evaluate(1, 5, 4, 3) == [-3, 8]


def test_vector_phi():
    graph = llvm_to_sfg("""
define <2 x float> @branch(i1 %flag, <2 x float> %v) noinline optnone {
entry:
  br i1 %flag, label %left, label %right
left:
  %l = fneg <2 x float> %v
  br label %exit
right:
  %r = fadd <2 x float> %v, %v
  br label %exit
exit:
  %merged = phi <2 x float> [%l, %left], [%r, %right]
  ret <2 x float> %merged
}
""")
    assert graph.evaluate(True, 2, 3) == [-2, -3]
    assert graph.evaluate(False, 2, 3) == [4, 6]


def test_vector_math_intrinsics_and_splat():
    graph = llvm_to_sfg("""
declare <2 x float> @llvm.fma.v2f32(<2 x float>, <2 x float>, <2 x float>)
declare <2 x float> @llvm.sqrt.v2f32(<2 x float>)
define <2 x float> @kernel(<2 x float> %x, <2 x float> %y) {
  %v = call <2 x float> @llvm.fma.v2f32(<2 x float> %x, <2 x float> %y, <2 x float> <float 1.0, float 1.0>)
  %r = call <2 x float> @llvm.sqrt.v2f32(<2 x float> %v)
  ret <2 x float> %r
}
""")
    assert graph.evaluate(3, 5, 5, 7) == [4, 6]


@pytest.mark.parametrize(("kind", "expected"), [("fadd", 26), ("fmul", 216)])
def test_floating_reduction_with_start(kind, expected):
    ir = f"""
declare double @llvm.vector.reduce.{kind}.v2f64(double, <2 x double>)
define double @dot(<2 x double> %x, <2 x double> %y) {{
  %prod = fmul <2 x double> %x, %y
  %r = call double @llvm.vector.reduce.{kind}.v2f64(double 2.0, <2 x double> %prod)
  ret double %r
}}
"""
    assert analyze_llvm(ir).estimated_graph_size == 10
    assert llvm_to_sfg(ir).evaluate(2, 3, 3, 6) == expected


@pytest.mark.parametrize(
    ("kind", "typ", "suffix", "data", "expected"),
    [
        ("fmin", "float", "f32", [5, -2, 3], -2),
        ("fmax", "double", "f64", [5, -2, 3], 5),
        ("add", "i32", "i32", [5, -2, 3], 6),
        ("smin", "i32", "i32", [5, -2, 3], -2),
        ("umax", "i32", "i32", [5, -2, 3], -2),
        ("umin", "i32", "i32", [5, -2, 3], 3),
        ("and", "i1", "i1", [True, False, True], False),
        ("or", "i1", "i1", [True, False, True], True),
        ("xor", "i1", "i1", [True, False, True], False),
    ],
)
def test_reductions(kind, typ, suffix, data, expected):
    graph = llvm_to_sfg(f"""
declare {typ} @llvm.vector.reduce.{kind}.v3{suffix}(<3 x {typ}>)
define {typ} @kernel(<3 x {typ}> %x) {{
  %r = call {typ} @llvm.vector.reduce.{kind}.v3{suffix}(<3 x {typ}> %x)
  ret {typ} %r
}}
""")
    assert graph.evaluate(*data) == expected


def test_discard_undefined_arithmetic_lane():
    ir = """
define float @kernel(<2 x float> %x) {
  %p = fadd <2 x float> %x, <float 1.0, float poison>
  %r = extractelement <2 x float> %p, i32 0
  ret float %r
}
"""
    assert llvm_to_sfg(ir).evaluate(2, 3) == 3
    assert not analyze_llvm(ir.replace("i32 0", "i32 1")).supported


def test_undefined_reduction_is_rejected():
    report = analyze_llvm("""
declare float @llvm.vector.reduce.fadd.v2f32(float, <2 x float>)
define float @kernel(float %x) {
  %v = insertelement <2 x float> poison, float %x, i32 0
  %r = call float @llvm.vector.reduce.fadd.v2f32(float 0.0, <2 x float> %v)
  ret float %r
}
""")
    assert not report.supported
    assert "Undefined element" in str(report)


def test_constant_mask_discards_unselected_poison():
    graph = llvm_to_sfg("""
define <2 x float> @choose(float %x, float %y) {
  %a = insertelement <2 x float> poison, float %x, i32 0
  %b = insertelement <2 x float> poison, float %y, i32 1
  %r = select <2 x i1> <i1 true, i1 false>, <2 x float> %a, <2 x float> %b
  ret <2 x float> %r
}
""")
    assert graph.evaluate(2, 3) == [2, 3]


def test_scalable_vector_is_rejected():
    report = analyze_llvm("""
define <vscale x 2 x float> @bad(<vscale x 2 x float> %x) {
  %r = fneg <vscale x 2 x float> %x
  ret <vscale x 2 x float> %r
}
""")
    assert not report.supported


def test_explicit_c_vectors(tmp_path):
    clang = shutil.which("clang")
    if not clang:
        pytest.skip("Clang is not installed")
    path = tmp_path / "vectors.c"
    path.write_text(
        "typedef float vec __attribute__((vector_size(16)));\n"
        "void scale(const vec *x, vec *out) { *out = *x * 2.0f; }\n",
        encoding="utf-8",
    )
    graph = c_to_sfg(path, clang=clang, infer_arrays=True)
    assert graph.evaluate(1, 2, 3, 4) == [2, 4, 6, 8]
