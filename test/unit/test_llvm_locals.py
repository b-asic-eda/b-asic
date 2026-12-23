"""Static local storage, including IR LLVM is asked not to optimize."""

import pytest

from b_asic import (
    LLVMArray,
    LLVMImportWarning,
    UnsupportedLLVMError,
    analyze_llvm,
    llvm_to_sfg,
)

pytest.importorskip("llvmlite.binding")


def test_promote_local_after_unrolling():
    ir = """
define float @test(float %x) {
entry:
  %tmp = alloca [4 x float]
  br label %loop
loop:
  %i = phi i32 [0, %entry], [%next, %loop]
  %p = getelementptr float, ptr %tmp, i32 %i
  store float %x, ptr %p
  %next = add i32 %i, 1
  %done = icmp eq i32 %next, 4
  br i1 %done, label %exit, label %loop
exit:
  %v = load float, ptr %tmp
  ret float %v
}
"""
    report = analyze_llvm(ir)
    assert report.supported
    assert not report.locals
    assert llvm_to_sfg(ir).evaluate(3) == 3


def test_promote_spilled_counter_before_unrolling():
    ir = """
define float @test(float %x) {
  %counter = alloca i32
  %tmp = alloca float
  store float %x, ptr %tmp
  store i32 0, ptr %counter
  br label %loop
loop:
  %i = load i32, ptr %counter
  %v = load float, ptr %tmp
  %sum = fadd float %v, %x
  store float %sum, ptr %tmp
  %next = add i32 %i, 1
  store i32 %next, ptr %counter
  %done = icmp eq i32 %next, 4
  br i1 %done, label %exit, label %loop
exit:
  %result = load float, ptr %tmp
  ret float %result
}
"""
    assert llvm_to_sfg(ir).evaluate(3) == 15


def test_specialized_local_count():
    ir = """
define float @test(float %x, i32 %n) noinline optnone {
  %tmp = alloca float, i32 %n
  %p = getelementptr float, ptr %tmp, i32 2
  store float %x, ptr %p
  %v = load float, ptr %p
  ret float %v
}
"""
    assert not analyze_llvm(ir).supported
    assert analyze_llvm(ir, specialize={"n": 3}).locals[0].count == 3
    assert llvm_to_sfg(ir, specialize={"n": 3}).evaluate(8) == 8
    assert "out of bounds" in str(analyze_llvm(ir, specialize={"n": 2}))


@pytest.mark.parametrize("typ", ["float", "double", "i1", "i8", "i16", "i32", "i64"])
def test_local_scalar_forwards_last_store_without_ports(typ):
    ir = f"""
define {typ} @test({typ} %x, {typ} %y) noinline optnone {{
  %tmp = alloca {typ}
  store {typ} %x, ptr %tmp
  store {typ} %y, ptr %tmp
  %v = load {typ}, ptr %tmp
  ret {typ} %v
}}
"""
    report = analyze_llvm(ir, infer_arrays=True)
    assert report.supported
    assert not report.arrays
    assert not report.inferred_arrays
    assert not report.state
    assert not report.constants
    assert [port.name for port in report.inputs] == ["x", "y"]
    assert len(report.outputs) == 1
    assert report.estimated_graph_size == 3
    assert report.locals[0].name == "%tmp"
    assert report.locals[0].type == typ
    assert "Local temporaries" in str(report)
    sfg = llvm_to_sfg(ir)
    assert sfg.evaluate(0, 1) == 1
    assert sfg.evaluate(1, 0) == 0


def test_nested_local_and_vector_assignments():
    ir = """
define <2 x float> @test(<2 x float> %x, float %y) noinline optnone {
  %tmp = alloca [2 x [3 x float]]
  %p = getelementptr [2 x [3 x float]], ptr %tmp, i64 0, i64 1, i64 1
  store <2 x float> %x, ptr %p, align 4
  %q = getelementptr i8, ptr %p, i64 4
  store float %y, ptr %q
  %v = load <2 x float>, ptr %p, align 4
  ret <2 x float> %v
}
"""
    (local,) = analyze_llvm(ir).locals
    assert (local.type, local.count) == ("float[2][3]", 6)
    assert llvm_to_sfg(ir).evaluate(1, 2, 3) == [1, 3]


def test_local_vector_and_integer_constant():
    ir = """
define <2 x i32> @test(<2 x i32> %x) noinline optnone {
  %tmp = alloca <2 x i32>
  store <2 x i32> %x, ptr %tmp
  %p = getelementptr <2 x i32>, ptr %tmp, i64 0, i64 0
  store i32 -7, ptr %p
  %v = load <2 x i32>, ptr %tmp
  ret <2 x i32> %v
}
"""
    assert llvm_to_sfg(ir).evaluate(1, 2) == [-7, 2]


@pytest.mark.parametrize("attrs", ["", "noinline optnone"])
def test_local_branch_requires_definite_assignment(attrs):
    ir = f"""
define float @choose(i1 %cond, float %x, float %y) {attrs} {{
  %tmp = alloca float
  br i1 %cond, label %left, label %right
left:
  store float %x, ptr %tmp
  br label %join
right:
  store float %y, ptr %tmp
  br label %join
join:
  %v = load float, ptr %tmp
  ret float %v
}}
"""
    sfg = llvm_to_sfg(ir)
    assert sfg.evaluate(True, 3, 5) == 3
    assert sfg.evaluate(False, 3, 5) == 5
    invalid = ir.replace("store float %y, ptr %tmp", "")
    report = analyze_llvm(invalid)
    assert report.unsupported_instructions == {"load": 1}
    assert report.diagnostics[0].block == "join"
    assert "Initialize" in report.suggestions[0]
    with (
        pytest.warns(LLVMImportWarning, match="every incoming path"),
        pytest.raises(UnsupportedLLVMError) as error,
    ):
        llvm_to_sfg(invalid)
    assert error.value.report == report
    # A missing definition is harmless if the value is overwritten first.
    overwrite = invalid.replace("join:", "join: store float %y, ptr %tmp")
    assert llvm_to_sfg(overwrite).evaluate(True, 3, 5) == 5


_TRANSFERS = """
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
"""


@pytest.mark.parametrize("attrs", ["", "noinline optnone"])
@pytest.mark.parametrize("infer", [False, True])
def test_local_copies_infer_only_external_ports(attrs, infer):
    ir = (
        _TRANSFERS
        + f"""
define void @test(ptr %src, ptr %dst) {attrs} {{
  %tmp = alloca double, i32 2
  call void @llvm.memcpy.p0.p0.i64(ptr %tmp, ptr %src, i64 16, i1 false)
  %p = getelementptr double, ptr %tmp, i64 1
  call void @llvm.memset.p0.i64(ptr %p, i8 0, i64 8, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr %dst, ptr %tmp, i64 16, i1 false)
  ret void
}}
"""
    )
    arrays = {
        "src": LLVMArray("input", 2, element_type="double"),
        "dst": LLVMArray("output", 2, element_type="double"),
    }
    options = {"infer_arrays": True} if infer else {"arrays": arrays}
    report = analyze_llvm(ir, **options)
    assert report.arrays == arrays
    assert llvm_to_sfg(ir, **options).evaluate(3, 4) == [3, 0]


def test_local_memset_and_copy_snapshot():
    ir = (
        _TRANSFERS
        + """
define i32 @test(i32 %x) noinline optnone {
  %a = alloca i32
  %b = alloca i32
  call void @llvm.memset.p0.i64(ptr %a, i8 -1, i64 4, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr %b, ptr %a, i64 4, i1 false)
  store i32 %x, ptr %a
  %v = load i32, ptr %b
  %result = add i32 %v, %x
  ret i32 %result
}
"""
    )
    assert llvm_to_sfg(ir).evaluate(7) == 6
    assert "Local temporary %a" in str(
        analyze_llvm(ir.replace("i64 4, i1 false)", "i64 0, i1 false)", 1))
    )


@pytest.mark.parametrize("attrs", ["", "noinline optnone"])
def test_lifetimes_discard_previous_assignments(attrs):
    ir = f"""
declare void @llvm.lifetime.start.p0(i64, ptr)
declare void @llvm.lifetime.end.p0(i64, ptr)
define float @test(float %x, float %y) {attrs} {{
  %tmp = alloca float
  call void @llvm.lifetime.start.p0(i64 4, ptr %tmp)
  store float %x, ptr %tmp
  call void @llvm.lifetime.end.p0(i64 4, ptr %tmp)
  call void @llvm.lifetime.start.p0(i64 4, ptr %tmp)
  store float %y, ptr %tmp
  %v = load float, ptr %tmp
  ret float %v
}}
"""
    assert llvm_to_sfg(ir).evaluate(2, 7) == 7
    missing = ir.replace("store float %y, ptr %tmp", "")
    assert "read before" in str(analyze_llvm(missing))
    ended = ir.replace(
        "%v = load", "call void @llvm.lifetime.end.p0(i64 4, ptr %tmp)\n %v = load"
    )
    assert "outside its lifetime" in str(analyze_llvm(ended))


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ("%a = alloca float, i32 %n", "positive compile-time constant"),
        (
            "%p = getelementptr float, ptr %tmp, i32 %n\n store float %x, ptr %p",
            "compile-time constants",
        ),
        ("store volatile float %x, ptr %tmp", "Volatile"),
        ("store atomic float %x, ptr %tmp monotonic, align 4", "atomic"),
        ("call void @escape(ptr %tmp)", "escapes"),
        (
            "%p = getelementptr float, ptr %tmp, i32 1\n call void @escape(ptr %p)",
            "escapes",
        ),
        ("%v = load double, ptr %tmp", "does not match"),
        (
            "%p = getelementptr float, ptr %tmp, i32 2\n store float %x, ptr %p",
            "out of bounds",
        ),
        (
            "call void @llvm.memset.p0.i64(ptr %tmp, i8 0, i64 3, i1 false)",
            "whole elements",
        ),
    ],
)
def test_invalid_local_access(body, reason):
    ir = (
        _TRANSFERS
        + f"""
declare void @escape(ptr)
define float @test(float %x, i32 %n) noinline optnone {{
  %tmp = alloca [2 x float]
  {body}
  ret float %x
}}
"""
    )
    report = analyze_llvm(ir)
    assert not report.supported
    assert any(reason in issue.message for issue in report.diagnostics)
