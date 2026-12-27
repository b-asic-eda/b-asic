"""LLVM normalization, static wiring, and block memory assignments."""

import operator
import struct

import pytest

from b_asic import (
    LLVMArray,
    LLVMImportWarning,
    SignalType,
    Simulation,
    UnsupportedLLVMError,
    llvm_to_sfg,
)

pytest.importorskip("llvmlite.binding")


@pytest.mark.parametrize(
    "predicate", ["eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge"]
)
@pytest.mark.parametrize(
    ("width", "attrs"), [(1, ""), (1, "noinline optnone"), (8, ""), (32, "")]
)
def test_icmp(predicate, width, attrs):
    graph = llvm_to_sfg(f"""
define i1 @cmp(i{width} %a, i{width} %b) {attrs} {{
  %v = icmp {predicate} i{width} %a, %b
  ret i1 %v
}}
""")
    assert graph.output(0).signal_type is SignalType.BOOLEAN
    if width == 1:
        assert set(graph.validate_signal_types().values()) == {SignalType.BOOLEAN}
        # LLVM may split the comparison into multiple logical instructions.
        # When preserved, it needs just two inputs, one gate and one output.
        if attrs:
            assert len(graph.operations) == 4
    inputs = [False, True] if width == 1 else [-128, -1, 0, 1, 127]

    def interpret(n):
        if predicate.startswith("u"):
            return n % (1 << width)
        return -int(n) if width == 1 else n

    for a in inputs:
        for b in inputs:
            expected = getattr(operator, predicate[-2:])(interpret(a), interpret(b))
            assert bool(graph.evaluate(a, b)) is expected


def test_fp_casts_are_wires():
    graph = llvm_to_sfg("""
define double @cast(double %x) {
  %a = fptrunc double %x to float
  %b = fpext float %a to double
  ret double %b
}
""")
    value = 1.0 + 2**-40
    assert graph.evaluate(value) == value
    assert len(graph.operations) == 2
    constant = llvm_to_sfg("""
define float @cast_constant() {
  %v = fptrunc double 1.100000e+00 to float
  ret float %v
}
""")
    assert constant.evaluate() == 1.1


def test_constant_index_propagation():
    graph = llvm_to_sfg("""
define float @fixed(<2 x float> %v) {
  %index = sub i32 3, 2
  %x = extractelement <2 x float> %v, i32 %index
  ret float %x
}
""")
    assert graph.evaluate(3.0, 7.0) == 7.0


@pytest.mark.parametrize("attrs", ["", "noinline optnone"])
def test_switch_shared_destination_phi_default_and_state(attrs):
    graph = llvm_to_sfg(
        """
define i32 @dispatch(i32 %mode, ptr %state) ATTRS {
entry:
  switch i32 %mode, label %fallback [
    i32 -2, label %write
    i32 1, label %write
    i32 3, label %skip
  ]
write:
  store float 4.0, ptr %state
  br label %exit
skip:
  br label %exit
fallback:
  store float 9.0, ptr %state
  br label %exit
exit:
  %result = phi i32 [1, %write], [2, %skip], [3, %fallback]
  ret i32 %result
}
""".replace("ATTRS", attrs),
        arrays={"state": LLVMArray("inout", 1)},
    )
    for mode, expected in [(-2, [1, 4]), (1, [1, 4]), (3, [2, 7]), (0, [3, 9])]:
        assert graph.evaluate(mode, 7.0) == expected


def test_nested_aggregate_assignment():
    graph = llvm_to_sfg("""
define {double, i32} @pair({i32, [2 x double]} %x, double %y) {
  %a = insertvalue {i32, [2 x double]} %x, double %y, 1, 0
  %b = extractvalue {i32, [2 x double]} %a, 1, 0
  %c = extractvalue {i32, [2 x double]} %a, 0
  %d = insertvalue {double, i32} poison, double %b, 0
  %e = insertvalue {double, i32} %d, i32 %c, 1
  ret {double, i32} %e
}
""")
    assert graph.evaluate(3, 5.0, 6.0, 7.0) == [7.0, 3]
    assert len(graph.operations) == 4  # Two connected inputs and two outputs.


def test_vector_static_permutation():
    graph = llvm_to_sfg("""
define <4 x float> @permute(<2 x float> %x, float %y) {
  %a = insertelement <2 x float> undef, float %y, i32 1
  %b = shufflevector <2 x float> %x, <2 x float> %a, <4 x i32> <i32 3, i32 1, i32 0, i32 3>
  %c = extractelement <4 x float> %b, i32 0
  %d = insertelement <4 x float> %b, float %c, i32 2
  ret <4 x float> %d
}
""")
    assert graph.evaluate(2.0, 4.0, 6.0) == [6.0, 4.0, 6.0, 6.0]
    assert len(graph.operations) == 6  # Two connected inputs and four outputs.


def test_vector_memory_and_constants():
    graph = llvm_to_sfg(
        """
define void @permute(ptr %src, ptr %dst) {
  %a = load <2 x double>, ptr %src
  %b = shufflevector <2 x double> %a, <2 x double> <double 3.0, double 4.0>, <3 x i32> <i32 1, i32 3, i32 0>
  store <3 x double> %b, ptr %dst
  ret void
}
""",
        infer_arrays=True,
    )
    assert graph.evaluate(1.0, 2.0) == [2.0, 4.0, 1.0]


def test_aggregate_memory_and_constants():
    graph = llvm_to_sfg(
        """
define void @pair(ptr %src, ptr %dst) {
  %v = load [2 x float], ptr %src
  %x = extractvalue [2 x float] %v, 0
  %r = insertvalue [2 x float] [float 3.0, float 4.0], float %x, 1
  store [2 x float] %r, ptr %dst
  ret void
}
""",
        infer_arrays=True,
    )
    assert graph.evaluate(1.0, 2.0) == [3.0, 1.0]


def test_always_inline_and_unroll_direct_ir():
    graph = llvm_to_sfg(
        """
define internal float @step(float %x) alwaysinline {
  %y = fadd float %x, 2.0
  ret float %y
}
define float @kernel(float %x) {
entry:
  br label %body
body:
  %i = phi i32 [0, %entry], [%next, %body]
  %a = phi float [%x, %entry], [%b, %body]
  %b = call float @step(float %a)
  %next = add nuw nsw i32 %i, 1
  %done = icmp eq i32 %next, 4
  br i1 %done, label %exit, label %body
exit:
  ret float %b
}
""",
        "kernel",
    )
    assert graph.evaluate(5.0) == 13.0


def test_shuffle_discarded_poison_and_splat():
    graph = llvm_to_sfg("""
define <2 x float> @splat(float %x) {
  %v = insertelement <2 x float> poison, float %x, i32 0
  %w = shufflevector <2 x float> %v, <2 x float> poison, <2 x i32> zeroinitializer
  ret <2 x float> %w
}
""")
    assert graph.evaluate(4.0) == [4.0, 4.0]


def test_poison_lane_cannot_escape():
    with pytest.warns(LLVMImportWarning), pytest.raises(UnsupportedLLVMError):
        llvm_to_sfg("""
define <2 x float> @bad(float %x) {
  %v = insertelement <2 x float> poison, float %x, i32 0
  ret <2 x float> %v
}
""")


@pytest.mark.parametrize(
    "instruction",
    [
        "extractelement <2 x float> %x, i32 %i",
        "extractelement <2 x float> %x, i32 2",
        "extractelement <2 x float> poison, i32 0",
        "extractvalue {float, i32} undef, 0",
    ],
)
def test_invalid_extract(instruction):
    with pytest.warns(LLVMImportWarning), pytest.raises(UnsupportedLLVMError):
        llvm_to_sfg(
            f"define float @bad(<2 x float> %x, i32 %i) {{ %r = {instruction}\n ret float %r }}"
        )


_MEM = """
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
"""


def test_memory_intrinsics_forward_stores_and_infer_width():
    graph = llvm_to_sfg(
        _MEM
        + """
define double @copy(ptr %src, ptr %dst) {
  %p = getelementptr double, ptr %src, i64 1
  call void @llvm.memcpy.p0.p0.i64(ptr %dst, ptr %p, i64 16, i1 false)
  %v = load double, ptr %dst
  call void @llvm.memset.p0.i64(ptr %dst, i8 1, i64 8, i1 false)
  ret double %v
}
""",
        arrays={"dst": LLVMArray("output", 2, element_type="double")},
        infer_arrays=True,
    )
    pattern = struct.unpack("d", b"\x01" * 8)[0]
    assert graph.evaluate(1.0, 2.0, 3.0) == [2.0, pattern, 3.0]


def test_memory_intrinsics_state():
    graph = llvm_to_sfg(
        _MEM
        + """
define void @copy(ptr %src, ptr %history, ptr %out) {
  call void @llvm.memcpy.p0.p0.i64(ptr %out, ptr %history, i64 8, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr %history, ptr %src, i64 8, i1 false)
  call void @llvm.memset.p0.i64(ptr %history, i8 0, i64 4, i1 false)
  ret void
}
""",
        arrays={"history": LLVMArray("state", 2, initial_values=[1, 2])},
        infer_arrays=True,
    )
    sim = Simulation(graph, [[3.0, 4.0], [5.0, 6.0]])
    assert sim.step() == [1, 2]
    assert sim.step() == [0, 5]


def test_copy_read_before_write():
    with (
        pytest.warns(LLVMImportWarning, match="read before"),
        pytest.raises(UnsupportedLLVMError),
    ):
        llvm_to_sfg(
            _MEM
            + """
define void @bad(ptr %src, ptr %dst) {
  call void @llvm.memcpy.p0.p0.i64(ptr %dst, ptr %src, i64 4, i1 false)
  ret void
}
""",
            arrays={"src": LLVMArray("output", 1), "dst": LLVMArray("output", 1)},
        )


def test_copy_no_type_evidence():
    with pytest.warns(LLVMImportWarning), pytest.raises(UnsupportedLLVMError):
        llvm_to_sfg(
            _MEM
            + """
define void @bad(ptr %src, ptr %dst) {
  call void @llvm.memcpy.p0.p0.i64(ptr %dst, ptr %src, i64 8, i1 false)
  ret void
}
""",
            infer_arrays=True,
        )


def test_copy_overlapping_ranges():
    with (
        pytest.warns(LLVMImportWarning, match="Overlapping"),
        pytest.raises(UnsupportedLLVMError),
    ):
        llvm_to_sfg(
            _MEM
            + """
define void @bad(ptr %buf) {
  %dst = getelementptr float, ptr %buf, i64 1
  call void @llvm.memcpy.p0.p0.i64(ptr %dst, ptr %buf, i64 8, i1 false)
  ret void
}
""",
            arrays={"buf": LLVMArray("inout", 3)},
        )


@pytest.mark.parametrize(
    "body",
    [
        "call void @llvm.memcpy.p0.p0.i64(ptr %dst, ptr %src, i64 %n, i1 false)",
        "call void @llvm.memcpy.p0.p0.i64(ptr %dst, ptr %src, i64 12, i1 false)",
        "call void @llvm.memcpy.p0.p0.i64(ptr %dst, ptr %src, i64 4, i1 true)",
        "call void @llvm.memset.p0.i64(ptr %dst, i8 0, i64 3, i1 false)",
        "call void @llvm.memset.p0.i64(ptr %dst, i8 %byte, i64 4, i1 false)",
        "call void @llvm.memcpy.p0.p0.i64(ptr %src, ptr %dst, i64 4, i1 false)",
    ],
)
def test_unsupported_transfers(body):
    with pytest.warns(LLVMImportWarning), pytest.raises(UnsupportedLLVMError):
        llvm_to_sfg(
            _MEM
            + f"""
define void @bad(ptr %src, ptr %dst, i64 %n, i8 %byte) {{
  {body}
  ret void
}}
""",
            arrays={"src": LLVMArray("input", 2), "dst": LLVMArray("output", 2)},
        )


def test_normalization_preserves_mapped_global():
    graph = llvm_to_sfg(
        """
@table = constant [2 x float] [float 3.0, float 4.0]
define float @read() {
  %v = load float, ptr getelementptr ([2 x float], ptr @table, i64 0, i64 1)
  ret float %v
}
""",
        arrays={"@table": LLVMArray("input", 2)},
    )
    assert graph.evaluate(7.0, 8.0) == 8.0
