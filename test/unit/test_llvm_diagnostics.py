"""LLVM analysis, source provenance and compiler output preservation."""

import shutil
import warnings

import pytest

from b_asic import (
    LLVMAnalysis,
    LLVMArray,
    LLVMImportWarning,
    UnsupportedLLVMError,
    analyze_llvm,
    c_to_sfg,
    cpp_to_sfg,
    list_llvm_functions,
    llvm_file_to_sfg,
    llvm_to_sfg,
    rust_to_sfg,
)

binding = pytest.importorskip("llvmlite.binding")


def test_definitions_and_analysis_without_build(monkeypatch):
    from b_asic.llvm import _importer

    def unexpected_build(*args):
        pytest.fail("Analysis must not expand the plan into a graph")

    monkeypatch.setattr(_importer, "_build", unexpected_build)
    ir = """
declare float @external(float)
define float @gain(float %x, float %g) {
  %product = fmul float %x, %g
  ret float %product
}
define void @other() { ret void }
"""
    assert list_llvm_functions(ir) == {
        "gain": "float (float, float)",
        "other": "void ()",
    }
    with pytest.raises(ValueError, match="Specify function_name"):
        analyze_llvm(ir)
    with pytest.raises(ValueError, match="gain"):
        analyze_llvm(ir, "missing")
    report = analyze_llvm(ir, "gain")
    assert isinstance(report, LLVMAnalysis)
    assert report.supported
    assert report.functions == list_llvm_functions(ir)
    assert report.instruction_count == 2
    assert report.basic_block_count == 1
    assert [port.name for port in report.inputs] == ["x", "g"]
    assert report.outputs[0].name == "result"
    assert report.estimated_graph_size == 4
    assert report.llvm_version == ".".join(map(str, binding.llvm_version_info))
    assert report.compiler_version is None
    assert not report.source_locations
    assert "Function: gain" in str(report)
    assert "Estimated graph size" in str(report)


def test_analysis_reports_inferred_and_explicit_ports():
    ir = """
@s = global [2 x float] [float 3.0, float 4.0]
define float @kernel(ptr %x, float %gain, ptr %dst) {
  %p = getelementptr float, ptr %x, i64 7
  %a = load float, ptr %p
  %old = load float, ptr @s
  %v = fmul float %a, %gain
  store float %v, ptr @s
  %q = getelementptr float, ptr %dst, i64 2
  store float %old, ptr %q
  ret float %v
}
"""
    arrays = {"dst": LLVMArray("output", 4, interface="stream")}
    report = analyze_llvm(ir, arrays=arrays, infer_arrays=True)
    assert report.supported
    assert report.inferred_arrays == {
        "x": LLVMArray("input", 8),
        "@s": LLVMArray("state", 2, initial_values=[3, 4]),
    }
    assert report.arrays == {**arrays, **report.inferred_arrays}
    assert [port.count for port in report.inputs] == [8, 1]
    assert [port.interface for port in report.outputs] == ["scalar", "stream"]
    assert report.outputs[1].indices == (2,)
    assert report.state[0].indices == (0,)
    assert report.state[0].interface == "delays"
    assert "Persistent state:" in str(report)
    assert "float[8]  memory (inferred)" in str(report)
    graph = llvm_to_sfg(ir, arrays=report.arrays)
    assert graph.input_count == sum(port.count for port in report.inputs)
    assert graph.output_count == sum(port.count for port in report.outputs)


def test_diagnostics_and_exception_agree():
    ir = """
define i32 @unsupported(i32 %x, i32 %y) {
entry:
  %a = mul i32 %x, %y
  %b = mul i32 %a, %x
  %c = sdiv i32 %b, %y
  ret i32 %c
}
"""
    with warnings.catch_warnings():
        warnings.simplefilter("error", LLVMImportWarning)
        report = analyze_llvm(ir)
    assert not report.supported
    assert report.unsupported_instructions == {"mul": 2, "sdiv": 1}
    assert report.diagnostics[0].block == "entry"
    assert report.diagnostics[0].instruction.startswith("%a = mul")
    assert len(report.suggestions) == 1
    assert "Unsupported instructions:" in str(report)
    with (
        pytest.warns(LLVMImportWarning) as caught,
        pytest.raises(UnsupportedLLVMError) as error,
    ):
        llvm_to_sfg(ir)
    assert len(caught) == 3
    assert error.value.report == report


def test_bad_access_is_counted_once():
    report = analyze_llvm("""
define <2 x half> @vector(<2 x half> %x) {
  %a = fadd <2 x half> %x, %x
  ret <2 x half> %a
}
""")
    assert len(report.diagnostics) > 1
    assert report.unsupported_instructions == {"fadd": 1, "ret": 1}


def test_loop_diagnostics():
    report = analyze_llvm("""
define float @loop(float %x, float %limit) {
entry:
  br label %body
body:
  %v = phi float [ %x, %entry ], [ %next, %body ]
  %next = fmul float %v, 0.5
  %c = fcmp ogt float %next, %limit
  br i1 %c, label %body, label %end
end:
  ret float %next
}
""")
    assert not report.supported
    assert any(
        "body" in hint and "limit" in hint and "trip count" in hint
        for hint in report.suggestions
    )


@pytest.mark.parametrize("frontend", [c_to_sfg, cpp_to_sfg])
def test_save_and_map_compiled_ir(tmp_path, frontend):
    compiler = shutil.which("clang")
    if not compiler:
        pytest.skip("Clang is not installed")
    source = tmp_path / ("kernel.c" if frontend is c_to_sfg else "kernel.cpp")
    prefix = "" if frontend is c_to_sfg else 'extern "C" '
    source.write_text(
        f"{prefix}float first(float x) {{ return -x; }}\n"
        f"{prefix}float kernel(float x, float y) {{\n"
        "  return x * y;\n}\n"
        f"{prefix}int bad(int x, int y) {{\n"
        "  return x * y;\n}\n",
        encoding="utf-8",
    )
    output = tmp_path / "saved.ll"
    locations = {}
    graph = frontend(
        source, "kernel", clang=compiler, save_ir=output, source_map=locations
    )
    assert graph.evaluate(3, 4) == 12
    assert locations
    for op_id, location in locations.items():
        assert graph.find_by_id(op_id) is not None
        assert location.file.endswith(source.name)
        assert location.line == 3
    ir = output.read_text(encoding="utf-8")
    report = analyze_llvm(ir, "kernel")
    assert "clang" in report.compiler_version.lower()
    assert report.source_locations[0].line == 3
    saved_map = {}
    llvm_file_to_sfg(output, "kernel", source_map=saved_map)
    assert saved_map == locations
    failed = tmp_path / "failed.ll"
    with (
        pytest.warns(LLVMImportWarning, match=r"kernel\.c(pp)?:6"),
        pytest.raises(UnsupportedLLVMError) as exc,
    ):
        frontend(source, "bad", clang=compiler, save_ir=failed)
    assert failed.is_file()
    assert exc.value.report.diagnostics[0].location.line == 6
    assert "bad" in list_llvm_functions(failed.read_text(encoding="utf-8"))


def test_save_rust_ir(tmp_path):
    compiler = shutil.which("rustc")
    if not compiler:
        pytest.skip("rustc is not installed")
    source = tmp_path / "kernel.rs"
    source.write_text(
        '#[no_mangle]\npub extern "C" fn kernel(x: f32) -> f32 { -x }', encoding="utf-8"
    )
    output = tmp_path / "kernel.ll"
    graph = rust_to_sfg(source, "kernel", rustc=compiler, save_ir=output)
    assert graph.evaluate(2) == -2
    report = analyze_llvm(output.read_text(encoding="utf-8"), "kernel")
    assert "rustc" in report.compiler_version.lower()


def test_invalid_module_is_not_an_analysis():
    with pytest.raises(ValueError, match="LLVM reader"):
        analyze_llvm("invalid IR")
    with pytest.raises(ValueError, match="Invalid LLVM IR"):
        list_llvm_functions("define void @bad() { entry: br label %entry }")


def test_large_interface_is_not_expanded():
    report = analyze_llvm(
        "define float @read(ptr %p) { %v = load float, ptr %p\n ret float %v }",
        arrays={"p": LLVMArray("input", 1_000_000)},
    )
    assert len(report.inputs) == 1
    assert report.estimated_graph_size == 1_000_001


def test_unroll_disabled_by_metadata():
    report = analyze_llvm("""
define i32 @loop(i32 %n) {
entry:
  br label %body
body:
  %i = phi i32 [0, %entry], [%next, %body]
  %next = add i32 %i, 1
  %done = icmp eq i32 %next, %n
  br i1 %done, label %end, label %body, !llvm.loop !0
end:
  ret i32 %next
}
!0 = distinct !{!0, !1}
!1 = !{!"llvm.loop.unroll.disable"}
""")
    assert not report.supported
    assert "metadata disables unrolling" in str(report)


def test_direct_ir_line_table_and_unnamed_operation():
    ir = """
source_filename = "demo.c"
define float @scale(float %x, ptr %out) !dbg !4 {
  %1 = fmul float %x, 2.0, !dbg !7
  store float %1, ptr %out, !dbg !8
  ret float %1, !dbg !9
}
!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2}
!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, producer: "test compiler 1.2", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly)
!1 = !DIFile(filename: "demo.c", directory: "/src")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!4 = distinct !DISubprogram(name: "scale", scope: !1, file: !1, line: 1, type: !5, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0)
!5 = !DISubroutineType(types: !6)
!6 = !{}
!7 = !DILocation(line: 2, column: 7, scope: !4)
!8 = !DILocation(line: 3, column: 3, scope: !4)
!9 = !DILocation(line: 4, column: 3, scope: !4)
"""
    report = analyze_llvm(ir, infer_arrays=True)
    assert report.compiler_version == "test compiler 1.2"
    assert "fmul" in report.instructions[0]
    assert str(report.source_locations[0]) == "/src/demo.c:2:7"
    locations = {}
    graph = llvm_to_sfg(ir, infer_arrays=True, source_map=locations)
    assert locations[graph.output_operations[0].graph_id].line == 4
    assert locations[graph.output_operations[1].graph_id].line == 3
    assert any(location.line == 2 for location in locations.values())
    llvm_to_sfg("define float @f(float %x) { ret float %x }", source_map=locations)
    assert locations == {}
