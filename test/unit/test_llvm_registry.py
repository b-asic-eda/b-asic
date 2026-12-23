"""Contract between LLVM instruction planning, inspection and graph construction."""

import pytest

from b_asic import (
    LLVMImportWarning,
    Multiplication,
    UnsupportedLLVMError,
    analyze_llvm,
    llvm_to_sfg,
)
from b_asic.llvm._instructions import (
    INSTRUCTIONS,
    Instruction,
    _operation,
)

pytest.importorskip("llvmlite.binding")


@pytest.mark.parametrize(
    ("typ", "inputs", "expected"),
    [
        ("float", (3, -4), -12),
        ("<2 x float>", (3, -4, 5, 6), [15, -24]),
    ],
)
def test_one_registration_enables_validation_and_lowering(
    monkeypatch, typ, inputs, expected
):
    ir = f"""
define {typ} @product({typ} %x, {typ} %y) {{
  %v = fmul {typ} %x, %y
  ret {typ} %v
}}
"""
    # Register a narrower type rule without touching the planner or builder.
    monkeypatch.delitem(INSTRUCTIONS, "fmul")
    assert analyze_llvm(ir).unsupported_instructions == {"fmul": 1}
    monkeypatch.setitem(
        INSTRUCTIONS,
        "fmul",
        _operation(Multiplication, lambda lane: lane == "float"),
    )
    assert analyze_llvm(ir).supported
    assert llvm_to_sfg(ir).evaluate(*inputs) == expected
    wider = ir.replace("float", "double")
    assert analyze_llvm(wider).unsupported_instructions == {"fmul": 1}


def test_unregistered_instruction_is_rejected_consistently(monkeypatch):
    ir = """
define float @sum(float %x, float %y) {
  %v = fadd float %x, %y
  ret float %v
}
"""
    monkeypatch.delitem(INSTRUCTIONS, "fadd")
    report = analyze_llvm(ir)
    assert report.unsupported_instructions == {"fadd": 1}
    with (
        pytest.warns(LLVMImportWarning, match="fadd"),
        pytest.raises(UnsupportedLLVMError) as error,
    ):
        llvm_to_sfg(ir)
    assert error.value.report == report


def test_lowering_only_runs_for_the_chosen_valid_plan(monkeypatch):
    original = INSTRUCTIONS["fneg"]
    calls = []

    def prepare(check, inst, args):
        emit = original.prepare(check, inst, args)

        def lower(graph):
            calls.append(inst.name)
            return emit(graph)

        return lower

    monkeypatch.setitem(INSTRUCTIONS, "fneg", Instruction(prepare))
    ir = """
define float @negate(float %x) {
  %v = fneg float %x
  ret float %v
}
"""
    assert analyze_llvm(ir).supported
    bad = ir.replace("ret float %v", "%r = frem float %v, %x\n  ret float %r")
    with (
        pytest.warns(LLVMImportWarning, match="frem"),
        pytest.raises(UnsupportedLLVMError),
    ):
        llvm_to_sfg(bad)
    assert not calls
    assert llvm_to_sfg(ir).evaluate(2.0) == -2.0
    assert calls == ["v"]


def test_missing_lowering_is_a_handler_error(monkeypatch):
    monkeypatch.setitem(INSTRUCTIONS, "ret", Instruction(lambda *_: None))
    with pytest.raises(TypeError, match="Handler for ret did not provide a lowering"):
        analyze_llvm("define void @empty() { ret void }")
