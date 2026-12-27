"""LLVM importer validation and source compiler integration tests."""

import math
import operator
import shutil
import subprocess
import warnings

import pytest

from b_asic import (
    Comparison,
    Constant,
    Delay,
    LLVMArray,
    LLVMImportWarning,
    Select,
    SignalType,
    Simulation,
    UnsupportedLLVMError,
    c_to_sfg,
    cpp_to_sfg,
    llvm_file_to_sfg,
    llvm_to_sfg,
    rust_to_sfg,
)
from b_asic.boolean_operations import And, Not, NotAnd, NotOr, Or, Xor

pytest.importorskip("llvmlite.binding")


def test_arithmetic_and_argument_order():
    sfg = llvm_to_sfg("""
define float @arithmetic(float %x, float %y, float %unused) {
  %a = fadd float %x, 2.0
  %b = fsub float %a, %y
  %c = fmul float %b, %x
  %d = fdiv float %c, %y
  %e = fneg float %d
  ret float %e
}
""")
    assert sfg.input_count == 3
    assert sfg.output_count == 1
    assert sfg.evaluate(4.0, 2.0, 99.0) == -8.0
    assert sfg.name == "arithmetic"
    constants = sfg.find_by_type(Constant)
    assert constants
    assert all(isinstance(op.value, float) for op in constants)


@pytest.mark.parametrize("precision", ["float", "double"])
def test_constant_and_identity(precision):
    constant = llvm_to_sfg(f"define {precision} @constant() {{ ret {precision} 2.5 }}")
    assert constant.evaluate() == 2.5
    identity = llvm_to_sfg(
        f"define {precision} @identity({precision} %x) {{ ret {precision} %x }}"
    )
    assert identity.evaluate(-3.0) == -3.0


@pytest.mark.parametrize(("precision", "suffix"), [("float", "f32"), ("double", "f64")])
def test_math_intrinsics(precision, suffix):
    sfg = llvm_to_sfg(f"""
declare {precision} @llvm.sqrt.{suffix}({precision})
declare {precision} @llvm.fabs.{suffix}({precision})
define {precision} @math({precision} %x) {{
  %a = call {precision} @llvm.fabs.{suffix}({precision} %x)
  %b = call {precision} @llvm.sqrt.{suffix}({precision} %a)
  ret {precision} %b
}}
""")
    assert sfg.evaluate(-9.0) == 3.0


@pytest.mark.parametrize(("precision", "suffix"), [("float", "f32"), ("double", "f64")])
@pytest.mark.parametrize(
    ("intrinsic", "inputs", "expected"),
    [
        ("fma", (2.0, -3.0, 4.0), -2.0),
        ("fmuladd", (2.0, -3.0, 4.0), -2.0),
        ("copysign", (2.0, -0.0), -2.0),
        ("minnum", (2.0, -3.0), -3.0),
        ("maxnum", (2.0, -3.0), 2.0),
        ("minimum", (0.0, -0.0), -0.0),
        ("maximum", (-0.0, 0.0), 0.0),
    ],
)
def test_multi_operand_intrinsics(precision, suffix, intrinsic, inputs, expected):
    types = ", ".join([precision] * len(inputs))
    args = ", ".join(f"{precision} %x{i}" for i in range(len(inputs)))
    symbol = f"@llvm.{intrinsic}.{suffix}"
    graph = llvm_to_sfg(f"""
declare {precision} {symbol}({types})
define {precision} @kernel({args}) {{
  %result = call {precision} {symbol}({args})
  ret {precision} %result
}}
""")
    result = graph.evaluate(*inputs)
    assert result == expected
    assert math.copysign(1, result) == math.copysign(1, expected)
    if intrinsic in {"minimum", "maximum", "minnum", "maxnum"}:
        for operands in [(math.nan, 2.0), (2.0, math.nan)]:
            result = graph.evaluate(*operands)
            if intrinsic in {"minimum", "maximum"}:
                assert math.isnan(result)
            else:
                assert result == 2.0


@pytest.mark.parametrize("value", ["undef", "poison"])
def test_undefined_values_are_rejected(value):
    with (
        pytest.warns(LLVMImportWarning, match="Unsupported operand"),
        pytest.raises(UnsupportedLLVMError),
    ):
        llvm_to_sfg(f"define float @bad() {{ ret float {value} }}")


@pytest.mark.parametrize(
    "instruction",
    [
        "%v = frem float %x, 2.0",
        "%v = fptosi float %x to i32",
        "%v = freeze float %x",
    ],
)
def test_unsupported_instructions_even_when_unused(instruction):
    with (
        pytest.warns(LLVMImportWarning, match="Unsupported LLVM instruction"),
        pytest.raises(UnsupportedLLVMError),
    ):
        llvm_to_sfg(f"define float @bad(float %x) {{ {instruction}\n ret float %x }}")


def test_promote_static_alloca():
    graph = llvm_to_sfg("""
define float @identity(float %x) {
  %a = alloca float
  store float %x, ptr %a
  %v = load float, ptr %a
  ret float %v
}
""")
    assert graph.evaluate(3.0) == 3.0


def test_reports_all_unsupported_instructions():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", LLVMImportWarning)
        with pytest.raises(UnsupportedLLVMError):
            llvm_to_sfg("""
define i32 @bad(float %x) {
  %v = fptosi float %x to i32
  %w = mul i32 %v, 3
  ret i32 %w
}
""")
    assert len(caught) == 2
    assert all(issubclass(w.category, LLVMImportWarning) for w in caught)


@pytest.mark.parametrize(
    ("signature", "body"),
    [
        ("ptr %x", "ret float 0.0"),
        ("<vscale x 2 x float> %x", "ret float 0.0"),
        ("float %x, ...", "ret float %x"),
    ],
)
def test_unsupported_signature(signature, body):
    with pytest.warns(LLVMImportWarning), pytest.raises(UnsupportedLLVMError):
        llvm_to_sfg(f"define float @bad({signature}) {{ {body} }}")


@pytest.mark.parametrize("precision", ["i2", "i8", "i16", "i32", "i64", "i128"])
def test_integer_assignment_and_arithmetic(precision):
    constant = llvm_to_sfg(f"define {precision} @constant() {{ ret {precision} -1 }}")
    assert constant.evaluate() == -1
    assert constant.output(0).signal_type is SignalType.INTEGER
    assert type(constant.find_by_type(Constant)[0].value) is int
    graph = llvm_to_sfg(f"""
define {precision} @arithmetic({precision} %x, {precision} %y, {precision} %unused) {{
  %a = add {precision} %x, -1
  %b = sub {precision} %a, %y
  ret {precision} %b
}}
""")
    assert graph.evaluate(1, -1, 0) == 1
    assert graph.input_count == 3
    assert all(port.signal_type is SignalType.INTEGER for port in graph.inputs)
    assert graph.output(0).signal_type is SignalType.INTEGER


def test_large_integer_constant_is_exact():
    value = 2**60 + 3
    graph = llvm_to_sfg(f"define i64 @constant() {{ ret i64 {value} }}")
    assert graph.find_by_type(Constant)[0].value == value


def test_integer_select_and_phi():
    graph = llvm_to_sfg("""
define i32 @assign(i1 %condition, i32 %x) {
entry:
  %a = select i1 %condition, i32 %x, i32 -3
  br i1 %condition, label %yes, label %no
yes:
  %b = add i32 %a, 2
  br label %end
no:
  %c = sub i32 %a, 4
  br label %end
end:
  %value = phi i32 [ %b, %yes ], [ %c, %no ]
  ret i32 %value
}
""")
    assert graph.evaluate(True, 10) == 12
    assert graph.evaluate(False, 10) == -7
    assert graph.input(0).signal_type is SignalType.BOOLEAN
    assert graph.output(0).signal_type is SignalType.INTEGER


@pytest.mark.parametrize(
    "instruction",
    [
        "%v = mul i32 %x, 2",
        "%v = sdiv i32 %x, 2",
        "%v = udiv i32 %x, 2",
        "%v = srem i32 %x, 2",
        "%v = shl i32 %x, 1",
        "%v = sitofp i32 %x to float",
        "%v = zext i32 %x to i64",
        "%v = and i32 %x, 1",
        "%v = or i32 %x, 1",
        "%v = xor i32 %x, 1",
    ],
)
def test_other_integer_operations_are_rejected(instruction):
    with pytest.warns(LLVMImportWarning), pytest.raises(UnsupportedLLVMError):
        llvm_to_sfg(f"define i32 @bad(i32 %x) {{ {instruction}\n ret i32 %x }}")


@pytest.mark.parametrize("opcode", ["add", "sub"])
def test_boolean_arithmetic_is_rejected(opcode):
    with pytest.warns(LLVMImportWarning), pytest.raises(UnsupportedLLVMError):
        llvm_to_sfg(f"""
define i1 @bad(i1 %x) {{
  %v = {opcode} i1 %x, true
  ret i1 %v
}}
""")


def test_conditional_returns():
    graph = llvm_to_sfg("""
define float @branch(float %x, float %y) {
entry:
  %c = fcmp ogt float %x, %y
  br i1 %c, label %yes, label %no
yes:
  ret float %x
no:
  ret float %y
}
""")
    assert graph.evaluate(3.0, 2.0) == 3.0
    assert graph.evaluate(1.0, 2.0) == 2.0
    assert graph.find_by_type(Comparison)
    assert graph.find_by_type(Select)


@pytest.mark.parametrize(
    "predicate",
    [
        "false",
        "oeq",
        "ogt",
        "oge",
        "olt",
        "ole",
        "one",
        "ord",
        "ueq",
        "ugt",
        "uge",
        "ult",
        "ule",
        "une",
        "uno",
        "true",
    ],
)
@pytest.mark.parametrize(
    ("a", "b"),
    [
        (1.0, 2.0),
        (2.0, 1.0),
        (2.0, 2.0),
        (-0.0, 0.0),
        (float("inf"), float("inf")),
        (float("nan"), 1.0),
        (1.0, float("nan")),
        (float("nan"), float("nan")),
    ],
)
def test_floating_point_predicates(predicate, a, b):
    graph = llvm_to_sfg(f"""
define i1 @compare(double %a, double %b) {{
  %c = fcmp {predicate} double %a, %b
  ret i1 %c
}}
""")
    ordered = not (math.isnan(a) or math.isnan(b))
    if predicate in {"true", "false", "ord", "uno"}:
        expected = {"true": True, "false": False, "ord": ordered, "uno": not ordered}[
            predicate
        ]
    else:
        comparison = {
            "eq": operator.eq,
            "ne": operator.ne,
            "lt": operator.lt,
            "le": operator.le,
            "gt": operator.gt,
            "ge": operator.ge,
        }[predicate[1:]](a, b)
        expected = (
            (not ordered or comparison)
            if predicate[0] == "u"
            else (ordered and comparison)
        )
    assert bool(graph.evaluate(a, b)) is expected
    assert graph.output(0).signal_type is SignalType.BOOLEAN
    assert not graph.find_by_type(Select)


@pytest.mark.parametrize(
    ("opcode", "expected"),
    [
        ("and", [False, False, False, True]),
        ("or", [False, True, True, True]),
        ("xor", [False, True, True, False]),
    ],
)
def test_boolean_conditions(opcode, expected):
    graph = llvm_to_sfg(f"""
define i1 @logical(i1 %a, i1 %b) {{
  %c = {opcode} i1 %a, %b
  %r = select i1 %c, i1 true, i1 false
  ret i1 %r
}}
""")
    assert [
        bool(graph.evaluate(a, b))
        for a, b in [(False, False), (False, True), (True, False), (True, True)]
    ] == expected
    assert all(port.signal_type is SignalType.BOOLEAN for port in graph.inputs)
    gate = {"and": And, "or": Or, "xor": Xor}[opcode]
    assert len(graph.find_by_type(gate)) == 1
    assert not graph.find_by_type(Select)


@pytest.mark.parametrize(
    ("expr", "gate", "expected"),
    [
        ("select i1 %a, i1 true, i1 %b", Or, [False, True, True, True]),
        ("select i1 %a, i1 false, i1 %b", NotAnd, [False, True, False, False]),
        ("select i1 %a, i1 %b, i1 true", NotOr, [True, True, False, True]),
        ("select i1 %a, i1 %b, i1 false", And, [False, False, False, True]),
        ("select i1 %a, i1 false, i1 true", Not, [True, True, False, False]),
        ("xor i1 %a, true", Not, [True, True, False, False]),
    ],
)
def test_boolean_literals_lower_to_gates(expr, gate, expected):
    graph = llvm_to_sfg(f"""
define i1 @logical(i1 %a, i1 %b) noinline optnone {{
  %r = {expr}
  ret i1 %r
}}
""")
    assert len(graph.find_by_type(gate)) == 1
    assert not graph.find_by_type(Select)
    assert not graph.find_by_type(Constant)
    assert [
        graph.evaluate(a, b) for a in (False, True) for b in (False, True)
    ] == expected


def test_diamond_phi_and_non_topological_block_order():
    graph = llvm_to_sfg("""
define float @branch(float %x) {
entry:
  %c = fcmp ogt float %x, 0.0
  br i1 %c, label %yes, label %no
merge:
  %v = phi float [ %positive, %yes ], [ %negative, %no ]
  %result = fadd float %v, 1.0
  ret float %result
no:
  %negative = fsub float 0.0, %x
  br label %merge
yes:
  %positive = fmul float %x, 2.0
  br label %merge
}
""")
    assert graph.evaluate(3.0) == 7.0
    assert graph.evaluate(-3.0) == 4.0
    assert graph.evaluate(0.0) == 1.0


def test_nested_branches_and_multiple_returns():
    graph = llvm_to_sfg("""
define float @nested(float %x, float %y) {
entry:
  %a = fcmp ogt float %x, 0.0
  br i1 %a, label %positive, label %negative
positive:
  %b = fcmp ogt float %y, 0.0
  br i1 %b, label %both, label %one
both:
  %product = fmul float %x, %y
  ret float %product
one:
  %difference = fsub float %x, %y
  ret float %difference
negative:
  %sum = fadd float %x, %y
  ret float %sum
}
""")
    for x, y in [(2.0, 3.0), (2.0, -3.0), (-2.0, 3.0), (-2.0, -3.0)]:
        expected = (x * y if y > 0 else x - y) if x > 0 else x + y
        assert graph.evaluate(x, y) == expected


def test_conditional_global_state_retains_previous_value():
    graph = llvm_to_sfg(
        """
@history = global float 1.5
define float @accumulate(float %x) {
entry:
  %c = fcmp ogt float %x, 0.0
  br i1 %c, label %update, label %merge
update:
  %old = load float, ptr @history
  %next = fadd float %old, %x
  store float %next, ptr @history
  br label %merge
merge:
  %result = load float, ptr @history
  ret float %result
}
""",
        arrays={"@history": LLVMArray("state", 1, initial_values=[1.5])},
    )
    simulation = Simulation(graph, [[2.0, -1.0, 3.0, 0.0]])
    simulation.run()
    assert list(simulation.results["out0"]) == [3.5, 3.5, 6.5, 6.5]
    assert len(graph.find_by_type(Delay)) == 1
    assert graph.find_by_type(Select)


def test_successive_conditions_merge_state_in_program_order():
    graph = llvm_to_sfg(
        """
@s = global float 1.0
define float @update(float %x, float %y) {
entry:
  %a = fcmp ogt float %x, 0.0
  br i1 %a, label %add, label %next
add:
  %old = load float, ptr @s
  %sum = fadd float %old, %x
  store float %sum, ptr @s
  br label %next
next:
  %b = fcmp ogt float %y, 0.0
  br i1 %b, label %multiply, label %end
multiply:
  %current = load float, ptr @s
  %product = fmul float %current, %y
  store float %product, ptr @s
  br label %end
end:
  %result = load float, ptr @s
  ret float %result
}
""",
        arrays={"@s": LLVMArray("state", 1, initial_values=[1.0])},
    )
    simulation = Simulation(graph, [[2.0, -1.0, 1.0], [3.0, 4.0, -1.0]])
    assert [simulation.step()[0] for _ in range(3)] == [9.0, 36.0, 37.0]


def test_early_returns_merge_state_updates():
    graph = llvm_to_sfg(
        """
@s = global float 1.0
define float @update(float %x) {
entry:
  %c = fcmp ogt float %x, 0.0
  br i1 %c, label %yes, label %no
yes:
  store float %x, ptr @s
  ret float %x
no:
  %old = load float, ptr @s
  ret float %old
}
""",
        arrays={"@s": LLVMArray("state", 1, initial_values=[1.0])},
    )
    simulation = Simulation(graph, [[2.0, -1.0, 3.0]])
    assert [simulation.step()[0] for _ in range(3)] == [2.0, 2.0, 3.0]


@pytest.mark.parametrize("value", ["undef", "poison"])
def test_undefined_select_condition_rejected(value):
    with (
        pytest.warns(LLVMImportWarning, match="Unsupported operand"),
        pytest.raises(UnsupportedLLVMError),
    ):
        llvm_to_sfg(
            f"define float @bad(float %x) {{ %r = select i1 {value}, float %x, float 0.0\n ret float %r }}"
        )


def test_output_store_missing_on_one_path_rejected():
    with (
        pytest.warns(LLVMImportWarning, match="every return path"),
        pytest.raises(UnsupportedLLVMError),
    ):
        llvm_to_sfg(
            """
define void @bad(float %x, ptr %dst) {
entry:
  %c = fcmp ogt float %x, 0.0
  br i1 %c, label %write, label %end
write:
  store float %x, ptr %dst
  br label %end
end:
  ret void
}
""",
            arrays={"dst": LLVMArray("output", 1)},
        )


def test_phi_feedback_loop_rejected():
    with (
        pytest.warns(LLVMImportWarning, match="Cyclic control flow"),
        pytest.raises(UnsupportedLLVMError),
    ):
        llvm_to_sfg("""
define float @loop(float %x) {
entry:
  br label %body
body:
  %v = phi float [ %x, %entry ], [ %next, %body ]
  %next = fmul float %v, 0.5
  %c = fcmp ogt float %next, 1.0
  br i1 %c, label %body, label %end
end:
  ret float %next
}
""")


def test_unknown_call_rejected():
    with (
        pytest.warns(LLVMImportWarning, match="Unsupported LLVM instruction"),
        pytest.raises(UnsupportedLLVMError),
    ):
        llvm_to_sfg("""
declare float @external(float)
define float @caller(float %x) {
  %v = call float @external(float %x)
  ret float %v
}
""")


def test_selection_and_file(tmp_path):
    ir = """
define float @one(float %x) { ret float %x }
define float @two() { ret float 2.0 }
"""
    with pytest.raises(ValueError, match="Specify function_name"):
        llvm_to_sfg(ir)
    with pytest.raises(ValueError, match="No LLVM function definition"):
        llvm_to_sfg(ir, "absent")
    path = tmp_path / "module.ll"
    path.write_text(ir, encoding="utf-8")
    assert llvm_file_to_sfg(path, "two").evaluate() == 2.0


def test_invalid_ir():
    with pytest.raises(ValueError, match="Cannot parse LLVM IR"):
        llvm_to_sfg("invalid llvm assembly")
    with pytest.raises(ValueError, match="Invalid LLVM IR"):
        llvm_to_sfg("define float @bad() { entry: br label %entry }")


@pytest.fixture
def clang():
    compiler = shutil.which("clang")
    if compiler is None:
        pytest.skip("Clang is not installed")
    return compiler


def test_c_integer_gate_and_mixed_precision(tmp_path, clang):
    path = tmp_path / "gate.c"
    path.write_text(
        "float gate(int mode, float x) { return mode == 2 ? 0.1 * x + 1.0 : -x; }",
        encoding="utf-8",
    )
    graph = c_to_sfg(path, clang=clang)
    assert graph.evaluate(2, 3.0) == 1.3
    assert graph.evaluate(-1, 3.0) == -3.0


def test_c_loop_and_compile_time_branch(tmp_path, clang):
    path = tmp_path / "constant loop.c"
    path.write_text(
        """
float kernel(float x, float y) {
    float result = x;
    for (int i = 0; i < 4; ++i) {
        if (i % 2 == 0) result = result * y;
        else result = result + x;
    }
    return result;
}
""",
        encoding="utf-8",
    )
    sfg = c_to_sfg(path, "kernel", clang=clang)
    assert sfg.evaluate(2.0, 3.0) == 26.0


@pytest.mark.parametrize("predicate", ["<", "<=", ">", ">=", "==", "!="])
def test_c_runtime_if(tmp_path, clang, predicate):
    path = tmp_path / "conditional.c"
    path.write_text(
        f"""
float kernel(float x, float y) {{
    float result = x + 1.0f;
    if (x {predicate} y) result = x * 2.0f;
    return result;
}}
""",
        encoding="utf-8",
    )
    graph = c_to_sfg(path, clang=clang)
    compare = {
        "<": operator.lt,
        "<=": operator.le,
        ">": operator.gt,
        ">=": operator.ge,
        "==": operator.eq,
        "!=": operator.ne,
    }[predicate]
    for x, y in [(1.0, 2.0), (2.0, 1.0), (2.0, 2.0), (1.0, float("nan"))]:
        assert graph.evaluate(x, y) == (2 * x if compare(x, y) else x + 1)
    assert graph.find_by_type(Comparison)
    assert graph.find_by_type(Select)


@pytest.mark.parametrize("local", [False, True])
def test_c_conditional_static_or_global_delay(tmp_path, clang, local):
    path = tmp_path / "conditional_state.c"
    declaration = "static float history = 1.5f;" if local else ""
    global_declaration = "" if local else "float history = 1.5f;"
    path.write_text(
        f"""
{global_declaration}
float kernel(float x) {{
    {declaration}
    if (x > 0.0f) history += x;
    return history;
}}
""",
        encoding="utf-8",
    )
    state_name = "@kernel.history" if local else "@history"
    graph = c_to_sfg(
        path,
        clang=clang,
        arrays={state_name: LLVMArray("state", 1, initial_values=[1.5])},
    )
    simulation = Simulation(graph, [[2.0, -1.0, 3.0, 0.0]])
    simulation.run()
    assert list(simulation.results["out0"]) == [3.5, 3.5, 6.5, 6.5]
    assert len(graph.find_by_type(Delay)) == 1


def test_cpp_constexpr_template_and_if_constexpr(tmp_path, clang):
    path = tmp_path / "constexpr.cpp"
    path.write_text(
        """
constexpr float gain(int n) { return n == 0 ? 1.0f : 2.0f * gain(n - 1); }
template<bool Scale> float transform(float x) {
    constexpr float scale = gain(3);
    if constexpr (Scale) return x * scale;
    else return x;
}
extern "C" float kernel(float x) { return transform<true>(x) + 1.0f; }
""",
        encoding="utf-8",
    )
    assert cpp_to_sfg(path, "kernel", clang=clang).evaluate(2.0) == 17.0
    assert c_to_sfg(path, "kernel", clang=clang).evaluate(2.0) == 17.0


def test_runtime_loop_rejected(tmp_path, clang):
    path = tmp_path / "dynamic.c"
    path.write_text(
        """
float kernel(float x) {
    while (x > 1.0f) x = x / 2.0f;
    return x;
}
""",
        encoding="utf-8",
    )
    with pytest.warns(LLVMImportWarning), pytest.raises(UnsupportedLLVMError):
        c_to_sfg(path, "kernel", clang=clang)


def test_compiler_failure(tmp_path, clang):
    path = tmp_path / "invalid.c"
    path.write_text("this is invalid C", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Clang failed"):
        c_to_sfg(path, clang=clang)


def test_rust_library_to_sfg(tmp_path):
    compiler = shutil.which("rustc")
    if compiler is None:
        pytest.skip("rustc is not installed")
    path = tmp_path / "rust kernels.rs"
    path.write_text(
        """
#[no_mangle]
pub extern "C" fn kernel(x: f32, gain: f32) -> f32 { x * gain + 1.0 }
#[no_mangle]
pub extern "C" fn other(x: f32) -> f32 { -x }
""",
        encoding="utf-8",
    )
    graph = rust_to_sfg(path, "kernel", rustc=compiler, extra_args=["--edition=2021"])
    assert graph.evaluate(2.0, 3.0) == 7.0


def test_compiler_diagnostics_and_arguments(tmp_path, monkeypatch):
    path = tmp_path / "source.cpp"
    path.touch()
    commands = []

    def compile_ir(command, **kwargs):
        commands.append(command)
        from pathlib import Path

        Path(command[command.index("-o") + 1]).write_text(
            "define float @kernel(float %x) { ret float %x }", encoding="utf-8"
        )
        return subprocess.CompletedProcess(command, 0, "", "compiler warning")

    monkeypatch.setattr(subprocess, "run", compile_ir)
    with pytest.warns(LLVMImportWarning, match="compiler warning"):
        sfg = cpp_to_sfg(path, clang="custom-clang", extra_args=["-DCOUNT=4"])
    assert sfg.evaluate(5.0) == 5.0
    assert commands[0][0] == "custom-clang"
    assert "-DCOUNT=4" in commands[0]
    assert "-funroll-loops" in commands[0]
    assert "-ffp-contract=off" in commands[0]
