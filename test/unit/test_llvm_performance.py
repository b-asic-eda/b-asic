"""Check work sharing without machine-dependent timing thresholds."""

from types import SimpleNamespace

import pytest

from b_asic import LLVMArray, analyze_llvm, llvm_to_sfg
from b_asic.llvm._importer import _module, _plan
from b_asic.llvm._ir import _IR
from b_asic.llvm._state import _Flow

pytest.importorskip("llvmlite.binding")


_INDEXED = """
@coeff = constant [2 x float] [float 3.0, float 4.0]
define float @kernel(ptr %x) noinline optnone {
  %p = getelementptr [2 x [2 x float]], ptr %x, i64 0, i64 1, i64 1
  %a = load float, ptr %p
  %b = load float, ptr getelementptr ([2 x float], ptr @coeff, i64 0, i64 1)
  %r = fmul float %a, %b
  ret float %r
}
"""


def test_snapshot_shares_operands_types_and_decoded_addresses():
    with _module(_INDEXED) as module:
        ir = _IR(module.get_function("kernel"))
        plan = _plan(ir, {}, True, frozenset())
        assert not plan.issues
        gep, a, b, mul, ret = ir.instructions[plan.blocks[0]]
        assert gep.operands[0] is ir.arguments[0]
        assert a.operands[0] is gep
        assert mul.operands == (a, b)
        assert ret.operands[0] is mul
        assert a.type is b.type is mul.type
        # One instruction and one folded expression, reused by inference,
        # its access probe, and validation against the inferred bounds.
        info = ir.gep.cache_info()
        assert info.misses == 2
        assert info.hits >= 4
        assert plan.memory.arrays["x"].shape == (2, 2)
    assert llvm_to_sfg(_INDEXED, infer_arrays=True).evaluate(1, 2, 3, 5) == 20


def test_inference_does_not_cache_bounds_from_a_probe():
    options = {"arrays": {"x": LLVMArray("input", 3)}, "infer_arrays": True}
    assert not analyze_llvm(_INDEXED, **options).supported
    assert analyze_llvm(_INDEXED, infer_arrays=True).supported


def test_sparse_joins_only_visit_changed_addresses():
    # Repeated diamonds must not scan the 4096 original writes or extend
    # the lookup chain by one level per diamond.
    ir = SimpleNamespace(successors={})
    flow = _Flow(ir)
    merged = []

    def combine(address, values):
        merged.append(address)
        return max(values)

    count = 64
    for i in range(count):
        ir.successors[i] = (i + 1, f"arm{i}")
        ir.successors[f"arm{i}"] = (i + 1,)
    ir.successors[count] = ()
    root = flow.enter(0, [], combine)
    root.changes.update(dict.fromkeys(range(4096), 1))
    for i in range(count):
        arm = flow.enter(f"arm{i}", [i], combine)
        assert not arm.changes
        arm.changes[i] = 2
        joined = flow.enter(i + 1, [i, f"arm{i}"], combine)
        assert joined.depth == 0
    result = flow.exit(combine)
    assert merged == list(range(count))
    assert result.get(0) == 2
    assert result.get(4095) == 1


def test_nested_writes_do_not_leak_to_an_earlier_return():
    ir = """
define float @test(ptr %out, i1 %early, i1 %update, float %x) noinline optnone {
  store float %x, ptr %out
  br i1 %early, label %done, label %branch
done:
  ret float %x
branch:
  br i1 %update, label %write, label %join
write:
  store float 7.0, ptr %out
  br label %join
join:
  %v = load float, ptr %out
  %r = fadd float %v, 1.0
  store float %r, ptr %out
  ret float %v
}
"""
    graph = llvm_to_sfg(ir, arrays={"out": LLVMArray("output", 1)})
    assert graph.evaluate(True, True, 3) == [3, 3]
    assert graph.evaluate(False, True, 3) == [7, 8]
    assert graph.evaluate(False, False, 3) == [3, 4]


def test_switch_indexes_shared_destinations_once():
    ir = """
define void @test(i32 %key, ptr %out) noinline optnone {
entry:
  store float 1.0, ptr %out
  switch i32 %key, label %join [i32 0, label %write
                               i32 1, label %write]
write:
  store float 2.0, ptr %out
  br label %join
join:
  ret void
}
"""
    with _module(ir) as module:
        snapshot = _IR(module.get_function("test"))
        entry, write, join = snapshot.instructions
        assert snapshot.predecessors[write] == [entry]
        assert snapshot.predecessors[join] == [entry, write]
    graph = llvm_to_sfg(ir, infer_arrays=True)
    assert [graph.evaluate(i) for i in range(3)] == [2, 2, 1]
