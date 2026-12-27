"""Build scalar operations and merge graph state from validated LLVM steps."""

from b_asic.boolean_operations import (
    And,
    AndNot,
    Nand,
    Nor,
    Not,
    NotAnd,
    NotOr,
    Or,
    OrNot,
    Xnor,
    Xor,
)
from b_asic.comparison_operations import Comparison, Select
from b_asic.core_operations import (
    Addition,
    Constant,
    CopySign,
    Max,
    Min,
    Multiplication,
)
from b_asic.llvm._assignments import _leaves
from b_asic.llvm._diagnostics import _operation_locations
from b_asic.llvm._instructions import _FCMP, _ICMP, _INTRINSICS, _is_integer_type
from b_asic.llvm._memory import _signed_index
from b_asic.llvm._state import _Flow
from b_asic.llvm._vectors import _map_lanes
from b_asic.sfg import SFG
from b_asic.signal_type import SignalType
from b_asic.special_operations import Output

# In i1, true represents -1 for signed comparisons and +1 for unsigned ones.
_I1_COMPARISONS = {
    "eq": Xnor,
    "ne": Xor,
    "slt": AndNot,
    "sle": OrNot,
    "sgt": NotAnd,
    "sge": NotOr,
    "ult": NotAnd,
    "ule": NotOr,
    "ugt": AndNot,
    "uge": OrNot,
}


def _boolean_literal(value):
    """Recognize scalar and vector-lane i1 constants, not numeric zeros or ones."""
    if isinstance(value, Constant) and value.signal_type is SignalType.BOOLEAN:
        return bool(value.value)
    return None


class _Builder:
    """Per-graph values, branch predicates and memory shared by instruction handlers."""

    def __init__(self, plan):
        self.memory = plan.memory
        self.inputs, self.values = self.memory.create_inputs()
        self.values.update(plan.literals)
        self.true = Constant(True, signal_type=SignalType.BOOLEAN)
        self.false = Constant(False, signal_type=SignalType.BOOLEAN)
        self.edges = {block: {} for block in plan.blocks}
        self.returns = []
        self.path = self.true

    def lanes(self, inst, args, emit):
        return _map_lanes(inst, [self.source(arg) for arg in args], emit)

    def branch(self, block, targets, conditions):
        for target, condition in zip(targets, conditions, strict=True):
            predecessors = self.edges[target]
            predecessors[block] = (
                self.choose(condition, self.true, predecessors[block])
                if block in predecessors
                else condition
            )

    def source(self, value):
        if value not in self.values:
            self.values[value] = (
                Constant(bool(value.constant), signal_type=SignalType.BOOLEAN)
                if str(value.type) == "i1"
                else Constant(_signed_index(value), signal_type=SignalType.INTEGER)
                if _is_integer_type(str(value.type))
                else Constant(float(value.constant))
            )
        return self.values[value]

    def choose(self, condition, yes, no, name=""):
        if isinstance(condition, Constant):
            return yes if condition.value else no
        if yes is no:
            return yes
        on_true, on_false = _boolean_literal(yes), _boolean_literal(no)
        if on_true is not None and on_false is not None:
            if on_true == on_false:
                return yes
            return condition if on_true else Not(condition, name=name)
        if on_true is not None:
            return (Or if on_true else NotAnd)(condition, no, name=name)
        if on_false is not None:
            return (NotOr if on_false else And)(condition, yes, name=name)
        return Select(condition, yes, no, name=name)

    def compare_integer(self, predicate, a, b, operand_type, name):
        if operand_type == "i1":
            return _I1_COMPARISONS[predicate](a, b, name=name)
        op = _ICMP[predicate]
        if predicate in {"eq", "ne"} or predicate.startswith("s"):
            return Comparison(op, a, b, name=name)
        # Inputs and LLVM literals use signed representatives. For opposite
        # signs unsigned ordering is exactly the reverse of signed ordering.
        zero = Constant(0, signal_type=SignalType.INTEGER)
        negative_a = Comparison("<", a, zero)
        negative_b = Comparison("<", b, zero)
        return self.choose(
            Xnor(negative_a, negative_b),
            Comparison(op, a, b),
            negative_b if op.startswith("<") else negative_a,
            name,
        )

    def compare(self, predicate, a, b, name):
        if predicate in {"true", "false"}:
            return self.true if predicate == "true" else self.false
        if predicate in {"oeq", "une", "olt", "ole", "ogt", "oge"}:
            return Comparison(_FCMP[predicate], a, b, name=name)
        if predicate in {"ord", "uno"}:
            gate = And if predicate == "ord" else Nand
            return gate(Comparison("==", a, a), Comparison("==", b, b), name=name)
        if predicate in {"one", "ueq"}:
            # Both comparisons are false for equal or unordered operands.
            gate = Or if predicate == "one" else Nor
            return gate(Comparison("<", a, b), Comparison(">", a, b), name=name)
        # Negating the opposite ordered comparison also accepts NaNs.
        opposite = {"ult": ">=", "ule": ">", "ugt": "<=", "uge": "<"}
        return Not(Comparison(opposite[predicate], a, b), name=name)

    def intrinsic(self, symbol, args, name):
        operation, _ = _INTRINSICS[symbol]
        if operation not in (Min, Max):
            return operation(*args, name=name)

        a, b = args
        result = operation(a, b)
        if symbol.split(".")[1] in {"minimum", "maximum"}:
            # Equal zeros must select -0 for minimum and +0 for maximum.
            sign_a = CopySign(Constant(1.0), a)
            preferred = Comparison(
                "<" if operation is Min else ">", sign_a, Constant(0.0)
            )
            result = self.choose(
                Comparison("==", a, b), self.choose(preferred, a, b), result
            )
            # Propagate either NaN, independent of operand order.
            return self.choose(
                Comparison("==", a, a),
                self.choose(Comparison("==", b, b), result, b),
                a,
                name,
            )
        # minnum/maxnum prefer the number if just one operand is NaN.
        return self.choose(
            Comparison("==", a, a),
            self.choose(Comparison("==", b, b), result, a),
            b,
            name,
        )

    def merge(self, incoming):
        # Incoming edge predicates are mutually exclusive. The fallback is
        # observed only when its block is reached; enclosing merges guard it.
        result = incoming[-1][1]
        for condition, value in reversed(incoming[:-1]):
            result = self.choose(condition, value, result)
        return result

    def boolean(self, opcode, a, b, name):
        if isinstance(a, Constant):
            a, b = b, a
        if isinstance(b, Constant):
            if opcode == "xor":
                return Not(a, name=name) if b.value else a
            if opcode == "and":
                return a if b.value else b
            return b if b.value else a
        gate = {"and": And, "or": Or, "xor": Xor}[opcode]
        return gate(a, b, name=name)

    def reduce_lanes(self, kind, args, name, typ):
        lanes = args[-1]
        if kind in {"fadd", "fmul"}:
            result = args[0]
        else:
            result, *lanes = lanes
        for i, lane in enumerate(lanes):
            step = name if i == len(lanes) - 1 else ""
            if kind in {"add", "fadd", "fmul"}:
                operation = Multiplication if kind == "fmul" else Addition
                result = operation(result, lane, name=step)
            elif kind in {"and", "or", "xor"}:
                result = self.boolean(kind, result, lane, step)
            elif kind.startswith("f"):
                op = {"fmin": "minnum", "fmax": "maxnum"}.get(kind, kind[1:])
                suffix = "f32" if typ == "float" else "f64"
                result = self.intrinsic(f"llvm.{op}.{suffix}", (result, lane), step)
            else:
                pred = kind[0] + ("lt" if kind.endswith("min") else "gt")
                test = self.compare_integer(pred, result, lane, typ, "")
                result = self.choose(test, result, lane, step)
        return result


def _build(function, plan, source_map):
    """Run only the lowering callables selected during validation."""
    graph = _Builder(plan)
    memory = graph.memory
    flow = _Flow(plan.ir)

    def merge_values(conditions):
        def combine(address, values):
            if any(value is None for value in values):
                role = memory.storage[address[0]].role
                if role in {"local", "output"}:
                    # Only a later store can make a partial definition readable.
                    return None
                initial = (
                    memory._delay(address)
                    if role == "state"
                    else memory.array_inputs[address]
                )
                values = [initial if value is None else value for value in values]
            return graph.merge(list(zip(conditions, values, strict=True)))

        return combine

    for block in plan.blocks:
        incoming = graph.edges[block]
        graph.path = graph.true if not incoming else graph.false
        for condition in incoming.values():
            graph.path = graph.choose(condition, graph.true, graph.path)
        memory.current = flow.enter(block, incoming, merge_values(incoming.values()))
        for inst, lower in plan.steps[block]:
            result = lower(graph)
            if result is not None:
                graph.values[inst] = result

    returns = graph.returns
    paths = [path for path, _ in returns]
    memory.current = flow.exit(merge_values(paths))
    outputs = (
        []
        if str(plan.ir.return_type) == "void"
        else [
            Output(graph.merge(list(zip(paths, lane, strict=True))), real_valued=True)
            for lane in zip(*(_leaves(value) for _, value in returns), strict=True)
        ]
    )
    outputs.extend(memory.outputs())
    sfg = SFG(graph.inputs, outputs, name=function.name)
    if source_map is not None:
        locations = _operation_locations(sfg, plan, graph.values)
        source_map.clear()
        source_map.update(locations)
    return sfg
