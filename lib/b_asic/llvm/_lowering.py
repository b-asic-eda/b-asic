"""Build scalar operations and merge graph state from validated LLVM steps."""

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
from b_asic.llvm._vectors import _map_lanes
from b_asic.sfg import SFG
from b_asic.signal_type import SignalType
from b_asic.special_operations import Output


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
                Constant(
                    bool(value.get_constant_value()), signal_type=SignalType.BOOLEAN
                )
                if str(value.type) == "i1"
                else Constant(_signed_index(value), signal_type=SignalType.INTEGER)
                if _is_integer_type(str(value.type))
                else Constant(float(value.get_constant_value()))
            )
        return self.values[value]

    def choose(self, condition, yes, no, name=""):
        if condition is self.true or yes is no:
            return yes
        if condition is self.false:
            return no
        return Select(condition, yes, no, name=name)

    def compare_integer(self, predicate, a, b, operand_type, name):
        op = _ICMP[predicate]
        if predicate in {"eq", "ne"}:
            return Comparison(op, a, b, name=name)
        if operand_type == "i1":
            # Ordered boolean comparisons are not B-ASIC operations. Interpret
            # true as -1 for signed comparisons, +1 for unsigned comparisons.
            one = Constant(
                -1 if predicate.startswith("s") else 1, signal_type=SignalType.INTEGER
            )
            zero = Constant(0, signal_type=SignalType.INTEGER)
            return Comparison(
                op, self.choose(a, one, zero), self.choose(b, one, zero), name=name
            )
        if predicate.startswith("s"):
            return Comparison(op, a, b, name=name)
        # Inputs and LLVM literals use signed representatives. For opposite
        # signs unsigned ordering is exactly the reverse of signed ordering.
        zero = Constant(0, signal_type=SignalType.INTEGER)
        negative_a = Comparison("<", a, zero)
        negative_b = Comparison("<", b, zero)
        return self.choose(
            Comparison("==", negative_a, negative_b),
            Comparison(op, a, b),
            negative_b if op.startswith("<") else negative_a,
            name,
        )

    def compare(self, predicate, a, b, name):
        if predicate in {"true", "false"}:
            return self.true if predicate == "true" else self.false
        if predicate in {"oeq", "une", "olt", "ole", "ogt", "oge"}:
            return Comparison(_FCMP[predicate], a, b, name=name)
        ordered = self.choose(
            Comparison("==", a, a), Comparison("==", b, b), self.false
        )
        if predicate == "ord":
            return ordered
        if predicate == "uno":
            return self.choose(ordered, self.false, self.true, name)
        result = Comparison(_FCMP[predicate], a, b)
        return self.choose(
            ordered,
            result,
            self.true if predicate.startswith("u") else self.false,
            name,
        )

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
        if opcode == "and":
            return self.choose(a, b, self.false, name)
        if opcode == "or":
            return self.choose(a, self.true, b, name)
        return self.choose(a, self.choose(b, self.false, self.true), b, name)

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
    states = {}

    def initial(address):
        return (
            memory._delay(address)
            if memory.arrays[address[0]].role == "state"
            else memory.array_inputs[address]
        )

    def merged_state(incoming):
        # Inout/state values missing from a predecessor retain their initial value.
        # Partially initialized locals and outputs cannot be loaded until a later
        # store defines them on every path (validated before building the graph).
        addresses = set().union(*(state.keys() for _, state in incoming))
        return {
            address: graph.merge(
                [
                    (
                        condition,
                        state[address] if address in state else initial(address),
                    )
                    for condition, state in incoming
                ]
            )
            for address in sorted(addresses)
            if memory.storage[address[0]].role not in {"output", "local"}
            or all(address in state for _, state in incoming)
        }

    for block in plan.blocks:
        incoming = graph.edges[block].items()
        graph.path = graph.true if not incoming else graph.false
        for _, condition in incoming:
            graph.path = graph.choose(condition, graph.true, graph.path)
        memory.current = (
            merged_state([(condition, states[pred]) for pred, condition in incoming])
            if incoming
            else {}
        )
        for inst, lower in plan.steps[block]:
            result = lower(graph)
            if result is not None:
                graph.values[inst] = result
        states[block] = memory.current.copy()

    returns = graph.returns
    memory.current = merged_state([(path, state) for path, _, state in returns])
    paths = [path for path, _, _ in returns]
    outputs = (
        []
        if str(function.global_value_type.get_function_return()) == "void"
        else [
            Output(graph.merge(list(zip(paths, lane, strict=True))), real_valued=True)
            for lane in zip(*(_leaves(value) for _, value, _ in returns), strict=True)
        ]
    )
    outputs.extend(memory.outputs())
    sfg = SFG(graph.inputs, outputs, name=function.name)
    if source_map is not None:
        locations = _operation_locations(function, sfg, plan, graph.values)
        source_map.clear()
        source_map.update(locations)
    return sfg
