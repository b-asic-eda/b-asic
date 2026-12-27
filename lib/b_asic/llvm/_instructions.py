"""
LLVM instruction registry shared by inspection and SFG construction.

Each handler validates one instruction and returns its lowering callable. The
validated plan owns those callables only while its LLVM module is alive.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from b_asic.comparison_operations import Comparison
from b_asic.core_operations import (
    MAD,
    Absolute,
    Addition,
    Constant,
    CopySign,
    Division,
    Max,
    Min,
    Multiplication,
    Negation,
    SquareRoot,
    Subtraction,
)
from b_asic.llvm._assignments import (
    _composite,
    _leaves,
    _map_type,
    _route,
    _typed_literal,
)
from b_asic.llvm._memory import (
    _lifetime_intrinsic,
    _memory_intrinsic,
    _UnresolvedAddress,
    _UnsupportedMemory,
)
from b_asic.llvm._vectors import _lane_type, _map_lanes, _reduction, _scalar_symbol
from b_asic.signal_type import SignalType

if TYPE_CHECKING:
    from b_asic.llvm._ir import _Instruction, _Value
    from b_asic.llvm._lowering import _Builder

_INTRINSICS = {
    f"llvm.{name}.{suffix}": (operation, arity)
    for name, operation, arity in (
        ("sqrt", SquareRoot, 1),
        ("fabs", Absolute, 1),
        ("fma", MAD, 3),
        ("fmuladd", MAD, 3),
        ("copysign", CopySign, 2),
        ("minnum", Min, 2),
        ("maxnum", Max, 2),
        ("minimum", Min, 2),
        ("maximum", Max, 2),
    )
    for suffix in ("f32", "f64")
}
_FLOAT_TYPES = {"float", "double"}
_VALUE_TYPES = {*_FLOAT_TYPES, "i1"}
_FCMP = {
    "oeq": "==",
    "one": "!=",
    "olt": "<",
    "ole": "<=",
    "ogt": ">",
    "oge": ">=",
    "ueq": "==",
    "une": "!=",
    "ult": "<",
    "ule": "<=",
    "ugt": ">",
    "uge": ">=",
}


_ICMP = {
    "eq": "==",
    "ne": "!=",
    **{
        prefix + pred: op
        for prefix in ("s", "u")
        for pred, op in (("lt", "<"), ("le", "<="), ("gt", ">"), ("ge", ">="))
    },
}


def _is_integer_type(type_text: str) -> bool:
    """Recognize scalar LLVM integers, keeping i1 reserved for booleans."""
    return type_text != "i1" and re.fullmatch(r"i[1-9]\d*", type_text) is not None


def _is_value_type(type_text: str) -> bool:
    return type_text in _VALUE_TYPES or _is_integer_type(type_text)


def _supported_type(typ):
    if _composite(typ):
        return all(_supported_type(child) for child in typ.elements)
    return _is_value_type(str(typ))


def _comparison_predicate(inst: "_Instruction") -> str:
    """Read the predicate after any LLVM floating-point fast-math flags."""
    match = re.search(
        r"\b[fi]cmp\s+(?:samesign\s+)?(?:(?:fast|reassoc|nnan|ninf|nsz|arcp|contract|afn)\s+)*(\w+)",
        str(inst),
    )
    return match[1] if match else ""


def _switch_cases(inst, operands):
    """LLVM 22 moved case constants out of the switch operand list."""
    kind = SignalType.BOOLEAN if str(operands[0].type) == "i1" else SignalType.INTEGER
    keys = re.findall(r"^\s*i\d+ (true|false|-?\d+), label ", str(inst), re.MULTILINE)
    if len(keys) + 1 != sum(op.value_kind.name == "basic_block" for op in operands):
        raise ValueError("Unsupported switch case labels")
    return [
        Constant(
            key == "true" if kind is SignalType.BOOLEAN else int(key), signal_type=kind
        )
        for key in keys
    ]


class _Validation:
    """Track placeholder lanes and decoded constants without building an SFG."""

    def __init__(self, memory):
        self.memory = memory
        self.issues = memory.issues
        self.literals = {}
        self.routes = {}

    def placeholder(self, value):
        if value in self.routes:
            return self.routes[value]
        if str(value.type) == "i1" and value.value_kind.name == "constant_int":
            return Constant(bool(value.constant), signal_type=SignalType.BOOLEAN)
        if value.is_constant and value.value_kind.name not in {
            "constant_fp",
            "constant_int",
        }:
            if value not in self.literals:
                self.literals[value] = _typed_literal(value.type, str(value))
            return self.literals[value]
        return _map_type(value.type, lambda *_: True)

    def operands(self, inst, args, accepts):
        for arg in args:
            if not accepts(_lane_type(arg.type)) or (
                arg.type.type_kind.name != "vector"
                and arg.value_kind.name
                not in {
                    "argument",
                    "instruction",
                    "constant_fp",
                    "constant_int",
                }
            ):
                self.issues.append(f"Unsupported operand {arg} in {str(inst).strip()}")

    def lanes(self, inst, args, accepts, result=None):
        # LLVM verification already enforces arity, matching lane counts and
        # legal broadcasts. Validate B-ASIC types and propagate undefined lanes.
        if not (result or accepts)(_lane_type(inst.type)):
            self.issues.append(f"Unsupported result type: {str(inst).strip()}")
        self.operands(inst, args, accepts)
        if inst.type.type_kind.name == "vector":
            self.routes[inst] = _map_lanes(
                inst, [self.placeholder(arg) for arg in args], lambda *_: True
            )

    def aggregate(self, value):
        if not _supported_type(value.type):
            raise ValueError("Unsupported aggregate or vector element type")
        if any(item is None for item in _leaves(self.placeholder(value))):
            raise ValueError("Undefined element in return or store")


type _Lower = Callable[["_Builder"], object]
type _Prepare = Callable[[_Validation, "_Instruction", tuple["_Value", ...]], _Lower]


@dataclass(frozen=True, slots=True)
class Instruction:
    """
    Bind a lowering during validation.

    Wiring reuses existing signals. Sensitive operations must survive LLVM
    cleanup unchanged, even if the optimized program would still verify.
    """

    prepare: _Prepare
    wiring: bool = False
    sensitive: bool = False


def _float(typ):
    return typ in _FLOAT_TYPES


def _boolean(typ):
    return typ == "i1"


def _integer_or_bool(typ):
    return _boolean(typ) or _is_integer_type(typ)


def _operation(operation, accepts=_float, *, sensitive=False):
    """Register one scalar operation and its fixed-vector overloads."""

    def prepare(check, inst, args):
        check.lanes(inst, args, accepts)

        def lower(graph):
            return graph.lanes(
                inst, args, lambda items, name: operation(*items, name=name)
            )

        return lower

    return Instruction(prepare, sensitive=sensitive)


def _comparison(check, inst, args):
    integer = inst.opcode == "icmp"
    check.lanes(inst, args, _integer_or_bool if integer else _float, _boolean)
    predicate = _comparison_predicate(inst)
    if integer:
        if predicate not in _ICMP:
            raise ValueError("Unsupported integer comparison")
        typ = _lane_type(args[0].type)
        return lambda graph: graph.lanes(
            inst,
            args,
            lambda items, name: graph.compare_integer(predicate, *items, typ, name),
        )
    if predicate not in {*_FCMP, "ord", "uno", "true", "false"}:
        raise ValueError("Unsupported floating-point comparison")
    return lambda graph: graph.lanes(
        inst, args, lambda items, name: graph.compare(predicate, *items, name)
    )


def _select(check, inst, args):
    check.lanes(inst, args, _is_value_type)
    return lambda graph: graph.lanes(
        inst, args, lambda items, name: graph.choose(*items, name=name)
    )


def _logic(check, inst, args):
    check.lanes(inst, args, _boolean)
    opcode = inst.opcode
    return lambda graph: graph.lanes(
        inst, args, lambda items, name: graph.boolean(opcode, *items, name)
    )


def _phi(check, inst, args):
    check.lanes(inst, args, _is_value_type)
    predecessors = tuple(inst.incoming_blocks)

    def lower(graph):
        conditions = [graph.edges[inst.block][pred] for pred in predecessors]
        return graph.lanes(
            inst,
            args,
            lambda items, _: graph.merge(list(zip(conditions, items, strict=True))),
        )

    return lower


def _cast(check, inst, args):
    check.lanes(inst, args, _float)
    return lambda graph: graph.source(args[0])


def _assignment(check, inst, args):
    if not all(_supported_type(arg.type) for arg in args):
        raise ValueError("Unsupported aggregate or vector element type")
    route = _route(inst, args)
    check.routes[inst] = route(check.placeholder)
    if check.routes[inst] is None:
        raise ValueError("Extraction of an undefined element")
    return lambda graph: route(graph.source)


def _load(check, inst, args):
    check.memory.plan(inst)
    return lambda graph: graph.memory.load(inst)


def _store(check, inst, args):
    if _composite(args[0].type):
        check.aggregate(args[0])
    check.memory.plan(inst)
    return lambda graph: graph.memory.store(inst, graph.source(args[0]))


def _address(check, inst, args):
    check.memory.plan(inst)
    # Address calculation is complete at validation time.
    return lambda graph: None


def _call(check, inst, operands):
    if _lifetime_intrinsic(inst):
        check.memory.plan(inst)
        return lambda graph: graph.memory.reset_local(inst)
    if _memory_intrinsic(inst):
        check.memory.plan(inst)
        return lambda graph: graph.memory.store(inst)
    args, callee = operands[:-1], operands[-1]
    if callee.value_kind.name != "function":
        raise ValueError("Unsupported LLVM instruction")
    if re.search(r"\]\s*(?:,\s*!.*)?$", str(inst)):
        raise ValueError("Call operand bundles are unsupported")
    kind = _reduction(callee.name)
    if kind:
        typ = str(inst.type)
        if (
            len(args) != (2 if kind in {"fadd", "fmul"} else 1)
            or args[-1].type.type_kind.name != "vector"
            or _lane_type(args[-1].type) != typ
        ):
            raise ValueError("Unsupported LLVM instruction")
        check.operands(inst, args, _is_value_type)
        if any(item is None for item in check.placeholder(args[-1])):
            raise ValueError("Undefined element in vector reduction")
        return lambda graph: graph.reduce_lanes(
            kind, [graph.source(arg) for arg in args], inst.name, typ
        )
    symbol = _scalar_symbol(callee.name)
    if symbol not in _INTRINSICS or len(args) != _INTRINSICS[symbol][1]:
        raise ValueError("Unsupported LLVM instruction")
    check.lanes(inst, args, _float)
    return lambda graph: graph.lanes(
        inst, args, lambda items, name: graph.intrinsic(symbol, items, name)
    )


def _return(check, inst, args):
    if args and _composite(args[0].type):
        check.aggregate(args[0])
    else:
        check.operands(inst, args, _is_value_type)

    def lower(graph):
        value = graph.source(args[0]) if args else None
        graph.returns.append((graph.path, value))

    return lower


def _branch(check, inst, args):
    if len(args) == 1:
        return lambda graph: graph.branch(inst.block, args, [graph.path])
    check.operands(inst, args[:1], _boolean)
    # LLVM exposes conditional branch operands as condition, false, true.
    condition, no, yes = args

    def lower(graph):
        test = graph.source(condition)
        graph.branch(
            inst.block,
            (yes, no),
            (
                graph.choose(graph.path, test, graph.false),
                graph.choose(test, graph.false, graph.path),
            ),
        )

    return lower


def _switch(check, inst, args):
    check.operands(inst, args[:1], _integer_or_bool)
    cases = _switch_cases(inst, args)
    targets = [arg for arg in args if arg.value_kind.name == "basic_block"]

    def lower(graph):
        selector = graph.source(args[0])
        matches = [Comparison("==", selector, case) for case in cases]
        default = graph.path
        for match in matches:
            default = graph.choose(match, graph.false, default)
        conditions = [
            default,
            *(graph.choose(graph.path, match, graph.false) for match in matches),
        ]
        graph.branch(inst.block, targets, conditions)

    return lower


INSTRUCTIONS: dict[str, Instruction] = {
    "add": _operation(Addition, _is_integer_type, sensitive=True),
    "sub": _operation(Subtraction, _is_integer_type, sensitive=True),
    "fadd": _operation(Addition),
    "fsub": _operation(Subtraction),
    "fmul": _operation(Multiplication),
    "fdiv": _operation(Division),
    "fneg": _operation(Negation),
    "icmp": Instruction(_comparison),
    "fcmp": Instruction(_comparison),
    "select": Instruction(_select),
    "phi": Instruction(_phi),
    **{op: Instruction(_logic) for op in ("and", "or", "xor")},
    **{
        op: Instruction(_cast, wiring=True, sensitive=True)
        for op in ("fpext", "fptrunc")
    },
    "extractvalue": Instruction(_assignment, wiring=True),
    "insertvalue": Instruction(_assignment, wiring=True),
    "extractelement": Instruction(_assignment, wiring=True),
    "insertelement": Instruction(_assignment, wiring=True),
    "shufflevector": Instruction(_assignment, wiring=True),
    "load": Instruction(_load, sensitive=True),
    "store": Instruction(_store, sensitive=True),
    "alloca": Instruction(_address, wiring=True, sensitive=True),
    "getelementptr": Instruction(_address, wiring=True, sensitive=True),
    "call": Instruction(_call),
    "ret": Instruction(_return),
    "br": Instruction(_branch),
    "switch": Instruction(_switch),
}


def _prepare_instructions(blocks, memory):
    """Associate issues with their original instructions and cache validated steps."""
    check = _Validation(memory)
    issue_instructions = {}
    steps = {block: [] for block in blocks}
    for block in blocks:
        for inst in memory.ir.instructions[block]:
            start = len(check.issues)
            try:
                operands = inst.operands
                memory.check_local_uses(inst, operands)
                handler = INSTRUCTIONS.get(inst.opcode)
                if handler is None:
                    raise ValueError("Unsupported LLVM instruction")
                lower = handler.prepare(check, inst, operands)
                if not callable(lower):
                    raise TypeError(
                        f"Handler for {inst.opcode} did not provide a lowering."
                    )
                steps[block].append((inst, lower))
            except _UnsupportedMemory as exc:
                affected = {
                    memory.pointers[arg][0]
                    for arg in operands
                    if arg in memory.pointers
                    and memory.pointers[arg][0] in memory.locals
                }
                if isinstance(exc, _UnresolvedAddress):
                    memory.unresolved_locals.update(affected)
                elif affected:
                    memory.invalid_local = True
                check.issues.append(f"{exc} Instruction: {str(inst).strip()}")
            except ValueError as exc:
                check.issues.append(f"{exc}: {str(inst).strip()}")
            for index in range(start, len(check.issues)):
                issue_instructions[index] = inst
    return steps, check.literals, issue_instructions
