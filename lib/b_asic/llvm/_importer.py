"""
Normalize, validate and lower LLVM IR to a static signal flow graph.
"""

import os
import re
import warnings
from collections import deque
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from b_asic.comparison_operations import Comparison, Select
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
    _ASSIGNMENTS,
    _composite,
    _leaves,
    _map_type,
    _route,
    _typed_literal,
)
from b_asic.llvm._diagnostics import (
    LLVMAnalysis,
    LLVMSourceLocation,
    _operation_locations,
    _report,
)
from b_asic.llvm._inference import _infer_arrays
from b_asic.llvm._memory import (
    LLVMArray,
    _ArrayContext,
    _memory_intrinsic,
    _signed_index,
    _UnsupportedMemory,
)
from b_asic.llvm._specialization import _Bindings, _specialized_ir
from b_asic.llvm._vectors import _lane_type, _map_lanes, _reduction, _scalar_symbol
from b_asic.sfg import SFG
from b_asic.signal_type import SignalType
from b_asic.special_operations import Output

if TYPE_CHECKING:
    from llvmlite.binding import ValueRef

    from b_asic.port import SignalSourceProvider

_BINARY = {
    "add": Addition,
    "sub": Subtraction,
    "fadd": Addition,
    "fsub": Subtraction,
    "fmul": Multiplication,
    "fdiv": Division,
}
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


def _comparison_predicate(inst: "ValueRef") -> str:
    """Read the predicate after any LLVM floating-point fast-math flags."""
    match = re.search(
        r"\b[fi]cmp\s+(?:samesign\s+)?(?:(?:fast|reassoc|nnan|ninf|nsz|arcp|contract|afn)\s+)*(\w+)",
        str(inst),
    )
    return match[1] if match else ""


def _successors(block: "ValueRef") -> list["ValueRef"]:
    terminator = list(block.instructions)[-1]
    if terminator.opcode == "switch":
        # Default target followed by one destination per case.
        return [op for op in terminator.operands if op.value_kind.name == "basic_block"]
    if terminator.opcode != "br":
        return []
    operands = list(terminator.operands)
    # LLVM exposes conditional branch operands as condition, false, true.
    return operands if len(operands) == 1 else [operands[2], operands[1]]


def _switch_cases(inst):
    """LLVM 22 moved case constants out of the switch operand list."""
    operands = list(inst.operands)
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


def _ordered_blocks(function: "ValueRef", issues: list[str]) -> list["ValueRef"]:
    """Topologically order the CFG, rejecting loops and unreachable blocks."""
    blocks = list(function.blocks)
    canonical = {block: block for block in blocks}
    successors = {
        block: list(dict.fromkeys(canonical[target] for target in _successors(block)))
        for block in blocks
    }
    predecessors = {block: set() for block in blocks}
    for block in blocks:
        for successor in successors[block]:
            predecessors[successor].add(block)
    remaining = {block: len(preds) for block, preds in predecessors.items()}
    ready = deque(block for block in blocks if not remaining[block])
    ordered = []
    reachable = set()
    pending = [blocks[0]]
    while pending:
        block = pending.pop()
        if block not in reachable:
            reachable.add(block)
            pending.extend(successors[block])
    while ready:
        block = ready.popleft()
        ordered.append(block)
        for successor in successors[block]:
            remaining[successor] -= 1
            if not remaining[successor]:
                ready.append(successor)
    if len(ordered) != len(blocks):
        issues.append("Cyclic control flow is unsupported: fully unroll runtime loops.")
    if any(block not in reachable for block in blocks):
        issues.append("Unreachable basic blocks are unsupported.")
    return ordered if len(ordered) == len(blocks) else blocks


class LLVMImportWarning(UserWarning):
    """Unsupported LLVM features or diagnostics emitted by a source compiler."""


class UnsupportedLLVMError(ValueError):
    """The selected function cannot be translated completely to an SFG."""

    def __init__(self, report: LLVMAnalysis):
        self.report = report
        super().__init__(
            f"Cannot import {report.function_name!r}: {len(report.diagnostics)} unsupported construct(s)."
        )


def _binding():
    """Load the optional dependency only when an importer is used."""
    try:
        from llvmlite import binding  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "LLVM import requires llvmlite; install B-ASIC with 'pip install b-asic[llvm]'."
        ) from exc
    return binding


def _normalize(binding, module, function, *, specialized, arrays):
    """Expose static assignments before planning memory."""
    name = function.name
    with (
        binding.create_pipeline_tuning_options(speed_level=3) as options,
        binding.create_pass_builder(None, options) as builder,
        binding.create_new_module_pass_manager() as inline,
        binding.create_new_function_pass_manager() as passes,
    ):
        if name:
            # Keep even internal alwaysinline entry points available for import.
            function.linkage = "external"
            inline.add_always_inliner_pass()
            inline.run(module, builder)
            function = module.get_function(name)
        passes.add_sroa_pass()
        # Expose computed indices and byte counts before static routing.
        # Defer SCCP to the checked cleanup stage if it might round a cast
        # or replace a mapped global input/state with its LLVM initializer.
        # During specialization LLVM may fold ordinary immutable globals,
        # but an explicit mapping can override even a constant initializer.
        protect_globals = any(
            not specialized or "@" + value.name in arrays
            for value in module.global_variables
        )
        can_propagate = not any(
            inst.opcode in {"fpext", "fptrunc"}
            or (protect_globals and inst.opcode == "load")
            for block in function.blocks
            for inst in block.instructions
        )
        if specialized:
            # Resolve bound trip counts and remove untaken branches before
            # unrolling, including paths that cannot be represented in an SFG.
            if can_propagate:
                passes.add_sccp_pass()
            passes.add_simplify_cfg_pass()
        passes.add_loop_simplify_pass()
        passes.add_loop_unroll_pass()
        if can_propagate:
            passes.add_sccp_pass()
        if specialized:
            passes.add_simplify_cfg_pass()
        passes.run(function, builder)
    module.verify()
    return function


def _simplify(binding, function):
    """Run LLVM cleanup separately: it can introduce non-SFG instructions."""
    with (
        binding.create_pipeline_tuning_options(speed_level=3) as options,
        binding.create_pass_builder(None, options) as builder,
        binding.create_new_function_pass_manager() as passes,
    ):
        passes.add_sccp_pass()
        passes.add_instruction_combine_pass()
        passes.add_simplify_cfg_pass()
        passes.add_dead_code_elimination_pass()
        passes.add_lower_switch_pass()
        passes.run(function, builder)


def llvm_to_sfg(
    ir: str,
    function_name: str | None = None,
    *,
    specialize: _Bindings | None = None,
    arrays: Mapping[str, LLVMArray] | None = None,
    infer_arrays: bool = False,
    source_map: dict[str, LLVMSourceLocation] | None = None,
) -> SFG:
    """
    Convert textual LLVM IR to an SFG using llvmlite.

    Parameters
    ----------
    ir : str
        LLVM assembly text containing a statically expandable kernel.
    function_name : str, optional
        Exact LLVM symbol to import. Required if several definitions exist.
    specialize : mapping of str to bool, int or float, optional
        Bind scalar parameters by LLVM argument name before importer optimization.
        Bound arguments do not become graph inputs. Use argN for an unnamed
        argument at zero-based position N.
    arrays : mapping of str to LLVMArray, optional
        Interpret pointer arguments by name and globals by ``@name``. Input
        and output arrays can use memory or ordinary stream ports. State
        arrays use delays. Constant arrays supply fixed values internally.
        Different configured names denote disjoint storage.
    infer_arrays : bool, default: False
        Infer unconfigured pointer and external global I/O from static accesses,
        and mutable global definitions as state. Immutable global definitions
        supply constants even when disabled. Explicit mappings override defaults.

    source_map : dict, optional
        Populate this mapping from SFG operation IDs to source positions when
        the IR contains debug locations. Unmapped operations are omitted.

    Returns
    -------
    SFG
        Arguments in declaration order, with input/inout pointers expanded into
        element ports. Fixed vectors and aggregates flatten in lane/field order.
        Return values precede output-array writes.
        Floating-point constants are Python floats; integer constants are signed
        Python integers. LLVM precision and overflow wrapping are not retained
        as simulation data types. Unused arguments remain SFG inputs.

    Raises
    ------
    UnsupportedLLVMError
        After warning about each unsupported construct in the selected function.
        No partial graph is returned.
    ValueError
        If LLVM parsing/verification or function selection fails.
    ImportError
        If llvmlite is not installed.

    Notes
    -----
    Supports scalar ``float``/``double``, integer, and boolean ``i1`` interfaces,
    ``fadd``, ``fsub``, ``fmul``, ``fdiv``, ``fneg``, and scalar sqrt, fabs, fma/fmuladd,
    copysign, minnum/maxnum, and minimum/maximum intrinsics.
    Integers use ``SignalType.INTEGER`` and support assignment, ``add``, ``sub``,
    and all scalar integer ``icmp`` predicates. Supply signed representatives
    even for unsigned comparisons. Float/double extensions and truncations
    are wires, not rounding operations.
    Comparisons, boolean logic, selects, and acyclic branches/switches/phi
    nodes become comparisons and selectors. Both arithmetic branches execute;
    selectors do not provide short-circuit evaluation or guard invalid arithmetic.
    Fixed vectors use the same scalar operations per lane, with scalar or
    lane-wise select conditions. Supported reductions combine the lanes into
    a scalar. Aggregate and vector insertions, extractions and permutations
    are static wiring. Configured arrays support constant-address GEPs, scalar or
    fixed-vector loads and stores, and whole-element memcpy and memset.
    Array values are merged across acyclic branches. Unwritten
    inout/state branches retain their input/previous value. Output-only elements
    must be initialized on every path before a load or return.
    LLVM normalization runs before validation. Remaining cycles, dynamic
    addresses, scalable vectors, integer arrays, other integer arithmetic,
    other conversions and unsupported calls are rejected.
    """
    with _prepare(ir, function_name, arrays, infer_arrays, specialize) as (
        function,
        plan,
        signatures,
    ):
        if plan.issues:
            report = _report(
                function, plan, signatures, arrays or {}, _reader_version(), specialize
            )
            for issue in report.diagnostics:
                warnings.warn(
                    f"{function.name}: {issue}", LLVMImportWarning, stacklevel=2
                )
            raise UnsupportedLLVMError(report)
        return _build(function, plan, source_map)


def _reader_version():
    return ".".join(map(str, _binding().llvm_version_info))


def analyze_llvm(
    ir: str,
    function_name: str | None = None,
    *,
    specialize: _Bindings | None = None,
    arrays: Mapping[str, LLVMArray] | None = None,
    infer_arrays: bool = False,
) -> LLVMAnalysis:
    """
    Inspect the import plan without expanding it into an SFG.

    Uses the same specialization, normalization and array options as :func:`llvm_to_sfg`.
    Unsupported constructs are reported instead of warning or raising.
    Invalid IR, ambiguous function selection and invalid configuration still
    raise exceptions. The result holds no references to the LLVM module.
    """
    with _prepare(ir, function_name, arrays, infer_arrays, specialize) as (
        function,
        plan,
        signatures,
    ):
        return _report(
            function, plan, signatures, arrays or {}, _reader_version(), specialize
        )


def _signatures(module):
    return {
        fn.name: str(fn.global_value_type)
        for fn in module.functions
        if not fn.is_declaration
    }


def list_llvm_functions(ir: str) -> dict[str, str]:
    """Return definition names and LLVM type signatures, excluding declarations."""
    with _module(ir) as module:
        return _signatures(module)


@contextmanager
def _module(ir):
    binding = _binding()
    try:
        module = binding.parse_assembly(ir)
    except RuntimeError as exc:
        raise ValueError(
            f"Cannot parse LLVM IR: {exc} (LLVM reader {_reader_version()})"
        ) from exc
    with module:
        try:
            module.verify()
        except RuntimeError as exc:
            raise ValueError(f"Invalid LLVM IR: {exc}") from exc
        yield module


@contextmanager
def _prepare(ir, function_name, arrays, infer_arrays, specialize):
    """Keep the original or optimized module alive until its plan is consumed."""
    binding = _binding()
    if specialize is not None and not isinstance(specialize, Mapping):
        raise TypeError("specialize must be a mapping of argument names to scalars.")
    with ExitStack() as stack:
        module = stack.enter_context(_module(ir))
        functions = [fn for fn in module.functions if not fn.is_declaration]
        signatures = _signatures(module)
        if function_name is None:
            if len(functions) != 1:
                raise ValueError(
                    "Specify function_name when the module does not have exactly "
                    f"one function definition; found {[fn.name for fn in functions]}."
                )
            function = functions[0]
        else:
            function = next((fn for fn in functions if fn.name == function_name), None)
            if function is None:
                raise ValueError(
                    f"No LLVM function definition named {function_name!r}. Available: {list(signatures)}."
                )
        if specialize:
            name = function.name
            names = [arg.name for arg in function.arguments]
            module = stack.enter_context(_module(_specialized_ir(function, specialize)))
            function = next(fn for fn in module.functions if fn.name == name)
            for arg, original in zip(function.arguments, names, strict=True):
                arg.name = original
        function = _normalize(
            binding, module, function, specialized=bool(specialize), arrays=arrays or {}
        )
        # Validate before DCE: unused invalid accesses must not disappear.
        bound = frozenset(specialize or {})
        plan = _plan(function, arrays or {}, infer_arrays, bound)
        if plan.issues:
            yield function, plan, signatures
            return
        with module.clone() as optimized:
            candidate = next(
                fn for fn in optimized.functions if fn.name == function.name
            )
            _simplify(binding, candidate)
            optimized.verify()
            # InstCombine can turn memcpy into integer loads, erase ports,
            # fold casts with rounding, or rely on wrapping integer arithmetic.
            # Only use a cleanup that preserves the B-ASIC contract.
            if _sensitive_ops(function) == _sensitive_ops(candidate):
                alternate = _plan(candidate, arrays or {}, infer_arrays, bound)
                if not alternate.issues:
                    yield candidate, alternate, signatures
                    return
        yield function, plan, signatures


def _sensitive_ops(function):
    return [
        str(inst)
        for block in function.blocks
        for inst in block.instructions
        if inst.opcode
        in {"fpext", "fptrunc", "add", "sub", "load", "store", "getelementptr"}
        or _memory_intrinsic(inst)
    ]


class _Plan(NamedTuple):
    blocks: list["ValueRef"]
    memory: _ArrayContext
    literals: dict
    issues: list[str]
    issue_instructions: dict[int, "ValueRef"]


def _plan(
    function: "ValueRef",
    arrays: Mapping[str, LLVMArray],
    infer_arrays: bool,
    bound: frozenset[str],
) -> "_Plan":
    """Validate the entire function before constructing any graph."""
    issues = []
    signature = function.global_value_type
    if signature.is_function_vararg:
        issues.append("Variadic functions are unsupported.")
    return_type = str(signature.get_function_return())
    if return_type != "void" and not _supported_type(signature.get_function_return()):
        issues.append(
            "Unsupported return type; expected supported scalars, fixed aggregates or void."
        )
    arguments = list(function.arguments)
    blocks = _ordered_blocks(function, issues)
    instructions = [inst for block in blocks for inst in block.instructions]
    globals_ = list(function.module.global_variables)
    if infer_arrays or globals_:
        arrays = _infer_arrays(
            function, globals_, instructions, arrays, issues, infer_arrays=infer_arrays
        )
    memory = _ArrayContext(function, globals_, arrays, issues, bound=bound)
    issues.extend(
        f"Unsupported argument {argument}: expected float/double, integer, i1, or a configured array pointer."
        for argument in arguments
        if not _supported_type(argument.type) and argument not in memory.pointers
    )
    # Validate routing using placeholders, preserving undefined lanes only
    # until they are overwritten or discarded. Cache decoded LLVM literals.
    literals = {}
    routes = {}

    def placeholder(value):
        if value in routes:
            return routes[value]
        if str(value.type) == "i1" and value.value_kind.name == "constant_int":
            return Constant(
                bool(value.get_constant_value()), signal_type=SignalType.BOOLEAN
            )
        if value.is_constant and value.value_kind.name not in {
            "constant_fp",
            "constant_int",
        }:
            if value not in literals:
                literals[value] = _typed_literal(value.type, str(value))
            return literals[value]
        return _map_type(value.type, lambda *_: True)

    def validate(inst):
        operands = list(inst.operands)
        opcode = inst.opcode
        if opcode in _ASSIGNMENTS or (
            opcode in {"ret", "store"} and operands and _composite(operands[0].type)
        ):
            try:
                data = operands[:1] if opcode == "store" else operands
                if not all(_supported_type(arg.type) for arg in data):
                    raise ValueError("Unsupported aggregate or vector element type")
                if opcode in _ASSIGNMENTS:
                    routes[inst] = _route(inst, operands, placeholder)
                    if routes[inst] is None:
                        raise ValueError("Extraction of an undefined element")
                elif any(item is None for item in _leaves(placeholder(operands[0]))):
                    raise ValueError("Undefined element in return or store")
            except ValueError as exc:
                issues.append(f"{exc}: {str(inst).strip()}")
            if opcode != "store":
                return
        if opcode in {"getelementptr", "load", "store"} or _memory_intrinsic(inst):
            try:
                memory.plan(inst)
            except _UnsupportedMemory as exc:
                issues.append(f"{exc} Instruction: {str(inst).strip()}")
            return
        reduction = None
        if opcode == "call":
            symbol = _scalar_symbol(operands[-1].name)
            reduction = _reduction(operands[-1].name)
            data_operands = operands[:-1]
            if reduction:
                arity = 2 if reduction in {"fadd", "fmul"} else 1
                supported = (
                    len(data_operands) == arity
                    and data_operands[-1].type.type_kind.name == "vector"
                    and _lane_type(data_operands[-1].type) == str(inst.type)
                )
            else:
                supported = (
                    symbol in _INTRINSICS
                    and len(data_operands) == _INTRINSICS[symbol][1]
                )
            supported = supported and operands[-1].value_kind.name == "function"
        else:
            supported = opcode in {
                *_BINARY,
                "fneg",
                "ret",
                "fcmp",
                "icmp",
                "fpext",
                "fptrunc",
                "select",
                "phi",
                "br",
                "switch",
                "and",
                "or",
                "xor",
            }
            data_operands = operands
            if opcode == "switch":
                data_operands = operands[:1]
                try:
                    literals[inst] = _switch_cases(inst)
                except ValueError as exc:
                    issues.append(f"{exc}: {str(inst).strip()}")
            elif opcode == "br":
                data_operands = operands[:1] if len(operands) == 3 else []
        if not supported:
            issues.append(f"Unsupported LLVM instruction: {str(inst).strip()}")
            return
        # LLVM verification establishes matching vector widths and legal
        # broadcasts. Check the B-ASIC operation subset on the scalar types.
        result_type = _lane_type(inst.type)
        result_types = _FLOAT_TYPES
        if opcode in {"fcmp", "icmp", "and", "or", "xor"}:
            result_types = {"i1"}
        elif opcode in {"select", "phi"} or reduction:
            result_types = _VALUE_TYPES
        elif opcode in {"add", "sub"}:
            result_types = set()
        if (
            opcode not in {"ret", "br", "switch"}
            and result_type not in result_types
            and not (
                (opcode in {"add", "sub", "select", "phi"} or reduction)
                and _is_integer_type(result_type)
            )
        ):
            issues.append(f"Unsupported result type: {str(inst).strip()}")
        operand_types = _FLOAT_TYPES
        if opcode in {"select", "phi", "ret"} or reduction:
            operand_types = _VALUE_TYPES
        elif opcode in {"icmp", "switch", "br", "and", "or", "xor"}:
            operand_types = {"i1"}
        for operand in data_operands:
            typ = _lane_type(operand.type)
            valid_type = typ in operand_types or (
                (
                    opcode in {"add", "sub", "select", "phi", "ret", "icmp", "switch"}
                    or reduction
                )
                and _is_integer_type(typ)
            )
            if not valid_type or (
                operand.type.type_kind.name != "vector"
                and operand.value_kind.name
                not in {
                    "argument",
                    "instruction",
                    "constant_fp",
                    "constant_int",
                }
            ):
                issues.append(f"Unsupported operand {operand} in {str(inst).strip()}")
        if inst.type.type_kind.name == "vector" or reduction:
            try:
                args = [placeholder(arg) for arg in data_operands]
                if reduction:
                    if any(item is None for item in args[-1]):
                        raise ValueError("Undefined element in vector reduction")
                else:
                    routes[inst] = _map_lanes(inst, args, lambda *_: True)
            except ValueError as exc:
                issues.append(f"{exc}: {str(inst).strip()}")
        if opcode == "icmp" and _comparison_predicate(inst) not in _ICMP:
            issues.append(f"Unsupported integer comparison: {str(inst).strip()}")
        if opcode == "fcmp" and _comparison_predicate(inst) not in {
            *_FCMP,
            "ord",
            "uno",
            "true",
            "false",
        }:
            issues.append(f"Unsupported floating-point comparison: {str(inst).strip()}")
        # Operand bundles could otherwise be mistaken for ordinary call arguments.
        if opcode == "call" and re.search(r"\]\s*(?:,\s*!.*)?$", str(inst)):
            issues.append(f"Call operand bundles are unsupported: {str(inst).strip()}")

    issue_instructions = {}
    for inst in instructions:
        start = len(issues)
        validate(inst)
        for index in range(start, len(issues)):
            issue_instructions[index] = inst
    memory.validate_paths(
        blocks, {block: _successors(block) for block in blocks}, issue_instructions
    )
    return _Plan(blocks, memory, literals, issues, issue_instructions)


def _build(function, plan, source_map):
    """Emit the chosen validation plan without any LLVM mutations."""
    blocks, memory, literals = plan.blocks, plan.memory, plan.literals
    signature = function.global_value_type

    inputs, values = memory.create_inputs()
    values.update(literals)

    def source(value: "ValueRef") -> "SignalSourceProvider":
        if value not in values:
            values[value] = (
                Constant(
                    bool(value.get_constant_value()), signal_type=SignalType.BOOLEAN
                )
                if str(value.type) == "i1"
                else Constant(_signed_index(value), signal_type=SignalType.INTEGER)
                if _is_integer_type(str(value.type))
                else Constant(float(value.get_constant_value()))
            )
        return values[value]

    true = Constant(True, signal_type=SignalType.BOOLEAN)
    false = Constant(False, signal_type=SignalType.BOOLEAN)

    def choose(condition, yes, no, name=""):
        if condition is true or yes is no:
            return yes
        if condition is false:
            return no
        return Select(condition, yes, no, name=name)

    def compare_integer(predicate, a, b, operand_type, name):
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
            return Comparison(op, choose(a, one, zero), choose(b, one, zero), name=name)
        if predicate.startswith("s"):
            return Comparison(op, a, b, name=name)
        # Inputs and LLVM literals use signed representatives. For opposite
        # signs unsigned ordering is exactly the reverse of signed ordering.
        zero = Constant(0, signal_type=SignalType.INTEGER)
        negative_a = Comparison("<", a, zero)
        negative_b = Comparison("<", b, zero)
        return choose(
            Comparison("==", negative_a, negative_b),
            Comparison(op, a, b),
            negative_b if op.startswith("<") else negative_a,
            name,
        )

    def compare(predicate, a, b, name):
        if predicate in {"true", "false"}:
            return true if predicate == "true" else false
        if predicate in {"oeq", "une", "olt", "ole", "ogt", "oge"}:
            return Comparison(_FCMP[predicate], a, b, name=name)
        ordered = choose(Comparison("==", a, a), Comparison("==", b, b), false)
        if predicate == "ord":
            return ordered
        if predicate == "uno":
            return choose(ordered, false, true, name)
        result = Comparison(_FCMP[predicate], a, b)
        return choose(
            ordered, result, true if predicate.startswith("u") else false, name
        )

    def intrinsic(symbol, args, name):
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
            result = choose(Comparison("==", a, b), choose(preferred, a, b), result)
            # Propagate either NaN, independent of operand order.
            return choose(
                Comparison("==", a, a),
                choose(Comparison("==", b, b), result, b),
                a,
                name,
            )
        # minnum/maxnum prefer the number if just one operand is NaN.
        return choose(
            Comparison("==", a, a), choose(Comparison("==", b, b), result, a), b, name
        )

    def merge(incoming):
        # Incoming edge predicates are mutually exclusive. The fallback is
        # observed only when its block is reached; enclosing merges guard it.
        result = incoming[-1][1]
        for condition, value in reversed(incoming[:-1]):
            result = choose(condition, value, result)
        return result

    def boolean(opcode, a, b, name):
        if opcode == "and":
            return choose(a, b, false, name)
        if opcode == "or":
            return choose(a, true, b, name)
        return choose(a, choose(b, false, true), b, name)

    def reduce_lanes(kind, args, name, typ):
        lanes = args[-1]
        if kind in {"fadd", "fmul"}:
            result = args[0]
        else:
            result, *lanes = lanes
        for i, lane in enumerate(lanes):
            step = name if i == len(lanes) - 1 else ""
            if kind in _BINARY:
                result = _BINARY[kind](result, lane, name=step)
            elif kind in {"and", "or", "xor"}:
                result = boolean(kind, result, lane, step)
            elif kind.startswith("f"):
                op = {"fmin": "minnum", "fmax": "maxnum"}.get(kind, kind[1:])
                suffix = "f32" if typ == "float" else "f64"
                result = intrinsic(f"llvm.{op}.{suffix}", (result, lane), step)
            else:
                pred = kind[0] + ("lt" if kind.endswith("min") else "gt")
                test = compare_integer(pred, result, lane, typ, "")
                result = choose(test, result, lane, step)
        return result

    def compute(inst, operands):
        """Use identical scalar semantics for a scalar or each fixed vector lane."""
        opcode = inst.opcode
        if opcode == "call":
            symbol = operands[-1].name
            args = [source(arg) for arg in operands[:-1]]
            if kind := _reduction(symbol):
                return reduce_lanes(kind, args, inst.name, str(inst.type))
            symbol = _scalar_symbol(symbol)
        else:
            args = [source(arg) for arg in operands]
        if opcode in {"icmp", "fcmp"}:
            predicate = _comparison_predicate(inst)
            typ = _lane_type(operands[0].type)
        if opcode == "phi":
            conditions = [edges[inst.block][pred] for pred in inst.incoming_blocks]

        def scalar(items, name):
            if opcode == "phi":
                return merge(list(zip(conditions, items, strict=True)))
            if opcode == "icmp":
                return compare_integer(predicate, *items, typ, name)
            if opcode == "fcmp":
                return compare(predicate, *items, name)
            if opcode == "select":
                return Select(*items, name=name)
            if opcode in {"and", "or", "xor"}:
                return boolean(opcode, *items, name)
            if opcode == "call":
                return intrinsic(symbol, items, name)
            operation = Negation if opcode == "fneg" else _BINARY[opcode]
            return operation(*items, name=name)

        return _map_lanes(inst, args, scalar)

    edges = {block: {} for block in blocks}
    states = {}
    returns = []

    def initial(address):
        return (
            memory._delay(address)
            if memory.arrays[address[0]].role == "state"
            else memory.array_inputs[address]
        )

    def merged_state(incoming):
        # Inout/state values missing from a predecessor retain their initial value.
        # Partially initialized output-only values cannot be loaded until a later
        # store defines them on every path (validated before building the graph).
        addresses = set().union(*(state.keys() for _, state in incoming))
        return {
            address: merge(
                [
                    (
                        condition,
                        state[address] if address in state else initial(address),
                    )
                    for condition, state in incoming
                ]
            )
            for address in sorted(addresses)
            if memory.arrays[address[0]].role != "output"
            or all(address in state for _, state in incoming)
        }

    for block in blocks:
        incoming = edges[block].items()
        path = true if not incoming else false
        for _, condition in incoming:
            path = choose(condition, true, path)
        memory.current = (
            merged_state([(condition, states[pred]) for pred, condition in incoming])
            if incoming
            else {}
        )
        for inst in block.instructions:
            operands = list(inst.operands)
            opcode = inst.opcode
            if opcode == "ret":
                returns.append(
                    (
                        path,
                        source(operands[0]) if operands else None,
                        memory.current.copy(),
                    )
                )
            elif opcode in {"br", "switch"}:
                targets = _successors(block)
                if opcode == "switch":
                    # Also handle switches retained by LLVM (e.g. optnone).
                    selector = source(operands[0])
                    matches = [
                        Comparison("==", selector, case) for case in literals[inst]
                    ]
                    default = path
                    for match in matches:
                        default = choose(match, false, default)
                    conditions = [
                        default,
                        *(choose(path, match, false) for match in matches),
                    ]
                elif len(operands) == 1:
                    conditions = [path]
                else:
                    condition = source(operands[0])
                    conditions = [
                        choose(path, condition, false),
                        choose(condition, false, path),
                    ]
                for target, condition in zip(targets, conditions, strict=True):
                    predecessors = edges[target]
                    predecessors[block] = (
                        choose(condition, true, predecessors[block])
                        if block in predecessors
                        else condition
                    )
            elif opcode in _ASSIGNMENTS:
                values[inst] = _route(inst, operands, source)
            elif opcode in {"fpext", "fptrunc"}:
                values[inst] = source(operands[0])
            elif opcode == "load":
                values[inst] = memory.load(inst)
            elif opcode == "store":
                memory.store(inst, source(operands[0]))
            elif opcode == "call" and inst in memory.accesses:
                memory.store(inst)
            elif opcode != "getelementptr":
                values[inst] = compute(inst, operands)
        states[block] = memory.current.copy()
    memory.current = merged_state([(path, state) for path, _, state in returns])
    paths = [path for path, _, _ in returns]
    outputs = (
        []
        if str(signature.get_function_return()) == "void"
        else [
            Output(merge(list(zip(paths, lane, strict=True))), real_valued=True)
            for lane in zip(*(_leaves(value) for _, value, _ in returns), strict=True)
        ]
    )
    outputs.extend(memory.outputs())
    graph = SFG(inputs, outputs, name=function.name)
    if source_map is not None:
        locations = _operation_locations(function, graph, plan, values)
        source_map.clear()
        source_map.update(locations)
    return graph


def llvm_file_to_sfg(
    path: str | os.PathLike[str],
    function_name: str | None = None,
    *,
    specialize: _Bindings | None = None,
    arrays: Mapping[str, LLVMArray] | None = None,
    infer_arrays: bool = False,
    source_map: dict[str, LLVMSourceLocation] | None = None,
) -> SFG:
    """Read a textual LLVM IR file and import it with :func:`llvm_to_sfg`."""
    return llvm_to_sfg(
        Path(path).read_text(encoding="utf-8"),
        function_name,
        specialize=specialize,
        arrays=arrays,
        infer_arrays=infer_arrays,
        source_map=source_map,
    )
