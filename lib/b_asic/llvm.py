"""
Import static scalar LLVM functions as signal flow graphs.

The optional ``llvm`` extra supplies llvmlite. Compiling source additionally
requires Clang (C/C++) or rustc (Rust) with LLVM IR compatible with llvmlite.
See :doc:`/llvm` for the supported subset and source-writing guidance.
"""

import os
import re
import subprocess
import warnings
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from b_asic._llvm_inference import _infer_arrays
from b_asic._llvm_memory import (
    LLVMArray,
    _ArrayContext,
    _signed_index,
    _UnsupportedMemory,
)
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
from b_asic.sfg import SFG
from b_asic.signal_type import SignalType
from b_asic.special_operations import Output

if TYPE_CHECKING:
    from llvmlite.binding import ValueRef

    from b_asic.port import SignalSourceProvider

__all__ = [
    "LLVMArray",
    "LLVMImportWarning",
    "UnsupportedLLVMError",
    "c_to_sfg",
    "cpp_to_sfg",
    "llvm_file_to_sfg",
    "llvm_to_sfg",
    "rust_to_sfg",
]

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


def _is_integer_type(type_text: str) -> bool:
    """Recognize scalar LLVM integers, keeping i1 reserved for booleans."""
    return type_text != "i1" and re.fullmatch(r"i[1-9]\d*", type_text) is not None


def _is_value_type(type_text: str) -> bool:
    return type_text in _VALUE_TYPES or _is_integer_type(type_text)


def _comparison_predicate(inst: "ValueRef") -> str:
    """Read the predicate after any LLVM floating-point fast-math flags."""
    match = re.search(
        r"\bfcmp\s+(?:(?:fast|reassoc|nnan|ninf|nsz|arcp|contract|afn)\s+)*(\w+)",
        str(inst),
    )
    return match[1] if match else ""


def _successors(block: "ValueRef") -> list["ValueRef"]:
    terminator = list(block.instructions)[-1]
    if terminator.opcode != "br":
        return []
    operands = list(terminator.operands)
    # LLVM exposes conditional branch operands as condition, false, true.
    return operands if len(operands) == 1 else [operands[2], operands[1]]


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


def _binding():
    """Load the optional dependency only when an importer is used."""
    try:
        from llvmlite import binding  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "LLVM import requires llvmlite; install B-ASIC with 'pip install b-asic[llvm]'."
        ) from exc
    return binding


def llvm_to_sfg(
    ir: str,
    function_name: str | None = None,
    *,
    arrays: Mapping[str, LLVMArray] | None = None,
    infer_arrays: bool = False,
) -> SFG:
    """
    Convert textual LLVM IR to an SFG using llvmlite.

    Parameters
    ----------
    ir : str
        LLVM assembly text containing scalar code and acyclic conditionals.
    function_name : str, optional
        Exact LLVM symbol to import. Required if several definitions exist.
    arrays : mapping of str to LLVMArray, optional
        Interpret pointer arguments by name and globals by ``@name``. Input
        and output arrays can use memory or ordinary stream ports. State
        arrays use delays.
        Different configured names denote disjoint storage.
    infer_arrays : bool, default: False
        Infer unconfigured pointer I/O from constant accesses and defined globals
        as state using their LLVM initializers. Explicit arrays override defaults.

    Returns
    -------
    SFG
        Arguments in declaration order, with input/inout pointers expanded into
        element ports. A scalar return, if any, precedes output-array writes.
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
    Integers use ``SignalType.INTEGER`` and support assignment, ``add``, and
    ``sub`` only, including selection through select/phi nodes.
    Floating-point comparisons, boolean logic, selects, and acyclic branches/phi
    nodes become comparisons and selectors. Both arithmetic branches execute;
    selectors do not provide short-circuit evaluation or guard invalid arithmetic.
    Configured arrays support constant-address GEPs, scalar loads and stores,
    and void returns. Array values are merged across acyclic branches. Unwritten
    inout/state branches retain their input/previous value. Output-only elements
    must be initialized on every path before a load or return.
    Cyclic control flow, dynamic
    addressing, vectors, integer arrays, other integer arithmetic, conversions,
    and other calls are rejected, including unused instructions. Other functions
    are not inspected.
    """
    binding = _binding()
    try:
        module = binding.parse_assembly(ir)
    except RuntimeError as exc:
        raise ValueError(f"Cannot parse LLVM IR: {exc}") from exc
    with module:
        try:
            module.verify()
        except RuntimeError as exc:
            raise ValueError(f"Invalid LLVM IR: {exc}") from exc
        functions = [fn for fn in module.functions if not fn.is_declaration]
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
                    f"No LLVM function definition named {function_name!r}."
                )
        return _function_to_sfg(
            function, list(module.global_variables), arrays or {}, infer_arrays
        )


def _function_to_sfg(
    function: "ValueRef",
    globals_: Sequence["ValueRef"],
    arrays: Mapping[str, LLVMArray],
    infer_arrays: bool = False,
) -> SFG:
    """Validate the entire function before constructing any graph."""
    issues = []
    signature = function.global_value_type
    if signature.is_function_vararg:
        issues.append("Variadic functions are unsupported.")
    return_type = str(signature.get_function_return())
    if return_type != "void" and not _is_value_type(return_type):
        issues.append(
            "The function must return a scalar float/double, integer, i1, or void."
        )
    arguments = list(function.arguments)
    blocks = _ordered_blocks(function, issues)
    instructions = [inst for block in blocks for inst in block.instructions]
    if infer_arrays:
        arrays = _infer_arrays(function, globals_, instructions, arrays, issues)
    memory = _ArrayContext(function, globals_, arrays, issues)
    issues.extend(
        f"Unsupported argument {argument}: expected float/double, integer, i1, or a configured array pointer."
        for argument in arguments
        if not _is_value_type(str(argument.type)) and argument not in memory.pointers
    )
    for inst in instructions:
        operands = list(inst.operands)
        opcode = inst.opcode
        if opcode in {"getelementptr", "load", "store"}:
            try:
                memory.plan(inst)
            except _UnsupportedMemory as exc:
                issues.append(f"{exc} Instruction: {str(inst).strip()}")
            continue
        if opcode == "call":
            supported = (
                operands[-1].name in _INTRINSICS
                and operands[-1].value_kind.name == "function"
                and len(operands) - 1 == _INTRINSICS[operands[-1].name][1]
            )
            data_operands = operands[:-1]
        else:
            supported = opcode in {
                *_BINARY,
                "fneg",
                "ret",
                "fcmp",
                "select",
                "phi",
                "br",
                "and",
                "or",
                "xor",
            }
            data_operands = operands
            if opcode == "br":
                data_operands = operands[:1] if len(operands) == 3 else []
        if not supported:
            issues.append(f"Unsupported LLVM instruction: {str(inst).strip()}")
            continue
        result_types = _FLOAT_TYPES
        if opcode in {"fcmp", "and", "or", "xor"}:
            result_types = {"i1"}
        elif opcode in {"select", "phi"}:
            result_types = _VALUE_TYPES
        elif opcode in {"add", "sub"}:
            result_types = set()
        if (
            opcode not in {"ret", "br"}
            and str(inst.type) not in result_types
            and not (
                opcode in {"add", "sub", "select", "phi"}
                and _is_integer_type(str(inst.type))
            )
        ):
            issues.append(f"Unsupported result type: {str(inst).strip()}")
        operand_types = _FLOAT_TYPES
        if opcode in {"select", "phi", "ret"}:
            operand_types = _VALUE_TYPES
        elif opcode in {"br", "and", "or", "xor"}:
            operand_types = {"i1"}
        issues.extend(
            f"Unsupported operand {operand} in {str(inst).strip()}"
            for operand in data_operands
            if (
                str(operand.type) not in operand_types
                and not (
                    opcode in {"add", "sub", "select", "phi", "ret"}
                    and _is_integer_type(str(operand.type))
                )
            )
            or (
                operand.value_kind.name
                not in {
                    "argument",
                    "instruction",
                    "constant_fp",
                }
                and not (
                    _is_value_type(str(operand.type))
                    and operand.value_kind.name == "constant_int"
                )
            )
        )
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
    memory.validate_paths(blocks, {block: _successors(block) for block in blocks})
    if issues:
        for issue in issues:
            warnings.warn(f"{function.name}: {issue}", LLVMImportWarning, stacklevel=3)
        raise UnsupportedLLVMError(
            f"Cannot import {function.name!r}: {len(issues)} unsupported construct(s)."
        )

    inputs, values = memory.create_inputs()
    for argument in arguments:
        if str(argument.type) == "i1":
            values[argument].source.operation.signal_type = SignalType.BOOLEAN
        elif _is_integer_type(str(argument.type)):
            values[argument].source.operation.signal_type = SignalType.INTEGER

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

    def compare(inst, a, b):
        predicate = _comparison_predicate(inst)
        if predicate in {"true", "false"}:
            return true if predicate == "true" else false
        if predicate in {"oeq", "une", "olt", "ole", "ogt", "oge"}:
            return Comparison(_FCMP[predicate], a, b, name=inst.name)
        ordered = choose(Comparison("==", a, a), Comparison("==", b, b), false)
        if predicate == "ord":
            return ordered
        if predicate == "uno":
            return choose(ordered, false, true, inst.name)
        result = Comparison(_FCMP[predicate], a, b)
        return choose(
            ordered, result, true if predicate.startswith("u") else false, inst.name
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

    edges = {}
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
        incoming = [
            (pred, condition)
            for (pred, target), condition in edges.items()
            if target == block
        ]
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
            elif opcode == "br":
                targets = _successors(block)
                conditions = (
                    [path]
                    if len(operands) == 1
                    else [
                        choose(path, source(operands[0]), false),
                        choose(path, choose(source(operands[0]), false, true), false),
                    ]
                )
                for target, condition in zip(targets, conditions, strict=True):
                    key = (block, target)
                    edges[key] = (
                        choose(condition, true, edges[key])
                        if key in edges
                        else condition
                    )
            elif opcode == "phi":
                values[inst] = merge(
                    [
                        (edges[pred, block], source(value))
                        for pred, value in zip(
                            inst.incoming_blocks, operands, strict=True
                        )
                    ]
                )
            elif opcode == "fcmp":
                values[inst] = compare(inst, *(source(arg) for arg in operands))
            elif opcode == "select":
                values[inst] = Select(
                    *(source(arg) for arg in operands), name=inst.name
                )
            elif opcode in {"and", "or", "xor"}:
                a, b = (source(arg) for arg in operands)
                if opcode == "and":
                    values[inst] = choose(a, b, false, inst.name)
                elif opcode == "or":
                    values[inst] = choose(a, true, b, inst.name)
                else:
                    values[inst] = choose(a, choose(b, false, true), b, inst.name)
            elif opcode == "load":
                values[inst] = memory.load(inst)
            elif opcode == "store":
                memory.store(inst, source(operands[0]))
            elif opcode == "call":
                values[inst] = intrinsic(
                    operands[-1].name, [source(arg) for arg in operands[:-1]], inst.name
                )
            elif opcode != "getelementptr":
                operation = Negation if opcode == "fneg" else _BINARY[opcode]
                values[inst] = operation(
                    *(source(arg) for arg in operands), name=inst.name
                )
        states[block] = memory.current.copy()
    memory.current = merged_state([(path, state) for path, _, state in returns])
    outputs = (
        []
        if str(signature.get_function_return()) == "void"
        else [
            Output(
                merge([(path, value) for path, value, _ in returns]), real_valued=True
            )
        ]
    )
    outputs.extend(memory.outputs())
    return SFG(inputs, outputs, name=function.name)


def llvm_file_to_sfg(
    path: str | os.PathLike[str],
    function_name: str | None = None,
    *,
    arrays: Mapping[str, LLVMArray] | None = None,
    infer_arrays: bool = False,
) -> SFG:
    """Read a textual LLVM IR file and import it with :func:`llvm_to_sfg`."""
    return llvm_to_sfg(
        Path(path).read_text(encoding="utf-8"),
        function_name,
        arrays=arrays,
        infer_arrays=infer_arrays,
    )


def _run_compiler(command: list[str], compiler: str) -> str:
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(
            f"{compiler} failed (exit {result.returncode}):\n{result.stderr or result.stdout}"
        )
    if result.stderr.strip():
        warnings.warn(result.stderr.strip(), LLVMImportWarning, stacklevel=3)
    return result.stdout


def c_to_sfg(
    path: str | os.PathLike[str],
    function_name: str | None = None,
    *,
    clang: str | os.PathLike[str] = "clang",
    language: str | None = None,
    extra_args: Sequence[str] = (),
    arrays: Mapping[str, LLVMArray] | None = None,
    infer_arrays: bool = False,
) -> SFG:
    """
    Compile a C or C++ file to optimized LLVM IR, then attempt SFG import.

    Parameters
    ----------
    path : path-like
        Source file. ``.c`` selects C; other suffixes select C++.
    function_name : str, optional
        Exact LLVM function symbol; C++ entry points should use ``extern "C"``.
    clang : path-like, default: "clang"
        Clang executable compatible with llvmlite's LLVM reader.
    language : {"c", "c++"}, optional
        Override language detection. Defaults to C11 or C++17 respectively.
    extra_args : sequence of str
        Additional compiler arguments, for example ``["-Iinclude", "-DCOUNT=4"]``
        or ``["-std=c++20"]``. Paths are relative to the current working directory.
        Passed as individual arguments without a shell.
    arrays : mapping of str to LLVMArray, optional
        Array roles and interfaces, as for :func:`llvm_to_sfg`.
    infer_arrays : bool, default: False
        Infer unconfigured array I/O and global/static state, as for :func:`llvm_to_sfg`.

    Returns
    -------
    SFG
        The translated function. Compilation occurs in a temporary directory.

    Raises
    ------
    RuntimeError
        If Clang fails; includes the compiler diagnostics.
    UnsupportedLLVMError
        If optimization leaves unsupported constructs in the selected function.
    FileNotFoundError
        If the source file or compiler cannot be found.

    Notes
    -----
    Requests O3 optimization, aggressive full loop unrolling and inlining, and
    disables vectorization and floating-point contraction. These are requests,
    not guarantees: the importer checks the resulting IR. Compiler diagnostics
    are surfaced as :class:`LLVMImportWarning`. No fast-math flags are enabled.
    """
    _binding()  # Fail before invoking a compiler if the extra is missing.
    path = Path(path).resolve(strict=True)
    if language is None:
        language = "c" if path.suffix == ".c" else "c++"
    if language not in {"c", "c++"}:
        raise ValueError("language must be 'c' or 'c++'.")
    with TemporaryDirectory(prefix="b-asic-llvm-") as directory:
        output = Path(directory) / "module.ll"
        command = [
            os.fspath(clang),
            "-x",
            language,
            "-std=c11" if language == "c" else "-std=c++17",
            *extra_args,
            "-O3",
            "-S",
            "-emit-llvm",
            "-fno-vectorize",
            "-fno-slp-vectorize",
            "-ffp-contract=off",
            "-fno-math-errno",
            "-funroll-loops",
            "-mllvm",
            "-unroll-threshold=1000000",
            "-mllvm",
            "-inline-threshold=1000000",
            "-fno-discard-value-names",
            "-o",
            str(output),
            str(path),
        ]
        _run_compiler(command, "Clang")
        return llvm_file_to_sfg(
            output, function_name, arrays=arrays, infer_arrays=infer_arrays
        )


def cpp_to_sfg(
    path: str | os.PathLike[str],
    function_name: str | None = None,
    *,
    clang: str | os.PathLike[str] = "clang",
    extra_args: Sequence[str] = (),
    arrays: Mapping[str, LLVMArray] | None = None,
    infer_arrays: bool = False,
) -> SFG:
    """Compile C++ (including constexpr) using :func:`c_to_sfg` in C++ mode."""
    return c_to_sfg(
        path,
        function_name,
        clang=clang,
        language="c++",
        extra_args=extra_args,
        arrays=arrays,
        infer_arrays=infer_arrays,
    )


def rust_to_sfg(
    path: str | os.PathLike[str],
    function_name: str | None = None,
    *,
    rustc: str | os.PathLike[str] = "rustc",
    extra_args: Sequence[str] = (),
    arrays: Mapping[str, LLVMArray] | None = None,
    infer_arrays: bool = False,
) -> SFG:
    """
    Compile a Rust library source file to optimized LLVM IR and import an SFG.

    Pass the crate root as ``path``; no Cargo build or main function is needed.
    Select a function by its exact LLVM symbol, or omit ``function_name`` if
    there is just one definition. Export a ``pub extern "C" fn`` with
    ``#[unsafe(no_mangle)]`` to keep its source name.

    The ``rustc`` executable must emit IR compatible with llvmlite. Additional
    compiler arguments, such as ``["--edition=2024"]``, are passed individually.
    Compiler warnings become :class:`LLVMImportWarning`; compilation errors
    raise :class:`RuntimeError` with the diagnostics. The supported operations
    and the ``arrays`` and ``infer_arrays`` options are the same as for
    :func:`llvm_to_sfg`. See :ref:`rust-array-state` for fixed-size Rust array
    arguments, memory or stream ports, and persistent state.
    """
    _binding()
    path = Path(path).resolve(strict=True)
    command = [
        os.fspath(rustc),
        "--crate-name",
        "b_asic_kernel",
        "--crate-type=lib",
        *extra_args,
        "--emit=llvm-ir",
        "-Copt-level=3",
        "-Ccodegen-units=1",
        "-Cpanic=abort",
        "-Cno-vectorize-loops",
        "-Cno-vectorize-slp",
        "-o",
        "-",
        str(path),
    ]
    ir = _run_compiler(command, "rustc")
    return llvm_to_sfg(ir, function_name, arrays=arrays, infer_arrays=infer_arrays)
