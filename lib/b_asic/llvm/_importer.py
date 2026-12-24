"""
Normalize, validate and lower LLVM IR to a static signal flow graph.
"""

import os
import warnings
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import NamedTuple

from b_asic.llvm._diagnostics import LLVMAnalysis, LLVMSourceLocation, _report
from b_asic.llvm._inference import _infer_arrays
from b_asic.llvm._instructions import (
    INSTRUCTIONS,
    _Lower,
    _prepare_instructions,
    _supported_type,
)
from b_asic.llvm._ir import _IR, _Instruction, _Value
from b_asic.llvm._lowering import _build
from b_asic.llvm._memory import (
    LLVMArray,
    _ArrayContext,
    _lifetime_intrinsic,
    _memory_intrinsic,
)
from b_asic.llvm._specialization import _Bindings, _specialized_ir
from b_asic.sfg import SFG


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


def _inline(binding, module, function):
    name = function.name
    if not name:
        return function
    with (
        binding.create_pipeline_tuning_options(speed_level=3) as options,
        binding.create_pass_builder(None, options) as builder,
        binding.create_new_module_pass_manager() as inline,
    ):
        # Keep even internal alwaysinline entry points available for import.
        function.linkage = "external"
        inline.add_always_inliner_pass()
        inline.run(module, builder)
        return module.get_function(name)


def _normalize(binding, function, *, specialized, arrays, promote=True):
    """Expose static assignments before planning memory."""
    module = function.module
    with (
        binding.create_pipeline_tuning_options(speed_level=3) as options,
        binding.create_pass_builder(None, options) as builder,
        binding.create_new_function_pass_manager() as passes,
    ):
        if promote:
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
        if promote:
            # Unrolling and propagation may have made every index constant.
            passes.add_sroa_pass()
        passes.run(function, builder)
    module.verify()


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
    Fixed-size nonescaping local allocations are internal signals. Each
    loaded element must be written on every incoming path in its lifetime.
    LLVM normalization runs before validation. Remaining cycles, dynamic
    addresses, scalable vectors, external integer arrays, other integer arithmetic,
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
        function = _inline(binding, module, function)
        arrays = arrays or {}
        bound = frozenset(specialize or {})
        native = None
        if any(
            inst.opcode == "alloca"
            for block in function.blocks
            for inst in block.instructions
        ):
            # Promotion can turn a partially initialized load into an arbitrary
            # incoming value, or a valid block copy into unsupported bitcasts.
            # Keep a checked, unpromoted form for both cases.
            original = stack.enter_context(module.clone())
            local_fn = next(fn for fn in original.functions if fn.name == function.name)
            _normalize(
                binding,
                local_fn,
                specialized=bool(specialize),
                arrays=arrays,
                promote=False,
            )
            native = _plan(_IR(local_fn), arrays, infer_arrays, bound)
            if native.memory.invalid_local:
                yield local_fn, native, signatures
                return
        _normalize(binding, function, specialized=bool(specialize), arrays=arrays)
        # Validate before DCE: unused invalid accesses must not disappear.
        if native is not None and str(function) == str(local_fn):
            # Neither promotion pass changed the function. Keep using the
            # original snapshot with its owning module, not the new handles.
            module, function, plan = original, local_fn, native
        else:
            plan = _plan(_IR(function), arrays, infer_arrays, bound)
        if plan.issues:
            if native is not None and not native.issues:
                yield local_fn, native, signatures
            else:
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
            if str(function) == str(candidate):
                yield function, plan, signatures
                return
            candidate_ir = _IR(candidate)
            if _sensitive_ops(plan.ir) == _sensitive_ops(candidate_ir):
                alternate = _plan(candidate_ir, arrays, infer_arrays, bound)
                if not alternate.issues:
                    yield candidate, alternate, signatures
                    return
        yield function, plan, signatures


def _sensitive_ops(ir):
    return [
        str(inst)
        for instructions in ir.instructions.values()
        for inst in instructions
        if ((handler := INSTRUCTIONS.get(inst.opcode)) and handler.sensitive)
        or _memory_intrinsic(inst)
        or _lifetime_intrinsic(inst)
    ]


class _Plan(NamedTuple):
    ir: _IR
    blocks: list[_Value]
    memory: _ArrayContext
    steps: dict[_Value, list[tuple[_Instruction, _Lower]]]
    literals: dict
    issues: list[str]
    issue_instructions: dict[int, _Instruction]


def _plan(
    ir: _IR,
    arrays: Mapping[str, LLVMArray],
    infer_arrays: bool,
    bound: frozenset[str],
) -> "_Plan":
    """Validate the entire function before constructing any graph."""
    issues = []
    if ir.variadic:
        issues.append("Variadic functions are unsupported.")
    if str(ir.return_type) != "void" and not _supported_type(ir.return_type):
        issues.append(
            "Unsupported return type; expected supported scalars, fixed aggregates or void."
        )
    blocks = ir.ordered_blocks(issues)
    if infer_arrays or ir.globals:
        instructions = [inst for block in blocks for inst in ir.instructions[block]]
        arrays = _infer_arrays(
            ir, instructions, arrays, issues, infer_arrays=infer_arrays
        )
    memory = _ArrayContext(ir, arrays, issues, bound=bound)
    issues.extend(
        f"Unsupported argument {argument}: expected float/double, integer, i1, or a configured array pointer."
        for argument in ir.arguments
        if not _supported_type(argument.type) and argument not in memory.pointers
    )
    steps, literals, issue_instructions = _prepare_instructions(blocks, memory)
    memory.validate_paths(blocks, issue_instructions)
    return _Plan(ir, blocks, memory, steps, literals, issues, issue_instructions)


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
