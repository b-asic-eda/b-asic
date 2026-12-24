"""Conservative defaults for LLVM array interfaces and persistent state."""

import math
from dataclasses import replace

from b_asic.llvm._assignments import _fields, _float_value, _leaves, _typed_literal
from b_asic.llvm._memory import (
    _GLOBAL_HEADER,
    LLVMArray,
    _ArrayContext,
    _memory_intrinsic,
    _shape,
    _UnsupportedMemory,
)


def _global_initial_values(value):
    """Decode a floating initializer without constructing graph operations."""
    text = str(value)
    match = _GLOBAL_HEADER.match(text)
    if match is None:
        raise _UnsupportedMemory("No supported global initializer is available.")
    # Ignore trailing attributes such as alignment, but not nested commas.
    initializer = next(_fields(text[match.end() :]))
    try:
        values = _typed_literal(value.ref.global_value_type, initializer, _float_value)
    except ValueError as exc:
        raise _UnsupportedMemory("Unsupported global initializer.") from exc
    initial = tuple(_leaves(values))
    if None in initial:
        raise _UnsupportedMemory(
            "Undefined global values require an explicit LLVMArray mapping."
        )
    return initial


def _pointer_shape(size, hints):
    """Keep consistent array strides without inventing unused trailing inputs."""
    if not hints:
        return (size,)
    shape = max(hints, key=len)
    if any(shape[-len(hint) :] != hint for hint in hints):
        return (size,)
    blocks, remainder = divmod(size, math.prod(shape))
    if remainder:
        return (size,)
    return shape if blocks == 1 else (blocks, *shape)


def _infer_arrays(ir, instructions, explicit, issues, *, infer_arrays):
    """Resolve defined constants and optionally infer array I/O and state."""
    arguments = ir.arguments
    layout = ir.layout
    names = {arg: arg.name or f"arg{index}" for index, arg in enumerate(arguments)}
    origins = {arg: name for arg, name in names.items() if str(arg.type) == "ptr"}
    globals_by_name = {"@" + value.name: value for value in ir.globals}
    origins.update({value: name for name, value in globals_by_name.items()})
    tokens = {}
    immutable = set()
    candidates = {
        name: LLVMArray("inout", 2**63)
        for name in origins.values()
        if infer_arrays and name not in globals_by_name
    }
    for name, value in globals_by_name.items():
        token = _GLOBAL_HEADER.match(str(value))
        if token:
            tokens[token[1]] = name
            if token[2] == "constant":
                immutable.add(name)
        if not infer_arrays and (name not in immutable or value.ref.is_declaration):
            continue
        try:
            dimensions, element = _shape(str(value.ref.global_value_type), layout)
            if element in {"float", "double"} and math.prod(dimensions) > 0:
                candidates[name] = LLVMArray(
                    "inout", shape=dimensions or (1,), element_type=element
                )
        except _UnsupportedMemory:
            pass
    if not infer_arrays and candidates.keys() <= explicit.keys():
        return explicit

    def origin(pointer):
        if pointer in origins:
            return origins[pointer]
        if pointer.value_kind.name == "constant_expr":
            try:
                return tokens.get(ir.gep(pointer).global_token)
            except _UnsupportedMemory:
                return None
        return None

    types = {
        name: {arr.element_type}
        for name, arr in candidates.items()
        if name in globals_by_name
    }
    copies = []
    shapes = {}

    def record_shape(name, pointer, dimensions, element):
        # A GEP on a derived pointer may instead describe an unrelated slice.
        if pointer in names and dimensions and element != "i8" and all(dimensions):
            shapes.setdefault(name, set()).add(tuple(dimensions))

    for inst in instructions:
        operands = inst.operands
        if inst.opcode == "alloca":
            try:
                name, local = ir.allocation(inst)
            except _UnsupportedMemory:
                continue
            origins[inst] = name
            types[name] = {local.element_type}
        elif inst.opcode == "getelementptr":
            name = origin(operands[0])
            if name is not None:
                origins[inst] = name
                try:
                    gep = ir.gep(inst)
                except _UnsupportedMemory:
                    continue
                record_shape(name, operands[0], gep.shape, gep.element)
                if gep.element != "i8":
                    types.setdefault(name, set()).add(gep.element)
        elif inst.opcode in {"load", "store"}:
            pointer = operands[0] if inst.opcode == "load" else operands[1]
            name = origin(pointer)
            if name is not None:
                typ = inst.type if inst.opcode == "load" else operands[0].type
                element, _ = ir.access_type(typ)
                types.setdefault(name, set()).add(element)
                if typ.type_kind.name == "array" and element in {"float", "double"}:
                    record_shape(name, pointer, *_shape(str(typ), layout))
        elif _memory_intrinsic(inst) == "memcpy":
            dst, src = origin(operands[0]), origin(operands[1])
            if (
                dst
                and src
                and operands[2].value_kind.name == "constant_int"
                and operands[2].constant
            ):
                copies.append((dst, src))
    for name, array in explicit.items():
        if not isinstance(array, LLVMArray):
            raise TypeError(f"Array {name!r} must be an LLVMArray.")
        types.setdefault(name, set()).add(array.element_type)
    # Opaque pointers carry no width. Propagate known types across copies,
    # but never guess a float/double layout from the byte count alone.
    changed = True
    while changed:
        changed = False
        for dst, src in copies:
            union = types.get(dst, set()) | types.get(src, set())
            if types.get(dst, set()) != union or types.get(src, set()) != union:
                types[dst] = types[src] = union
                changed = True
    for name, elements in types.items():
        if (
            name in candidates
            and len(elements) == 1
            and next(iter(elements)) in {"float", "double"}
        ):
            candidates[name] = replace(
                candidates[name], element_type=next(iter(elements))
            )
    for name, array in explicit.items():
        candidates[name] = LLVMArray(
            "inout", array.size, element_type=array.element_type
        )

    probe = _ArrayContext(ir, candidates, [])
    accesses = {}
    for inst in instructions:
        if inst.opcode not in {
            "alloca",
            "getelementptr",
            "load",
            "store",
        } and not _memory_intrinsic(inst):
            continue
        try:
            probe.plan(inst)
        except _UnsupportedMemory:
            # The regular validation reports unsupported/ambiguous accesses.
            continue
        if inst in probe.accesses:
            access = probe.accesses[inst]
            for kind, addresses in enumerate((access.reads, access.writes)):
                for name, index in addresses:
                    if name in probe.locals:
                        continue
                    groups = accesses.setdefault(name, (set(), set()))
                    groups[kind].add(index)

    inferred = dict(explicit)
    for name, (reads, writes) in accesses.items():
        if name in inferred:
            continue
        if len(types.get(name, ())) != 1:
            issues.append(
                f"Cannot infer missing or mixed element types for {name!r}; provide an LLVMArray mapping."
            )
            continue
        candidate = candidates[name]
        global_value = globals_by_name.get(name)
        if global_value is not None and not global_value.ref.is_declaration:
            role = "constant" if name in immutable else "state"
            try:
                initial = _global_initial_values(global_value)
            except _UnsupportedMemory as exc:
                issues.append(f"Cannot infer {role} {name!r}: {exc}")
                continue
            inferred[name] = replace(candidate, role=role, initial_values=initial)
        else:
            if name in immutable:
                # External constant declarations have no value to specialize.
                role = "input"
            else:
                role = "inout" if reads and writes else "input" if reads else "output"
            shape = (
                candidate.shape
                if global_value is not None
                else _pointer_shape(max(reads | writes) + 1, shapes.get(name))
            )
            inferred[name] = LLVMArray(
                role, shape=shape, element_type=candidate.element_type
            )
    for name in names.values():
        if name in candidates and name not in inferred:
            issues.append(
                f"Cannot infer {name!r} from constant accesses; provide an LLVMArray mapping."
            )
    return inferred
