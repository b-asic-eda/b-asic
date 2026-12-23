"""Conservative defaults for LLVM array interfaces and persistent state."""

import math
import re
import struct

from b_asic.llvm._memory import (
    LLVMArray,
    _access_type,
    _ArrayContext,
    _memory_intrinsic,
    _shape,
    _UnsupportedMemory,
)

_NUMBER = r"(?:0x[0-9A-Fa-f]{16}|[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"


def _global_initial_values(value, size, element):
    """Read scalar, explicit aggregate, or all-zero floating initializers."""
    text = str(value)
    match = re.search(
        rf"\b(?:global|constant)\s+{re.escape(str(value.global_value_type))}\s+(.*)",
        text,
    )
    if match is None:
        raise _UnsupportedMemory("No supported global initializer is available.")
    initializer = match[1]
    if initializer.startswith("zeroinitializer"):
        return [0.0] * size
    if str(value.global_value_type) in {"float", "double"}:
        tokens = [initializer.split(",", 1)[0].strip()]
    else:
        tokens = re.findall(rf"\b{element}\s+({_NUMBER})(?=\s*[,\]])", initializer)
    if len(tokens) != size or any(
        re.fullmatch(_NUMBER, token) is None for token in tokens
    ):
        raise _UnsupportedMemory(
            "Global reset values require an explicit LLVMArray mapping."
        )
    return [
        struct.unpack(">d", struct.pack(">Q", int(token, 16)))[0]
        if token.startswith("0x")
        else float(token)
        for token in tokens
    ]


def _infer_arrays(function, globals_, instructions, explicit, issues):
    """Infer accessed extents/roles; explicit mappings always take precedence."""
    arguments = list(function.arguments)
    names = {arg: arg.name or f"arg{index}" for index, arg in enumerate(arguments)}
    origins = {arg: name for arg, name in names.items() if str(arg.type) == "ptr"}
    globals_by_name = {"@" + value.name: value for value in globals_}
    origins.update({value: name for name, value in globals_by_name.items()})
    tokens = {}
    candidates = {
        name: LLVMArray("inout", 2**63)
        for name in origins.values()
        if name not in globals_by_name
    }
    for name, value in globals_by_name.items():
        token = re.match(r'(@(?:"(?:[^"\\]|\\.)*"|[-a-zA-Z$._0-9]+))\s*=', str(value))
        if token:
            tokens[token[1]] = name
        try:
            dimensions, element = _shape(str(value.global_value_type))
            if element in {"float", "double"} and math.prod(dimensions) > 0:
                candidates[name] = LLVMArray(
                    "inout", math.prod(dimensions), element_type=element
                )
        except _UnsupportedMemory:
            pass

    def origin(pointer):
        if pointer in origins:
            return origins[pointer]
        if pointer.value_kind.name == "constant_expr":
            return next(
                (
                    name
                    for token, name in tokens.items()
                    if re.search(re.escape(token) + r"(?=[,\s)])", str(pointer))
                ),
                None,
            )
        return None

    types = {
        name: {arr.element_type}
        for name, arr in candidates.items()
        if name in globals_by_name
    }
    copies = []
    for inst in instructions:
        operands = list(inst.operands)
        if inst.opcode == "getelementptr":
            name = origin(operands[0])
            if name is not None:
                origins[inst] = name
                match = re.search(
                    r"getelementptr(?:\s+(?:inbounds|nuw|nusw))*\s+([^,]+),", str(inst)
                )
                if match:
                    try:
                        _, element = _shape(match[1])
                    except _UnsupportedMemory:
                        continue
                    if element != "i8":
                        types.setdefault(name, set()).add(element)
        elif inst.opcode in {"load", "store"}:
            name = origin(operands[0] if inst.opcode == "load" else operands[1])
            if name is not None:
                types.setdefault(name, set()).add(
                    _access_type(
                        inst.type if inst.opcode == "load" else operands[0].type
                    )[0]
                )
        elif _memory_intrinsic(inst) == "memcpy":
            dst, src = origin(operands[0]), origin(operands[1])
            if (
                dst
                and src
                and operands[2].value_kind.name == "constant_int"
                and operands[2].get_constant_value()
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
            candidates[name] = LLVMArray(
                "inout", candidates[name].size, element_type=next(iter(elements))
            )
    for name, array in explicit.items():
        candidates[name] = LLVMArray(
            "inout", array.size, element_type=array.element_type
        )

    probe = _ArrayContext(function, globals_, candidates, [])
    accesses = {}
    for inst in instructions:
        if inst.opcode not in {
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
        if global_value is not None and not global_value.is_declaration:
            try:
                initial = _global_initial_values(
                    global_value, candidate.size, candidate.element_type
                )
            except _UnsupportedMemory as exc:
                issues.append(f"Cannot infer state {name!r}: {exc}")
                continue
            inferred[name] = LLVMArray(
                "state",
                candidate.size,
                initial_values=initial,
                element_type=candidate.element_type,
            )
        else:
            role = "inout" if reads and writes else "input" if reads else "output"
            size = (
                candidate.size if global_value is not None else max(reads | writes) + 1
            )
            inferred[name] = LLVMArray(role, size, element_type=candidate.element_type)
    for name in names.values():
        if name in candidates and name not in inferred:
            issues.append(
                f"Cannot infer {name!r} from constant accesses; provide an LLVMArray mapping."
            )
    return inferred
