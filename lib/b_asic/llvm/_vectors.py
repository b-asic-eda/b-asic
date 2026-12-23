"""Scalar views of fixed-width LLVM operations for validation and lowering."""

import re

from b_asic.core_operations import Constant


def _lane_type(typ):
    """Keep scalable vectors distinct: they have no compile-time lane count."""
    if typ.type_kind.name == "vector":
        typ = next(iter(typ.elements))
    return str(typ)


def _scalar_symbol(symbol):
    """Use the same intrinsic implementations for scalar and vector overloads."""
    return re.sub(r"\.v\d+(f32|f64)$", r".\1", symbol)


def _reduction(symbol):
    """Return the reduction kind only for supported scalar operations."""
    match = re.fullmatch(r"llvm\.vector\.reduce\.(\w+)\.v\d+(f32|f64|i\d+)", symbol)
    if not match:
        return None
    kind, element = match.groups()
    if element == "i1":
        supported = {"and", "or", "xor"}
    elif element.startswith("i"):
        supported = {"add", "smin", "smax", "umin", "umax"}
    else:
        supported = {"fadd", "fmul", "fmin", "fmax", "fminimum", "fmaximum"}
    return kind if kind in supported else None


def _map_lanes(inst, args, emit):
    """Apply one scalar rule per lane, broadcasting a scalar select condition."""
    if inst.type.type_kind.name != "vector":
        return emit(args, inst.name)
    width = inst.type.element_count
    columns = [arg if isinstance(arg, tuple) else (arg,) * width for arg in args]
    result = []
    for i, lane in enumerate(zip(*columns, strict=True)):
        if inst.opcode == "select" and isinstance(lane[0], Constant):
            # Poison in the unselected arm does not affect the result.
            value = lane[1] if lane[0].value else lane[2]
        elif any(item is None for item in lane):
            # A later shuffle or insertion may discard this lane. Only reject
            # undefined lanes when read as scalars, reduced, returned or stored.
            value = None
        else:
            value = emit(lane, f"{inst.name}[{i}]" if inst.name else "")
        result.append(value)
    return tuple(result)
