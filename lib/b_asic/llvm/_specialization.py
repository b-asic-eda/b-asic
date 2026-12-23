"""Bind scalar arguments in verified LLVM IR before normalization."""

import re
import struct
from collections.abc import Mapping

type _Bindings = Mapping[str, bool | int | float]


def _literal(name, typ, value):
    """Encode a Python scalar without silently truncating integer arguments."""
    if typ == "i1":
        if type(value) not in {bool, int} or value not in (0, 1):
            raise ValueError(f"Expected a boolean or 0/1 for {name!r} (i1).")
        return "true" if value else "false"
    if re.fullmatch(r"i[1-9]\d*", typ):
        if type(value) is not int:
            raise TypeError(f"Expected an integer for {name!r} ({typ}).")
        bits = int(typ[1:])
        if not -(1 << (bits - 1)) <= value < (1 << bits):
            raise ValueError(f"Value {value} for {name!r} does not fit {typ}.")
        return str(value)
    if typ in {"float", "double"}:
        if type(value) not in {int, float}:
            raise TypeError(f"Expected a number for {name!r} ({typ}).")
        # LLVM spells even single-precision hex literals as binary64 bits.
        try:
            if typ == "float":
                value = struct.unpack(">f", struct.pack(">f", float(value)))[0]
            return "0x" + struct.pack(">d", float(value)).hex()
        except OverflowError as exc:
            raise ValueError(f"Value for {name!r} does not fit {typ}.") from exc
    raise ValueError(
        f"Cannot specialize {name!r} ({typ}); bind only scalar arguments. "
        "Use LLVMArray('constant', ...) for coefficient pointers."
    )


def _specialized_ir(function, specialize: _Bindings) -> str:
    """Replace scalar uses but retain the ABI for callers and debug metadata."""
    module = function.module
    # ValueRef has no replace_all_uses_with. Give just the selected arguments
    # fresh names via LLVM so even numbered SSA values, quoted identifiers and
    # identical argument names in other functions are unambiguous. Inlining a
    # wrapper instead would fold global loads and precision casts prematurely.
    prefix = "b_asic.bound."
    original = str(module)
    while prefix in original:
        prefix += "_"
    replacements = {}
    names = set()
    for index, arg in enumerate(function.arguments):
        name = arg.name or f"arg{index}"
        if name in names:
            raise ValueError(f"Ambiguous LLVM argument name {name!r}.")
        names.add(name)
        if name in specialize:
            literal = _literal(name, str(arg.type), specialize[name])
            arg.name = f"{prefix}{index}."
            replacements["%" + arg.name] = literal
    for name in specialize:
        if name not in names:
            raise ValueError(
                f"Unknown LLVM argument {name!r}; available: {sorted(names)}."
            )

    text = str(module)
    for marker, literal in replacements.items():
        # The first occurrence is the parameter declaration. Only subsequent
        # occurrences (uses) become literals. Reparse and verify before passes.
        declaration, separator, body = text.partition(marker)
        if not separator:
            raise ValueError("LLVM did not retain the specialization marker.")
        text = declaration + separator + body.replace(marker, literal)
    return text
