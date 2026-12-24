"""Static aggregate and fixed-vector wiring. Tuples never become SFG operations."""

import re
import struct

from b_asic.core_operations import Constant
from b_asic.signal_type import SignalType


def _composite(typ):
    return typ.type_kind.name in {"struct", "array", "vector"}


def _children(typ):
    if typ.type_kind.name == "struct":
        return tuple(typ.elements)
    return (next(iter(typ.elements)),) * typ.element_count


def _map_type(typ, make, name=""):
    """Build nested tuples in LLVM field/lane order."""
    if not _composite(typ):
        return make(str(typ), name)
    return tuple(
        _map_type(child, make, f"{name}[{index}]")
        for index, child in enumerate(_children(typ))
    )


def _leaves(value):
    if isinstance(value, tuple):
        for item in value:
            yield from _leaves(item)
    else:
        yield value


def _literal(typ, text, scalar):
    """Decode LLVM's printed constants; llvmlite only exposes instruction operands."""
    if text in {"undef", "poison"}:
        return _map_type(typ, lambda *_: None)
    if text == "zeroinitializer":
        return _map_type(typ, lambda t, _: scalar(t, "0"))
    if not _composite(typ):
        return scalar(str(typ), text)
    children = _children(typ)
    if text.startswith("splat (") and typ.type_kind.name == "vector":
        return (_typed_literal(children[0], text[7:-1], scalar),) * len(children)
    if text.startswith("<{"):
        text = text[1:-1]
    if not text.startswith(("[", "{", "<")):
        raise ValueError("Unsupported aggregate constant")
    return tuple(
        _typed_literal(t, part, scalar)
        for t, part in zip(children, _fields(text[1:-1]), strict=True)
    )


def _fields(text):
    """Split at top-level commas only, keeping nested types and literals intact."""
    depth = 0
    start = 0
    for i, char in enumerate(text):
        if char in "[{<(":
            depth += 1
        elif char in "]}>)":
            depth -= 1
        elif char == "," and not depth:
            yield text[start:i].strip()
            start = i + 1
    yield text[start:].strip()


def _float_value(typ, token):
    if typ not in {"float", "double"}:
        raise ValueError("Unsupported aggregate element type")
    return (
        struct.unpack(">d", bytes.fromhex(token[2:]))[0]
        if re.fullmatch(r"0x[0-9A-Fa-f]{16}", token)
        else float(token)
    )


def _scalar(typ, token):
    if typ == "i1":
        if token not in {"0", "true", "false"}:
            raise ValueError("Unsupported boolean constant")
        return Constant(token == "true", signal_type=SignalType.BOOLEAN)
    if typ.startswith("i"):
        return Constant(int(token), signal_type=SignalType.INTEGER)
    return Constant(_float_value(typ, token))


def _typed_literal(typ, text, scalar=_scalar):
    prefix = str(typ).split(" = type ", 1)[0] + " "
    if not text.startswith(prefix):
        raise ValueError("Unsupported aggregate element type")
    return _literal(typ, text[len(prefix) :], scalar)


def _replace(value, indices, replacement):
    if not indices:
        return replacement
    i = indices[0]
    return (*value[:i], _replace(value[i], indices[1:], replacement), *value[i + 1 :])


def _route(inst, operands):
    """Decode wiring once for both placeholder validation and real signals."""
    opcode = inst.opcode
    if opcode == "shufflevector":
        # LLVM stores the mask on the instruction, not in its operand list.
        match = re.search(
            r", <\d+ x i32> (zeroinitializer|poison|undef|<[^>]+>)(?:, !|$)",
            str(inst).strip(),
        )
        if not match:
            raise ValueError("Unsupported shuffle mask")
        mask = match[1]
        if mask == "zeroinitializer":
            return lambda source: (source(operands[0])[0],) * inst.type.element_count
        if mask in {"poison", "undef"}:
            return lambda _: (None,) * inst.type.element_count
        permutation = tuple(
            None if item in {"poison", "undef"} else int(item)
            for item in re.findall(r"i32 (\d+|undef|poison)", mask)
        )

        def shuffle(source):
            lanes = source(operands[0]) + source(operands[1])
            return tuple(None if i is None else lanes[i] for i in permutation)

        return shuffle

    if opcode.endswith("element"):
        index = operands[-1]
        if index.value_kind.name != "constant_int":
            raise ValueError("Vector index must be a compile-time constant")
        indices = [index.constant]
        if indices[0] >= operands[0].type.element_count:
            raise ValueError("Vector index out of bounds")
    else:
        match = re.search(r"((?:, \d+)+)(?:, !|$)", str(inst).strip())
        if not match:
            raise ValueError("Unsupported aggregate indices")
        indices = [int(i) for i in match[1].split(", ")[1:]]
    if opcode.startswith("insert"):
        return lambda source: _replace(
            source(operands[0]), indices, source(operands[1])
        )

    def extract(source):
        value = source(operands[0])
        for index in indices:
            value = value[index]
        return value

    return extract
