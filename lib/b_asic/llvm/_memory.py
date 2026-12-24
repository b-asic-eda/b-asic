"""Array layout, access validation, and state lowering for LLVM import."""

import math
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Literal

import numpy as np
import numpy.typing as npt

from b_asic.core_operations import Constant
from b_asic.llvm._assignments import _composite, _leaves, _map_type
from b_asic.llvm._state import _Flow, _State
from b_asic.signal_type import SignalType
from b_asic.special_operations import Delay, Input, MemoryRead, MemoryWrite, Output

if TYPE_CHECKING:
    from b_asic.llvm._ir import _IR, _Instruction, _Value
    from b_asic.port import SignalSourceProvider


type _Role = Literal["input", "output", "inout", "state", "constant"]
type _Interface = Literal["memory", "stream"]
type _ElementType = Literal["float", "double"]
type _Layout = Literal["row-major", "column-major"]


def _order(layout: _Layout) -> Literal["C", "F"]:
    return "C" if layout == "row-major" else "F"


@dataclass(frozen=True, slots=True, init=False)
class LLVMArray:
    """
    Describe an LLVM pointer argument or global as an SFG array.

    Parameters
    ----------
    role : {"input", "output", "inout", "state", "constant"}
        Input arrays are supplied anew each iteration. Output arrays expose
        final stored values. Inout arrays do both without persisting internally.
        State arrays persist between iterations as delays. Constant arrays
        supply fixed, read-only values without external ports or delays.
    size : int, optional
        Number of scalar elements. Supply this or ``shape``. If both are given,
        the size must equal the product of the dimensions.
    interface : {"memory", "stream"}, default: "memory"
        For input/output arrays, use MemoryRead/MemoryWrite or ordinary
        Input/Output ports respectively. Streams expose a separate scalar port
        per element in the same SFG iteration, not a serialized bus protocol.
        This setting does not affect state or constant arrays.
    initial_values : array-like, optional
        Fixed values for constants (required) or reset values for state, one
        per element. Pointer state defaults to zero. Explicit global state
        mappings require reset values. A flat sequence is in physical address
        order. A nested array must match ``shape`` and uses logical coordinates.
    element_type : {"float", "double"}, default: "float"
        LLVM scalar element type, used to reject reinterpretation and mixed
        access widths. SFG constants and reset values are Python floats.
    shape : sequence of int, optional
        Logical dimensions, each positive. Defaults to ``(size,)``.
    layout : {"row-major", "column-major"}, default: "row-major"
        The last or first index varies fastest, respectively. Ports and
        memory addresses always follow the physical order in the LLVM IR.
    """

    role: _Role
    size: int
    interface: _Interface
    initial_values: tuple[float, ...] | None
    element_type: _ElementType
    shape: tuple[int, ...]
    layout: _Layout

    def __init__(
        self,
        role: _Role,
        size: int | None = None,
        interface: _Interface = "memory",
        initial_values: npt.ArrayLike | None = None,
        element_type: _ElementType = "float",
        *,
        shape: Sequence[int] | None = None,
        layout: _Layout = "row-major",
    ) -> None:
        if role not in {"input", "output", "inout", "state", "constant"}:
            raise ValueError(
                "Array role must be 'input', 'output', 'inout', 'state', or 'constant'."
            )
        if size is not None and (type(size) is not int or size <= 0):
            raise ValueError("Array size must be a positive integer.")
        if shape is None:
            if size is None:
                raise ValueError("Array size or shape is required.")
            shape = (size,)
        if (
            not isinstance(shape, Sequence)
            or isinstance(shape, (str, bytes))
            or not shape
            or any(type(dim) is not int or dim <= 0 for dim in shape)
        ):
            raise ValueError(
                "Array shape must be a nonempty sequence of positive integers."
            )
        dimensions = tuple(shape)
        count = math.prod(dimensions)
        if size is not None and size != count:
            raise ValueError("Array size does not match the product of its shape.")
        if layout not in {"row-major", "column-major"}:
            raise ValueError("Array layout must be 'row-major' or 'column-major'.")
        if interface not in {"memory", "stream"}:
            raise ValueError("Array interface must be 'memory' or 'stream'.")
        if element_type not in {"float", "double"}:
            raise ValueError("Array element_type must be 'float' or 'double'.")
        if role == "constant" and initial_values is None:
            raise ValueError("Constant arrays require initial_values.")
        initial = None
        if initial_values is not None:
            if role not in {"state", "constant"}:
                raise ValueError(
                    "Only state and constant arrays can have initial_values."
                )
            values = np.asarray(initial_values, dtype=object)
            if values.shape not in {(count,), dimensions}:
                raise ValueError(
                    f"Array initial_values must be flat with {count} elements or match shape {dimensions}."
                )
            try:
                initial = tuple(float(v) for v in values.ravel(order=_order(layout)))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "Array initial_values must contain real numbers."
                ) from exc
        object.__setattr__(self, "role", role)
        object.__setattr__(self, "size", count)
        object.__setattr__(self, "interface", interface)
        object.__setattr__(self, "initial_values", initial)
        object.__setattr__(self, "element_type", element_type)
        object.__setattr__(self, "shape", dimensions)
        object.__setattr__(self, "layout", layout)

    def flat_index(self, *indices: int) -> int:
        """Return the physical element address for zero-based logical indices."""
        if len(indices) != len(self.shape) or any(
            type(i) is not int or not 0 <= i < dim
            for i, dim in zip(indices, self.shape, strict=True)
        ):
            raise IndexError(f"Invalid indices {indices} for shape {self.shape}.")
        return int(np.ravel_multi_index(indices, self.shape, order=_order(self.layout)))

    def coordinates(self, address: int) -> tuple[int, ...]:
        """Return the logical indices of a zero-based physical element address."""
        if type(address) is not int or not 0 <= address < self.size:
            raise IndexError(f"Invalid address {address} for shape {self.shape}.")
        if len(self.shape) == 1:
            return (address,)
        indices = np.unravel_index(address, self.shape, order=_order(self.layout))
        return tuple(map(int, indices))


class _UnsupportedMemory(ValueError):
    """An access cannot be given static array semantics."""


class _UnresolvedAddress(_UnsupportedMemory):
    """Promotion of a spilled pointer or index may resolve this access."""


# llvmlite's is_constant describes the address, not the storage it points to.
_GLOBAL_HEADER = re.compile(
    r'(@(?:"(?:[^"\\]|\\.)*"|[-a-zA-Z$._0-9]+))\s*=\s*.*?\b(global|constant)\s+'
)


def _memory_intrinsic(inst):
    if inst.opcode != "call":
        return None
    callee = inst.operands[-1]
    if callee.value_kind.name != "function":
        return None
    match = re.fullmatch(r"llvm\.(memcpy|memset)\.p0(?:\.p0)?\.i\d+", callee.name)
    return match[1] if match else None


def _lifetime_intrinsic(inst):
    if inst.opcode != "call":
        return None
    callee = inst.operands[-1]
    if callee.value_kind.name == "function":
        match = re.fullmatch(r"llvm\.lifetime\.(start|end)\.p0", callee.name)
        if match:
            return match[1]
    return None


_WIDTHS = {"float": 4, "double": 8, "i1": 1, "i8": 1, "i16": 2, "i32": 4, "i64": 8}


def _access_type(typ, layout):
    """Return the scalar type and width of a contiguous load/store."""
    if typ.type_kind.name == "vector":
        return str(next(iter(typ.elements))), typ.element_count
    if typ.type_kind.name == "array":
        count = 1
        while typ.type_kind.name == "array":
            count *= typ.element_count
            typ = next(iter(typ.elements))
        if typ.type_kind.name == "vector":
            element = str(next(iter(typ.elements)))
            if (
                element in _WIDTHS
                and element != "i1"
                and _vector_stride(str(typ), element, layout) == typ.element_count
            ):
                return element, count * typ.element_count
        return str(typ), count
    return str(typ), 1


type _Address = tuple[str, int]


@dataclass(frozen=True)
class _Access:
    reads: tuple[_Address, ...] = ()
    writes: tuple[_Address, ...] = ()
    fill: float | int | None = None


def _signed_index(value: "_Value") -> int:
    """Sign-extend LLVM indices at their declared width, not a host word width."""
    number = value.constant
    width = int(str(value.type)[1:])
    return number - (1 << width) if number & (1 << (width - 1)) else number


@lru_cache(maxsize=128)
def _vector_stride(vector, element, layout):
    """Measure vector allocation size, not store size, in scalar elements."""
    from llvmlite import binding  # noqa: PLC0415

    # Opaque pointer GEPs expose the source type only in their LLVM text.
    with (
        binding.parse_assembly(f"@v = external global {vector}") as module,
        binding.create_target_data(layout) as data,
    ):
        typ = next(module.global_variables).global_value_type
        return data.get_abi_size(typ) // _WIDTHS[element]


def _shape(type_text: str, layout: str) -> tuple[list[int], str]:
    """Read homogeneous scalars, fixed vectors and dense nested arrays."""
    dimensions = []
    while match := re.fullmatch(r"\[(\d+) x (.*)\]", type_text):
        dimensions.append(int(match[1]))
        type_text = match[2]
    if match := re.fullmatch(r"<(\d+) x (float|double|i8|i16|i32|i64)>", type_text):
        lanes, element = int(match[1]), match[2]
        if dimensions and _vector_stride(type_text, element, layout) != lanes:
            raise _UnsupportedMemory("Arrays of padded vectors are unsupported.")
        return [*dimensions, lanes], element
    if type_text not in _WIDTHS:
        raise _UnsupportedMemory(f"Unsupported array element type: {type_text}.")
    return dimensions, type_text


@dataclass(frozen=True, slots=True)
class _GEP:
    """Layout-dependent address arithmetic, independent of configured bounds."""

    element: str
    shape: tuple[int, ...]
    displacement: int | None
    global_token: str | None


def _decode_gep(value, *, layout):
    """Decode instruction and folded global GEPs once per normalized function."""
    token = None
    if value.value_kind.name == "constant_expr":
        # llvmlite only exposes the text of folded constant expressions.
        match = re.fullmatch(
            r"ptr getelementptr(?:\s+(?:inbounds|nuw|nusw))*\s*\(([^,]+), ptr "
            r'(@(?:"(?:[^"\\]|\\.)*"|[-a-zA-Z$._0-9]+)), (.*)\)',
            str(value),
        )
        if not match:
            raise _UnresolvedAddress(
                f"Unconfigured or unsupported array pointer: {value}."
            )
        token = match[2]
        parts = [re.fullmatch(r"i\d+ (-?\d+)", part) for part in match[3].split(", ")]
        if not all(parts):
            raise _UnresolvedAddress("Array addresses must be compile-time constants.")
        indices = tuple(int(part[1]) for part in parts)
    else:
        match = re.search(
            r"getelementptr(?:\s+(?:inbounds|nuw|nusw))*\s+([^,]+),", str(value)
        )
        if not match:
            raise _UnsupportedMemory("Unsupported GEP source type or flags.")
        indices = tuple(
            _signed_index(index) if index.value_kind.name == "constant_int" else None
            for index in value.operands[1:]
        )
    source = match[1]
    dimensions, element = _shape(source, layout)
    shape = tuple(dimensions) if source.startswith("[") else ()
    if None in indices:
        # Keep the source type for inference even if the offset is dynamic.
        return _GEP(element, shape, None, token)
    if not indices or len(indices) > len(dimensions) + 1:
        raise _UnsupportedMemory("Unsupported GEP indexing depth.")
    if source.startswith("<") and indices[0]:
        # Stepping between vectors skips ABI padding; indexing a lane does not.
        dimensions[0] = _vector_stride(source, element, layout)
    displacement = sum(
        index * math.prod(dimensions[level:]) for level, index in enumerate(indices)
    )
    return _GEP(element, shape, displacement, token)


@dataclass(frozen=True)
class _Local:
    """A fixed-size, invocation-local object, never an array interface."""

    shape: tuple[int, ...]
    element_type: str
    role = "local"

    @property
    def size(self):
        return math.prod(self.shape)

    def coordinates(self, index):
        indices = []
        for extent in reversed(self.shape):
            index, coordinate = divmod(index, extent)
            indices.append(coordinate)
        return tuple(reversed(indices))


def _allocation(inst, layout):
    # Opaque pointer results don't expose the allocated type via ValueRef.
    match = re.match(r"\s*(%.*) = alloca ([^,]+)", str(inst))
    count = inst.operands[0]
    if not match or str(inst.type) != "ptr":
        raise _UnsupportedMemory("Unsupported local allocation or address space.")
    if count.value_kind.name != "constant_int" or _signed_index(count) <= 0:
        raise _UnsupportedMemory(
            "Local allocation size must be a positive compile-time constant."
        )
    shape, element = _shape(match[2], layout)
    if count.constant != 1:
        if (
            match[2].startswith("<")
            and _vector_stride(match[2], element, layout) != shape[0]
        ):
            raise _UnsupportedMemory("Arrays of padded vectors are unsupported.")
        shape.insert(0, count.constant)
    if not all(shape):
        raise _UnsupportedMemory("Local allocation dimensions must be positive.")
    return match[1], _Local(tuple(shape), element)


class _ArrayContext:
    """Validate accesses before translating them in original instruction order."""

    def __init__(
        self,
        ir: "_IR",
        arrays: Mapping[str, LLVMArray],
        issues: list[str],
        *,
        bound: frozenset[str] = frozenset(),
    ) -> None:
        self.arrays = arrays
        self.locals: dict[str, _Local] = {}
        self.storage: dict[str, LLVMArray | _Local] = dict(arrays)
        self.lifetimes: dict[_Value, tuple[str, str]] = {}
        self.invalid_local = False
        self.unresolved_locals: set[str] = set()
        self.ir = ir
        self.layout = ir.layout
        self.issues = issues
        self.arguments = ir.arguments
        self.argument_names = {
            arg: name
            for index, arg in enumerate(self.arguments)
            if (name := arg.name or f"arg{index}") not in bound
        }
        self.globals = {"@" + value.name: value for value in ir.globals}
        known = set(self.argument_names.values()) | set(self.globals)
        for name, array in arrays.items():
            if name not in known:
                raise ValueError(
                    f"Unknown LLVM array {name!r}; use argument names or @global names."
                )
            if not isinstance(array, LLVMArray):
                raise TypeError(f"Array {name!r} must be an LLVMArray.")
        self.pointers: dict[_Value, tuple[str, int]] = {}
        self.global_tokens: dict[str, str] = {}
        for arg, name in self.argument_names.items():
            if name in arrays:
                if str(arg.type) != "ptr":
                    issues.append(
                        f"Configured array {name!r} is not a default-address-space pointer."
                    )
                else:
                    self.pointers[arg] = (name, 0)
                attributes = b" ".join(arg.ref.attributes).decode()
                if re.search(
                    r"\b(?:byval|sret|inalloca|preallocated|byref)\b", attributes
                ):
                    issues.append(
                        f"Array argument {name!r} has unsupported ABI copy/aggregate attributes."
                    )
        for name, value in self.globals.items():
            if name not in arrays:
                continue
            array = arrays[name]
            try:
                if str(value.type) != "ptr":
                    raise _UnsupportedMemory(
                        "Only default-address-space array globals are supported."
                    )
                dimensions, element = _shape(
                    str(value.ref.global_value_type), self.layout
                )
                if element != array.element_type or math.prod(dimensions) != array.size:
                    raise _UnsupportedMemory(
                        f"Global {name} does not match its configured size/type."
                    )
                if array.role == "state" and array.initial_values is None:
                    raise _UnsupportedMemory(
                        f"Global state {name} requires explicit initial_values; LLVM initializers are not inferred."
                    )
            except _UnsupportedMemory as exc:
                issues.append(str(exc))
            self.pointers[value] = (name, 0)
            token = _GLOBAL_HEADER.match(str(value))
            if token:
                self.global_tokens[token[1]] = name
        self.accesses: dict[_Value, _Access] = {}
        self.written: set[tuple[str, int]] = set()
        self.current = _State()
        self.local_writes: dict[str, list[_Address]] = {}
        self.delays: dict[tuple[str, int], Delay] = {}
        self.constants: dict[_Address, Constant] = {}
        self.array_inputs: dict[tuple[str, int], Input] = {}

    def element_name(self, name: str, index: int) -> str:
        """Use logical coordinates for labels, never for pointer arithmetic."""
        return name + "".join(f"[{i}]" for i in self.storage[name].coordinates(index))

    def _gep(self, base: _Address, gep: _GEP) -> _Address:
        name, offset = base
        element, displacement = gep.element, gep.displacement
        if displacement is None:
            raise _UnresolvedAddress("Array addresses must be compile-time constants.")
        if element not in {self.storage[name].element_type, "i8"}:
            raise _UnsupportedMemory("GEP changes the configured array element type.")
        if element == "i8":
            width = _WIDTHS[self.storage[name].element_type]
            if displacement % width:
                kind = (
                    "integer"
                    if self.storage[name].element_type.startswith("i")
                    else "floating-point"
                )
                raise _UnsupportedMemory(
                    f"Byte GEPs must address whole {kind} elements."
                )
            displacement //= width
        offset += displacement
        if not 0 <= offset <= self.storage[name].size:
            raise _UnsupportedMemory(
                f"Array pointer {name}[{offset}] is outside its configured bounds."
            )
        return name, offset

    def _pointer(self, value: "_Value") -> tuple[str, int]:
        if value in self.pointers:
            return self.pointers[value]
        if value.value_kind.name == "constant_expr":
            gep = self.ir.gep(value)
            if gep.global_token in self.global_tokens:
                address = self._gep((self.global_tokens[gep.global_token], 0), gep)
                self.pointers[value] = address
                return address
        raise _UnresolvedAddress(f"Unconfigured or unsupported array pointer: {value}.")

    def _range(self, pointer, count, *, write=False):
        name, start = self._pointer(pointer)
        array = self.storage[name]
        if start + count > array.size:
            raise _UnsupportedMemory(
                f"Access to {name}[{start + count - 1}] is out of bounds."
            )
        if write and array.role in {"input", "constant"} and count:
            raise _UnsupportedMemory(f"Cannot write {array.role} array {name!r}.")
        return tuple((name, i) for i in range(start, start + count))

    def _transfer(self, inst, operands):
        if len(operands) != 5 or re.search(r"\]\s*(?:,\s*!.*)?$", str(inst)):
            raise _UnsupportedMemory(
                "Memory intrinsic operand bundles are unsupported."
            )
        dst, src, length, volatile, _ = operands
        if volatile.value_kind.name != "constant_int" or volatile.constant:
            raise _UnsupportedMemory("Volatile memory intrinsics are unsupported.")
        if length.value_kind.name != "constant_int":
            raise _UnsupportedMemory("Memory length must be a compile-time constant.")
        size = length.constant
        if not size:
            return _Access()
        element = self.storage[self._pointer(dst)[0]].element_type
        width = _WIDTHS[element]
        count, remainder = divmod(size, width)
        if remainder:
            raise _UnsupportedMemory("Memory length must cover whole elements.")
        writes = self._range(dst, count, write=True)
        if _memory_intrinsic(inst) == "memset":
            if src.value_kind.name != "constant_int":
                raise _UnsupportedMemory("memset requires a constant fill byte.")
            pattern = bytes([src.constant]) * width
            if element == "i1":
                fill = bool(pattern[0] & 1)
            elif element.startswith("i"):
                fill = int.from_bytes(pattern, signed=True)
            else:
                fill = struct.unpack("f" if width == 4 else "d", pattern)[0]
            return _Access(writes=writes, fill=fill)
        if self.storage[self._pointer(src)[0]].element_type != element:
            raise _UnsupportedMemory("memcpy requires matching element types.")
        reads = self._range(src, count)
        if reads != writes and set(reads).intersection(writes):
            raise _UnsupportedMemory("Overlapping memcpy ranges are unsupported.")
        return _Access(reads, writes)

    def plan(self, inst: "_Instruction") -> None:
        """Record a validated static allocation, address or access."""
        operands = inst.operands
        if inst.opcode == "alloca":
            if operands[0].value_kind.name == "argument" or (
                operands[0].value_kind.name == "constant_int"
                and _signed_index(operands[0]) <= 0
            ):
                self.invalid_local = True
            name, local = self.ir.allocation(inst)
            if name in self.storage:
                raise _UnsupportedMemory(f"Ambiguous local storage name {name}.")
            self.locals[name] = self.storage[name] = local
            self.pointers[inst] = (name, 0)
            return
        if inst.opcode == "call":
            if event := _lifetime_intrinsic(inst):
                # LLVM 22 dropped the leading byte count.
                name, offset = self._pointer(operands[-2])
                if name not in self.locals or offset or len(operands) not in {2, 3}:
                    raise _UnsupportedMemory(
                        "Lifetime markers require a whole local allocation."
                    )
                local = self.locals[name]
                if len(operands) == 3 and _signed_index(operands[0]) not in {
                    -1,
                    local.size * _WIDTHS[local.element_type],
                }:
                    raise _UnsupportedMemory("Partial local lifetimes are unsupported.")
                self.lifetimes[inst] = (name, event)
                return
            access = self._transfer(inst, operands)
            self.accesses[inst] = access
            self.written.update(access.writes)
            return
        if inst.opcode == "getelementptr":
            self.pointers[inst] = self._gep(
                self._pointer(operands[0]), self.ir.gep(inst)
            )
            return
        if re.search(r"\b(?:load|store)\s+(?:atomic|volatile)\b", str(inst)):
            raise _UnsupportedMemory(
                "Volatile and atomic memory accesses are unsupported."
            )
        store = inst.opcode == "store"
        pointer = operands[1] if store else operands[0]
        name, _ = self._pointer(pointer)
        array = self.storage[name]
        typ = operands[0].type if store else inst.type
        value_type, count = self.ir.access_type(typ)
        if value_type != array.element_type:
            raise _UnsupportedMemory(
                f"Access type {value_type} does not match {name}'s {array.element_type} elements."
            )
        if value_type == "i1" and typ.type_kind.name == "vector":
            raise _UnsupportedMemory("Packed boolean vector accesses are unsupported.")
        addresses = self._range(pointer, count, write=store)
        if store:
            if not _composite(operands[0].type) and operands[0].value_kind.name not in {
                "argument",
                "instruction",
                "constant_fp",
                "constant_int",
            }:
                raise _UnsupportedMemory(f"Unsupported stored value: {operands[0]}.")
            self.written.update(addresses)
            self.accesses[inst] = _Access(writes=addresses)
        else:
            self.accesses[inst] = _Access(reads=addresses)

    def check_local_uses(self, inst, operands):
        """Only direct, statically resolvable uses of a local pointer are safe."""
        if not self.locals or inst.opcode in {"load", "getelementptr"}:
            return
        if inst.opcode == "store":
            operands = operands[:1]
        if _memory_intrinsic(inst) or _lifetime_intrinsic(inst):
            return
        for operand in operands:
            if operand in self.pointers:
                name, _ = self.pointers[operand]
                if name in self.locals:
                    raise _UnsupportedMemory(
                        f"Local pointer {name} escapes or has an unsupported use."
                    )

    def reset_local(self, inst):
        """Discard signals at a lifetime boundary."""
        name, _ = self.lifetimes[inst]
        for address in self.local_writes[name]:
            self.current.changes[address] = None

    def validate_paths(
        self,
        blocks: Sequence["_Value"],
        issue_instructions: dict[int, "_Value"],
    ) -> None:
        """Prove reads and required outputs are initialized on every CFG path."""
        predecessors = self.ir.predecessors
        if not self.locals and not any(
            array.role == "output" for array in self.arrays.values()
        ):
            return
        required = {a for a in self.written if self.storage[a[0]].role == "output"}
        self.local_writes = {name: [] for name, _ in self.lifetimes.values()}
        for address in self.written:
            if address[0] in self.local_writes:
                self.local_writes[address[0]].append(address)
        flow = _Flow(self.ir)
        # Track only locals with explicit lifetime boundaries. Ordinary
        # allocations are always live and need no per-block set copies.
        inactive = {}
        initially_inactive = frozenset(
            name for name, event in self.lifetimes.values() if event == "start"
        )

        def definite(_, values):
            return all(values)

        for block in blocks:
            # A back edge means that this form still needs loop unrolling.
            # Do not mistake its unknown predecessor state for a missing store.
            if any(pred not in inactive for pred in predecessors[block]):
                continue
            written = flow.enter(block, predecessors[block], definite)
            lifetimes = [inactive[pred] for pred in predecessors[block]]
            expired = frozenset.union(*lifetimes) if lifetimes else initially_inactive
            for inst in self.ir.instructions[block]:
                if inst in self.lifetimes:
                    name, event = self.lifetimes[inst]
                    for address in self.local_writes[name]:
                        written.changes[address] = None
                    expired = expired - {name} if event == "start" else expired | {name}
                    continue
                if inst not in self.accesses:
                    continue
                access = self.accesses[inst]
                # Each side of a transfer addresses a single contiguous object.
                outside = {
                    side[0][0]
                    for side in (access.reads, access.writes)
                    if side and side[0][0] in expired
                }
                for name in sorted(outside):
                    self.invalid_local = True
                    issue_instructions[len(self.issues)] = inst
                    self.issues.append(
                        f"Local allocation {name} is accessed outside its lifetime."
                    )
                for address in access.reads:
                    if address[0] in outside or address[0] in self.unresolved_locals:
                        continue
                    role = self.storage[address[0]].role
                    if role in {"local", "output"} and not written.get(address):
                        if role == "local":
                            self.invalid_local = True
                        issue_instructions[len(self.issues)] = inst
                        kind = "Local temporary" if role == "local" else "Output array"
                        self.issues.append(
                            f"{kind} {self.element_name(*address)} is read before it is "
                            "written on every incoming path."
                        )
                for address in access.writes:
                    if self.storage[address[0]].role in {"local", "output"}:
                        written.changes[address] = True
            inactive[block] = expired
        if not required or len(inactive) != len(blocks):
            return
        final = flow.exit(definite)
        for address in sorted(required):
            if not final.get(address):
                self.issues.append(
                    f"Output array {self.element_name(*address)} is not written on every "
                    "return path; use an inout array to preserve its input value."
                )

    def create_inputs(
        self,
    ) -> tuple[list[Input], dict["_Value", "SignalSourceProvider"]]:
        """Keep argument ordering, followed by global arrays in name order."""
        inputs = []
        values = {}

        def add_array(name):
            array = self.arrays[name]
            if array.role in {"input", "inout"}:
                for index in range(array.size):
                    label = self.element_name(name, index)
                    operation = (
                        MemoryRead(
                            index,
                            memory_name=name,
                            name=label,
                            real_valued=True,
                        )
                        if array.interface == "memory"
                        else Input(name=label, real_valued=True)
                    )
                    inputs.append(operation)
                    self.array_inputs[name, index] = operation

        def scalar_input(typ, name):
            operation = Input(name=name, real_valued=True)
            if typ == "i1":
                operation.signal_type = SignalType.BOOLEAN
            elif typ.startswith("i"):
                operation.signal_type = SignalType.INTEGER
            inputs.append(operation)
            return operation

        for arg, name in self.argument_names.items():
            if name in self.arrays:
                add_array(name)
            else:
                values[arg] = _map_type(arg.type, scalar_input, name)
        for name in sorted(self.globals.keys() & self.arrays.keys()):
            add_array(name)
        return inputs, values

    def _delay(self, address: tuple[str, int]) -> Delay:
        if address not in self.delays:
            name, index = address
            initial = self.arrays[name].initial_values
            self.delays[address] = Delay(
                initial_value=0.0 if initial is None else initial[index],
                name=self.element_name(name, index),
            )
        return self.delays[address]

    def _read(self, address: _Address) -> "SignalSourceProvider":
        """Forward stores, otherwise read the element's original source."""
        value = self.current.get(address)
        if value is not None:
            return value
        name, index = address
        array = self.arrays[name]
        if array.role == "constant":
            if address not in self.constants:
                assert array.initial_values is not None
                self.constants[address] = Constant(
                    array.initial_values[index], name=self.element_name(name, index)
                )
            return self.constants[address]
        if array.role == "state":
            return self._delay(address)
        return self.array_inputs[address]

    def load(self, inst):
        addresses = iter(self.accesses[inst].reads)
        return _map_type(inst.type, lambda *_: self._read(next(addresses)))

    def store(self, inst, value=None):
        """Snapshot all sources before committing a static block assignment."""
        access = self.accesses[inst]
        if access.fill is not None:
            if isinstance(access.fill, bool):
                source = Constant(access.fill, signal_type=SignalType.BOOLEAN)
            elif isinstance(access.fill, int):
                source = Constant(access.fill, signal_type=SignalType.INTEGER)
            else:
                source = Constant(access.fill)
            values = (source,) * len(access.writes)
        elif value is None:
            values = tuple(self._read(address) for address in access.reads)
        else:
            values = _leaves(value)
        for address, item in zip(access.writes, values, strict=True):
            self.current.changes[address] = item
            if self.storage[address[0]].role == "state":
                self._delay(address)

    def outputs(self) -> list[Output]:
        """Commit state simultaneously and expose final output-array writes."""
        for address, delay in self.delays.items():
            value = self.current.get(address)
            delay.input(0).connect(delay if value is None else value)
        names = [name for name in self.argument_names.values() if name in self.arrays]
        names.extend(sorted(self.globals.keys() & self.arrays.keys()))
        outputs = []
        for name in names:
            array = self.arrays[name]
            if array.role not in {"output", "inout"}:
                continue
            for index in sorted(index for key, index in self.written if key == name):
                value = self.current.get((name, index))
                assert value is not None
                label = self.element_name(name, index)
                outputs.append(
                    MemoryWrite(
                        index,
                        value,
                        memory_name=name,
                        name=label,
                        real_valued=True,
                    )
                    if array.interface == "memory"
                    else Output(value, name=label, real_valued=True)
                )
        return outputs
