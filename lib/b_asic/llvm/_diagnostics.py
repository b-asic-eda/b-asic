"""Standalone descriptions of LLVM import plans, independent of llvmlite lifetimes."""

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import PurePosixPath, PureWindowsPath

import networkx as nx

from b_asic.llvm._assignments import _leaves
from b_asic.llvm._instructions import INSTRUCTIONS
from b_asic.llvm._memory import LLVMArray
from b_asic.llvm._vectors import _reduction


@dataclass(frozen=True)
class LLVMSourceLocation:
    """A source position from LLVM debug metadata (one-based, if known)."""

    file: str
    line: int
    column: int | None = None

    def __str__(self):
        return f"{self.file}:{self.line}" + (f":{self.column}" if self.column else "")


@dataclass(frozen=True)
class LLVMPort:
    """One group of scalar ports, delays, constants or local signals."""

    name: str
    type: str
    interface: str
    count: int
    indices: tuple[int, ...] | None = None


@dataclass(frozen=True)
class LLVMDiagnostic:
    """One validation problem, with instruction context where available."""

    message: str
    opcode: str | None = None
    instruction: str | None = None
    block: str | None = None
    location: LLVMSourceLocation | None = None

    def __str__(self):
        return f"{self.location}: {self.message}" if self.location else self.message


@dataclass(frozen=True)
class LLVMAnalysis:
    """Snapshot of the selected LLVM function after importer normalization."""

    function_name: str
    functions: dict[str, str]
    specialize: dict[str, bool | int | float]
    instructions: tuple[str, ...]
    basic_block_count: int
    inputs: tuple[LLVMPort, ...]
    outputs: tuple[LLVMPort, ...]
    state: tuple[LLVMPort, ...]
    constants: tuple[LLVMPort, ...]
    locals: tuple[LLVMPort, ...]
    arrays: dict[str, LLVMArray]
    inferred_arrays: dict[str, LLVMArray]
    diagnostics: tuple[LLVMDiagnostic, ...]
    unsupported_instructions: dict[str, int]
    suggestions: tuple[str, ...]
    estimated_graph_size: int
    compiler_version: str | None
    llvm_version: str
    source_locations: dict[int, LLVMSourceLocation]

    @property
    def instruction_count(self) -> int:
        """Number of normalized instructions, including terminators."""
        return len(self.instructions)

    @property
    def supported(self) -> bool:
        """Whether the selected plan passed importer validation."""
        return not self.diagnostics

    def __str__(self):
        lines = [
            f"Function: {self.function_name}",
            f"Signature: {self.functions[self.function_name]}",
            f"Compiler: {self.compiler_version or 'unknown'}",
            f"LLVM reader: {self.llvm_version}",
            f"LLVM instructions: {self.instruction_count}",
            f"Basic blocks: {self.basic_block_count}",
            f"Estimated graph size: ~{self.estimated_graph_size} operations",
        ]
        if self.specialize:
            lines.append(
                "Specialized arguments: "
                + ", ".join(
                    f"{name}={value!r}" for name, value in self.specialize.items()
                )
            )
        for heading, groups in (
            ("Inputs", self.inputs),
            ("Outputs", self.outputs),
            ("Persistent state", self.state),
            ("Constants", self.constants),
            ("Local temporaries", self.locals),
        ):
            if groups:
                lines.append(f"\n{heading}:")
            for group in groups:
                inferred = " (inferred)" if group.name in self.inferred_arrays else ""
                suffix = (
                    f" indices={group.indices}" if group.indices is not None else ""
                )
                array = self.arrays.get(group.name)
                if array is not None and len(array.shape) > 1:
                    suffix = f" {array.layout}{suffix}"
                lines.append(
                    f"  {group.name}  {group.type}  {group.interface}{suffix}{inferred}"
                )
        if self.unsupported_instructions:
            lines.append("\nUnsupported instructions:")
            lines.extend(
                f"  {op}  {n}" for op, n in self.unsupported_instructions.items()
            )
        if self.diagnostics:
            lines.append("\nDiagnostics:")
            lines.extend(f"  {issue}" for issue in self.diagnostics)
        if self.suggestions:
            lines.append("\nSuggestions:")
            lines.extend(f"  {hint}" for hint in self.suggestions)
        return "\n".join(lines)


def _string_field(node, key):
    match = re.search(rf'\b{key}: "((?:[^"\\]|\\.)*)"', node)
    if not match:
        return ""
    return re.sub(
        r"\\([0-9a-fA-F]{2}|\\)",
        lambda m: "\\" if m[1] == "\\" else chr(int(m[1], 16)),
        match[1],
    )


class _Metadata:
    """Resolve canonical metadata numbers from the same module as the instructions."""

    def __init__(self, function):
        module = function.module
        text = str(module)
        self.nodes = dict(re.findall(r"^!(\d+) = (.+)$", text, re.MULTILINE))
        ident = re.search(r"^!llvm.ident = !\{!(\d+)", text, re.MULTILINE)
        producer = re.search(r'!"([^"]+)"', self.nodes[ident[1]]) if ident else None
        self.compiler = (
            producer[1]
            if producer
            else next(
                (
                    _string_field(node, "producer")
                    for node in self.nodes.values()
                    if "!DICompileUnit(" in node and "producer:" in node
                ),
                None,
            )
        )
        self.default_file = module.source_file
        # LLVM renumbers metadata when printing a single instruction in
        # isolation. Read attachment IDs from the complete module, pairing
        # them with their instructions in LLVM order (not CFG order).
        self.attachments = {}
        if "!dbg " not in text and "!llvm.loop " not in text:
            return
        index = [fn for fn in module.functions if not fn.is_declaration].index(function)
        body = re.split(r"^define ", text, flags=re.MULTILINE)[index + 1].split(
            "\n}", 1
        )[0]
        for key in ("dbg", "llvm.loop"):
            pattern = rf", !{re.escape(key)} !(\d+)"
            ids = re.findall(pattern, body)
            if not ids:
                continue
            marked = [
                inst
                for block in function.blocks
                for inst in block.instructions
                if re.search(pattern, str(inst))
            ]
            if len(marked) == len(ids):
                self.attachments[key] = dict(zip(marked, ids, strict=True))

    def unroll_disabled(self, inst):
        ref = self.attachments.get("llvm.loop", {}).get(inst)
        return any(
            "llvm.loop.unroll.disable" in self.nodes.get(child, "")
            for child in re.findall(r"!(\d+)", self.nodes.get(ref, ""))
        )

    def location(self, inst):
        ref = self.attachments.get("dbg", {}).get(inst)
        node = self.nodes.get(ref, "")
        line = re.search(r"\bline: (\d+)", node)
        if "!DILocation(" not in node or not line or not int(line[1]):
            return None
        column = re.search(r"\bcolumn: (\d+)", node)
        seen = set()
        while link := re.search(r"\bfile: !(\d+)", node) or re.search(
            r"\bscope: !(\d+)", node
        ):
            if link[1] in seen:
                break
            seen.add(link[1])
            node = self.nodes.get(link[1], "")
        filename = _string_field(node, "filename") or self.default_file
        directory = _string_field(node, "directory")
        if directory and filename:
            path = (
                PureWindowsPath
                if "\\" in directory or "\\" in filename
                else PurePosixPath
            )
            filename = str(path(directory) / filename)
        return LLVMSourceLocation(
            filename or "<unknown>", int(line[1]), int(column[1]) if column else None
        )


def _operation_locations(function, graph, plan, values):
    """Map original operations to their graph copies, even for unnamed SSA values."""
    metadata = _Metadata(function)
    locations = {}
    writes = {}
    returns = []
    for block in plan.blocks:
        for inst in block.instructions:
            location = metadata.location(inst)
            if inst.opcode == "ret":
                returns.append(location)
            if inst in plan.memory.accesses:
                for name, index in plan.memory.accesses[inst].writes:
                    label = plan.memory.element_name(name, index)
                    writes.setdefault(label, set()).add(location)
            if not location or inst not in values or INSTRUCTIONS[inst.opcode].wiring:
                continue
            for original in _leaves(values[inst]):
                copied = graph._original_components_to_new.get(original)
                if copied is not None:
                    locations.setdefault(copied.graph_id, location)
    # A merged output may have several writers. Never pick an arbitrary line.
    for output in graph.output_operations:
        sources = writes.get(output.name, set(returns))
        if len(sources) == 1 and None not in sources:
            locations[output.graph_id] = next(iter(sources))
    return locations


def _width(typ):
    if typ.is_struct:
        return sum(_width(t) for t in typ.elements)
    if typ.type_kind.name in {"array", "vector"}:
        return typ.element_count * _width(next(iter(typ.elements)))
    return 1


def _interfaces(function, memory):
    inputs, outputs, state, constants = [], [], [], []
    result = function.global_value_type.get_function_return()
    if str(result) != "void":
        outputs.append(_port("result", result))
    touched = set(memory.written)
    for access in memory.accesses.values():
        touched.update(access.reads)

    def array_ports(name):
        array = memory.arrays[name]
        typ = array.element_type + "".join(f"[{dim}]" for dim in array.shape)
        if array.role in {"input", "inout"}:
            inputs.append(LLVMPort(name, typ, array.interface, array.size))
        if array.role == "state":
            group, interface, addresses = state, "delays", touched
        elif array.role == "constant":
            group, interface, addresses = constants, "constant", touched
        elif array.role in {"output", "inout"}:
            group, interface, addresses = outputs, array.interface, memory.written
        else:
            return
        indices = tuple(sorted(index for key, index in addresses if key == name))
        if indices:
            group.append(
                LLVMPort(
                    name,
                    typ,
                    interface,
                    len(indices),
                    indices if len(indices) != array.size else None,
                )
            )

    for arg, name in memory.argument_names.items():
        if name in memory.arrays:
            array_ports(name)
        elif not arg.type.is_pointer:
            inputs.append(_port(name, arg.type))
    for name in sorted(memory.globals.keys() & memory.arrays.keys()):
        array_ports(name)
    return tuple(inputs), tuple(outputs), tuple(state), tuple(constants)


def _port(name, typ):
    count = _width(typ)
    return LLVMPort(name, str(typ), "scalar" if count == 1 else "flattened", count)


def _estimate(instructions, memory, ports):
    """Count interface nodes, constants and representative arithmetic/selector costs."""
    size = sum(port.count for group in ports for port in group)
    constants = set()
    for inst in instructions:
        opcode = inst.opcode
        handler = INSTRUCTIONS.get(opcode)
        if (handler and handler.wiring) or opcode == "load" or inst in memory.lifetimes:
            continue
        if opcode == "call" and inst in memory.accesses:
            size += int(memory.accesses[inst].fill is not None)
            continue
        operands = list(inst.operands)
        constants.update(
            arg
            for arg in operands
            if arg.value_kind.name in {"constant_fp", "constant_int"}
            or (arg.type.type_kind.name == "vector" and arg.is_constant)
        )
        if opcode == "phi":
            size += (len(operands) - 1) * _width(inst.type)
        elif opcode == "call" and _reduction(operands[-1].name):
            # Floating add/multiply also combine the scalar starting value.
            size += _width(operands[-2].type) + len(operands) - 3
        elif opcode == "switch":
            size += 2 * (
                sum(arg.value_kind.name == "basic_block" for arg in operands) - 1
            )
        elif opcode == "br":
            size += int(len(operands) == 3)
        elif opcode not in {"store", "ret"}:
            size += _width(inst.type)
    return size + sum(_width(value.type) for value in constants)


def _loop_hints(function, instructions, metadata):
    """Describe remaining cyclic regions without claiming LLVM cost-model decisions."""
    blocks = list(function.blocks)
    terms = {block: list(block.instructions)[-1] for block in blocks}
    cfg = nx.DiGraph()
    cfg.add_nodes_from(blocks)
    cfg.add_edges_from(
        (block, dest)
        for block, term in terms.items()
        for dest in term.operands
        if dest.value_kind.name == "basic_block"
    )
    by_value = {inst: inst for inst in instructions}
    for region in nx.strongly_connected_components(cfg):
        member = next(iter(region))
        if len(region) == 1 and not cfg.has_edge(member, member):
            continue
        header = next(block for block in blocks if block in region)
        name = header.name or f"block {blocks.index(header)}"
        reason = f"Loop at {name} remains after unrolling."
        if any(b"optnone" in attr for attr in function.attributes):
            yield f"{reason} Remove optnone to allow LLVM optimization."
            continue
        if any(metadata.unroll_disabled(terms[b]) for b in region):
            yield f"{reason} LLVM loop metadata disables unrolling; remove the disabling pragma."
            continue
        work = [
            next(iter(terms[b].operands))
            for b in region
            if terms[b].opcode in {"br", "switch"}
            and any(dest not in region for dest in cfg[b])
        ]
        seen = set()
        while work:
            value = work.pop()
            if value not in seen:
                seen.add(value)
                if value in by_value:
                    work.extend(by_value[value].operands)
        args = [
            arg.name or f"arg{i}"
            for i, arg in enumerate(function.arguments)
            if arg in seen
        ]
        if args:
            yield f"{reason} Exit condition depends on {', '.join(args)}; use a compile-time trip count or bind scalar bounds with specialize."
        else:
            yield f"{reason} Check the trip count, early exits and LLVM unroll limits."


def _suggestions(function, instructions, diagnostics, metadata):
    for issue in diagnostics:
        if issue.message.startswith("Local temporary"):
            yield "Initialize each local element on every incoming path before reading it."
            continue
        if issue.message.startswith("Local pointer"):
            yield "Keep local addresses inside the kernel; inline helpers and pass values instead of pointers."
            continue
        if issue.opcode == "alloca":
            yield "Use a fixed-size local scalar, vector or dense array; specialize variable allocation counts."
            continue
        if "lifetime" in issue.message:
            yield "Access the whole local object within its lifetime and initialize it after each lifetime start."
            continue
        if "Cyclic control flow" in issue.message:
            yield from _loop_hints(function, instructions, metadata)
        elif "pointer" in issue.message.lower() or "Cannot infer" in issue.message:
            yield "Use infer_arrays=True for typed constant accesses or provide explicit LLVMArray mappings."
        if issue.opcode in {"getelementptr", "insertelement", "extractelement"}:
            yield "Use constant, in-bounds indices and fully unroll indexing loops."
        elif (
            issue.opcode
            and issue.instruction
            and re.search(r"<\d+ x ", issue.instruction)
        ):
            yield "Use fixed vectors of supported scalar types and operations, or disable compiler vectorization."
        elif issue.opcode == "frem":
            yield "Floating-point remainder is unsupported; move it outside the imported kernel."
        elif issue.opcode == "call":
            if "llvm.mem" in issue.instruction:
                yield "Use nonvolatile, constant-length transfers of whole elements with matching array types."
            else:
                yield "Inline helper functions or replace external calls with supported LLVM intrinsics."
        elif issue.opcode in {"load", "store"}:
            yield "Use constant addresses with matching element types and array roles."
        elif issue.opcode in {
            "fptosi",
            "fptoui",
            "sitofp",
            "uitofp",
            "trunc",
            "sext",
            "zext",
        }:
            yield "Keep data in one numeric type; only float/double precision casts are supported."
        elif issue.opcode in {
            "mul",
            "sdiv",
            "udiv",
            "srem",
            "urem",
            "shl",
            "ashr",
            "lshr",
        }:
            yield "Integer arithmetic is limited to add and sub; specialize other integer calculations at compile time."


def _report(function, plan, functions, explicit, llvm_version, specialize):
    metadata = _Metadata(function)
    instructions = [inst for block in plan.blocks for inst in block.instructions]
    locations = {
        i: loc
        for i, inst in enumerate(instructions)
        if (loc := metadata.location(inst))
    }
    indices = {inst: i for i, inst in enumerate(instructions)}
    diagnostics = []
    for i, message in enumerate(plan.issues):
        inst = plan.issue_instructions.get(i)
        if inst is None:
            diagnostics.append(LLVMDiagnostic(message))
        else:
            diagnostics.append(
                LLVMDiagnostic(
                    message,
                    inst.opcode,
                    str(inst).strip(),
                    inst.block.name,
                    locations.get(indices[inst]),
                )
            )
    invalid = set(plan.issue_instructions.values())
    counts = Counter(inst.opcode for inst in instructions if inst in invalid)
    ports = _interfaces(function, plan.memory)
    arrays = dict(plan.memory.arrays)
    return LLVMAnalysis(
        function.name,
        functions,
        dict(specialize or {}),
        tuple(str(inst).strip() for inst in instructions),
        len(plan.blocks),
        *ports,
        tuple(
            LLVMPort(
                name,
                local.element_type + "".join(f"[{dim}]" for dim in local.shape),
                "internal signals",
                local.size,
            )
            for name, local in plan.memory.locals.items()
        ),
        arrays,
        {name: arr for name, arr in arrays.items() if name not in explicit},
        tuple(diagnostics),
        dict(counts),
        tuple(
            dict.fromkeys(_suggestions(function, instructions, diagnostics, metadata))
        ),
        _estimate(instructions, plan.memory, ports),
        metadata.compiler,
        llvm_version,
        locations,
    )
