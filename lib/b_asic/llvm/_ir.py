"""Decode one immutable LLVM function after a normalization pass."""

from collections import deque
from functools import cache, cached_property, partial

from b_asic.llvm._memory import _access_type, _allocation, _decode_gep


class _Type:
    """Cache type inspection and printing across values of the same LLVM type."""

    def __init__(self, ref):
        self.ref = ref
        self.type_kind = ref.type_kind

    @cached_property
    def elements(self):
        return tuple(_Type(child) for child in self.ref.elements)

    @cached_property
    def element_count(self):
        return self.ref.element_count

    @cached_property
    def text(self):
        return str(self.ref)

    def __str__(self):
        return self.text


class _Value:
    """One identity per LLVM value, including references from other blocks."""

    def __init__(self, ref, types):
        self.ref = ref
        self._types = types

    @cached_property
    def type(self):
        ref = self.ref.type
        if ref not in self._types:
            self._types[ref] = _Type(ref)
        return self._types[ref]

    @cached_property
    def name(self):
        return self.ref.name

    @cached_property
    def value_kind(self):
        return self.ref.value_kind

    @cached_property
    def text(self):
        return str(self.ref)

    def __str__(self):
        return self.text

    @cached_property
    def is_constant(self):
        return self.ref.is_constant

    @cached_property
    def constant(self):
        return self.ref.get_constant_value()


class _Instruction(_Value):
    """A definition with its canonical operands, in LLVM operand order."""

    def __init__(self, ref, types, block):
        super().__init__(ref, types)
        self.block = block
        self.opcode = ref.opcode

    def bind(self, resolve):
        self.operands = tuple(resolve(arg) for arg in self.ref.operands)
        if self.opcode == "phi":
            self.incoming_blocks = tuple(resolve(b) for b in self.ref.incoming_blocks)


def _successors(term):
    if term.opcode == "switch":
        # Default target followed by one destination per case.
        return (op for op in term.operands if op.value_kind.name == "basic_block")
    if term.opcode != "br":
        return ()
    args = term.operands
    # LLVM exposes conditional branch operands as condition, false, true.
    return args if len(args) == 1 else (args[2], args[1])


class _IR:
    """Share decoded values and CFG indices only while this module is alive."""

    def __init__(self, function):
        self.function = function
        self.layout = function.module.data_layout
        signature = function.global_value_type
        self.variadic = signature.is_function_vararg
        self.return_type = _Type(signature.get_function_return())
        # Resolution still checks the storage role and bounds in each context.
        self.gep = cache(partial(_decode_gep, layout=self.layout))
        self.allocation = cache(partial(_allocation, layout=self.layout))
        self.access_type = cache(partial(_access_type, layout=self.layout))
        types = {self.return_type.ref: self.return_type}
        values = {}

        def resolve(ref):
            value = values.get(ref)
            if value is None:
                values[ref] = value = _Value(ref, types)
            return value

        self.arguments = tuple(resolve(arg) for arg in function.arguments)
        self.globals = tuple(resolve(g) for g in function.module.global_variables)
        self.instructions = {}
        # Register definitions first: phi operands can refer to later blocks.
        for ref in function.blocks:
            block = resolve(ref)
            instructions = tuple(
                _Instruction(inst, types, block) for inst in ref.instructions
            )
            self.instructions[block] = instructions
            values.update((inst.ref, inst) for inst in instructions)
        self.predecessors = {block: [] for block in self.instructions}
        self.successors = {}
        for block, instructions in self.instructions.items():
            for inst in instructions:
                inst.bind(resolve)
            # A switch can have multiple edges to the same block.
            targets = tuple(dict.fromkeys(_successors(instructions[-1])))
            self.successors[block] = targets
            for target in targets:
                self.predecessors[target].append(block)

    def ordered_blocks(self, issues):
        """Topologically order the CFG, rejecting loops and unreachable blocks."""
        remaining = {block: len(preds) for block, preds in self.predecessors.items()}
        ready = deque(block for block in remaining if not remaining[block])
        ordered = []
        reachable = set()
        pending = [next(iter(self.instructions))]
        while pending:
            block = pending.pop()
            if block not in reachable:
                reachable.add(block)
                pending.extend(self.successors[block])
        while ready:
            block = ready.popleft()
            ordered.append(block)
            for successor in self.successors[block]:
                remaining[successor] -= 1
                if not remaining[successor]:
                    ready.append(successor)
        if len(ordered) != len(remaining):
            issues.append(
                "Cyclic control flow is unsupported: fully unroll runtime loops."
            )
            ordered = list(self.instructions)
        if len(reachable) != len(remaining):
            issues.append("Unreachable basic blocks are unsupported.")
        return ordered
