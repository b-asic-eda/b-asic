"""Simplify Selects and align their upstream operations for sharing."""

from collections import Counter
from collections.abc import Iterator
from typing import cast

from b_asic.comparison_operations import Select, _Selector
from b_asic.core_operations import Max, Min
from b_asic.operation import Operation
from b_asic.port import OutputPort
from b_asic.sfg import SFG
from b_asic.special_operations import Compression, Delay, Expansion, Input, Output
from b_asic.types import GraphID, Name

_SelectSources = dict[tuple[OutputPort, OutputPort, OutputPort], OutputPort]
_SourcePair = tuple[OutputPort, OutputPort]
_SelectCandidate = tuple[OutputPort, OutputPort, int]


def _input_variants(
    operation: Operation,
) -> Iterator[tuple[Operation, tuple[int, ...]]]:
    """Yield the original order and any declared swap preserving output order."""
    yield operation, tuple(range(operation.input_count))
    if operation.input_count < 2 or not operation.is_swappable:
        return
    # A swap may also modify parameters or reorder outputs. Inspect a detached
    # copy so the caller can check compatibility without touching live ports.
    swapped = cast(Operation, operation.copy())
    inputs = list(swapped.inputs)
    outputs = list(swapped.outputs)
    swapped.swap_io()
    if list(swapped.outputs) == outputs:
        yield swapped, tuple(inputs.index(port) for port in swapped.inputs)


def _select_alignments(
    yes: OutputPort, no: OutputPort, uses: int, condition: OutputPort, select: Operation
) -> Iterator[list[_SourcePair]]:
    """Yield legal alignments for an actual or prospective Select."""
    left, right = yes.operation, no.operation
    if (
        left is right
        or type(left) is not type(right)
        or (left.input_count, left.output_count)
        != (right.input_count, right.output_count)
        or yes.index != no.index
        or isinstance(
            left, (_Selector, Delay, Compression, Expansion, SFG, Input, Output)
        )
    ):
        return
    # Each occurrence of this ordered pair accounts for one use of each
    # producer. Any additional use (including another output) prevents sharing.
    branches = (left, right)
    if any(sum(port.signal_count for port in op.outputs) != uses for op in branches):
        return
    if condition.operation in (*branches, select) or any(
        (source := port.connected_source) is None
        or source.operation in (*branches, select)
        for branch in branches
        for port in branch.inputs
    ):
        return

    for variant, order in _input_variants(right):
        # min/max return the first operand on ties and unordered comparisons
        # (notably signed zeros and NaNs), despite being algebraically swappable.
        if variant is not right and isinstance(right, (Min, Max)):
            continue
        try:
            if left.params != variant.params or getattr(
                left, "real_valued", None
            ) != getattr(variant, "real_valued", None):
                continue
        except (TypeError, ValueError):
            continue
        yield [
            (
                cast(OutputPort, port.connected_source),
                cast(OutputPort, right.input(index).connected_source),
            )
            for port, index in zip(left.inputs, order, strict=True)
        ]


def _select_input_pairs(
    yes: OutputPort,
    no: OutputPort,
    condition: OutputPort,
    select: Operation,
    shared: _SelectSources,
) -> list[_SourcePair] | None:
    """Prefer more upstream merges, then fewer distinct new Selects."""
    choices = list(_select_alignments(yes, no, 1, condition, select))
    if len(choices) < 2:
        return choices[0] if choices else None

    def children(pairs: list[_SourcePair]) -> list[_SelectCandidate]:
        return [
            (a, b, uses)
            for (a, b), uses in Counter(pairs).items()
            if a is not b and (condition, a, b) not in shared
        ]

    # A producer can be merged only if all its uses belong to one pair, so
    # merge counts add. Boundary Selects can be shared across different pairs.
    scores: dict[_SelectCandidate, tuple[int, set[_SourcePair]]] = {}

    def score(pairs: list[_SourcePair]) -> tuple[int, set[_SourcePair]]:
        merges = 0
        boundary = set()
        for child in children(pairs):
            count, sources = scores[child]
            merges += count
            boundary.update(sources)
        return merges, boundary

    def rank(result: tuple[int, set[_SourcePair]]) -> tuple[int, int]:
        merges, boundary = result
        return -merges, len(boundary)

    # Score in postorder without a recursion limit. The cache is local to
    # this condition and wiring; propagation can change fanout on the next pass.
    pending: list[tuple[_SelectCandidate, list[list[_SourcePair]] | None]] = [
        (child, None) for pairs in choices for child in children(pairs)
    ]
    while pending:
        key, alternatives = pending.pop()
        if key in scores:
            continue
        if alternatives is None:
            alternatives = list(_select_alignments(*key, condition, select))
            if not alternatives:
                scores[key] = (0, {(key[0], key[1])})
                continue
            pending.append((key, alternatives))
            pending.extend(
                (child, None) for pairs in alternatives for child in children(pairs)
            )
        else:
            merges, boundary = min(map(score, alternatives), key=rank)
            scores[key] = (merges + 1, boundary)

    return min(choices, key=lambda pairs: rank(score(pairs)))


def _simplify_selects(graph: SFG) -> _SelectSources | None:
    """Return reusable Selects, or None if rewiring requires another pass."""
    shared: _SelectSources = {}
    changed = False
    for select in graph.operations:
        if type(select) is not Select or not select.output(0).signals:
            continue
        condition = select.input(0).connected_source
        if condition is None:
            continue
        # Only this edge knows the outcome. Other consumers of the inner
        # Select must still see both alternatives.
        for index in (1, 2):
            port = select.input(index)
            source = port.connected_source
            if source is None or type(source.operation) is not Select:
                continue
            inner = source.operation
            if inner.input(0).connected_source is condition:
                branch = inner.input(index).connected_source
                if branch is not None and branch is not source:
                    port.signals[0].set_source(branch)
                    changed = True

        yes = select.input(1).connected_source
        no = select.input(2).connected_source
        if yes is None or no is None:
            continue
        output = select.output(0)
        replacement = (
            yes if yes is no else shared.setdefault((condition, yes, no), output)
        )
        if replacement is not output:
            for signal in list(output.signals):
                signal.set_source(replacement)
            changed = True

    if changed:
        # Dead arms would otherwise retain fanout and block propagation.
        graph._disconnect_dead_operations(set(graph.operations))
        return None
    return shared


def _new_select(
    template: Select, condition: OutputPort, yes: OutputPort, no: OutputPort
) -> OutputPort:
    """Create an unnamed Select with the original timing and a fresh ID."""
    upstream = cast(Select, template.copy())
    upstream.name = Name("")
    upstream.graph_id = GraphID("")
    upstream.input(0).connect(condition)
    upstream.input(1).connect(yes)
    upstream.input(2).connect(no)
    return upstream.output(0)


def _propagate_direct(result: SFG) -> SFG:
    """Simplify and propagate in place without exploring predicate exchanges."""
    while True:
        selections = _simplify_selects(result)
        if selections is None:
            result._refresh_components()
            continue
        for select in cast(list[Select], result.find_by_type(Select)):
            condition, yes, no = (port.connected_source for port in select.inputs)
            if condition is None or yes is None or no is None:
                continue
            pairs = _select_input_pairs(yes, no, condition, select, selections)
            if pairs is None:
                continue
            left, right = yes.operation, no.operation
            for index, (a, b) in enumerate(pairs):
                if a is b:
                    source = a
                else:
                    key = (condition, a, b)
                    if key not in selections:
                        selections[key] = _new_select(select, condition, a, b)
                    source = selections[key]
                for signal in list(left.input(index).signals):
                    signal.set_source(source)
            for port in right.inputs:
                for signal in list(port.signals):
                    signal.remove_source()
                    signal.remove_destination()
            for signal in list(select.output(0).signals):
                signal.set_source(yes)
            for port in select.inputs:
                for signal in list(port.signals):
                    signal.remove_source()
                    signal.remove_destination()
            break
        else:
            return result
        result._refresh_components()


def _exchange_roots(graph: SFG) -> Iterator[GraphID]:
    """Find S(p, S(q, a, b), S(q, c, d)) with distinct predicate ports."""
    for root in graph.operations:
        if type(root) is not Select:
            continue
        p, yes, no = (port.connected_source for port in root.inputs)
        if p is None or yes is None or no is None or yes is no:
            continue
        left, right = yes.operation, no.operation
        if type(left) is not Select or type(right) is not Select:
            continue
        q = left.input(0).connected_source
        if q is not None and q is not p and q is right.input(0).connected_source:
            yield root.graph_id


def _exchange_predicates(graph: SFG, root_id: GraphID) -> None:
    """Regroup the four leaves as S(q, S(p, a, c), S(p, b, d))."""
    root = cast(Select, graph.find_by_id(root_id))
    p, yes, no = (cast(OutputPort, port.connected_source) for port in root.inputs)
    left, right = yes.operation, no.operation
    q = cast(OutputPort, left.input(0).connected_source)
    # Build new children rather than changing the choices seen by other
    # consumers of either inner Select (including probes and other outputs).
    for index in (1, 2):
        a = cast(OutputPort, left.input(index).connected_source)
        b = cast(OutputPort, right.input(index).connected_source)
        root.input(index).signals[0].set_source(_new_select(root, p, a, b))
    root.input(0).signals[0].set_source(q)
    for child in (left, right):
        if not child.output(0).signals:
            for port in child.inputs:
                for signal in list(port.signals):
                    signal.remove_source()
                    signal.remove_destination()
    graph._refresh_components()


def _select_score(graph: SFG) -> tuple[int, int]:
    """Minimize internal non-Select operations first, then remaining Selects."""
    operations = selects = 0
    for op in graph.operations:
        if isinstance(op, Select):
            selects += 1
        elif not isinstance(op, (Input, Output)):
            operations += 1
    return operations, selects


def _select_propagation(graph: SFG) -> SFG:
    """Accept an exchange only when it improves on the cleaned current order."""
    result = _propagate_direct(graph())
    best = _select_score(result)
    # A direct merge can consume a child before a better pairing is tried.
    # Also search the cleaned graph, where new exchange sites may appear.
    source = graph if _select_score(graph) != best else result
    while True:
        for root_id in _exchange_roots(source):
            trial = source()
            _exchange_predicates(trial, root_id)
            # Keep the unmerged trial while searching the original order:
            # other sites can also disappear during direct propagation.
            candidate = _propagate_direct(trial() if source is not result else trial)
            score = _select_score(candidate)
            if score < best:
                source, result, best = trial, candidate, score
                break
        else:
            if source is result:
                return result
            source = result
