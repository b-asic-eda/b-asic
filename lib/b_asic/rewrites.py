"""Directed replacement of combinational SFG regions using named templates."""

from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from logging import DEBUG
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

import networkx as nx
import numpy as np

import b_asic.logger
from b_asic.core_operations import (
    Addition,
    ConstantMultiplication,
    LeftShift,
    Multiplication,
    Negation,
    RightShift,
    Shift,
    Subtraction,
)
from b_asic.operation import Operation
from b_asic.port import OutputPort, SignalSourceProvider
from b_asic.signal import Signal
from b_asic.special_operations import Compression, Delay, Expansion, Input, Output
from b_asic.types import GraphID

if TYPE_CHECKING:
    from b_asic.sfg import SFG, OpSpecifier

log = b_asic.logger.getLogger()

__all__ = [
    "RewriteMatch",
    "RewriteRegistry",
    "RewriteRule",
    "available_rewrites",
    "get_rewrite",
    "register_rewrite",
]


def _equal(left: Any, right: Any) -> bool:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(
            _equal(value, right[key]) for key, value in left.items()
        )
    if isinstance(left, (list, tuple)) and type(left) is type(right):
        return len(left) == len(right) and all(
            _equal(a, b) for a, b in zip(left, right, strict=True)
        )
    try:
        if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
            return np.array_equal(left, right)
        return bool(np.all(left == right))
    except (TypeError, ValueError):
        return False


def _boundaries(operations: Sequence[Operation], prefix: str) -> dict[str, Operation]:
    result = {}
    for index, operation in enumerate(operations):
        name = operation.name or f"{prefix}{index}"
        if name in result:
            raise ValueError(f"Duplicate boundary name {name!r}")
        result[name] = operation
    return result


def _nodes(graph: "SFG") -> dict[str, Operation]:
    result = {}
    for operation in dict.fromkeys(graph.operations):
        if isinstance(operation, (Input, Output)):
            continue
        alias = operation.name or operation.graph_id
        if alias in result:
            raise ValueError(f"Duplicate template operation name {alias!r}")
        result[alias] = operation
    return result


def _network(operations: Iterable[Operation]) -> nx.MultiDiGraph:
    result = nx.MultiDiGraph()
    for operation in operations:
        result.add_node(operation, operation=operation)
    for operation in result:
        for port in operation.inputs:
            source = port.connected_source
            if source is not None and source.operation in result:
                result.add_edge(
                    source.operation,
                    operation,
                    source=source.index,
                    # Actual input positions and allowed swaps are bound later.
                    destination=-1
                    if type(operation) in (Addition, Multiplication)
                    else port.index,
                )
    return result


def _validate_template(graph: "SFG", *, pattern: bool) -> None:
    from b_asic.sfg import SFG  # noqa: PLC0415

    if not isinstance(graph, SFG):
        raise TypeError("Rewrite templates must be SFGs")
    nodes = _nodes(graph)
    if any(
        isinstance(op, (Delay, Compression, Expansion, SFG)) for op in nodes.values()
    ):
        raise ValueError(
            "Rewrite templates must be combinational and single-rate; nested SFGs are boundaries"
        )
    network = _network(nodes.values())
    if not nx.is_directed_acyclic_graph(network):
        raise ValueError("Rewrite templates cannot contain feedback")
    if pattern and (
        not nodes
        or not nx.is_weakly_connected(
            _network([*graph.input_operations, *nodes.values()])
        )
    ):
        raise ValueError(
            "A rewrite pattern must contain a connected region of operations"
        )
    _boundaries(graph.input_operations, "in")
    _boundaries(graph.output_operations, "out")
    if not graph.output_operations:
        raise ValueError("Rewrite templates must have an output")
    output_sources = []
    live = set()
    pending = []
    for output in graph.output_operations:
        source = output.input(0).connected_source
        if source is None:
            raise ValueError("Template outputs must be connected")
        if pattern and source.operation not in nodes.values():
            raise ValueError("Pattern outputs must originate from matched operations")
        output_sources.append(source)
        pending.append(source.operation)
    if pattern and len(set(output_sources)) != len(output_sources):
        raise ValueError("Pattern outputs must identify distinct source ports")
    while pending:
        operation = pending.pop()
        if operation in live:
            continue
        live.add(operation)
        for port in operation.inputs:
            source = port.connected_source
            if source is None:
                raise ValueError("Template inputs must be connected")
            pending.append(source.operation)
    if any(operation not in live for operation in nodes.values()):
        raise ValueError("All template operations must feed a declared output")
    if pattern and any(
        not any(
            signal.destination is not None
            and signal.destination.operation in nodes.values()
            for signal in operation.output(0).signals
        )
        for operation in graph.input_operations
    ):
        raise ValueError("Every pattern input must feed a matched operation")


def _build_template(inputs: Sequence[str], builder: Callable[..., Any]) -> "SFG":
    from b_asic.sfg import SFG  # noqa: PLC0415

    arguments = [Input(name) for name in inputs]
    value = builder(*arguments)
    if isinstance(value, SFG):
        result = cast(SFG, value.copy())
        if result.input_count != len(inputs):
            raise ValueError("Builder SFG has the wrong input count")
        for operation, name in zip(result.input_operations, inputs, strict=True):
            operation.name = name
        return result
    if isinstance(value, SignalSourceProvider):
        outputs = {"out0": value}
    elif isinstance(value, Mapping):
        outputs = dict(value)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        outputs = {f"out{index}": source for index, source in enumerate(value)}
    else:
        raise TypeError(
            "Builders must return a signal source, sequence, mapping, or SFG"
        )
    if any(
        not isinstance(name, str) or not isinstance(source, SignalSourceProvider)
        for name, source in outputs.items()
    ):
        raise TypeError("Builder outputs require string names and signal sources")
    return SFG(
        arguments, [Output(source, name=name) for name, source in outputs.items()]
    )


@dataclass(frozen=True)
class _CompiledPattern:
    """Structural metadata owned by an independent, validated rule template."""

    nodes: Mapping[str, Operation]
    inputs: Mapping[Operation, str]
    outputs: Mapping[str, OutputPort]
    required_types: Mapping[type[Operation], int]
    anchor: str
    anchor_first: bool

    @cached_property
    def network(self) -> nx.MultiDiGraph:
        # Specialized rules may only bind matches and never need a network.
        anchor = self.nodes[self.anchor]
        operations = (
            (anchor, *(op for op in self.nodes.values() if op is not anchor))
            if self.anchor_first
            else self.nodes.values()
        )
        return nx.freeze(_network(operations))


@dataclass(frozen=True, init=False, eq=False)
class RewriteRule:
    """
    A directed, guarded replacement of a combinational SFG region.

    Input/output names identify boundary ports, with unnamed ports falling back
    to ``in0``, ``out0``, etc. Internal operation names identify template nodes;
    unnamed operations use their template graph IDs. Names and timing do not
    constrain matching. Types, port counts, computational parameters, and port
    connections match exactly by default, including ``real_valued`` settings.
    Multiplication inputs match in either order, as do Addition inputs with
    equal input scales and ``mul_j=False``.

    ``preserve`` maps pattern aliases to replacement aliases whose names,
    execution times, and port latency offsets should survive. Graph IDs survive
    only when the operation type is unchanged; type changes receive fresh IDs.
    Parameters come from the replacement. ``node_match(pattern, candidate)``
    may customize parameter matching, and ``condition(match)`` may reject
    complete matches.
    A replacement factory receives the match and must return an independent
    SFG with the same named boundary. Callbacks must not mutate the host graph.
    """

    name: str
    anchor: str
    preserve: Mapping[str, str]
    condition: "Callable[[RewriteMatch], bool] | None"
    node_match: Callable[[Operation, Operation], bool] | None
    _pattern: "SFG" = field(repr=False)
    _replacement: "SFG | Callable[[RewriteMatch], SFG]" = field(repr=False)
    _compiled: _CompiledPattern = field(repr=False)

    def __init__(
        self,
        name: str,
        pattern: "SFG",
        replacement: "SFG | Callable[[RewriteMatch], SFG]",
        *,
        anchor: str | None = None,
        preserve: Mapping[str, str] | None = None,
        condition: "Callable[[RewriteMatch], bool] | None" = None,
        node_match: Callable[[Operation, Operation], bool] | None = None,
    ) -> None:
        from b_asic.sfg import SFG  # noqa: PLC0415

        if not isinstance(name, str) or not name.strip():
            raise ValueError("Rewrite rules require a nonempty name")
        _validate_template(pattern, pattern=True)
        template = cast(SFG, pattern.copy())
        nodes = _nodes(template)
        if anchor is None:
            source = template.output_operations[0].input(0).connected_source
            anchor = next(
                (
                    alias
                    for alias, operation in nodes.items()
                    if source is not None and operation is source.operation
                ),
                next(iter(nodes)),
            )
        if anchor not in nodes:
            raise ValueError(f"Unknown pattern anchor {anchor!r}")
        correspondence = dict(preserve or {})
        if any(alias not in nodes for alias in correspondence):
            raise ValueError("Preserved pattern nodes must exist")
        if len(set(correspondence.values())) != len(correspondence):
            raise ValueError("Preserved replacement nodes must be distinct")
        if isinstance(replacement, SFG):
            _validate_replacement(template, replacement, correspondence)
            replacement = cast(SFG, replacement.copy())
        elif not callable(replacement):
            raise TypeError("replacement must be an SFG or a factory")
        if condition is not None and not callable(condition):
            raise TypeError("condition must be callable")
        if node_match is not None and not callable(node_match):
            raise TypeError("node_match must be callable")
        for key, value in {
            "name": name,
            "anchor": anchor,
            "preserve": MappingProxyType(correspondence),
            "condition": condition,
            "node_match": node_match,
            "_pattern": template,
            "_replacement": replacement,
            "_compiled": _CompiledPattern(
                MappingProxyType(nodes),
                MappingProxyType(
                    {
                        op: name
                        for name, op in _boundaries(
                            template.input_operations, "in"
                        ).items()
                    }
                ),
                MappingProxyType(
                    {
                        name: cast(OutputPort, output.input(0).connected_source)
                        for name, output in _boundaries(
                            template.output_operations, "out"
                        ).items()
                    }
                ),
                MappingProxyType(Counter(type(op) for op in nodes.values())),
                anchor,
                (node_match is None or node_match is _match_variable_value)
                and condition is None,
            ),
        }.items():
            object.__setattr__(self, key, value)

    @classmethod
    def from_builders(
        cls,
        name: str,
        *,
        inputs: Sequence[str],
        pattern: Callable[..., Any],
        replacement: Callable[..., Any],
        **kwargs: Any,
    ) -> "RewriteRule":
        """Build both templates using fresh named Input placeholders."""
        if isinstance(inputs, str) or any(
            not isinstance(name, str) or not name for name in inputs
        ):
            raise TypeError("inputs must be a sequence of nonempty names")
        if len(set(inputs)) != len(inputs):
            raise ValueError("Input placeholder names must be distinct")
        return cls(
            name,
            _build_template(inputs, pattern),
            _build_template(inputs, replacement),
            **kwargs,
        )

    @property
    def pattern(self) -> "SFG":
        """Return a disconnected copy of the pattern template."""
        return cast("SFG", self._pattern.copy())

    def build_replacement(self, match: "RewriteMatch | None" = None) -> "SFG":
        """Return an independent replacement for preview or application."""
        from b_asic.sfg import SFG  # noqa: PLC0415

        if isinstance(self._replacement, SFG):
            template = self._replacement
        else:
            if match is None or match.rule is not self:
                raise ValueError("A replacement factory requires a match for this rule")
            template = self._replacement(match)
        _validate_replacement(self._pattern, template, self.preserve)
        return cast(SFG, template.copy())


class _NegatedProductRule(RewriteRule):
    """A built-in product rule that can absorb its sign into all consumers."""

    __slots__ = ()


class _SeparatedCoefficientRule(RewriteRule):
    """Collect coefficients through an ordinary addition/subtraction tree."""

    __slots__ = ()


class _SumFactorRule(RewriteRule):
    """Extract a product factor through an ordinary addition/subtraction tree."""

    __slots__ = ()


@dataclass(frozen=True, init=False, eq=False)
class _ComplexProductRule(RewriteRule):
    """One selectable variant of real-valued complex-product reduction."""

    __slots__ = ("multiplication_method",)

    multiplication_method: str

    def __init__(self, *args: Any, multiplication_method: str, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        object.__setattr__(self, "multiplication_method", multiplication_method)


@dataclass(frozen=True, eq=False)
class RewriteMatch:
    """An inspectable match belonging to one specific, unchanged host graph."""

    rule: RewriteRule
    operations: Mapping[str, Operation]
    inputs: Mapping[str, OutputPort]
    outputs: Mapping[str, OutputPort]
    _input_indices: Mapping[str, tuple[int, ...]] = field(repr=False)
    _graph: "SFG" = field(repr=False)
    _snapshot: Any = field(repr=False)

    @property
    def anchor(self) -> Operation:
        """Return the matched anchor operation."""
        return self.operations[self.rule.anchor]


def _validate_replacement(
    pattern: "SFG", replacement: "SFG", preserve: Mapping[str, str]
) -> None:
    _validate_template(replacement, pattern=False)
    for attribute, prefix in (("input_operations", "in"), ("output_operations", "out")):
        if (
            _boundaries(getattr(pattern, attribute), prefix).keys()
            != _boundaries(getattr(replacement, attribute), prefix).keys()
        ):
            raise ValueError("Replacement must preserve named input/output boundaries")
    old, new = _nodes(pattern), _nodes(replacement)
    for source, destination in preserve.items():
        if destination not in new:
            raise ValueError(f"Unknown preserved replacement node {destination!r}")
        if (old[source].input_count, old[source].output_count) != (
            new[destination].input_count,
            new[destination].output_count,
        ):
            raise ValueError("Preserved operations must have matching port counts")


class RewriteRegistry:
    """An ordered collection of named rules and explicitly named rule groups."""

    def __init__(self) -> None:
        self._rules: dict[str, RewriteRule] = {}
        self._collections: dict[str, list[str]] = {}

    def register(self, rule: RewriteRule, *, collections: Iterable[str] = ()) -> None:
        """Register a rule without overwriting an existing name."""
        if not isinstance(rule, RewriteRule):
            raise TypeError("Only RewriteRule objects can be registered")
        groups = [collections] if isinstance(collections, str) else list(collections)
        if rule.name in self._rules or rule.name in self._collections:
            raise ValueError(f"Rewrite name {rule.name!r} is already registered")
        if any(
            not isinstance(group, str)
            or not group
            or group == rule.name
            or group in self._rules
            for group in groups
        ):
            raise ValueError(
                "Collection names must be nonempty and distinct from rule names"
            )
        self._rules[rule.name] = rule
        for group in dict.fromkeys(groups):
            self._collections.setdefault(group, []).append(rule.name)

    def get(self, name: str) -> RewriteRule:
        """Look up one rule by name."""
        return self._rules[name]

    def names(self) -> tuple[str, ...]:
        """Return rule names in registration order."""
        return tuple(self._rules)

    def select(
        self, rules: RewriteRule | str | Iterable[RewriteRule | str] | None = None
    ) -> list[RewriteRule]:
        """Resolve rule objects, rule names, or collection names in order."""
        if rules is None:
            return list(self._rules.values())
        specifiers = [rules] if isinstance(rules, (RewriteRule, str)) else list(rules)
        selected: dict[str, RewriteRule] = {}
        for specifier in specifiers:
            if isinstance(specifier, RewriteRule):
                values = [specifier]
            elif isinstance(specifier, str):
                values = (
                    [self._rules[specifier]]
                    if specifier in self._rules
                    else [self._rules[name] for name in self._collections[specifier]]
                )
            else:
                raise TypeError("Rules must be RewriteRule objects or registered names")
            for rule in values:
                if rule.name in selected and selected[rule.name] is not rule:
                    raise ValueError(f"Different rules share the name {rule.name!r}")
                selected[rule.name] = rule
        return list(selected.values())


def _match_variable_value(pattern: Operation, operation: Operation) -> bool:
    """Capture coefficients or shift amounts without relaxing other parameters."""
    variable = isinstance(
        pattern, (ConstantMultiplication, LeftShift, RightShift, Shift)
    )
    return _equal(
        {
            key: value
            for key, value in pattern.params.items()
            if not variable or key != "value"
        },
        {
            key: value
            for key, value in operation.params.items()
            if not variable or key != "value"
        },
    ) and _equal(
        getattr(pattern, "real_valued", None), getattr(operation, "real_valued", None)
    )


@lru_cache(maxsize=1)
def _default_registry() -> RewriteRegistry:
    from b_asic._rewrite_rules import _build_default_registry  # noqa: PLC0415

    return _build_default_registry()


def register_rewrite(rule: RewriteRule, *, collections: Iterable[str] = ()) -> None:
    """Register a custom rule in the default registry."""
    _default_registry().register(rule, collections=collections)


def get_rewrite(name: str) -> RewriteRule:
    """Look up a built-in or registered custom rule."""
    return _default_registry().get(name)


def available_rewrites() -> tuple[str, ...]:
    """List the built-in and registered custom rule names."""
    return _default_registry().names()


def _select_rewrites(rules, multiplication_method: str | None) -> list[RewriteRule]:
    """Resolve one product variant per call while retaining all other selected rules."""
    if multiplication_method not in (None, "four", "three", "threealt"):
        raise ValueError(
            'multiplication_method must be None, "four", "three", or "threealt"'
        )
    registry = _default_registry()
    specifiers = (
        None
        if rules is None
        else [rules]
        if isinstance(rules, (RewriteRule, str))
        else list(rules)
    )
    selected = registry.select(specifiers)
    explicit_methods = set()
    registered = set(registry.names())
    for specifier in specifiers or ():
        rule = (
            registry.get(specifier)
            if isinstance(specifier, str) and specifier in registered
            else specifier
        )
        if isinstance(rule, _ComplexProductRule):
            explicit_methods.add(rule.multiplication_method)
    if len(explicit_methods) > 1 or (
        explicit_methods
        and multiplication_method is not None
        and multiplication_method not in explicit_methods
    ):
        raise ValueError("Conflicting complex multiplication rewrite variants")
    method = multiplication_method or next(iter(explicit_methods), "three")
    return [
        rule
        for rule in selected
        if not isinstance(rule, _ComplexProductRule)
        or rule.multiplication_method == method
    ]


def _normalize_specifiers(
    graph: "SFG", values: "OpSpecifier | Iterable[OpSpecifier] | None"
) -> tuple | None:
    if values is None:
        return None
    try:
        specifiers = (
            [values] if isinstance(values, (str, Operation, type)) else list(values)
        )
    except TypeError as exc:
        raise TypeError(
            "Operation selections must contain IDs, instances, or operation types"
        ) from exc
    result: list[GraphID | type[Operation]] = []
    for value in specifiers:
        if isinstance(value, type):
            if not issubclass(value, Operation):
                raise TypeError("Selected types must be Operation subclasses")
            result.append(value)
        elif isinstance(value, Operation):
            if graph.find_by_id(value.graph_id) is not value:
                raise ValueError("Selected operations must belong to this SFG")
            result.append(value.graph_id)
        elif isinstance(value, str):
            component = graph.find_by_id(value)
            if component is None:
                raise ValueError(f"Unknown operation graph ID {value!r}")
            if not isinstance(component, Operation):
                raise TypeError(f"Graph ID {value!r} identifies a signal")
            result.append(value)
        else:
            raise TypeError(
                "Operation selections must contain IDs, instances, or operation types"
            )
    return tuple(dict.fromkeys(result))


def _selection_ids(graph: "SFG", specifiers: tuple | None) -> set[GraphID]:
    if specifiers is None:
        return {op.graph_id for op in graph.operations}
    return {
        op.graph_id
        for op in graph.operations
        if any(
            isinstance(op, value) if isinstance(value, type) else op.graph_id == value
            for value in specifiers
        )
    }


def _node_matches(rule: RewriteRule, pattern: Operation, operation: Operation) -> bool:
    if type(pattern) is not type(operation) or (
        pattern.input_count,
        pattern.output_count,
    ) != (operation.input_count, operation.output_count):
        return False
    if rule.node_match is not None:
        return bool(rule.node_match(pattern, operation))
    return _equal(pattern.params, operation.params) and _equal(
        getattr(pattern, "real_valued", None), getattr(operation, "real_valued", None)
    )


def _snapshot(operations: Mapping[str, Operation]) -> dict:
    return {
        alias: (
            type(op),
            deepcopy(dict(op.params)),
            getattr(op, "real_valued", None),
            tuple(
                (port.connected_source.operation.graph_id, port.connected_source.index)
                if port.connected_source is not None
                else None
                for port in op.inputs
            ),
            tuple(
                tuple(
                    sorted(
                        (
                            signal.graph_id,
                            signal.destination.operation.graph_id
                            if signal.destination
                            else None,
                            signal.destination.index if signal.destination else None,
                        )
                        for signal in port.signals
                    )
                )
                for port in op.outputs
            ),
        )
        for alias, op in operations.items()
    }


def _input_bindings(
    template_nodes: Mapping[str, Operation],
    operations: Mapping[str, Operation],
    input_names: Mapping[Operation, str],
    *,
    partial: bool = False,
) -> Iterator[tuple[dict[str, tuple[int, ...]], dict[str, OutputPort]]]:
    """
    Bind inputs consistently, exchanging inputs of commutative operations.

    Partial mappings may leave internal sources and boundary inputs unresolved.
    Every call considers all legal input orders without committing an earlier
    partial mapping to one of its alternatives.
    """
    pattern_to_host = {template_nodes[alias]: op for alias, op in operations.items()}
    template_operations = set(template_nodes.values())
    matched = set(operations.values())
    options: list[list[tuple[tuple[int, ...], dict[str, OutputPort]]]] = []
    for alias, pattern in template_nodes.items():
        if partial and alias not in operations:
            continue
        operation = operations[alias]
        orders = (
            ((0, 1), (1, 0))
            if type(pattern) in (Addition, Multiplication)
            and pattern.is_swappable
            and operation.is_swappable
            else (tuple(range(pattern.input_count)),)
        )
        choices = []
        for indices in orders:
            inputs: dict[str, OutputPort] = {}
            for port in pattern.inputs:
                expected = port.connected_source
                actual = operation.input(indices[port.index]).connected_source
                if expected is None or actual is None:
                    break
                if expected.operation in template_operations:
                    if actual.index != expected.index:
                        break
                    if expected.operation in pattern_to_host:
                        if actual.operation is not pattern_to_host[expected.operation]:
                            break
                    elif not partial or actual.operation in matched:
                        break
                elif expected.operation in input_names:
                    name = input_names[expected.operation]
                    if actual.operation in matched or (
                        name in inputs and inputs[name] is not actual
                    ):
                        break
                    inputs[name] = actual
                else:
                    break
            else:
                choices.append((indices, inputs))
        if not choices:
            return
        options.append(choices)
    if not options:
        if partial or not input_names:
            yield {}, {}
        return
    aliases = [alias for alias in template_nodes if alias in operations]
    required_inputs = set(input_names.values())
    bound_inputs: dict[str, OutputPort] = {}
    bound_indices: dict[str, tuple[int, ...]] = {}
    # An explicit DFS stack avoids both the Cartesian product and recursion
    # limits. Preserve the original operation/choice order for user callbacks.
    stack = [iter(options[0])]
    introduced: list[list[str]] = []
    while stack:
        depth = len(stack) - 1
        choice = next(stack[-1], None)
        if choice is None:
            stack.pop()
            if introduced:
                for name in introduced.pop():
                    del bound_inputs[name]
                del bound_indices[aliases[len(stack) - 1]]
            continue
        indices, inputs = choice
        if any(
            name in bound_inputs and bound_inputs[name] is not source
            for name, source in inputs.items()
        ):
            continue
        added = [name for name in inputs if name not in bound_inputs]
        bound_inputs.update(inputs)
        bound_indices[aliases[depth]] = indices
        if depth + 1 == len(options):
            if partial or bound_inputs.keys() == required_inputs:
                yield dict(bound_indices), dict(bound_inputs)
            for name in added:
                del bound_inputs[name]
            del bound_indices[aliases[depth]]
        else:
            introduced.append(added)
            stack.append(iter(options[depth + 1]))


def _bind_match(
    graph: "SFG",
    rule: RewriteRule,
    operations: Mapping[str, Operation],
    *,
    node_matches: Callable[[RewriteRule, Operation, Operation], bool] = _node_matches,
) -> RewriteMatch | None:
    template_nodes = rule._compiled.nodes
    if operations.keys() != template_nodes.keys() or len(
        set(operations.values())
    ) != len(operations):
        return None
    if any(
        not node_matches(rule, template_nodes[alias], op)
        for alias, op in operations.items()
    ):
        return None
    pattern_to_host = {template_nodes[alias]: op for alias, op in operations.items()}
    input_names = rule._compiled.inputs
    bound_outputs: dict[str, OutputPort] = {}
    for name, source in rule._compiled.outputs.items():
        if source.operation in pattern_to_host:
            bound_outputs[name] = pattern_to_host[source.operation].output(source.index)
        else:
            return None
    exposed = set(bound_outputs.values())
    matched = set(operations.values())
    for operation in matched:
        for output_port in operation.outputs:
            if any(signal.destination is None for signal in output_port.signals):
                return None
            if (
                any(
                    signal.destination is None
                    or signal.destination.operation not in matched
                    for signal in output_port.signals
                )
                and output_port not in exposed
            ):
                return None
    snapshot = None
    for indices, bound_inputs in _input_bindings(
        template_nodes, operations, input_names
    ):
        if snapshot is None:
            snapshot = _snapshot(operations)
        match = RewriteMatch(
            rule,
            MappingProxyType(dict(operations)),
            MappingProxyType(bound_inputs),
            MappingProxyType(bound_outputs),
            MappingProxyType(indices),
            graph,
            snapshot,
        )
        if rule.condition is None or rule.condition(match):
            return match
    return None


def _shared_negated_product_rule(
    base: RewriteRule,
    operations: Mapping[str, Operation],
    negated_index: int,
) -> RewriteRule | None:
    """Build a complete multi-output pattern, retaining consumer dependencies."""
    from b_asic.sfg import SFG  # noqa: PLC0415

    aliases = {operation: alias for alias, operation in operations.items()}
    boundaries: dict[OutputPort, str] = {}
    for operation in operations.values():
        for port in operation.inputs:
            source = port.connected_source
            if source is None:
                return None
            if source.operation not in aliases and source not in boundaries:
                boundaries[source] = f"in{len(boundaries)}"
    roots = [alias for alias in operations if alias not in ("negative", "product")]

    def template(*, replacement: bool) -> SFG:
        inputs = {source: Input(name) for source, name in boundaries.items()}
        nodes: dict[str, Operation] = {}
        for alias, operation in operations.items():
            if replacement and alias == "negative":
                continue
            node: Operation
            if replacement and alias in roots:
                node = (Subtraction if type(operation) is Addition else Addition)()
            else:
                node = cast(Operation, operation.copy())
            node.name = alias
            node.graph_id = GraphID("")
            nodes[alias] = node
        for alias, operation in operations.items():
            if alias not in nodes:
                continue
            for port in operation.inputs:
                source = cast(OutputPort, port.connected_source)
                index = port.index
                if alias == "product":
                    index = 0 if port.index == negated_index else 1
                    if replacement and port.index == negated_index:
                        source = cast(
                            OutputPort, operations["negative"].input(0).connected_source
                        )
                elif type(operation) is Addition:
                    is_product = source.operation is operations["product"]
                    index = int(is_product) if replacement else int(not is_product)
                upstream = (
                    nodes[aliases[source.operation]].output(source.index)
                    if source.operation in aliases
                    else inputs[source].output(0)
                )
                nodes[alias].input(index).connect(upstream)
        return SFG(
            list(inputs.values()),
            [
                Output(nodes[alias], name=f"out{index}")
                for index, alias in enumerate(roots)
            ],
        )

    return RewriteRule(
        base.name,
        template(replacement=False),
        template(replacement=True),
        anchor="root",
        preserve={alias: alias for alias in ("product", *roots)},
    )


def _shared_negated_product_matches(
    graph: "SFG",
    rule: RewriteRule,
    targets: set[GraphID],
    within: set[GraphID],
    *,
    node_matches: Callable[[RewriteRule, Operation, Operation], bool] = _node_matches,
) -> list[RewriteMatch]:
    """Match a shared product only when every consumer can absorb its sign."""
    prototypes = rule._compiled.nodes
    negative_prototype = next(op for op in prototypes.values() if type(op) is Negation)
    consumer_prototypes: dict[type[Operation], Operation] = {
        Addition: Addition(),
        Subtraction: Subtraction(),
    }
    order = {op: index for index, op in enumerate(dict.fromkeys(graph.operations))}
    matches = []
    for operation in order:
        if not node_matches(rule, prototypes["product"], operation):
            continue
        signals = operation.output(0).signals
        if len(signals) < 2:
            continue
        consumers = []
        for signal in signals:
            destination = signal.destination
            if destination is None:
                break
            consumer = destination.operation
            if (
                consumer not in order
                or type(consumer) not in consumer_prototypes
                or (type(consumer) is Subtraction and destination.index != 1)
                or consumer in consumers
                or not node_matches(rule, consumer_prototypes[type(consumer)], consumer)
            ):
                break
            consumers.append(consumer)
        else:
            consumers.sort(key=order.__getitem__)
            anchors = [
                consumer
                for consumer in consumers
                if type(consumer) is type(prototypes[rule.anchor])
                and consumer.graph_id in targets
            ]
            if not anchors:
                continue
            anchor = anchors[0]
            others = [consumer for consumer in consumers if consumer is not anchor]
            for index, port in enumerate(operation.inputs):
                source = port.connected_source
                if source is None or not node_matches(
                    rule, negative_prototype, source.operation
                ):
                    continue
                negative = source.operation
                if negative.output(0).signal_count != 1:
                    continue
                members = {
                    "negative": negative,
                    "product": operation,
                    "root": anchor,
                    **{f"root{i}": consumer for i, consumer in enumerate(others, 1)},
                }
                if any(
                    op.graph_id not in within for op in members.values()
                ) or not nx.is_directed_acyclic_graph(_network(members.values())):
                    continue
                expanded = _shared_negated_product_rule(rule, members, index)
                if expanded is not None:
                    match = _bind_match(
                        graph, expanded, members, node_matches=node_matches
                    )
                    if match is not None:
                        matches.append(match)
    return matches


def _sum_region(
    rule: RewriteRule,
    root: Operation,
    within: set[GraphID],
    prototypes: Mapping[type[Operation], Operation],
    node_matches: Callable[[RewriteRule, Operation, Operation], bool],
) -> tuple[list[Operation], list[tuple[int, OutputPort]]] | None:
    """Expand a single-use ordinary sum tree, stopping at shared or scoped sources."""
    operations = []
    terms = []
    visited = set()
    pending = [(1, root.output(0))]
    while pending:
        sign, source = pending.pop()
        operation = source.operation
        if (
            type(operation) not in prototypes
            or operation.graph_id not in within
            or (operation is not root and source.signal_count != 1)
            or not node_matches(rule, prototypes[type(operation)], operation)
        ):
            terms.append((sign, source))
            continue
        if operation in visited:
            return None
        visited.add(operation)
        operations.append(operation)
        for port in reversed(operation.inputs):
            upstream = port.connected_source
            if upstream is None:
                return None
            input_sign = (
                -sign if type(operation) is Subtraction and port.index else sign
            )
            pending.append((input_sign, upstream))
    return operations, terms


def _sum_group_rule(
    base: RewriteRule,
    sums: list[Operation],
    terms: list[tuple[int, OutputPort]],
    factor: OutputPort,
    group: list[tuple[int, Operation | None, OutputPort]],
) -> tuple[RewriteRule, dict[str, Operation]]:
    """Build an exact, reviewable rewrite for one group of terms in a sum tree."""
    from b_asic.sfg import SFG  # noqa: PLC0415

    members = {"root": sums[0]}
    members.update((f"sum{index}", op) for index, op in enumerate(sums[1:]))
    for _, operation, _ in group:
        if operation is not None and operation not in members.values():
            alias = "left" if "left" not in members else f"term{len(members)}"
            members[alias] = operation
    aliases = {op: alias for alias, op in members.items()}
    boundaries: dict[OutputPort, str] = {}
    for operation in members.values():
        for port in operation.inputs:
            source = cast(OutputPort, port.connected_source)
            if source.operation not in aliases and source not in boundaries:
                boundaries[source] = f"in{len(boundaries)}"

    pattern_inputs = {source: Input(name) for source, name in boundaries.items()}
    nodes = {}
    for alias, operation in members.items():
        node = cast(Operation, operation.copy())
        node.name = alias
        node.graph_id = GraphID("")
        nodes[alias] = node
    for alias, operation in members.items():
        for port in operation.inputs:
            source = cast(OutputPort, port.connected_source)
            upstream = (
                nodes[aliases[source.operation]].output(source.index)
                if source.operation in aliases
                else pattern_inputs[source].output(0)
            )
            nodes[alias].input(port.index).connect(upstream)
    pattern = SFG(list(pattern_inputs.values()), [Output(nodes["root"], name="out0")])

    inputs = {source: Input(name) for source, name in boundaries.items()}
    arithmetic: list[Operation] = []

    def combine(left, right, *, subtract: bool = False):
        operation = (Subtraction if subtract else Addition)(left, right)
        arithmetic.append(operation)
        return operation

    def signed_sum(items: list[tuple[int, SignalSourceProvider]]):
        sign, result = items[0]
        for item_sign, source in items[1:]:
            result = combine(result, source, subtract=item_sign != sign)
        return sign, result

    group_sign = terms[group[0][0]][0]
    if isinstance(base, _SeparatedCoefficientRule):
        coefficient = sum(
            group_sign
            * terms[index][0]
            * (cast(ConstantMultiplication, op).value if op is not None else 1)
            for index, op, _ in group
        )
        collected: SignalSourceProvider = ConstantMultiplication(
            coefficient, inputs[factor], name="left"
        )
    else:
        _, inner = signed_sum(
            [
                (group_sign * terms[index][0], inputs[source])
                for index, _, source in group
            ]
        )
        collected = Multiplication(inputs[factor], inner, name="left")

    selected = {index for index, _, _ in group}
    remaining = [
        (sign, inputs[source])
        for index, (sign, source) in enumerate(terms)
        if index not in selected
    ]
    result = collected
    if remaining:
        remaining_sign, other = signed_sum(remaining)
        # The original first term is positive, so at least one group is positive.
        result = (
            combine(collected, other, subtract=remaining_sign < 0)
            if group_sign > 0
            else combine(other, collected, subtract=True)
        )

    preserve = {"left": "left"}
    if arithmetic:
        retained = [alias for alias in members if alias.startswith("sum")]
        retained = [*retained[: len(arithmetic) - 1], "root"]
        for alias, operation in zip(retained, arithmetic, strict=True):
            operation.name = alias
            preserve[alias] = alias
    replacement = SFG(list(inputs.values()), [Output(result, name="out0")])
    return (
        RewriteRule(base.name, pattern, replacement, anchor="root", preserve=preserve),
        members,
    )


def _sum_rewrite_matches(
    graph: "SFG",
    rule: RewriteRule,
    targets: set[GraphID],
    within: set[GraphID],
    host_operations: Sequence[Operation],
    node_matches: Callable[[RewriteRule, Operation, Operation], bool],
) -> list[RewriteMatch]:
    """Find repeated coefficients/factors without enumerating sum tree shapes."""
    anchor = rule._compiled.nodes[rule.anchor]
    prototypes: dict[type[Operation], Operation] = {
        Addition: Addition(),
        Subtraction: Subtraction(),
    }
    coefficients = isinstance(rule, _SeparatedCoefficientRule)
    prototype = ConstantMultiplication() if coefficients else Multiplication()
    matches = []
    for root in host_operations:
        if (
            root.graph_id not in targets
            or root.graph_id not in within
            or not node_matches(rule, anchor, root)
        ):
            continue
        region = _sum_region(rule, root, within, prototypes, node_matches)
        if region is None:
            continue
        sums, terms = region
        if len(terms) < 3:
            continue
        groups: dict[OutputPort, list[tuple[int, Operation | None, OutputPort]]] = {}
        for index, (_, source) in enumerate(terms):
            operation = source.operation
            if (
                operation.graph_id not in within
                or source.signal_count != 1
                or not node_matches(rule, prototype, operation)
            ):
                continue
            sources = [port.connected_source for port in operation.inputs]
            if any(port is None for port in sources):
                continue
            if coefficients:
                source = cast(OutputPort, sources[0])
                groups.setdefault(source, []).append((index, operation, source))
            else:
                for factor, other in dict.fromkeys(
                    zip(sources, reversed(sources), strict=True)
                ):
                    groups.setdefault(cast(OutputPort, factor), []).append(
                        (index, operation, cast(OutputPort, other))
                    )
        if coefficients:
            for index, (_, source) in enumerate(terms):
                if source in groups:
                    groups[source].append((index, None, source))
        for factor, group in groups.items():
            if len(group) < 2:
                continue
            group.sort(key=lambda item: item[0])
            internal = set(sums) | {op for _, op, _ in group if op is not None}
            if factor.operation in internal or any(
                source.operation in internal for _, _, source in group
            ):
                continue
            expanded, members = _sum_group_rule(rule, sums, terms, factor, group)
            match = _bind_match(graph, expanded, members, node_matches=node_matches)
            if match is not None:
                matches.append(match)
                break
    return matches


class _RewriteMatcher(nx.algorithms.isomorphism.MultiDiGraphMatcher):
    """Reject incompatible candidates and inconsistent partial source bindings."""

    def __init__(
        self,
        graph: nx.MultiDiGraph,
        pattern: nx.MultiDiGraph,
        *,
        pattern_nodes: Mapping[str, Operation],
        input_names: Mapping[Operation, str],
        candidates: Mapping[Operation, set[Operation]] | None,
        **kwargs: Any,
    ) -> None:
        self._pattern_nodes = pattern_nodes
        self._input_names = input_names
        self._aliases = {op: alias for alias, op in pattern_nodes.items()}
        self._candidates = candidates
        super().__init__(graph, pattern, **kwargs)

    def candidate_pairs_iter(self) -> Iterator[tuple[Operation, Operation]]:
        for operation, pattern in super().candidate_pairs_iter():
            if self._candidates is None or operation in self._candidates[pattern]:
                yield operation, pattern

    def semantic_feasibility(self, operation: Operation, pattern: Operation) -> bool:
        if not super().semantic_feasibility(operation, pattern):
            return False
        if self._candidates is None:
            return True
        operations = {
            alias: self.core_2[op]
            for alias, op in self._pattern_nodes.items()
            if op in self.core_2
        }
        operations[self._aliases[pattern]] = operation
        return (
            next(
                _input_bindings(
                    self._pattern_nodes, operations, self._input_names, partial=True
                ),
                None,
            )
            is not None
        )


def _find(
    graph: "SFG",
    rules: Iterable[RewriteRule],
    targets: set[GraphID],
    within: set[GraphID],
) -> list[RewriteMatch]:
    from b_asic._rewrite_rules import _ReciprocalSquareRootRule  # noqa: PLC0415

    # Search is read-only. Discard compatibility results before graph mutation
    # or another pass, and preserve evaluation of arbitrary user callbacks.
    cached_node_matches = lru_cache(maxsize=None)(_node_matches)

    def node_matches(
        rule: RewriteRule, pattern: Operation, operation: Operation
    ) -> bool:
        if rule.node_match is not None and rule.node_match is not _match_variable_value:
            return _node_matches(rule, pattern, operation)
        return cached_node_matches(rule, pattern, operation)

    # Keep host traversal order. Binding still inspects the original ports,
    # including boundary sources and consumers outside the selected region.
    host_operations = tuple(
        dict.fromkeys(op for op in graph.operations if op.graph_id in within)
    )
    order = {op: index for index, op in enumerate(host_operations)}
    operations_by_type: dict[type[Operation], list[Operation]] = {}
    for operation in host_operations:
        operations_by_type.setdefault(type(operation), []).append(operation)
    available_types = {kind: len(ops) for kind, ops in operations_by_type.items()}
    anchor_types = {type(op) for op in host_operations if op.graph_id in targets}
    network = None
    result = []
    for rule in rules:
        pattern_nodes = rule._compiled.nodes
        anchor = pattern_nodes[rule.anchor]
        if isinstance(rule, (_SeparatedCoefficientRule, _SumFactorRule)):
            term_type = (
                ConstantMultiplication
                if isinstance(rule, _SeparatedCoefficientRule)
                else Multiplication
            )
            minimum = 1 if isinstance(rule, _SeparatedCoefficientRule) else 2
            if (
                type(anchor) in anchor_types
                and available_types.get(term_type, 0) >= minimum
            ):
                result.extend(
                    _sum_rewrite_matches(
                        graph, rule, targets, within, host_operations, node_matches
                    )
                )
            continue
        required_types = rule._compiled.required_types
        if type(anchor) not in anchor_types or any(
            count > available_types.get(operation_type, 0)
            for operation_type, count in required_types.items()
        ):
            continue
        if isinstance(rule, _ReciprocalSquareRootRule):
            result.extend(
                rule.matches(graph, operations_by_type[type(anchor)], targets, within)
            )
            continue
        pure_node_match = (
            rule.node_match is None or rule.node_match is _match_variable_value
        )
        candidates = None
        if pure_node_match:
            candidates = {
                pattern: {
                    operation
                    for operation in operations_by_type[type(pattern)]
                    if (pattern is not anchor or operation.graph_id in targets)
                    and node_matches(rule, pattern, operation)
                }
                for pattern in pattern_nodes.values()
            }
            if any(not choices for choices in candidates.values()):
                continue
        if network is None:
            network = _network(host_operations)
        # Preserve callback traversal for arbitrary predicates and guards.
        pattern_network = rule._compiled.network
        matcher = _RewriteMatcher(
            network,
            pattern_network,
            pattern_nodes=pattern_nodes,
            input_names=rule._compiled.inputs,
            candidates=candidates,
            node_match=lambda host, pattern, rule=rule, anchor=anchor: (
                (
                    pattern["operation"] is not anchor
                    or host["operation"].graph_id in targets
                )
                and node_matches(rule, pattern["operation"], host["operation"])
            ),
            edge_match=lambda host, pattern: (
                sorted((edge["source"], edge["destination"]) for edge in host.values())
                == sorted(
                    (edge["source"], edge["destination"]) for edge in pattern.values()
                )
            ),
        )
        matches = (
            _shared_negated_product_matches(
                graph, rule, targets, within, node_matches=node_matches
            )
            if isinstance(rule, _NegatedProductRule)
            else []
        )
        seen = set()
        for mapping in matcher.subgraph_monomorphisms_iter():
            inverse = {pattern: host for host, pattern in mapping.items()}
            operations = {
                alias: inverse[operation] for alias, operation in pattern_nodes.items()
            }
            key = tuple(op.graph_id for op in operations.values())
            if key in seen:
                continue
            seen.add(key)
            match = _bind_match(graph, rule, operations, node_matches=node_matches)
            if match is not None:
                matches.append(match)
        matches.sort(
            key=lambda match: (
                order[match.anchor],
                tuple(order[op] for op in match.operations.values()),
            )
        )
        result.extend(matches)
    return result


def find_rewrites(
    graph: "SFG",
    rules=None,
    target=None,
    *,
    within=None,
    multiplication_method: str | None = None,
) -> list[RewriteMatch]:
    """Find exact port-aware matches without modifying the graph."""
    selected_rules = _select_rewrites(rules, multiplication_method)
    targets = _selection_ids(graph, _normalize_specifiers(graph, target))
    region = _selection_ids(graph, _normalize_specifiers(graph, within))
    return _find(graph, selected_rules, targets, region)


def _source_key(
    source: OutputPort | None,
    aliases: Mapping[Operation, str],
    inputs: Mapping[Operation, str],
    renames: Mapping[str, str],
) -> tuple:
    if source is None:
        raise ValueError("Template inputs must be connected")
    if source.operation in inputs:
        return "input", inputs[source.operation], source.index
    alias = aliases[source.operation]
    return "node", renames.get(alias, alias), source.index


def _replace_inplace(graph: "SFG", match: RewriteMatch) -> None:
    """Splice a replacement into an owned graph and refresh its component indices."""
    rule = match.rule
    replacement = rule.build_replacement(match)
    new_nodes = _nodes(replacement)
    pattern_nodes = rule._compiled.nodes
    pattern_inputs = rule._compiled.inputs
    new_inputs = {
        op: name for name, op in _boundaries(replacement.input_operations, "in").items()
    }
    old_aliases = {op: alias for alias, op in pattern_nodes.items()}
    new_aliases = {op: alias for alias, op in new_nodes.items()}
    preserved = {destination: source for source, destination in rule.preserve.items()}
    for alias, operation in new_nodes.items():
        if alias not in preserved:
            operation.graph_id = graph._graph_id_generator.next_id(
                operation.type_name(), graph._used_ids
            )
            continue
        source_alias = preserved[alias]
        old = match.operations[source_alias]
        operation.graph_id = (
            old.graph_id
            if type(operation) is type(old)
            else graph._graph_id_generator.next_id(
                operation.type_name(), graph._used_ids
            )
        )
        operation.name = old.name
        operation.execution_time = old.execution_time
        old_pattern = pattern_nodes[source_alias]
        input_keys = [
            _source_key(
                port.connected_source, old_aliases, pattern_inputs, rule.preserve
            )
            for port in old_pattern.inputs
        ]
        for index, port in enumerate(operation.inputs):
            key = _source_key(port.connected_source, new_aliases, new_inputs, {})
            indices = [i for i, old_key in enumerate(input_keys) if key == old_key]
            old_index = indices[0] if len(indices) == 1 else index
            port.latency_offset = old.input(
                match._input_indices[source_alias][old_index]
            ).latency_offset
        for index, output_port in enumerate(operation.outputs):
            output_port.latency_offset = old.output(index).latency_offset

    incoming: dict[str, list[Signal]] = {name: [] for name in match.inputs}
    for alias, pattern in pattern_nodes.items():
        for port in pattern.inputs:
            source = port.connected_source
            if source is None:
                raise ValueError("Template inputs must be connected")
            if source.operation in pattern_inputs:
                original_port = match.operations[alias].input(
                    match._input_indices[alias][port.index]
                )
                incoming[pattern_inputs[source.operation]].extend(original_port.signals)
    _splice_replacement(
        graph,
        {op: incoming[name] for op, name in new_inputs.items()},
        {
            op: match.outputs[name]
            for name, op in _boundaries(replacement.output_operations, "out").items()
        },
        set(match.operations.values()),
        list(new_nodes.values()),
    )
    graph._refresh_components()


def _splice_replacement(
    graph: "SFG",
    incoming: Mapping[Operation, Sequence[Signal]],
    outputs: Mapping[Operation, OutputPort],
    removed: set[Operation],
    new_nodes: Sequence[Operation],
) -> None:
    """Wire template boundaries into an owned graph, preserving signal metadata."""
    sources = {
        op: cast(OutputPort, signals[0].source) for op, signals in incoming.items()
    }
    reused = set()
    for operation, signals in incoming.items():
        originals = iter(signals)
        for signal in list(operation.output(0).signals):
            destination = signal.destination
            if destination is None:
                raise ValueError("Replacement signals must have destinations")
            if destination.operation in outputs:
                continue
            existing = next(originals, None)
            signal.remove_source()
            signal.remove_destination()
            if existing is None or existing.destination_operation not in removed:
                # A shared producer still needs its original input signals.
                existing = cast(Signal, signals[0].copy())
                existing.graph_id = graph._graph_id_generator.next_id(
                    existing.type_name(), graph._used_ids
                )
                existing.set_source(sources[operation])
            existing.set_destination(destination)
            reused.add(existing)

    for output, old_port in outputs.items():
        source = output.input(0).connected_source
        if source is None:
            raise ValueError("Replacement outputs must be connected")
        if source.operation in incoming:
            source = sources[source.operation]
        for signal in list(old_port.signals):
            if (
                signal.destination is not None
                and signal.destination.operation not in removed
            ):
                signal.set_source(source)
        for signal in list(output.input(0).signals):
            signal.remove_source()
            signal.remove_destination()
    for operation in removed:
        for port in operation.inputs:
            for signal in list(port.signals):
                signal.remove_source()
                signal.remove_destination()
    for operation in new_nodes:
        for port in operation.inputs:
            for signal in port.signals:
                if signal not in reused:
                    signal.graph_id = graph._graph_id_generator.next_id(
                        signal.type_name(), graph._used_ids
                    )
    graph._operations_dfs_order.extend(new_nodes)


def apply_rewrites(
    graph: "SFG", matches: RewriteMatch | Iterable[RewriteMatch]
) -> "SFG":
    """Apply matches in order, skipping overlaps and invalidated later matches."""
    from b_asic.sfg import SFG  # noqa: PLC0415

    selected = [matches] if isinstance(matches, RewriteMatch) else list(matches)
    for match in selected:
        if not isinstance(match, RewriteMatch):
            raise TypeError("matches must contain RewriteMatch objects")
        if match._graph is not graph:
            raise ValueError("Rewrite matches must belong to this SFG")
        current = {
            alias: graph.find_by_id(op.graph_id)
            for alias, op in match.operations.items()
        }
        if any(not isinstance(op, Operation) for op in current.values()) or not _equal(
            _snapshot(cast(dict[str, Operation], current)), match._snapshot
        ):
            raise ValueError("Rewrite match is stale; find matches again")
    result = cast(SFG, graph.copy())
    _apply_rewrites_inplace(result, selected)
    return result


def _apply_rewrites_inplace(graph: "SFG", matches: Iterable[RewriteMatch]) -> None:
    """Apply a pass to an owned graph, rebinding after each successful replacement."""
    occupied: set[GraphID] = set()
    for match in matches:
        ids = {op.graph_id for op in match.operations.values()}
        if occupied.intersection(ids):
            continue
        current = {
            alias: graph.find_by_id(op.graph_id)
            for alias, op in match.operations.items()
        }
        if any(not isinstance(op, Operation) for op in current.values()):
            continue
        rebound = _bind_match(graph, match.rule, cast(dict[str, Operation], current))
        if rebound is not None:
            _replace_inplace(graph, rebound)
            occupied.update(ids)
            if log.isEnabledFor(DEBUG):
                log.debug(
                    "Applied rewrite %s at %s to operations %s",
                    rebound.rule.name,
                    rebound.anchor.graph_id,
                    {alias: op.graph_id for alias, op in rebound.operations.items()},
                )


def transform(
    graph: "SFG",
    rules=None,
    target=None,
    *,
    within=None,
    repeat: bool = False,
    max_iterations: int = 100,
    multiplication_method: str | None = None,
) -> "SFG":
    """Find and apply rules in deterministic passes, optionally until stable."""
    from b_asic.sfg import SFG  # noqa: PLC0415

    if (
        not isinstance(max_iterations, int)
        or isinstance(max_iterations, bool)
        or max_iterations < 1
    ):
        raise ValueError("max_iterations must be a positive integer")
    selected_rules = _select_rewrites(rules, multiplication_method)
    targets = _normalize_specifiers(graph, target)
    region = _normalize_specifiers(graph, within)
    result = cast(SFG, graph.copy())
    for _ in range(max_iterations):
        matches = _find(
            result,
            selected_rules,
            _selection_ids(result, targets),
            _selection_ids(result, region),
        )
        if not matches:
            return result
        _apply_rewrites_inplace(result, matches)
        if not repeat:
            return result
    if _find(
        result,
        selected_rules,
        _selection_ids(result, targets),
        _selection_ids(result, region),
    ):
        raise RuntimeError("Rewrite iteration limit reached; rules may not converge")
    return result
