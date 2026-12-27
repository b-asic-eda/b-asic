"""
Symbolic SFG equations, state space, and discrete-time transfer matrices.

SymPy is imported only when symbolic functionality is used. Install the
``symbolic`` extra to enable it: ``pip install 'b-asic[symbolic]'``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Literal, Self

if TYPE_CHECKING:
    import sympy as sp
    from sympy.logic.boolalg import Boolean

    from b_asic.operation import Operation
    from b_asic.port import InputPort, OutputPort
    from b_asic.sfg import SFG
    from b_asic.state_space import StateSpace
    from b_asic.types import Num

__all__ = [
    "CoefficientPolicy",
    "StatefulSymbolicSFG",
    "SymbolicContext",
    "SymbolicSFG",
    "SymbolicStateSpace",
]

CoefficientPolicy = Literal["value", "name", "graph_id"] | Mapping[str, "sp.Expr"]


def _sympy():
    """Import the optional dependency with an actionable error message."""
    try:
        import sympy  # noqa: PLC0415
    except ImportError as error:
        raise ImportError(
            "SymPy is required for symbolic SFGs. "
            "Install it with: pip install 'b-asic[symbolic]'"
        ) from error
    return sympy


class SymbolicContext:
    """
    Resolve numbers and coefficients for an operation's ``_sympy`` hook.

    ``sp`` exposes SymPy without requiring operations to import it eagerly.
    ``coefficient(operation)`` resolves an original Constant,
    ConstantMultiplication, ConstantGivensRotation, or WDF adaptor.
    For tuple-valued coefficients,
    ``coefficient(operation, index)`` selects an entry, identified with an
    indexed suffix such as ``_0``, ``_1``, or ``_2``. Coefficients introduced by
    composite expansion retain their numerical values. ``number(value)``
    preserves integers, rationals, floats, and complex values without automatic
    rationalization of floats.
    """

    def __init__(
        self,
        coefficients: CoefficientPolicy,
        coefficient_ids: Mapping[Operation, str],
        reserved_symbols: Sequence[sp.Symbol],
    ) -> None:
        self.sp = _sympy()
        if not isinstance(coefficients, Mapping) and coefficients not in (
            "value",
            "name",
            "graph_id",
        ):
            raise ValueError(
                "coefficients must be 'value', 'name', 'graph_id', or a mapping "
                "from qualified graph IDs to SymPy expressions."
            )
        self._policy = coefficients
        self._ids: dict[tuple[Operation, int | None], str] = {}
        for operation, graph_id in coefficient_ids.items():
            value = operation.param("value")
            indices = range(len(value)) if isinstance(value, Sequence) else (None,)
            for index in indices:
                suffix = "" if index is None else f"_{index}"
                self._ids[operation, index] = f"{graph_id}{suffix}"
        self._reserved = {symbol.name for symbol in reserved_symbols}
        self.parameters: dict[str, sp.Expr] = {}
        self.parameter_values: dict[sp.Symbol, sp.Expr] = {}
        self._symbols: dict[tuple[Operation, int | None], sp.Symbol] = {}

        if isinstance(coefficients, Mapping):
            unknown = set(coefficients) - set(self._ids.values())
            if unknown:
                raise ValueError(f"Unknown coefficient graph IDs: {sorted(unknown)}")
            for graph_id, value in coefficients.items():
                expression = self.sp.sympify(value)
                if not isinstance(expression, self.sp.Expr):
                    raise TypeError(
                        f"Coefficient {graph_id} must be a scalar expression."
                    )
                if any(
                    symbol.name in self._reserved for symbol in expression.free_symbols
                ):
                    raise ValueError(
                        f"Coefficient {graph_id} uses an input or state symbol."
                    )
            return

        desired = {}
        for key, graph_id in self._ids.items():
            operation, index = key
            suffix = "" if index is None else f"_{index}"
            desired[key] = (
                f"{operation.name}{suffix}"
                if coefficients == "name" and operation.name
                else graph_id
            )
        counts = Counter(desired.values())
        used_names = {symbol.name for symbol in reserved_symbols}
        for key, graph_id in sorted(self._ids.items(), key=lambda item: item[1]):
            name = desired[key]
            if counts[name] > 1 or name in used_names:
                name = f"{name}__{graph_id}"
            base = name
            index = 1
            while name in used_names:
                name = f"{base}__{index}"
                index += 1
            used_names.add(name)
            self._symbols[key] = self.sp.Symbol(name)

    def number(self, value: Num) -> sp.Expr:
        """Convert a finite numerical value to a SymPy scalar."""
        import apytypes as apy  # noqa: PLC0415

        if isinstance(value, (apy.APyFixed, apy.APyFloat)):
            value = self.sp.Rational(*value.as_integer_ratio())
        elif isinstance(value, (apy.APyCFixed, apy.APyCFloat)):
            value = self.number(value.real) + self.sp.I * self.number(value.imag)
        result = self.sp.sympify(value)
        if not isinstance(result, self.sp.Expr) or result.is_number is not True:
            raise TypeError(f"Expected a numerical coefficient, got {value!r}.")
        if result.is_finite is not True:
            raise ValueError("Symbolic SFG export requires finite numerical values.")
        return result

    def coefficient(self, operation: Operation, index: int | None = None) -> sp.Expr:
        """Resolve a scalar value or indexed tuple entry and record its identity."""
        value = operation.param("value")
        if index is not None:
            value = value[index]
        value = self.number(value)
        key = operation, index
        if key not in self._ids:
            return value
        graph_id = self._ids[key]
        if graph_id in self.parameters:
            return self.parameters[graph_id]
        if isinstance(self._policy, Mapping):
            result = self.sp.sympify(self._policy.get(graph_id, value))
        elif self._policy == "value":
            result = value
        else:
            result = self._symbols[key]
        if isinstance(result, self.sp.Symbol):
            previous = self.parameter_values.get(result, value)
            if self.sp.simplify(previous - value) != 0:
                raise ValueError(
                    f"Shared coefficient symbol {result} has inconsistent stored values."
                )
            self.parameter_values[result] = value
        self.parameters[graph_id] = result
        return result


class _SymbolicResult:
    """Share immutable, elementwise SymPy transformations between result types."""

    __slots__ = ()

    _expression_fields: ClassVar[tuple[str, ...]] = ()
    _symbol_fields: ClassVar[tuple[str, ...]] = ()

    def _entries(self):
        return (
            expression
            for name in self._expression_fields
            for expression in getattr(self, name)
        )

    @property
    def free_symbols(self) -> set[sp.Symbol]:
        """Return free symbols in the mathematical expressions and matrices."""
        return {
            symbol
            for expression in self._entries()
            for symbol in expression.free_symbols
        }

    def has(self, *patterns) -> bool:
        """Whether any mathematical expression contains one of the patterns."""
        return any(expression.has(*patterns) for expression in self._entries())

    def atoms(self, *types) -> set[sp.Basic]:
        """Return atoms in the mathematical expressions, excluding metadata."""
        return {
            atom for expression in self._entries() for atom in expression.atoms(*types)
        }

    def applyfunc(self, function: Callable[[sp.Expr], sp.Expr]) -> Self:
        """
        Return a copy with a scalar transformation applied to symbolic members.

        Transforms matrix entries, coefficient expressions, and default values;
        graph IDs and matrix shapes remain unchanged. Input/state declarations
        follow symbol-to-symbol renamings. When a declaration is replaced by a
        non-symbol, its interface slot is retained while its occurrences in the
        expressions are substituted. Differently valued coefficients merged into
        one symbol lose their ambiguous default and need explicit numeric values.
        """
        sympy = _sympy()

        def transform(expression):
            result = sympy.sympify(function(expression))
            if not isinstance(result, sympy.Expr):
                raise TypeError(
                    "Symbolic transformations must return scalar SymPy expressions."
                )
            return result

        updates = {
            name: getattr(self, name).applyfunc(transform)
            for name in self._expression_fields
        }

        def rename(symbol):
            result = transform(symbol)
            return result if isinstance(result, sympy.Symbol) else symbol

        declarations = []
        for name in self._symbol_fields:
            updates[name] = getattr(self, name).applyfunc(rename)
            declarations.extend(updates[name])
        if len(set(declarations)) != len(declarations):
            raise ValueError(
                "Transformed input and state symbols must remain distinct."
            )
        if hasattr(self, "parameters"):
            updates["parameters"] = MappingProxyType(
                {
                    graph_id: transform(value)
                    for graph_id, value in self.parameters.items()
                }
            )
        defaults = {}
        ambiguous = set()
        for symbol, value in self.parameter_values.items():
            symbol = transform(symbol)
            if not isinstance(symbol, sympy.Symbol) or symbol in ambiguous:
                continue
            value = transform(value)
            if symbol in defaults and sympy.simplify(defaults[symbol] - value) != 0:
                del defaults[symbol]
                ambiguous.add(symbol)
            else:
                defaults[symbol] = value
        updates["parameter_values"] = MappingProxyType(defaults)
        return dataclass_replace(self, **updates)

    def subs(self, *args, **kwargs) -> Self:
        """Return a copy with SymPy substitutions applied to symbolic members."""
        return self.applyfunc(lambda expression: expression.subs(*args, **kwargs))

    def xreplace(self, rule) -> Self:
        """Return a copy with exact expression-node replacements applied."""
        return self.applyfunc(lambda expression: expression.xreplace(rule))

    def replace(self, query, value, **kwargs):
        """
        Return a copy with SymPy pattern replacements applied to symbolic members.

        Supports SymPy's ``simultaneous``, ``exact``, and ``map`` keyword options.
        With ``map=True``, return the transformed result and the combined mapping
        of expression replacements.
        """
        return_mapping = kwargs.pop("map", False)
        replacements = {}

        def transform(expression):
            result, changes = expression.replace(query, value, map=True, **kwargs)
            replacements.update(changes)
            return result

        result = self.applyfunc(transform)
        return (result, replacements) if return_mapping else result

    def simplify(self, **kwargs) -> Self:
        """Return a copy with each scalar expression simplified by SymPy."""
        sympy = _sympy()
        return self.applyfunc(lambda expression: sympy.simplify(expression, **kwargs))

    def _sympy_(self) -> Self:
        """Allow SymPy dispatch to the result's transformation hooks."""
        return self

    def _eval_simplify(self, **kwargs) -> Self:
        return self.simplify(**kwargs)

    def expand(self, *args, **hints) -> Self:
        """Return a copy with expanded scalar expressions."""
        return self.applyfunc(lambda expression: expression.expand(*args, **hints))

    def factor(self, *gens, **kwargs) -> Self:
        """Return a copy with factored scalar expressions."""
        sympy = _sympy()
        return self.applyfunc(
            lambda expression: sympy.factor(expression, *gens, **kwargs)
        )

    def cancel(self, *gens, **kwargs) -> Self:
        """Return a copy with common rational factors cancelled."""
        sympy = _sympy()
        return self.applyfunc(
            lambda expression: sympy.cancel(expression, *gens, **kwargs)
        )

    def together(self, **kwargs) -> Self:
        """Return a copy with rational expressions combined over common denominators."""
        sympy = _sympy()
        return self.applyfunc(lambda expression: sympy.together(expression, **kwargs))

    def evalf(self, *args, **kwargs) -> Self:
        """Return a copy with numerical evaluation applied to scalar expressions."""
        return self.applyfunc(lambda expression: expression.evalf(*args, **kwargs))

    n = evalf

    def doit(self, **hints) -> Self:
        """Return a copy with unevaluated scalar operations evaluated."""
        return self.applyfunc(lambda expression: expression.doit(**hints))

    def rewrite(self, *args, **hints) -> Self:
        """Return a copy with scalar expressions rewritten using SymPy rules."""
        return self.applyfunc(lambda expression: expression.rewrite(*args, **hints))


@dataclass(frozen=True, slots=True)
class SymbolicSFG(_SymbolicResult):
    """
    Symbolic output expressions and coefficient metadata for an SFG.

    ``inputs`` and ``outputs`` are immutable SymPy column matrices in graph
    interface order. Input symbols have a real assumption when the corresponding
    Input is marked ``real_valued=True``. Boolean and integer inputs and states
    are always real; other symbols have no real assumption by default.
    ``input_ids`` and ``output_ids`` identify the corresponding graph nodes.
    ``parameters`` maps coefficient graph IDs to their resolved expressions.
    ``parameter_values`` maps coefficient symbols to their stored numbers;
    arbitrary expressions supplied in a coefficient mapping need explicit
    substitutions for their constituent symbols.

    Graphs with delays return the subclass :class:`StatefulSymbolicSFG`, which
    additionally exposes state vectors and initial values. Stateless results
    have no state-only attributes.
    """

    _expression_fields: ClassVar[tuple[str, ...]] = ("outputs",)
    _symbol_fields: ClassVar[tuple[str, ...]] = ("inputs",)

    inputs: sp.ImmutableDenseMatrix
    outputs: sp.ImmutableDenseMatrix
    input_ids: tuple[str, ...]
    output_ids: tuple[str, ...]
    parameters: Mapping[str, sp.Expr]
    parameter_values: Mapping[sp.Symbol, sp.Expr]

    def _state_equations(
        self,
    ) -> tuple[
        sp.ImmutableDenseMatrix, sp.ImmutableDenseMatrix, sp.ImmutableDenseMatrix
    ]:
        """Supply empty state vectors for explicit state-space conversion."""
        empty = _sympy().ImmutableMatrix(0, 1, [])
        return empty, empty, empty

    def to_ss(self) -> SymbolicStateSpace:
        """
        Extract affine state space, raising ValueError for nonlinear graphs.

        Symbolic coefficients remain parameters. The constant terms are retained
        in ``state_offset`` and ``output_offset``; operation linearity flags are
        not used to determine whether the equations are affine.
        """
        sp = _sympy()
        from sympy.solvers.solveset import NonlinearError  # noqa: PLC0415

        states, next_state, initial_state = self._state_equations()
        variables = states.col_join(self.inputs)
        expressions = next_state.col_join(self.outputs)
        try:
            matrix, rhs = sp.linear_eq_to_matrix(list(expressions), list(variables))
        except NonlinearError as error:
            raise ValueError(
                "SFG expressions must be affine in the inputs and states "
                "to obtain a linear state-space or transfer-function representation."
            ) from error
        n_states = states.rows
        return SymbolicStateSpace(
            A=sp.ImmutableMatrix(matrix[:n_states, :n_states]),
            B=sp.ImmutableMatrix(matrix[:n_states, n_states:]),
            C=sp.ImmutableMatrix(matrix[n_states:, :n_states]),
            D=sp.ImmutableMatrix(matrix[n_states:, n_states:]),
            state_offset=sp.ImmutableMatrix(-rhs[:n_states, :]),
            output_offset=sp.ImmutableMatrix(-rhs[n_states:, :]),
            initial_state=initial_state,
            parameter_values=self.parameter_values,
        )

    def to_tf(self, z: sp.Symbol | None = None) -> sp.ImmutableDenseMatrix:
        """
        Return the output-by-input transfer matrix of the affine linear part.

        This is the zero-initial-state, input-dependent response. Offsets and
        initial-state responses are available from the symbolic state space.
        """
        return self.to_ss().to_tf(z)


@dataclass(frozen=True, slots=True)
class StatefulSymbolicSFG(SymbolicSFG):
    """
    Symbolic output expressions and simultaneous updates for a graph with delays.

    Extends :class:`SymbolicSFG` with the immutable SymPy column matrices
    ``states``, ``next_state``, and ``initial_state``. States follow qualified
    graph ID order, identified by ``state_ids``. All output and next-state
    expressions read the current state.
    """

    _expression_fields: ClassVar[tuple[str, ...]] = (
        "outputs",
        "next_state",
        "initial_state",
    )
    _symbol_fields: ClassVar[tuple[str, ...]] = ("inputs", "states")

    states: sp.ImmutableDenseMatrix
    next_state: sp.ImmutableDenseMatrix
    initial_state: sp.ImmutableDenseMatrix
    state_ids: tuple[str, ...]

    def _state_equations(
        self,
    ) -> tuple[
        sp.ImmutableDenseMatrix, sp.ImmutableDenseMatrix, sp.ImmutableDenseMatrix
    ]:
        return self.states, self.next_state, self.initial_state


@dataclass(frozen=True, slots=True)
class SymbolicStateSpace(_SymbolicResult):
    """
    Affine state space with immutable SymPy matrices.

    Represents ``x_next = A*x + B*u + state_offset`` and
    ``y = C*x + D*u + output_offset``. ``initial_state`` retains the delay
    initial values. Use ``to_tf()`` for the input-dependent response and
    ``zero_input_response()`` for offsets and the initial state.
    """

    _expression_fields: ClassVar[tuple[str, ...]] = (
        "A",
        "B",
        "C",
        "D",
        "state_offset",
        "output_offset",
        "initial_state",
    )

    A: sp.ImmutableDenseMatrix
    B: sp.ImmutableDenseMatrix
    C: sp.ImmutableDenseMatrix
    D: sp.ImmutableDenseMatrix
    state_offset: sp.ImmutableDenseMatrix
    output_offset: sp.ImmutableDenseMatrix
    initial_state: sp.ImmutableDenseMatrix
    parameter_values: Mapping[sp.Symbol, sp.Expr]

    def _variable(self, z: sp.Symbol | None) -> sp.Symbol:
        sp = _sympy()
        z = sp.Symbol("z") if z is None else z
        if not isinstance(z, sp.Symbol):
            raise TypeError("The transform variable must be a SymPy Symbol.")
        if any(
            matrix.has(z)
            for matrix in (
                self.A,
                self.B,
                self.C,
                self.D,
                self.state_offset,
                self.output_offset,
                self.initial_state,
            )
        ):
            raise ValueError(
                "The transform variable also occurs in the system coefficients."
            )
        return z

    def to_tf(self, z: sp.Symbol | None = None) -> sp.ImmutableDenseMatrix:
        """
        Return ``C*(z*I - A)**(-1)*B + D`` using a symbolic linear solve.

        Rows follow output order and columns follow input order. For an affine
        system this describes the input-dependent part only. It excludes bias
        and initial-state responses, and represents one SFG iteration per step.
        """
        sp = _sympy()
        z = self._variable(z)
        if not self.A.rows or not self.B.cols or not self.C.rows:
            return self.D
        response = (z * sp.eye(self.A.rows) - self.A).LUsolve(self.B)
        return sp.ImmutableMatrix((self.C * response + self.D).applyfunc(sp.cancel))

    def zero_input_response(
        self, z: sp.Symbol | None = None
    ) -> sp.ImmutableDenseMatrix:
        r"""
        Return the unilateral Z transform of the response with zero input.

        Includes delay initial values and constant offsets starting at ``n=0``.
        The Z transform convention is ``sum(y[n] * z**(-n), (n, 0, oo))``.
        """
        sp = _sympy()
        z = self._variable(z)
        step = z / (z - 1)
        result = self.output_offset * step
        if self.A.rows and self.C.rows:
            source = z * self.initial_state + self.state_offset * step
            result += self.C * (z * sp.eye(self.A.rows) - self.A).LUsolve(source)
        return sp.ImmutableMatrix(result.applyfunc(sp.cancel))

    def to_numeric(
        self, substitutions: Mapping[sp.Symbol, Num] | None = None
    ) -> StateSpace:
        """
        Convert matrices to the existing numerical StateSpace class.

        Stored coefficient values are used by default; *substitutions* overrides
        them or supplies values for custom expressions. Nonzero affine offsets
        cannot be represented by that class and raise ValueError. Initial-state
        values remain available on this symbolic object, as the numerical class
        stores system matrices only.
        """
        import numpy as np  # noqa: PLC0415

        from b_asic.state_space import StateSpace  # noqa: PLC0415

        values = dict(self.parameter_values)
        if substitutions is not None:
            values.update(substitutions)
        for offset in (self.state_offset, self.output_offset):
            if any(
                value.subs(values, simultaneous=True).simplify() != 0
                for value in offset
            ):
                raise ValueError(
                    "Numerical StateSpace cannot represent nonzero affine offsets."
                )

        def numerical(matrix):
            matrix = matrix.subs(values, simultaneous=True)
            if matrix.free_symbols:
                raise ValueError(
                    f"Unresolved coefficient symbols: {matrix.free_symbols}"
                )
            if any(value.is_finite is not True for value in matrix):
                raise ValueError(
                    "Numerical state space requires finite matrix entries."
                )
            return np.array([complex(value) for value in matrix]).reshape(matrix.shape)

        return StateSpace(
            *(numerical(matrix) for matrix in (self.A, self.B, self.C, self.D))
        )


def _from_sfg(sfg: SFG, coefficients: CoefficientPolicy) -> SymbolicSFG:
    """Extract expressions through a virtual flattening with stable identities."""
    from b_asic.boolean_operations import _BooleanOperation  # noqa: PLC0415
    from b_asic.comparison_operations import _Selector  # noqa: PLC0415
    from b_asic.core_operations import (  # noqa: PLC0415
        Constant,
        ConstantGivensRotation,
        ConstantMultiplication,
    )
    from b_asic.operation import Operation  # noqa: PLC0415
    from b_asic.sfg import SFG  # noqa: PLC0415
    from b_asic.signal_type import SignalType  # noqa: PLC0415
    from b_asic.special_operations import Delay, Input, Output  # noqa: PLC0415
    from b_asic.wdf_operations import _Adaptor  # noqa: PLC0415

    sympy = _sympy()
    from sympy.logic.boolalg import Boolean  # noqa: PLC0415

    if sfg.is_multirate:
        raise ValueError(
            "Symbolic SFG export requires a single-rate graph. "
            "Use sfg.to_single_rate().sfg and retain its phase mappings."
        )
    aliases: dict[OutputPort, InputPort] = {}
    identities: dict[Operation, str] = {}
    coefficient_ids: dict[Operation, str] = {}
    delays: list[Delay] = []

    def collect(graph: SFG, prefix: str = "", original: bool = True) -> None:
        for op in graph.operations:
            graph_id = f"{prefix}{op.graph_id}"
            identities[op] = graph_id
            if isinstance(op, Delay):
                delays.append(op)
                continue
            if original and isinstance(
                op, (Constant, ConstantMultiplication, ConstantGivensRotation, _Adaptor)
            ):
                coefficient_ids[op] = graph_id
            if isinstance(op, (Input, Output)) or not op.output_count:
                continue
            if isinstance(op, SFG):
                inner = op
            elif type(op)._sympy is not Operation._sympy:
                continue
            else:
                inner = op.to_sfg()
                primitives = [
                    item
                    for item in inner.operations
                    if not isinstance(item, (Input, Output))
                ]
                if len(primitives) == 1 and type(primitives[0]) is type(op):
                    # Leave unsupported primitives for a precise error at the use site.
                    continue
            for input_port, input_op in zip(
                op.inputs, inner.input_operations, strict=True
            ):
                aliases[input_op.output(0)] = input_port
            for output_port, output_op in zip(
                op.outputs, inner.output_operations, strict=True
            ):
                aliases[output_port] = output_op.input(0)
            collect(inner, f"{graph_id}.", original and isinstance(op, SFG))

    collect(sfg)
    delays.sort(key=identities.__getitem__)
    types = sfg.validate_signal_types()
    inputs = [
        sympy.Symbol(f"u{index}", real=True)
        if getattr(op, "real_valued", None)
        or types[op.output(0)] != SignalType.ALGORITHM
        else sympy.Symbol(f"u{index}")
        for index, op in enumerate(sfg.input_operations)
    ]
    states = [
        sympy.Symbol(f"x{index}", real=True)
        if types.get(op.output(0), SignalType.ALGORITHM) != SignalType.ALGORITHM
        else sympy.Symbol(f"x{index}")
        for index, op in enumerate(delays)
    ]
    context = SymbolicContext(coefficients, coefficient_ids, [*inputs, *states])
    values = {
        op.output(0): symbol
        for op, symbol in zip(sfg.input_operations, inputs, strict=True)
    }
    values.update(
        {op.output(0): symbol for op, symbol in zip(delays, states, strict=True)}
    )
    visiting: set[OutputPort] = set()

    def as_number(value: sp.Expr | Boolean) -> sp.Expr:
        if isinstance(value, sympy.Expr):
            return value
        return sympy.Piecewise((1, value), (0, True))

    def source(port: InputPort) -> sp.Expr | Boolean:
        if port.connected_source is None:
            raise ValueError("Missing source in signal during symbolic SFG export.")
        return expression(port.connected_source)

    def expression(port: OutputPort) -> sp.Expr | Boolean:
        if port in values:
            return values[port]
        if port in visiting:
            raise ValueError(
                "Symbolic SFG export does not support combinational cycles "
                f"(at {identities[port.operation]})."
            )
        visiting.add(port)
        if port in aliases:
            result = source(aliases[port])
        else:
            op = port.operation
            arguments = [source(input_port) for input_port in op.inputs]
            result = op._sympy(
                [
                    value
                    if isinstance(op, _BooleanOperation)
                    or (isinstance(op, _Selector) and index == 0)
                    else as_number(value)
                    for index, value in enumerate(arguments)
                ],
                port.index,
                context,
            )
        result = sympy.sympify(result)
        if not isinstance(result, (sympy.Expr, Boolean)):
            raise TypeError(
                "Symbolic operation outputs must be scalar SymPy expressions or predicates."
            )
        values[port] = result
        visiting.remove(port)
        return result

    outputs = [as_number(source(op.input(0))) for op in sfg.output_operations]
    updates = [as_number(source(op.input(0))) for op in delays]

    def column(items):
        return sympy.ImmutableMatrix(len(items), 1, items)

    model = SymbolicSFG(
        inputs=column(inputs),
        outputs=column(outputs),
        input_ids=tuple(str(op.graph_id) for op in sfg.input_operations),
        output_ids=tuple(str(op.graph_id) for op in sfg.output_operations),
        parameters=MappingProxyType(context.parameters),
        parameter_values=MappingProxyType(context.parameter_values),
    )
    if not delays:
        return model
    return StatefulSymbolicSFG(
        inputs=model.inputs,
        outputs=model.outputs,
        input_ids=model.input_ids,
        output_ids=model.output_ids,
        parameters=model.parameters,
        parameter_values=model.parameter_values,
        states=column(states),
        next_state=column(updates),
        initial_state=column([context.number(op.initial_value) for op in delays]),
        state_ids=tuple(identities[op] for op in delays),
    )
