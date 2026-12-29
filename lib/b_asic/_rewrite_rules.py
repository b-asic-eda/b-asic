"""Built-in arithmetic rewrite factories and replacement builders."""

from collections.abc import Callable, Iterator
from functools import lru_cache
from itertools import permutations, product
from typing import TYPE_CHECKING, cast

from b_asic.core_operations import (
    Absolute,
    Addition,
    ComplexConjugate,
    Constant,
    ConstantMultiplication,
    Division,
    ImaginaryMultiplication,
    LeftShift,
    Multiplication,
    Negation,
    Reciprocal,
    ReciprocalSquareRoot,
    RightShift,
    Shift,
    SquareRoot,
    Subtraction,
)
from b_asic.operation import Operation, _ComplexPair
from b_asic.port import OutputPort, SignalSourceProvider
from b_asic.rewrites import (
    RewriteMatch,
    RewriteRegistry,
    RewriteRule,
    _bind_match,
    _build_template,
    _ComplexProductRule,
    _equal,
    _match_variable_value,
    _NegatedProductRule,
    _SeparatedCoefficientRule,
    _SumFactorRule,
)
from b_asic.types import GraphID

if TYPE_CHECKING:
    from b_asic.sfg import SFG


class _ReciprocalSquareRootRule(RewriteRule):
    """Share one reciprocal square root across the selected consumers."""

    __slots__ = ()

    @classmethod
    @lru_cache(maxsize=32)
    def for_consumers(
        cls,
        real_valued: bool | None,
        modes: tuple[bool | None, ...],
        *,
        shared: bool,
    ) -> RewriteRule:
        """Expose the square root only if another branch needs its value."""

        def pattern(x):
            root = SquareRoot(x, name="sqrt", real_valued=real_valued)
            outputs: dict[str, Operation] = {
                f"inv{i}": Reciprocal(root, name=f"inv{i}", real_valued=mode)
                for i, mode in enumerate(modes)
            }
            if shared:
                outputs["sqrt"] = root
            return outputs

        def replacement(x):
            inverse = ReciprocalSquareRoot(x, name="inv0", real_valued=real_valued)
            outputs: dict[str, Operation] = {
                f"inv{i}": inverse for i in range(len(modes))
            }
            if shared:
                # The original real-only sqrt ignores the imaginary part of x.
                operand = inverse._rewrite_input(x)
                outputs["sqrt"] = Multiplication(operand, inverse, name="sqrt")
            return outputs

        return cls.from_builders(
            "arithmetic.reciprocal_square_root",
            inputs=("x",),
            pattern=pattern,
            replacement=replacement,
            anchor="inv0",
            preserve={"inv0": "inv0"},
        )

    def matches(
        self,
        graph: "SFG",
        candidates: list[Operation],
        targets: set[GraphID],
        within: set[GraphID],
    ) -> Iterator[RewriteMatch]:
        """Bind all eligible reciprocals of each root in one atomic match."""
        groups: dict[SquareRoot, list[Reciprocal]] = {}
        for candidate in candidates:
            if candidate.graph_id not in targets:
                continue
            source = candidate.input(0).connected_source
            if source is None or type(source.operation) is not SquareRoot:
                continue
            root = source.operation
            reciprocal = cast(Reciprocal, candidate)
            if root.graph_id not in within or (
                reciprocal.real_valued and not root.real_valued
            ):
                continue
            groups.setdefault(root, []).append(reciprocal)

        for root, consumers in groups.items():
            modes = tuple(op.real_valued for op in consumers)
            shared = root.output(0).signal_count > len(consumers)
            rule = self.for_consumers(root.real_valued, modes, shared=shared)
            operations = {f"inv{i}": op for i, op in enumerate(consumers)}
            match = _bind_match(graph, rule, {"sqrt": root, **operations})
            if match is not None:
                yield match


def _factor_rewrites() -> Iterator[RewriteRule]:
    for suffix, arithmetic in (("addition", Addition), ("subtraction", Subtraction)):
        yield RewriteRule.from_builders(
            f"arithmetic.factor_{suffix}",
            inputs=("a", "b", "c"),
            pattern=lambda a, b, c, arithmetic=arithmetic: arithmetic(
                Multiplication(a, b, name="left"),
                Multiplication(a, c, name="right"),
                name="root",
            ),
            replacement=lambda a, b, c, arithmetic=arithmetic: Multiplication(
                a, arithmetic(b, c, name="root"), name="left"
            ),
            preserve={"root": "root", "left": "left"},
        )
        yield _SumFactorRule.from_builders(
            f"arithmetic.factor_{suffix}_sum",
            inputs=("a", "b", "c", "d", "e"),
            pattern=lambda a, b, c, d, e, arithmetic=arithmetic: arithmetic(
                Addition(Multiplication(a, b, name="left"), c),
                Addition(Multiplication(a, d), e),
                name="root",
            ),
            replacement=lambda a, b, c, d, e, arithmetic=arithmetic: Addition(
                Multiplication(a, arithmetic(b, d), name="left"),
                arithmetic(c, e),
                name="root",
            ),
            preserve={"root": "root", "left": "left"},
        )
        yield _share_unary_rule(
            f"arithmetic.factor_constant_{suffix}",
            arithmetic,
            ConstantMultiplication(),
            ConstantMultiplication(),
            condition=lambda match: _equal(
                match.operations["left"].param("value"),
                match.operations["right"].param("value"),
            ),
        )


def _share_unary_inputs(match: RewriteMatch) -> "SFG":
    """Move a common unary factor outside an addition or subtraction."""
    arithmetic = Addition if type(match.anchor) is Addition else Subtraction

    def replacement(a, b):
        unary = cast(Operation, match.operations["left"].copy())
        unary.name = "left"
        unary.graph_id = GraphID("")
        unary.input(0).connect(arithmetic(a, b, name="root"))
        return unary

    return _build_template(("a", "b"), replacement)


def _share_unary_rule(
    name: str,
    arithmetic: type[Addition] | type[Subtraction],
    left: Operation,
    right: Operation,
    *,
    condition: Callable[[RewriteMatch], bool] | None = None,
) -> RewriteRule:
    """Build a sharing rule with exact parameters except coefficient/shift values."""

    def pattern(a, b):
        operands = []
        for alias, prototype, source in (("left", left, a), ("right", right, b)):
            node = cast(Operation, prototype.copy())
            node.name = alias
            node.input(0).connect(source)
            operands.append(node)
        return arithmetic(*operands, name="root")

    return RewriteRule(
        name,
        _build_template(("a", "b"), pattern),
        _share_unary_inputs,
        preserve={"root": "root", "left": "left"},
        node_match=_match_variable_value,
        condition=condition,
    )


def _collect_coefficients(match: RewriteMatch) -> "SFG":
    coefficients = [
        cast(ConstantMultiplication, match.operations[alias]).value
        if alias in match.operations
        else 1
        for alias in ("left", "right")
    ]
    left, right = coefficients
    coefficient = (
        left - right if isinstance(match.anchor, Subtraction) else left + right
    )
    # Keep even zero/unit coefficients available to collect into their consumers.
    # Constant propagation can simplify the final multiplier afterwards.
    return _build_template(("x",), lambda x: ConstantMultiplication(coefficient, x))


def _coefficient_rewrites() -> Iterator[RewriteRule]:
    for suffix, arithmetic, left, right in (
        ("addition_coefficients", Addition, True, True),
        ("subtraction_coefficients", Subtraction, True, True),
        ("addition_unit_coefficient", Addition, True, False),
        ("subtraction_unit_coefficient", Subtraction, True, False),
        ("reverse_subtraction_unit_coefficient", Subtraction, False, True),
        ("repeated_input", Addition, False, False),
    ):
        pattern = _build_template(
            ("x",),
            lambda x, arithmetic=arithmetic, left=left, right=right: arithmetic(
                ConstantMultiplication(0, x, name="left") if left else x,
                ConstantMultiplication(0, x, name="right") if right else x,
                name="root",
            ),
        )
        yield RewriteRule(
            f"arithmetic.collect_{suffix}",
            pattern,
            _collect_coefficients,
            node_match=_match_variable_value,
        )
    for suffix, arithmetic in (("addition", Addition), ("subtraction", Subtraction)):
        yield _SeparatedCoefficientRule.from_builders(
            f"arithmetic.collect_separated_{suffix}_coefficients",
            inputs=("x", "y"),
            pattern=lambda x, y, arithmetic=arithmetic: arithmetic(
                Addition(ConstantMultiplication(0, x, name="left"), y),
                ConstantMultiplication(0, x),
                name="root",
            ),
            replacement=lambda x, y: Addition(
                ConstantMultiplication(0, x, name="left"), y, name="root"
            ),
            preserve={"root": "root", "left": "left"},
            node_match=_match_variable_value,
        )


def _cancellation_rewrites() -> Iterator[RewriteRule]:
    yield RewriteRule.from_builders(
        "arithmetic.subtract_self",
        inputs=("x",),
        pattern=lambda x: Subtraction(x, x),
        replacement=lambda x: Constant(0),
    )
    for name, pattern, replacement in (
        (
            "cancel_addend",
            lambda x, y: Subtraction(Addition(x, y), x),
            lambda x, y: y,
        ),
        (
            "cancel_subtrahend",
            lambda x, y: Addition(Subtraction(x, y), y),
            lambda x, y: x,
        ),
        (
            "subtract_difference",
            lambda x, y: Subtraction(x, Subtraction(x, y)),
            lambda x, y: y,
        ),
        (
            "cancel_minuend",
            lambda x, y: Subtraction(Subtraction(x, y), x),
            lambda x, y: Negation(y),
        ),
        (
            "subtract_sum",
            lambda x, y: Subtraction(x, Addition(x, y)),
            lambda x, y: Negation(y),
        ),
    ):
        yield RewriteRule.from_builders(
            f"arithmetic.{name}",
            inputs=("x", "y"),
            pattern=pattern,
            replacement=replacement,
        )


def _sharing_rule(
    shared_type: type[Addition | Subtraction],
    inner_type: type[Addition | Subtraction],
    root_type: type[Addition | Subtraction],
    input_order: tuple[int, ...],
    inner_index: int,
) -> RewriteRule | None:
    """Reuse a sum/difference when its two signed terms occur in another tree."""
    root_signs = (1, 1 if root_type is Addition else -1)
    inner_signs = (1, 1 if inner_type is Addition else -1)
    signs = [0, 0, 0]
    for index, sign in zip(input_order[:2], inner_signs, strict=True):
        signs[index] = root_signs[inner_index] * sign
    signs[input_order[2]] = root_signs[1 - inner_index]
    if signs[1] != signs[0] * (1 if shared_type is Addition else -1):
        return None

    def pattern(a, b, c):
        sources = (a, b, c)
        shared = shared_type(a, b, name="shared")
        inner = inner_type(
            sources[input_order[0]], sources[input_order[1]], name="inner"
        )
        other = sources[input_order[2]]
        operands = (inner, other) if inner_index == 0 else (other, inner)
        return {"shared": shared, "out": root_type(*operands, name="root")}

    def replacement(a, b, c):
        shared = shared_type(a, b, name="shared")
        if signs[0] > 0:
            arithmetic = Addition if signs[2] > 0 else Subtraction
            root = arithmetic(shared, c, name="root")
        elif signs[2] > 0:
            root = Subtraction(c, shared, name="root")
        else:
            root = Subtraction(Negation(c), shared, name="root")
        return {"shared": shared, "out": root}

    kind = "sum" if shared_type is Addition else "difference"
    inner_inputs = "".join("abc"[index] for index in input_order[:2])
    return RewriteRule.from_builders(
        f"arithmetic.share_{kind}_{inner_type.type_name()}_{inner_inputs}_{root_type.type_name()}_{inner_index}",
        inputs=("a", "b", "c"),
        pattern=pattern,
        replacement=replacement,
        anchor="root",
        preserve={"shared": "shared", "root": "root"},
    )


def _sharing_rewrites() -> Iterator[RewriteRule]:
    for shared_type, inner_type in product((Addition, Subtraction), repeat=2):
        for input_order in permutations(range(3)):
            # Addition matching already exchanges its inputs. A shared sum also
            # makes a and b interchangeable, so one outer operand is sufficient.
            if inner_type is Addition and input_order[0] > input_order[1]:
                continue
            if shared_type is Addition and input_order[2] == 0:
                continue
            for root_type, inner_index in (
                (Addition, 0),
                (Subtraction, 0),
                (Subtraction, 1),
            ):
                rule = _sharing_rule(
                    shared_type, inner_type, root_type, input_order, inner_index
                )
                if rule is not None:
                    yield rule

    def opposite_difference(a, b):
        shared = Subtraction(a, b, name="shared")
        return {"shared": shared, "opposite": Negation(shared, name="opposite")}

    yield RewriteRule.from_builders(
        "arithmetic.share_opposite_difference",
        inputs=("a", "b"),
        pattern=lambda a, b: {
            "shared": Subtraction(a, b, name="shared"),
            "opposite": Subtraction(b, a, name="opposite"),
        },
        replacement=opposite_difference,
        anchor="shared",
        preserve={"shared": "shared"},
    )


def _complex_product_template(
    a: SignalSourceProvider,
    b: SignalSourceProvider,
    c: SignalSourceProvider,
    d: SignalSourceProvider,
    method: str,
) -> dict[str, SignalSourceProvider]:
    from b_asic.complex_conversion import _product  # noqa: PLC0415

    real, imag = _product(_ComplexPair(a, b), _ComplexPair(c, d), method)
    real_operation = cast(Operation, real)
    real_operation.name = "real"
    cast(Operation, imag).name = "imag"
    for index, name in enumerate(("ac", "bd")):
        source = real_operation.input(index).connected_source
        assert source is not None
        source.operation.name = name
    return {"real": real, "imag": imag}


def _prefer_real_right_operand(match: RewriteMatch) -> bool:
    """Put a known-zero imaginary component in threealt's shared product."""

    def is_zero(source: OutputPort) -> bool:
        operation = source.operation
        return type(operation) is Constant and _equal(
            cast(Constant, operation).value, 0
        )

    return not is_zero(match.inputs["b"]) or is_zero(match.inputs["d"])


def _complex_rewrites() -> Iterator[RewriteRule]:
    yield RewriteRule(
        "complex.absolute_conjugate",
        _build_template(("x",), lambda x: Absolute(ComplexConjugate(x), name="root")),
        lambda match: _build_template(
            ("x",),
            lambda x: Absolute(
                x, name="root", real_valued=cast(Absolute, match.anchor).real_valued
            ),
        ),
        # The replacement retains the absolute's real_valued setting.
        node_match=lambda pattern, candidate: _equal(pattern.params, candidate.params),
        preserve={"root": "root"},
    )
    yield RewriteRule.from_builders(
        "complex.double_conjugate",
        inputs=("x",),
        pattern=lambda x: ComplexConjugate(ComplexConjugate(x)),
        replacement=lambda x: x,
    )
    yield RewriteRule.from_builders(
        "complex.double_imaginary_multiplication",
        inputs=("x",),
        pattern=lambda x: ImaginaryMultiplication(ImaginaryMultiplication(x)),
        replacement=Negation,
    )
    for suffix, arithmetic in (
        ("addition", Addition),
        ("subtraction", Subtraction),
        ("multiplication", Multiplication),
    ):
        yield RewriteRule.from_builders(
            f"complex.share_conjugate_{suffix}",
            inputs=("a", "b"),
            pattern=lambda a, b, arithmetic=arithmetic: arithmetic(
                ComplexConjugate(a, name="left"),
                ComplexConjugate(b, name="right"),
                name="root",
            ),
            replacement=lambda a, b, arithmetic=arithmetic: ComplexConjugate(
                arithmetic(a, b, name="root"), name="left"
            ),
            preserve={"root": "root", "left": "left"},
        )
    for suffix, arithmetic in (("addition", Addition), ("subtraction", Subtraction)):
        yield _share_unary_rule(
            f"complex.share_imaginary_{suffix}",
            arithmetic,
            ImaginaryMultiplication(),
            ImaginaryMultiplication(),
        )
    for method in ("three", "threealt"):
        yield _ComplexProductRule.from_builders(
            f"complex.{method}_multiplication_product",
            inputs=("a", "b", "c", "d"),
            pattern=lambda a, b, c, d: _complex_product_template(a, b, c, d, "four"),
            replacement=lambda a, b, c, d, method=method: _complex_product_template(
                a, b, c, d, method
            ),
            anchor="real",
            preserve={
                "ac": "ac",
                "bd": "bd",
                "real": "real",
                "imag": "imag",
            },
            multiplication_method=method,
            condition=_prefer_real_right_operand if method == "threealt" else None,
        )


def _fold_shifts(match: RewriteMatch) -> "SFG":
    amount = sum(
        -cast(LeftShift, operation).value
        if isinstance(operation, LeftShift)
        else cast(RightShift | Shift, operation).value
        for operation in match.operations.values()
    )
    return _build_template(
        ("x",),
        lambda x: (
            RightShift(amount, x)
            if amount > 0
            else LeftShift(-amount, x)
            if amount < 0
            else x
        ),
    )


def _shift_rewrites() -> Iterator[RewriteRule]:
    shifts = (LeftShift, RightShift, Shift)
    for outer, inner in product(shifts, repeat=2):
        yield RewriteRule(
            f"shifts.fold_{outer.type_name()}_{inner.type_name()}",
            _build_template(
                ("x",),
                lambda x, outer=outer, inner=inner: outer(
                    0, inner(0, x, name="inner"), name="root"
                ),
            ),
            _fold_shifts,
            node_match=_match_variable_value,
        )
    for shift in shifts:
        yield RewriteRule.from_builders(
            f"shifts.remove_zero_{shift.type_name()}",
            inputs=("x",),
            pattern=lambda x, shift=shift: shift(0, x),
            replacement=lambda x: x,
        )
    for left, right in product(shifts, repeat=2):
        if {left, right} == {LeftShift, RightShift}:
            continue
        for suffix, arithmetic in (
            ("addition", Addition),
            ("subtraction", Subtraction),
        ):
            # Addition matches either input order; prefer an explicit shift type.
            if arithmetic is Addition and left is Shift and right is not Shift:
                continue
            yield _share_unary_rule(
                f"shifts.share_{left.type_name()}_{right.type_name()}_{suffix}",
                arithmetic,
                left(0),
                right(0),
                condition=lambda match: _equal(
                    _right_shift_amount(match.operations["left"]),
                    _right_shift_amount(match.operations["right"]),
                ),
            )


def _right_shift_amount(operation: Operation) -> int:
    """Return the effective right-shift amount, including signed Shift values."""
    amount = cast(LeftShift | RightShift | Shift, operation).value
    return -amount if type(operation) is LeftShift else amount


def _negated_expression_rewrites() -> Iterator[RewriteRule]:
    """Absorb a sign through products and differences into their consumer."""
    for suffix, negative, positive, preserved in (
        (
            "product_chain",
            lambda a, b, c: Multiplication(
                Multiplication(Negation(a, name="negative"), b, name="inner_product"),
                c,
                name="product",
            ),
            lambda a, b, c: Multiplication(
                Multiplication(a, b, name="inner_product"), c, name="product"
            ),
            ("inner_product", "product"),
        ),
        (
            "product_difference",
            lambda a, b, c: Subtraction(
                Multiplication(Negation(a, name="negative"), b, name="product"),
                c,
                name="inner",
            ),
            lambda a, b, c: Addition(
                Multiplication(a, b, name="product"), c, name="inner"
            ),
            ("product", "inner"),
        ),
        (
            "sum_product",
            lambda a, b, c: Multiplication(
                Subtraction(Negation(a, name="negative"), b, name="inner"),
                c,
                name="product",
            ),
            lambda a, b, c: Multiplication(
                Addition(a, b, name="inner"), c, name="product"
            ),
            ("inner", "product"),
        ),
    ):
        for prefix, consumer, replacement in (
            ("", Addition, Subtraction),
            ("subtract_", Subtraction, Addition),
        ):
            yield RewriteRule.from_builders(
                f"arithmetic.{prefix}negated_{suffix}",
                inputs=("a", "b", "c", "d"),
                pattern=lambda a, b, c, d, build=negative, root=consumer: root(
                    d, build(a, b, c), name="root"
                ),
                replacement=lambda a, b, c, d, build=positive, root=replacement: root(
                    d, build(a, b, c), name="root"
                ),
                anchor="root",
                preserve={name: name for name in (*preserved, "root")},
            )


def _build_default_registry() -> RewriteRegistry:
    result = RewriteRegistry()

    result.register(
        _ReciprocalSquareRootRule.for_consumers(None, (None,), shared=False),
        collections=("arithmetic", "sharing"),
    )

    def negated_product(a, b):
        shared = Multiplication(a, b, name="shared")
        return {"shared": shared, "opposite": Negation(shared, name="negative")}

    # Reuse an existing product before consumer rules absorb its input sign.
    result.register(
        RewriteRule.from_builders(
            "arithmetic.share_negated_product",
            inputs=("a", "b"),
            pattern=lambda a, b: {
                "shared": Multiplication(a, b, name="shared"),
                "opposite": Multiplication(
                    Negation(a, name="negative"), b, name="opposite"
                ),
            },
            replacement=negated_product,
            anchor="shared",
            preserve={"shared": "shared", "negative": "negative"},
        ),
        collections=("arithmetic", "sharing"),
    )
    result.register(
        _NegatedProductRule.from_builders(
            "arithmetic.negated_product",
            inputs=("a", "b", "c"),
            pattern=lambda a, b, c: Addition(
                Multiplication(Negation(a), b, name="product"), c, name="root"
            ),
            replacement=lambda a, b, c: Subtraction(
                c, Multiplication(a, b, name="product"), name="root"
            ),
            anchor="root",
            preserve={"product": "product", "root": "root"},
        ),
        collections=("arithmetic", "negations"),
    )
    for rule in _negated_expression_rewrites():
        result.register(
            rule,
            collections=("arithmetic", "negations"),
        )
    result.register(
        _NegatedProductRule.from_builders(
            "arithmetic.subtract_negated_product",
            inputs=("a", "b", "c"),
            pattern=lambda a, b, c: Subtraction(
                c, Multiplication(Negation(a), b, name="product"), name="root"
            ),
            replacement=lambda a, b, c: Addition(
                c, Multiplication(a, b, name="product"), name="root"
            ),
            anchor="root",
            preserve={"product": "product", "root": "root"},
        ),
        collections=("arithmetic", "negations"),
    )
    for rewrite_name, product_pattern, product_replacement in (
        (
            "arithmetic.negated_product_subtraction",
            lambda a, b, c: Multiplication(Negation(a), Subtraction(b, c), name="root"),
            lambda a, b, c: Multiplication(a, Subtraction(c, b), name="root"),
        ),
        (
            "arithmetic.negated_dividend_difference",
            lambda a, b, c: Division(Negation(a), Subtraction(b, c), name="root"),
            lambda a, b, c: Division(a, Subtraction(c, b), name="root"),
        ),
        (
            "arithmetic.negated_divisor_difference",
            lambda a, b, c: Division(a, Negation(Subtraction(b, c)), name="root"),
            lambda a, b, c: Division(a, Subtraction(c, b), name="root"),
        ),
    ):
        result.register(
            RewriteRule.from_builders(
                rewrite_name,
                inputs=("a", "b", "c"),
                pattern=product_pattern,
                replacement=product_replacement,
                preserve={"root": "root"},
            ),
            collections=("arithmetic", "negations"),
        )
    result.register(
        RewriteRule.from_builders(
            "arithmetic.negated_product_minus_difference",
            inputs=("a", "b", "c", "d"),
            pattern=lambda a, b, c, d: Subtraction(
                Multiplication(Negation(a, name="negative"), b, name="product"),
                Subtraction(c, d, name="inner"),
                name="root",
            ),
            replacement=lambda a, b, c, d: Subtraction(
                Subtraction(d, c, name="inner"),
                Multiplication(a, b, name="product"),
                name="root",
            ),
            anchor="root",
            preserve={"product": "product", "inner": "inner", "root": "root"},
        ),
        collections=("arithmetic", "negations"),
    )
    result.register(
        RewriteRule.from_builders(
            "arithmetic.double_negation",
            inputs=("a",),
            pattern=lambda a: Negation(Negation(a), name="root"),
            replacement=lambda a: a,
        ),
        collections=("arithmetic", "negations", "complex"),
    )
    result.register(
        RewriteRule.from_builders(
            "arithmetic.add_negation",
            inputs=("a", "b"),
            pattern=lambda a, b: Addition(a, Negation(b), name="root"),
            replacement=lambda a, b: Subtraction(a, b, name="root"),
            preserve={"root": "root"},
        ),
        collections=("arithmetic", "negations"),
    )
    result.register(
        RewriteRule.from_builders(
            "arithmetic.subtract_negation",
            inputs=("a", "b"),
            pattern=lambda a, b: Subtraction(a, Negation(b), name="root"),
            replacement=lambda a, b: Addition(a, b, name="root"),
            preserve={"root": "root"},
        ),
        collections=("arithmetic", "negations"),
    )
    result.register(
        RewriteRule.from_builders(
            "arithmetic.negated_difference",
            inputs=("a", "b"),
            pattern=lambda a, b: Negation(
                Subtraction(a, b, name="difference"), name="root"
            ),
            replacement=lambda a, b: Subtraction(b, a, name="difference"),
            anchor="root",
            preserve={"difference": "difference"},
        ),
        collections=("arithmetic", "negations"),
    )
    for collection, rules in (
        ("cancellations", _cancellation_rewrites()),
        ("coefficients", _coefficient_rewrites()),
        ("factoring", _factor_rewrites()),
        ("sharing", _sharing_rewrites()),
        ("complex", _complex_rewrites()),
        ("shifts", _shift_rewrites()),
    ):
        for rule in rules:
            result.register(rule, collections=("arithmetic", collection))
    return result
