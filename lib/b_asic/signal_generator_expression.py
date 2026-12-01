"""Parse arithmetic expressions containing signal generator constructors."""

import ast
import operator

from b_asic import signal_generator
from b_asic.signal_generator import Constant, SignalGenerator

GENERATOR_CLASSES: dict[str, type[SignalGenerator]] = {
    name: cls
    for name, cls in vars(signal_generator).items()
    if not name.startswith("_")
    and isinstance(cls, type)
    and issubclass(cls, SignalGenerator)
    and cls is not SignalGenerator
}

_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_MAX_EXPRESSION_LENGTH = 65536


def parse_signal_expression(expression: str) -> SignalGenerator:
    """
    Construct a signal generator from an arithmetic expression.

    Supports public constructors from :mod:`b_asic.signal_generator`, positional
    and keyword arguments, numeric and string literals, None, lists, tuples,
    parentheses, and the operators +, -, *, and /. Numeric results are wrapped
    in :class:`~b_asic.signal_generator.Constant`. Unary signs are also accepted.

    No Python code is evaluated. Attributes, indexing, comprehensions, and calls
    to anything other than the allowed constructors are rejected. FromFile still
    reads the explicitly requested data file. Random generators are constructed
    fresh on each parse; parsing does not sample them.

    Raises
    ------
    ValueError
        If the expression is invalid or a generator cannot be constructed.
    """
    if len(expression) > _MAX_EXPRESSION_LENGTH:
        raise ValueError("Signal expression is too long")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 4096:
            raise ValueError("Signal expression is too complex")
        result = _evaluate(tree.body)
        if isinstance(result, SignalGenerator):
            return result
        if type(result) in (int, float, complex):
            return Constant(result)
        raise ValueError("Expression must produce a signal generator or number")
    except (SyntaxError, TypeError, ArithmeticError, OSError, RecursionError) as exc:
        raise ValueError(f"Invalid signal expression: {exc}") from exc


def _evaluate(node: ast.AST):
    if isinstance(node, ast.Constant):
        if node.value is None or type(node.value) in (int, float, complex, str):
            return node.value
    elif isinstance(node, (ast.List, ast.Tuple)):
        values = [_evaluate(element) for element in node.elts]
        return tuple(values) if isinstance(node, ast.Tuple) else values
    elif isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in GENERATOR_CLASSES:
            raise ValueError("Only signal generator constructors can be called")
        if any(keyword.arg is None for keyword in node.keywords):
            raise ValueError("Unpacked keyword arguments are not supported")
        keywords = [keyword.arg for keyword in node.keywords]
        if len(set(keywords)) != len(keywords):
            raise ValueError("Repeated keyword argument")
        return GENERATOR_CLASSES[node.func.id](
            *[_evaluate(argument) for argument in node.args],
            **{keyword.arg: _evaluate(keyword.value) for keyword in node.keywords},
        )
    elif isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if not _is_operand(left) or not _is_operand(right):
            raise ValueError("Arithmetic requires numbers or signal generators")
        return _OPERATORS[type(node.op)](left, right)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _evaluate(node.operand)
        if not _is_operand(value):
            raise ValueError("Unary signs require a number or signal generator")
        return -1 * value if isinstance(node.op, ast.USub) else value
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def _is_operand(value) -> bool:
    return isinstance(value, SignalGenerator) or type(value) in (int, float, complex)
