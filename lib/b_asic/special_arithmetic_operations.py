"""Arithmetic operations that combine several functions on one processing element."""

import math
import operator
from collections.abc import Sequence
from enum import StrEnum
from numbers import Real
from typing import TYPE_CHECKING, Literal, Self

import apytypes as apy
from numpy import abs as np_abs
from numpy import complexfloating

from b_asic.comparison_operations import (
    ConstantSelect,
    ConstantSemiSelect,
    Equal,
    GreaterThan,
    GreaterThanOrEqual,
    LessThan,
    ReplaceZero,
    Select,
)
from b_asic.core_operations import (
    Absolute,
    Addition,
    AddSub,
    Constant,
    CopySign,
    Division,
    Hypot,
    Max,
    Min,
    Multiplication,
    Negation,
    Reciprocal,
    Subtraction,
    _lean_literal,
    _RealValuedOperation,
    _ScaledBinaryOperation,
    _simplified_sfg,
    _simplify_add_sub,
)
from b_asic.operation import AbstractOperation, _ComplexPair
from b_asic.port import SignalSourceProvider
from b_asic.signal_type import SignalType
from b_asic.types import Name, Num, TypeName

if TYPE_CHECKING:
    from b_asic.sfg import SFG
    from b_asic.utility_operations import Sink

__all__ = [
    "AbsNeg",
    "AbsNegMode",
    "AddSubMinMax",
    "AddSubMinMaxMode",
    "ConditionalNegation",
    "JacobiParameters",
    "JacobiPivot",
    "JacobiPivotParams",
    "ReplaceZeroWithIndicator",
    "SafeReciprocal",
    "SafeReciprocalWithIndicator",
]


class _ZeroGuard(_RealValuedOperation):
    """Common interface for a guarded result and an optional zero indicator."""

    _has_indicator = True

    def __init__(
        self,
        in0: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
        real_valued: bool | None = None,
    ) -> None:
        super().__init__(
            input_count=1,
            output_count=2 if self._has_indicator else 1,
            name=name,
            input_sources=[in0],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.real_valued = real_valued

    @property
    def is_linear(self) -> bool:
        return False

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        from b_asic.complex_conversion import _real_valued  # noqa: PLC0415

        if self.real_valued:
            return _real_valued(self, inputs, sinks)
        return super()._complex_to_real(inputs, sinks, **kwargs)


class ReplaceZeroWithIndicator(_ZeroGuard):
    r"""
    Replace zero with one and return a numeric zero indicator.

    In port order the outputs are :math:`(1, 1)` for either signed zero
    and :math:`(x, 0)` otherwise. For finite inputs this is equivalent to
    computing :math:`y = \operatorname{ReplaceZero}(1, x)` and :math:`y-x`.
    Both outputs share one exact comparison, avoiding subtraction of infinities.

    Parameters
    ----------
    in0 : SignalSourceProvider, optional
        Input signal. A complex input is zero only if both components are zero.
    name : Name, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency.
    latency_offsets : dict[str, int], optional
        Input and output latency offsets.
    execution_time : int or None, default: 1
        Time before the operation can be reused.
    real_valued : bool or None, default: None
        Use only the real input part for both outputs.
    """

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("replacezeroind")

    def evaluate(self, x, data_type=None):
        if isinstance(x, SignalSourceProvider):
            x = self._rewrite_input(x)
            is_zero = Equal(x, Constant(0))
            return ConstantSemiSelect(1, is_zero, x), ConstantSelect(1, 0, is_zero)
        if self.real_valued:
            x = x.real
        return (1, 1) if x == 0 else (x, 0)

    def _sympy(self, inputs, output_index, context):
        (x,) = inputs
        return context.sp.Piecewise(
            (1, context.sp.Eq(x, 0)), (x if output_index == 0 else 0, True)
        )

    def _lean(self, inputs: Sequence[str], output_index: int = 0) -> str:
        (x,) = inputs
        other = x if output_index == 0 else "0"
        return f"(if {x} = (0 : Real) then 1 else {other})"


class SafeReciprocal(_ZeroGuard):
    r"""
    Return one at zero and :math:`1/x` otherwise.

    With ``real_valued=True``, use only the real part of the input.
    Expansion replaces zero with one before taking the reciprocal.
    Use :class:`SafeReciprocalWithIndicator` when the zero flag is needed.
    """

    _has_indicator = False

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("saferec")

    @classmethod
    def _from_Reciprocal(cls, op: Reciprocal) -> "SFG":
        """Change division by zero from infinity to one."""
        return _simplified_sfg(
            op, lambda inputs: cls(inputs[0], name=op.name, real_valued=op.real_valued)
        )

    def evaluate(self, x, data_type=None):
        if isinstance(x, SignalSourceProvider):
            safe = ReplaceZero(1, x, real_valued=self.real_valued)
            return Reciprocal(safe, real_valued=self.real_valued)
        if self.real_valued:
            x = x.real
        return 1 if x == 0 else 1 / x


class SafeReciprocalWithIndicator(_ZeroGuard):
    r"""
    Return a guarded reciprocal and a numeric zero indicator.

    In port order the outputs are :math:`(1, 1)` at zero and
    :math:`(1/x, 0)` otherwise. Expansion applies
    :class:`~b_asic.core_operations.Reciprocal` to the first output of
    :class:`ReplaceZeroWithIndicator`, so even a zero input never divides by zero.

    ``graph.rewrite(SafeReciprocalWithIndicator, SafeReciprocal)`` terminates
    the unused indicator with a :class:`~b_asic.utility_operations.Sink`.

    Parameters
    ----------
    in0 : SignalSourceProvider, optional
        Input signal. A complex input is zero only if both components are zero.
    name : Name, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency.
    latency_offsets : dict[str, int], optional
        Input and output latency offsets.
    execution_time : int or None, default: 1
        Time before the operation can be reused.
    real_valued : bool or None, default: None
        Use only the real input part for both outputs.
    """

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("saferecind")

    @classmethod
    def _from_SafeReciprocal(cls, op: SafeReciprocal) -> "SFG":
        """Expose only the guarded result of a two-output implementation."""
        from b_asic.utility_operations import Sink  # noqa: PLC0415

        def build(inputs):
            inverse, is_zero = cls(
                inputs[0], name=op.name, real_valued=op.real_valued
            ).outputs
            Sink(is_zero)
            return inverse

        return _simplified_sfg(op, build)

    def evaluate(self, x, data_type=None):
        if isinstance(x, SignalSourceProvider):
            safe, is_zero = ReplaceZeroWithIndicator(
                x, real_valued=self.real_valued
            ).outputs
            return Reciprocal(safe, real_valued=self.real_valued), is_zero
        if self.real_valued:
            x = x.real
        return (1, 1) if x == 0 else (1 / x, 0)


class ConditionalNegation(AbstractOperation):
    r"""
    Pass, negate or zero a real value according to a real control input.

    .. math::

        y = \begin{cases}
            x_0 & x_1 > 0, \\
            -x_0 & x_1 < 0, \\
            0 & \text{otherwise}.
        \end{cases}

    By default, ``graph.expand(ConditionalNegation)`` uses two comparisons
    and nested selectors. Both signed zeros give zero. With
    ``zero_at_zero=False``, expansion instead multiplies the value by
    ``CopySign(Constant(1), control)``: positive zero passes the value and
    negative zero negates it. SymPy and Lean do not distinguish signed zeros.

    Parameters
    ----------
    in0, in1 : SignalSourceProvider, optional
        Value and sign control, respectively.
    name : Name, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency.
    latency_offsets : dict[str, int], optional
        Input and output latency offsets.
    execution_time : int or None, default: 1
        Time before the operation can be reused.
    zero_at_zero : bool, default: True
        Return zero for a zero control instead of using its sign bit.
    """

    def __init__(
        self,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
        *,
        zero_at_zero: bool = True,
    ) -> None:
        """Construct a conditional negation operation."""
        super().__init__(
            input_count=2,
            output_count=1,
            name=name,
            input_sources=[in0, in1],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.zero_at_zero = zero_at_zero

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("condneg")

    @property
    def zero_at_zero(self) -> bool:
        """Whether a zero control forces the output to zero."""
        return self.param("zero_at_zero")

    @zero_at_zero.setter
    def zero_at_zero(self, value: bool) -> None:
        if not isinstance(value, bool):
            raise TypeError("zero_at_zero must be a bool")
        self.set_param("zero_at_zero", value)

    @property
    def is_linear(self) -> bool:
        return False

    def evaluate(self, value, control, data_type=None) -> Num:
        if isinstance(value, SignalSourceProvider):
            if self.zero_at_zero:
                zero = Constant(0)
                return Select(
                    GreaterThan(control, zero),
                    value,
                    ConstantSemiSelect(
                        0, LessThan(control, zero), -value, constant_on_true=False
                    ),
                )
            return Multiplication(value, CopySign(Constant(1), control))
        if value.imag != 0 or control.imag != 0:
            raise ValueError("ConditionalNegation does not support complex inputs")
        # FastSimulation passes real samples through its complex callback ABI.
        value, control = value.real, control.real
        if self.zero_at_zero:
            if control > 0:
                return value
            return -value if control < 0 else 0
        return -value if math.copysign(1, control) < 0 else value

    def _sympy(self, inputs, output_index, context):
        value, control = inputs
        if self.zero_at_zero:
            return context.sp.Piecewise(
                (value, context.sp.Gt(control, 0)),
                (-value, context.sp.Lt(control, 0)),
                (0, True),
            )
        return context.sp.Piecewise((-value, context.sp.Lt(control, 0)), (value, True))

    def _lean(self, inputs: Sequence[str], output_index: int = 0) -> str:
        value, control = inputs
        if self.zero_at_zero:
            return (
                f"(if {control} > (0 : Real) then {value} "
                f"else if {control} < (0 : Real) then -({value}) else 0)"
            )
        return f"(if {control} < (0 : Real) then -({value}) else {value})"

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        from b_asic.complex_conversion import _real_valued  # noqa: PLC0415

        return _real_valued(self, inputs, sinks)


def _validate_threshold(value: float, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be a nonnegative finite real number")
    return float(value)


class JacobiPivot(AbstractOperation):
    r"""
    Split a real pivot into its retained value and active magnitude.

    .. math::

        (y_0, y_1) = \begin{cases}
            (x, 0), & |x| < \tau, \\
            (0, |x|), & |x| \geq \tau.
        \end{cases}

    The nonnegative threshold :math:`\tau` is an operation parameter, not
    a signal input. By default, below the threshold the first output passes the original
    input through unchanged. At or above the threshold the second output
    passes its magnitude to :class:`JacobiParameters`. For example, with
    a threshold of 0.5, inputs -0.2 and -0.7 produce (-0.2, 0) and (0, 0.7),
    respectively.

    With ``retain_small_pivots=False`` the first output is always zero; the
    second output is unchanged. With a zero threshold the outputs are
    :math:`(0, |x|)` without a comparison.

    Parameters
    ----------
    in0 : SignalSourceProvider, optional
        Real input signal.
    name : Name, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency.
    latency_offsets : dict[str, int], optional
        Independent port latency offsets.
    execution_time : int or None, default: 1
        Time before the operation can be reused.
    threshold : float, default: 0
        Finite, nonnegative magnitude threshold.
    retain_small_pivots : bool, default: True
        Pass skipped pivots to the first output instead of discarding them.
    """

    def __init__(
        self,
        in0: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
        *,
        threshold: float = 0.0,
        retain_small_pivots: bool = True,
    ) -> None:
        """Construct a one-input, two-output magnitude threshold operation."""
        super().__init__(
            input_count=1,
            output_count=2,
            name=name,
            input_sources=[in0],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.threshold = threshold
        self.retain_small_pivots = retain_small_pivots

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("jacobipivot")

    @property
    def threshold(self) -> float:
        """Minimum magnitude passed to the second output."""
        return self.param("threshold")

    @threshold.setter
    def threshold(self, value: float) -> None:
        self.set_param("threshold", _validate_threshold(value, "threshold"))

    @property
    def retain_small_pivots(self) -> bool:
        """Whether the first output passes through skipped pivots."""
        return self.param("retain_small_pivots")

    @retain_small_pivots.setter
    def retain_small_pivots(self, value: bool) -> None:
        if not isinstance(value, bool):
            raise TypeError("retain_small_pivots must be a bool")
        self.set_param("retain_small_pivots", value)

    @property
    def is_linear(self) -> bool:
        return False

    def evaluate(self, x, data_type=None):
        if isinstance(x, SignalSourceProvider):
            magnitude = Absolute(x, real_valued=True)
            if self.threshold == 0:
                return Constant(0), magnitude
            active = GreaterThanOrEqual(magnitude, Constant(self.threshold))
            retained = (
                ConstantSemiSelect(0, active, x)
                if self.retain_small_pivots
                else Constant(0)
            )
            return retained, ConstantSemiSelect(
                0, active, magnitude, constant_on_true=False
            )
        if x.imag != 0:
            raise ValueError("JacobiPivot does not support complex inputs")
        x = x.real
        magnitude = abs(x)
        if self.threshold == 0 or magnitude >= self.threshold:
            return 0, magnitude
        return (x if self.retain_small_pivots else 0), 0

    def _lean(self, inputs: Sequence[str], output_index: int = 0) -> str:
        if self.threshold == 0:
            return "(0 : Real)" if output_index == 0 else f"(abs {inputs[0]})"
        if output_index == 0 and not self.retain_small_pivots:
            return "(0 : Real)"
        (x,) = inputs
        active = f"(abs {x}) ≥ {_lean_literal(self.threshold)}"
        yes, no = ("0", x) if output_index == 0 else (f"(abs {x})", "0")
        return f"(if {active} then {yes} else {no})"

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        from b_asic.complex_conversion import _real_valued  # noqa: PLC0415

        return _real_valued(self, inputs, sinks)


def _jacobi_coefficients(delta: float, r: float) -> tuple[float, float, float]:
    """Compute a stable Jacobi rotation for a nonnegative, gated magnitude."""
    if r == 0:
        return 1.0, 0.0, 0.0
    # Normalize before doubling or adding so even near-limit inputs fit.
    scale = max(abs(delta), r)
    d, twice_r = abs(delta) / scale, 2 * (r / scale)
    t = math.copysign(twice_r, delta) / (d + math.hypot(d, twice_r))
    c = 1 / math.hypot(1, t)
    return c, t * c, t * r


class JacobiParameters(AbstractOperation):
    r"""
    Compute a real Jacobi rotation and diagonal shift from two real inputs.

    For a symmetric or Hermitian pivot block, supply the diagonal difference
    :math:`\delta = a_{qq} - a_{pp}` and the magnitude :math:`r = |a_{qp}|`.
    Outputs in port order are :math:`c, s, \sigma`, where

    .. math::

        t = \frac{\operatorname{copysign}(2r, \delta)}
                 {|\delta| + \operatorname{hypot}(\delta, 2r)}, \qquad
        c = \frac{1}{\sqrt{1+t^2}}, \qquad s = tc, \qquad \sigma = tr.

    Subtract the shift from the first diagonal and add it to the second.
    Apply the sign or complex phase of the lower pivot to the sine only.
    For a zero or subthreshold magnitude return (1, 0, 0). At equal
    diagonals the sign of delta, including signed zero, breaks the tie.

    Parameters
    ----------
    in0, in1 : SignalSourceProvider, optional
        Diagonal difference and nonnegative pivot magnitude.
    name : Name, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency.
    latency_offsets : dict[str, int], optional
        Independent port offsets, e.g. for an earlier shift on ``out2``.
    execution_time : int or None, default: 1
        Time before the operation can be reused.
    eps_safe : float, default: 0
        Nonnegative absolute threshold. Zero skips only zero pivots.
    """

    def __init__(
        self,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
        *,
        eps_safe: float = 0.0,
    ) -> None:
        """Construct a two-input, three-output Jacobi parameter operation."""
        super().__init__(
            input_count=2,
            output_count=3,
            name=name,
            input_sources=[in0, in1],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.eps_safe = eps_safe

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("jacobiparams")

    @property
    def eps_safe(self) -> float:
        """Absolute pivot threshold."""
        return self.param("eps_safe")

    @eps_safe.setter
    def eps_safe(self, value: float) -> None:
        self.set_param("eps_safe", _validate_threshold(value, "eps_safe"))

    @property
    def is_linear(self) -> bool:
        return False

    def evaluate(self, delta, r, data_type=None):
        if isinstance(delta, SignalSourceProvider):
            return self._expand_parameters(delta, r)
        complex_types = (complex, complexfloating, apy.APyCFixed, apy.APyCFloat)
        # FastSimulation passes real samples through its complex callback ABI.
        if any(isinstance(x, complex_types) and x.imag != 0 for x in (delta, r)):
            raise ValueError("JacobiParameters does not support complex inputs")
        delta, r = float(delta.real), float(r.real)
        if r < 0:
            raise ValueError("JacobiParameters requires a nonnegative magnitude")
        return _jacobi_coefficients(delta, 0.0 if r < self.eps_safe else r)

    def _expand_parameters(self, delta, r):
        """Expose the arithmetic for to_sfg() and selective graph expansion."""
        active = (
            GreaterThanOrEqual(r, Constant(self.eps_safe))
            if self.eps_safe
            else GreaterThan(r, Constant(0))
        )
        # Select evaluates both branches. Keep both divisors nonzero at (0, 0).
        safe = ConstantSemiSelect(1, active, r, constant_on_true=False)
        magnitude = Absolute(delta, real_valued=True)
        scale = Max(magnitude, safe)
        d = Division(magnitude, scale, real_valued=True)
        twice_r = 2 * Division(safe, scale, real_valued=True)
        ratio = Division(
            CopySign(twice_r, delta), d + Hypot(d, twice_r), real_valued=True
        )
        t = ConstantSemiSelect(0, active, ratio, constant_on_true=False)
        c = Reciprocal(Hypot(Constant(1), t), real_valued=True)
        return c, t * c, t * r

    def _lean(self, inputs: Sequence[str], output_index: int = 0) -> str:
        delta, r = inputs
        signed = f"(if {delta} < (0 : Real) then -(2 * {r}) else 2 * {r})"
        denom = f"(abs {delta} + Real.sqrt ({delta} ^ 2 + (2 * {r}) ^ 2))"
        t = f"(if {r} < {_lean_literal(self.eps_safe)} then 0 else {signed} / {denom})"
        c = f"(1 / Real.sqrt (1 + {t} ^ 2))"
        return (c, f"({t} * {c})", f"({t} * {r})")[output_index]

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        from b_asic.complex_conversion import _real_valued  # noqa: PLC0415

        return _real_valued(self, inputs, sinks)


class JacobiPivotParams(AbstractOperation):
    r"""
    Compute a real Jacobi rotation directly from a signed pivot.

    Inputs are the diagonal difference :math:`\delta = a_{qq} - a_{pp}`
    and the signed lower pivot :math:`x = a_{qp}`. Outputs are cosine,
    signed sine, diagonal shift and retained pivot, in that order. The
    sign of :math:`x` affects the sine, not the diagonal shift.

    For :math:`|x| < \mathrm{threshold}`, return :math:`(1, 0, 0, x)`.
    Otherwise the retained pivot is zero. Connect unused outputs to
    :class:`~b_asic.utility_operations.Sink`. Expanding this operation gives
    :class:`JacobiPivot`, :class:`JacobiParameters` and :class:`ConditionalNegation`.

    Parameters
    ----------
    in0, in1 : SignalSourceProvider, optional
        Diagonal difference and signed pivot.
    name : Name, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency.
    latency_offsets : dict[str, int], optional
        Independent port offsets, for example an earlier retained pivot on
        ``out3``.
    execution_time : int or None, default: 1
        Time before the operation can be reused.
    threshold : float, default: 0
        Nonnegative pivot magnitude cutoff. Zero skips only zero pivots.
    """

    def __init__(
        self,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
        *,
        threshold: float = 0.0,
    ) -> None:
        """Construct a two-input, four-output Jacobi pivot operation."""
        super().__init__(
            input_count=2,
            output_count=4,
            name=name,
            input_sources=[in0, in1],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.threshold = threshold

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("jacobipivotparams")

    @property
    def threshold(self) -> float:
        """Minimum pivot magnitude for a rotation."""
        return self.param("threshold")

    @threshold.setter
    def threshold(self, value: float) -> None:
        self.set_param("threshold", _validate_threshold(value, "threshold"))

    @property
    def is_linear(self) -> bool:
        return False

    def evaluate(self, delta, pivot, data_type=None):
        if isinstance(delta, SignalSourceProvider):
            retained, r = JacobiPivot(pivot, threshold=self.threshold).outputs
            c, s, shift = JacobiParameters(delta, r).outputs
            return c, ConditionalNegation(s, pivot, zero_at_zero=False), shift, retained
        if delta.imag != 0 or pivot.imag != 0:
            raise ValueError("JacobiPivotParams does not support complex inputs")
        x = pivot.real
        magnitude = abs(x)
        skipped = magnitude < self.threshold
        c, s, shift = _jacobi_coefficients(
            float(delta.real), 0.0 if skipped else float(magnitude)
        )
        return c, -s if math.copysign(1, x) < 0 else s, shift, x if skipped else 0

    def _lean(self, inputs: Sequence[str], output_index: int = 0) -> str:
        delta, pivot = inputs
        if output_index == 3:
            return JacobiPivot(threshold=self.threshold)._lean([pivot], 0)
        term = JacobiParameters(eps_safe=self.threshold)._lean(
            [delta, f"(abs {pivot})"], output_index
        )
        if output_index == 1:
            return ConditionalNegation(zero_at_zero=False)._lean([term, pivot])
        return term

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        from b_asic.complex_conversion import _real_valued  # noqa: PLC0415

        return _real_valued(self, inputs, sinks)


class AbsNegMode(StrEnum):
    """Functions of :class:`AbsNeg` in processing-element control encoding order."""

    #: Negate the input.
    NEG = "neg"
    #: Return the magnitude of the input.
    ABS = "abs"
    #: Negate the magnitude of the input.
    NEGABS = "negabs"


class AbsNeg(_RealValuedOperation):
    r"""
    Negation, absolute value, or negated absolute value on a shared PE.

    .. math::
        y = \begin{cases}
            -x_0, & \text{mode} = \text{AbsNegMode.NEG} \\
            |x_0|, & \text{mode} = \text{AbsNegMode.ABS} \\
            -|x_0|, & \text{mode} = \text{AbsNegMode.NEGABS}
        \end{cases}

    The mode is an operation parameter, not a signal input. Use
    ``graph.rewrite(AbsNeg, [Negation, Absolute])`` to make both operations
    eligible for assignment to the same processing element.

    Parameters
    ----------
    mode : :class:`AbsNegMode` or {"neg", "abs", "negabs"}, default: AbsNegMode.ABS
        Select the function by enum member or its string value.
    in0 : SignalSourceProvider, optional
        Input signal.
    name : Name, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency.
    latency_offsets : dict[str, int], optional
        Input and output latency offsets.
    execution_time : int or None, default: 1
        Time before the operation can be reused.
    real_valued : bool or None, default: None
        Use only the real part of the input if True.
    signal_type : SignalType, optional
        Constrain the input and output to algorithm or integer signals.
    """

    _polymorphic_signal_types = frozenset({SignalType.ALGORITHM, SignalType.INTEGER})

    def __init__(
        self,
        mode: AbsNegMode | Literal["neg", "abs", "negabs"] = AbsNegMode.ABS,
        in0: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
        real_valued: bool | None = None,
        signal_type: SignalType | None = None,
    ) -> None:
        """Construct an AbsNeg operation."""
        super().__init__(
            input_count=1,
            output_count=1,
            name=name,
            input_sources=[in0],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.mode = mode
        self.real_valued = real_valued
        self.signal_type = signal_type

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("absneg")

    @classmethod
    def _from_Negation(cls, op: Negation) -> Self:
        return cls(AbsNegMode.NEG, name=op.name, signal_type=op.signal_type)

    @classmethod
    def _from_Absolute(cls, op: Absolute) -> Self:
        return cls(
            AbsNegMode.ABS,
            name=op.name,
            real_valued=op.real_valued,
            signal_type=op.signal_type,
        )

    @property
    def mode(self) -> AbsNegMode:
        """The :class:`AbsNegMode` selected for this operation."""
        return self.param("mode")

    @mode.setter
    def mode(self, value: AbsNegMode | Literal["neg", "abs", "negabs"]) -> None:
        self.set_param("mode", AbsNegMode(value))

    @property
    def is_linear(self) -> bool:
        return self.mode == AbsNegMode.NEG

    def evaluate(self, a, data_type=None) -> Num | Self:
        if self.real_valued:
            if isinstance(a, SignalSourceProvider):
                return self.copy(in0=a)
            a = a.real
        if self.mode == AbsNegMode.NEG:
            return -a
        magnitude = np_abs(a)
        return magnitude if self.mode == AbsNegMode.ABS else -magnitude

    def _expr(self, recursive: bool = False) -> str:
        (x,) = self._get_input_representations(recursive)
        if self.mode != AbsNegMode.NEG:
            x = f"abs({x})"
        return x if self.mode == AbsNegMode.ABS else f"-{x}"

    def _lean(self, inputs: Sequence[str], output_index: int = 0) -> str:
        x = inputs[0] if self.mode == AbsNegMode.NEG else f"(abs {inputs[0]})"
        return x if self.mode == AbsNegMode.ABS else f"(-{x})"

    def _sympy(self, inputs, output_index, context):
        x = inputs[0] if self.mode == AbsNegMode.NEG else context.sp.Abs(inputs[0])
        return x if self.mode == AbsNegMode.ABS else -x

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        from b_asic.complex_conversion import _componentwise, _real_valued  # noqa: PLC0415

        if self.real_valued:
            return _real_valued(self, inputs, sinks)
        if self.mode == AbsNegMode.NEG:
            return _componentwise(self, inputs, sinks)
        (magnitude,) = Absolute()._complex_to_real(inputs, sinks, **kwargs)
        if self.mode == AbsNegMode.NEGABS:
            return [_ComplexPair(AbsNeg(AbsNegMode.NEG, magnitude.re), magnitude.im)]
        return [magnitude]


class AddSubMinMaxMode(StrEnum):
    """Functions of :class:`AddSubMinMax` in PE control encoding order."""

    ADD = "add"
    SUB = "sub"
    MIN = "min"
    MAX = "max"


_MODE_FUNCTIONS = {
    AddSubMinMaxMode.ADD: operator.add,
    AddSubMinMaxMode.SUB: operator.sub,
    AddSubMinMaxMode.MIN: min,
    AddSubMinMaxMode.MAX: max,
}


class AddSubMinMax(_ScaledBinaryOperation):
    r"""
    Add, subtract, or select the minimum or maximum of two real inputs.

    All modes compute :math:`2^{-s_y} f(2^{-s_0} x_0, 2^{-s_1} x_1)`.
    Use ``graph.rewrite(AddSubMinMax, [Addition, Subtraction, AddSub, Min, Max])``
    to share a fixed-point adder across these operations. Complex values and
    multiplication by j are not supported.

    Parameters
    ----------
    mode : AddSubMinMaxMode or {"add", "sub", "min", "max"}, default: AddSubMinMaxMode.ADD
        Function to apply to the scaled inputs.
    in0, in1 : SignalSourceProvider, optional
        Input signals, in operand order.
    name : Name, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency.
    latency_offsets : dict[str, int], optional
        Input and output latency offsets.
    execution_time : int or None, default: 1
        Time before the operation can be reused.
    out0_scale, in0_scale, in1_scale : int, default: 0
        Non-negative right shifts of the output and the two inputs.
    signal_type : SignalType, optional
        Constrain the inputs and output to algorithm or integer signals.
    """

    def __init__(
        self,
        mode: AddSubMinMaxMode
        | Literal["add", "sub", "min", "max"] = AddSubMinMaxMode.ADD,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
        out0_scale: int = 0,
        in0_scale: int = 0,
        in1_scale: int = 0,
        signal_type: SignalType | None = None,
    ) -> None:
        """Construct an AddSubMinMax operation."""
        super().__init__(
            input_count=2,
            output_count=1,
            name=name,
            input_sources=[in0, in1],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.mode = mode
        self.in0_scale = in0_scale
        self.in1_scale = in1_scale
        self.out0_scale = out0_scale
        self.signal_type = signal_type

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("addsubminmax")

    @property
    def mode(self) -> AddSubMinMaxMode:
        """The function selected for this operation."""
        return self.param("mode")

    @mode.setter
    def mode(
        self, value: AddSubMinMaxMode | Literal["add", "sub", "min", "max"]
    ) -> None:
        self.set_param("mode", AddSubMinMaxMode(value))

    @property
    def is_linear(self) -> bool:
        return self.mode in (AddSubMinMaxMode.ADD, AddSubMinMaxMode.SUB)

    @property
    def is_swappable(self) -> bool:
        return self.mode != AddSubMinMaxMode.SUB and self.in0_scale == self.in1_scale

    def evaluate(self, a, b, data_type=None) -> Num:
        complex_types = (complex, complexfloating, apy.APyCFixed, apy.APyCFloat)
        if (
            isinstance(a, complex_types)
            or isinstance(b, complex_types)
            or (data_type is not None and data_type.is_complex)
        ):
            raise ValueError("AddSubMinMax does not support complex numbers.")
        left = self._scale(a, self.in0_scale)
        right = self._scale(b, self.in1_scale)
        return self._scale(self._combine(left, right), self.out0_scale)

    @property
    def _combine(self):
        """Function applied after numeric or integer scaling."""
        return _MODE_FUNCTIONS[self.mode]

    def _sympy(self, inputs, output_index, context):
        two = context.sp.Integer(2)
        left = inputs[0] * two ** (-self.in0_scale)
        right = inputs[1] * two ** (-self.in1_scale)
        if self.mode == AddSubMinMaxMode.MIN:
            result = context.sp.Min(left, right)
        elif self.mode == AddSubMinMaxMode.MAX:
            result = context.sp.Max(left, right)
        else:
            result = self._combine(left, right)
        return result * two ** (-self.out0_scale)

    @property
    def _operator(self) -> str:
        if self.mode == AddSubMinMaxMode.ADD:
            return "+"
        if self.mode == AddSubMinMaxMode.SUB:
            return "-"
        return self.mode.value

    @classmethod
    def _from_operation(
        cls, op: Addition | Subtraction | AddSub | Min | Max, mode: AddSubMinMaxMode
    ) -> Self:
        if op.param("mul_j"):
            raise ValueError("AddSubMinMax does not support mul_j=True.")
        return cls(
            mode,
            name=op.name,
            latency_offsets={
                k: v for k, v in op.latency_offsets.items() if v is not None
            },
            execution_time=op.execution_time,
            in0_scale=op.param("in0_scale") or 0,
            in1_scale=op.param("in1_scale") or 0,
            out0_scale=op.param("out0_scale") or 0,
            signal_type=op.signal_type,
        )

    @classmethod
    def _from_Addition(cls, op: Addition) -> Self:
        return cls._from_operation(op, AddSubMinMaxMode.ADD)

    @classmethod
    def _from_Subtraction(cls, op: Subtraction) -> Self:
        return cls._from_operation(op, AddSubMinMaxMode.SUB)

    @classmethod
    def _from_AddSub(cls, op: AddSub) -> Self:
        mode = AddSubMinMaxMode.ADD if op.is_add else AddSubMinMaxMode.SUB
        return cls._from_operation(op, mode)

    @classmethod
    def _from_Min(cls, op: Min) -> Self:
        return cls._from_operation(op, AddSubMinMaxMode.MIN)

    @classmethod
    def _from_Max(cls, op: Max) -> Self:
        return cls._from_operation(op, AddSubMinMaxMode.MAX)

    def _rewrite_Addition(self) -> "SFG | None":
        return self._specialize(Addition) if self.mode == AddSubMinMaxMode.ADD else None

    def _rewrite_Subtraction(self) -> "SFG | None":
        return (
            self._specialize(Subtraction) if self.mode == AddSubMinMaxMode.SUB else None
        )

    def _constant_propagation(self) -> "SFG | None":
        folded = super()._constant_propagation()
        if folded is not None or not self.is_linear:
            return folded
        return _simplify_add_sub(self, is_add=self.mode == AddSubMinMaxMode.ADD)

    def _negation_propagation(
        self,
        *,
        direction: str = "forward",
        input_indices: set[int] | None = None,
        propagate: bool = False,
    ) -> bool:
        from b_asic._negation import propagate_add_sub  # noqa: PLC0415

        return (
            type(self) is AddSubMinMax
            and self.is_linear
            and propagate_add_sub(
                self,
                is_add=self.mode == AddSubMinMaxMode.ADD,
                direction=direction,
                input_indices=input_indices,
                propagate=propagate,
            )
        )

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        raise NotImplementedError(
            "AddSubMinMax does not support complex-to-real conversion."
        )
