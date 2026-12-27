"""Signal flow graph generators for adaptive filters."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import reduce
from math import isfinite, sqrt
from numbers import Number
from operator import add
from typing import Literal, get_args

from b_asic.comparison_operations import ConstantSemiSelect, GreaterThan, ReplaceZero
from b_asic.core_operations import (
    Absolute,
    ComplexConjugate,
    Constant,
    GivensRotation,
    Hypot,
    Max,
    Multiplication,
    Reciprocal,
    Subtraction,
)
from b_asic.port import OutputPort, SignalSourceProvider
from b_asic.sfg import SFG
from b_asic.sfg_generators._validation import (
    _finite_real,
    _positive_int,
    _validate_choice,
    _validate_data_type,
)
from b_asic.sfg_generators.fft import _fft_ports
from b_asic.special_arithmetic_operations import ConditionalNegation
from b_asic.special_operations import Delay, Input, Output
from b_asic.utility_operations import ComplexToReal

type WeightUpdate = Callable[
    [tuple[OutputPort, ...], tuple[OutputPort, ...], OutputPort, float],
    Sequence[SignalSourceProvider],
]
type LMSMethod = Literal[
    "lms",
    "nlms",
    "leaky",
    "sign_error",
    "sign_data",
    "sign_sign",
    "vss",
    "pnlms",
    "za_lms",
    "lmf",
]


@dataclass(frozen=True)
class _FilterArithmetic:
    """Build split filters from the same recurrence as native complex filters."""

    data_type: Literal["real", "complex", "split"]

    def __post_init__(self) -> None:
        _validate_data_type(self.data_type)

    @property
    def real(self) -> bool:
        return self.data_type == "real"

    def conjugate(self, value: SignalSourceProvider) -> SignalSourceProvider:
        return value if self.real else ComplexConjugate(value)

    def input(self, name: str) -> Input:
        return Input(name=name, real_valued=self.real)

    def output(self, value: SignalSourceProvider, name: str) -> Output:
        return Output(value, name=name, real_valued=self.real)

    def graph(
        self,
        inputs: list[Input],
        outputs: list[Output],
        name: str,
        *,
        take_ownership: bool = True,
    ) -> SFG:
        graph = SFG(inputs, outputs, name=name, _take_ownership=take_ownership)
        return graph.complex_to_real() if self.data_type == "split" else graph

    def scalar_graph(
        self,
        x: Input,
        d: Input,
        y: SignalSourceProvider,
        error: SignalSourceProvider,
        name: str,
    ) -> SFG:
        return self.graph([x, d], [self.output(y, "y"), self.output(error, "e")], name)


def _nonnegative(value: float, label: str) -> None:
    if _finite_real(value, label) < 0:
        raise ValueError(f"{label} must be finite and nonnegative")


def _coefficients(
    taps: int, initial_weights: Sequence[complex] | None, *, real: bool
) -> tuple[complex, ...]:
    _positive_int(taps, "taps")
    coefficients = (0,) * taps if initial_weights is None else tuple(initial_weights)
    if len(coefficients) != taps:
        raise ValueError("initial_weights must contain exactly taps values")
    for value in coefficients:
        if not isinstance(value, Number):
            raise TypeError("initial_weights must contain numbers")
        number = complex(value)
        if not (isfinite(number.real) and isfinite(number.imag)):
            raise ValueError("initial_weights must contain finite values")
        if real and number.imag:
            raise ValueError('initial_weights must be real for data_type="real"')
    return tuple(w.real for w in coefficients) if real else coefficients


def _history(x: Input, length: int) -> list[OutputPort]:
    samples = [x.output(0)]
    for k in range(1, length):
        samples.append(Delay(samples[-1], name=f"x[{k}]").output(0))
    return samples


def _dot(
    left: Sequence[SignalSourceProvider], right: Sequence[SignalSourceProvider]
) -> SignalSourceProvider:
    return reduce(add, (a * b for a, b in zip(left, right, strict=True)))


@dataclass(frozen=True)
class _LMSUpdate:
    """One weight-update rule, independent of the FIR realization."""

    arithmetic: _FilterArithmetic
    method: LMSMethod | WeightUpdate
    step_size: float
    epsilon: float
    leakage: float
    vss_threshold: float
    proportionate_floor: float
    attraction: float

    def __post_init__(self) -> None:
        if not callable(self.method):
            _validate_choice(
                self.method, "update_method", get_args(LMSMethod.__value__)
            )
        if self.sign_update and not self.arithmetic.real:
            raise ValueError('Sign updates require data_type="real"')
        _nonnegative(self.step_size, "step_size")
        _nonnegative(self.leakage, "leakage")
        _nonnegative(self.attraction, "attraction")
        for value, label in (
            (self.epsilon, "epsilon"),
            (self.vss_threshold, "vss_threshold"),
            (self.proportionate_floor, "proportionate_floor"),
        ):
            if _finite_real(value, label) <= 0:
                raise ValueError(f"{label} must be finite and positive")

    @property
    def sign_update(self) -> bool:
        return self.method in ("sign_error", "sign_data", "sign_sign")

    def connect(
        self,
        weights: list[Delay],
        window: Sequence[SignalSourceProvider],
        errors: Sequence[SignalSourceProvider],
        spectrum: list[OutputPort] | None = None,
    ) -> None:
        """Connect the weight delays. The history and errors are oldest first."""
        taps = len(weights)
        if callable(self.method):
            _custom_update(self.method, self.step_size, weights, window, errors)
            return

        gains = None
        if self.method == "pnlms":
            floor = Constant(self.proportionate_floor)
            raw = [
                Max(Absolute(w, real_valued=self.arithmetic.real), floor)
                for w in weights
            ]
            inverse_sum = Reciprocal(reduce(add, raw), real_valued=True)
            gains = [value * inverse_sum for value in raw]

        # Each normalized update sees the energy of its own tap vector.
        # Only the error is scaled before correlation; tap gains commute
        # with the block sum because the weights stay fixed within a block.
        if self.method in ("nlms", "pnlms"):
            powers = [u * self.arithmetic.conjugate(u) for u in window]
            normalized = []
            for i, error in enumerate(errors):
                row = powers[i : i + taps]
                power = reduce(add, row) if gains is None else _dot(gains, row[::-1])
                normalized.append(
                    error * Reciprocal(self.epsilon + power, real_valued=True)
                )
            errors = normalized
        elif self.method in ("vss", "lmf"):
            scaled = []
            for error in errors:
                power = error * self.arithmetic.conjugate(error)
                if self.method == "vss":
                    power = power * Reciprocal(
                        self.vss_threshold + power, real_valued=True
                    )
                scaled.append(error * power)
            errors = scaled

        if spectrum is None:
            gradient = self._time_gradient(window, errors, taps)
        else:
            gradient = [
                self.step_size * g
                for g in self._fft_gradient(window, errors, taps, spectrum)
            ]

        for k, (weight, correction) in enumerate(zip(weights, gradient, strict=True)):
            if gains is not None:
                correction = gains[k] * correction
            # Sum the per-sample corrections, including any regularizer.
            base = weight
            if self.method == "leaky":
                base = (1 - len(errors) * self.step_size * self.leakage) * weight
            elif self.method == "za_lms":
                # A tiny FFT roundoff residual in a zero tap must not
                # turn into a full attraction step on the next block.
                magnitude = Absolute(weight, real_valued=self.arithmetic.real)
                phase = ConstantSemiSelect(
                    0,
                    GreaterThan(magnitude, Constant(self.epsilon)),
                    weight / ReplaceZero(1, magnitude, real_valued=True),
                    constant_on_true=False,
                )
                base = weight - (len(errors) * self.step_size * self.attraction) * phase
            weight.input(0).connect(base + correction)

    def _time_gradient(
        self,
        window: Sequence[SignalSourceProvider],
        errors: Sequence[SignalSourceProvider],
        taps: int,
    ) -> list[SignalSourceProvider]:
        """Use conditional negations for sign updates."""
        if self.method == "sign_sign":
            scaled = [ConditionalNegation(Constant(self.step_size), e) for e in errors]
        elif self.method == "sign_error":
            scaled = errors
            window = [self.step_size * u for u in window]
        else:
            scaled = [self.step_size * e for e in errors]
        if not self.sign_update:
            conjugates = [self.arithmetic.conjugate(u) for u in window]
            return [
                _dot(scaled, conjugates[i : i + len(errors)])
                for i in reversed(range(taps))
            ]
        result = []
        for i in reversed(range(taps)):
            pairs = zip(window[i : i + len(errors)], scaled, strict=True)
            result.append(
                reduce(
                    add,
                    (
                        ConditionalNegation(u, e)
                        if self.method == "sign_error"
                        else ConditionalNegation(e, u)
                        for u, e in pairs
                    ),
                )
            )
        return result

    def _fft_gradient(
        self,
        window: Sequence[SignalSourceProvider],
        errors: Sequence[SignalSourceProvider],
        taps: int,
        spectrum: list[OutputPort],
    ) -> list[SignalSourceProvider]:
        """Apply nonlinearities before, not after, the frequency transform."""
        size = len(spectrum)
        if self.method in ("sign_data", "sign_sign"):
            spectrum = _fft([ConditionalNegation(Constant(1), u) for u in window], size)
        if self.method in ("sign_error", "sign_sign"):
            errors = [ConditionalNegation(Constant(1), e) for e in errors]
        error_fft = _fft([Constant(0)] * (taps - 1) + list(errors), size)
        # A real window has conjugate-symmetric bins, even after a block delay.
        conjugates = (
            [spectrum[0], *spectrum[:0:-1]]
            if self.arithmetic.real
            else [ComplexConjugate(a) for a in spectrum]
        )
        gradient = _ifft_slice(
            [a * b for a, b in zip(conjugates, error_fft, strict=True)],
            0,
            taps,
        )
        if self.arithmetic.real:
            return [ComplexToReal(g).output(0) for g in gradient]
        return gradient


def _custom_update(
    method: WeightUpdate,
    step_size: float,
    weights: list[Delay],
    window: Sequence[SignalSourceProvider],
    errors: Sequence[SignalSourceProvider],
) -> None:
    """Use the same current weight ports for every proposal in a block."""
    taps = len(weights)
    current = tuple(w.source for w in weights)
    proposals = []
    for i, error in enumerate(errors):
        samples = tuple(u.source for u in window[i : i + taps][::-1])
        values = list(method(current, samples, error.source, step_size))
        if len(values) != taps:
            raise ValueError("update_method must return exactly taps signal sources")
        if any(not isinstance(value, SignalSourceProvider) for value in values):
            raise TypeError("update_method must return signal sources")
        proposals.append(values)
    for weight, values in zip(weights, zip(*proposals, strict=True), strict=True):
        # The callback returns next weights, not increments. Count the
        # current weight exactly once in the combined update.
        updated = values[0]
        for proposal in values[1:]:
            updated = updated + (proposal - weight)
        weight.input(0).connect(updated)


def lms(
    taps: int,
    step_size: float = 0.01,
    name: str | None = None,
    *,
    block_size: int = 1,
    delay: int = 0,
    update_method: LMSMethod | WeightUpdate = "lms",
    initial_weights: Sequence[complex] | None = None,
    epsilon: float = 1e-8,
    leakage: float = 0.001,
    vss_threshold: float = 1.0,
    proportionate_floor: float = 0.01,
    attraction: float = 0.001,
    data_type: Literal["real", "complex", "split"] = "real",
) -> SFG:
    r"""
    Generate a sample-wise, delayed, block or delayed block LMS filter.

    With :math:`u_k[n] = x[n-k]`, the outputs are

    .. math::

        y[n] = \sum_{k=0}^{M-1} w_k[n] u_k[n], \qquad e[n] = d[n] - y[n].

    With the default block size, delay and update method, the update is

    .. math::

        w_k[n+1] = w_k[n] + \mu e[n] \overline{u_k[n]}.

    For block size :math:`B` and delay :math:`D`, the weights are fixed
    throughout each block. Block :math:`m` produces the current predictions
    and errors, then adds the sum of the corrections from block :math:`m-D`
    to the weights. The default rule gives

    .. math::

        w_k[m+1] = w_k[m] + \mu \sum_{i=0}^{B-1}
            e[(m-D)B+i] \overline{x[(m-D)B+i-k]}.

    Sample and error histories start at zero. Divide the step size by
    the block size to average rather than sum the corrections.

    Parameters
    ----------
    taps : int
        Positive number of filter coefficients :math:`M`.
    step_size : float, default: 0.01
        Finite, nonnegative step :math:`\mu`. Zero freezes the built-in
        updates. Choose a step appropriate to the input power for convergence.
    name : str, optional
        Graph name. Defaults to ``"Adaptive FIR filter"``.
    block_size : int, default: 1
        Positive number :math:`B` of consecutive samples per iteration.
    delay : int, default: 0
        Extra adaptation delay :math:`D` in whole blocks, not individual samples.
        Only the sample vectors and errors are delayed, not the weights.
    update_method : str or callable, default: "lms"
        Choose ``"lms"``, ``"nlms"``, ``"leaky"``, ``"vss"``, ``"pnlms"``,
        ``"za_lms"``, or ``"lmf"`` for real or complex data. The variants
        ``"sign_error"``, ``"sign_data"``, and ``"sign_sign"`` require real data.
        See :ref:`lms-update-methods` for the equations.

        Alternatively, supply a graph-building callable with signature
        ``update(weights, samples, error, step_size)``. It receives tuples of
        current weight and sample output ports (newest sample first), the
        error output port, and the numeric step size. It must return exactly
        :math:`M` proposed next weights. Called once per position in the block
        during graph construction, it sees the same current weight ports
        each time. The graph sums the changes from the current weights.
    initial_weights : sequence of numbers, optional
        Initial coefficients in newest-to-oldest sample order. Must contain
        exactly :math:`M` finite values. Defaults to all zeros.
    epsilon : float, default: 1e-8
        Positive NLMS/PNLMS regularization or zero-magnitude tolerance for ZA-LMS.
    leakage : float, default: 0.001
        Nonnegative weight decay penalty for ``"leaky"``.
    vss_threshold : float, default: 1
        Positive error power at which ``"vss"`` uses half the maximum step.
    proportionate_floor : float, default: 0.01
        Positive lower bound on tap magnitudes before normalizing PNLMS gains.
    attraction : float, default: 0.001
        Nonnegative :math:`\ell_1` penalty for ``"za_lms"``.
    data_type : {"real", "complex", "split"}, default: "real"
        Use real samples, native complex samples, or complex samples with
        real arithmetic and adjacent ``_real``, ``_imag`` ports for each sample.
        Sign updates require real mode. In real mode the initial weights
        must also be real.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs ``x`` then ``d``; outputs ``y`` then ``e``. For :math:`B>1`,
        groups use ``x[i]``, ``d[i]``, ``y[i]`` and ``e[i]`` with :math:`B` samples
        each, oldest first. Each weight uses a delay ``w[k]`` (a pair in split mode).

    Examples
    --------
    >>> sfg = lms(8, step_size=0.1, update_method="nlms")
    >>> delayed_block = lms(8, block_size=4, delay=1, update_method="leaky")

    A custom update can also use a fixed weight retention factor:

    >>> def leaky_lms(weights, samples, error, step_size):
    ...     return [
    ...         0.999 * w + step_size * error * ComplexConjugate(x)
    ...         for w, x in zip(weights, samples)
    ...     ]
    >>> sfg = lms(4, update_method=leaky_lms, data_type="complex")
    """
    update = _LMSUpdate(
        _FilterArithmetic(data_type),
        update_method,
        step_size,
        epsilon,
        leakage,
        vss_threshold,
        proportionate_floor,
        attraction,
    )
    return _lms_filter(
        taps, block_size, delay, update, name, initial_weights, fft=False
    )


def frequency_domain_lms(
    taps: int,
    block_size: int,
    step_size: float = 0.01,
    name: str | None = None,
    *,
    delay: int = 0,
    update_method: LMSMethod | WeightUpdate = "lms",
    initial_weights: Sequence[complex] | None = None,
    epsilon: float = 1e-8,
    leakage: float = 0.001,
    vss_threshold: float = 1.0,
    proportionate_floor: float = 0.01,
    attraction: float = 0.001,
    data_type: Literal["real", "complex", "split"] = "real",
) -> SFG:
    r"""
    Generate a constrained frequency-domain block LMS filter.

    Let :math:`u_m` contain the previous :math:`M-1` samples followed by the
    :math:`B` samples of block :math:`m`, oldest first. Use a length
    :math:`L=2^{\lceil\log_2(M+B-1)\rceil}` FFT :math:`\mathcal F` with trailing
    zero padding. With :math:`\odot` denoting elementwise multiplication,
    overlap-save convolution gives

    .. math::

        X_m=\mathcal F(u_m),\qquad
        v_m=\mathcal F^{-1}(X_m\odot\mathcal F(w_m)),\qquad
        y_m[i]=v_m[M-1+i],\quad 0\le i<B.

    For the default LMS rule, prepend :math:`M-1` zeros to the error
    :math:`e_m=d_m-y_m` before computing the correlation:

    .. math::

        g_m=\mathcal F^{-1}\left(\overline{X_m}\odot
            \mathcal F([0_{M-1},e_m])\right),\qquad
        w_{m+1}[k]=w_m[k]+\mu g_{m-D}[k],\quad 0\le k<M.

    Keeping only the first :math:`M` gradient entries avoids circular wraparound.
    The result matches :func:`lms` for the same block size, delay and rule.

    Parameters
    ----------
    taps : int
        Positive number of coefficients :math:`M`.
    block_size : int
        Positive number :math:`B` of consecutive samples per iteration.
    step_size : float, default: 0.01
        Nonnegative step :math:`\mu` applied to the summed gradient.
    name : str, optional
        Graph name. Defaults to ``"Frequency-domain LMS"``.
    delay : int, default: 0
        Extra adaptation delay :math:`D` in whole blocks, not individual samples.
        Only the sample vectors and errors are delayed, not the weights.
    update_method : str or callable, default: "lms"
        Any :ref:`LMS update rule <lms-update-methods>` or :func:`lms` callback.
        Sum per-sample corrections using the same weights throughout the
        block. A callback is called once per sample during graph construction.
    initial_weights : sequence of numbers, optional
        Newest tap first. Defaults to zero.
    epsilon : float, default: 1e-8
        Positive NLMS/PNLMS regularization or zero-magnitude tolerance for ZA-LMS.
    leakage : float, default: 0.001
        Nonnegative weight decay penalty for ``"leaky"``.
    vss_threshold : float, default: 1
        Positive error power at which ``"vss"`` uses half the maximum step.
    proportionate_floor : float, default: 0.01
        Positive lower bound on tap magnitudes before normalizing PNLMS gains.
    attraction : float, default: 0.001
        Nonnegative :math:`\ell_1` penalty for ``"za_lms"``.
    data_type : {"real", "complex", "split"}, default: "real"
        Use real samples, native complex samples, or complex samples with
        real arithmetic and adjacent ``_real``, ``_imag`` ports for each sample.
        Sign updates require real mode. In real mode the initial weights
        must also be real.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs ``x[i]`` then ``d[i]``; outputs ``y[i]`` then ``e[i]``.
        Each group contains :math:`B` samples, oldest first.

    Notes
    -----
    In real mode only the internal spectra are complex. Inverse transforms
    return real predictions and weight corrections.
    """
    update = _LMSUpdate(
        _FilterArithmetic(data_type),
        update_method,
        step_size,
        epsilon,
        leakage,
        vss_threshold,
        proportionate_floor,
        attraction,
    )
    return _lms_filter(taps, block_size, delay, update, name, initial_weights, fft=True)


def _fft(values: Sequence[SignalSourceProvider], size: int) -> list[OutputPort]:
    ports = [v.source for v in values]
    if len(ports) < size:
        ports.extend([Constant(0).output(0)] * (size - len(ports)))
    return _fft_ports(ports)


def _ifft_slice(
    values: list[SignalSourceProvider], start: int, count: int
) -> list[SignalSourceProvider]:
    # Reversing frequency indices modulo N turns the forward FFT into N * IFFT.
    transformed = _fft([values[0], *values[:0:-1]], len(values))
    return [(1 / len(values)) * v for v in transformed[start : start + count]]


def _delay_blocks(source: SignalSourceProvider, delay: int, label: str) -> OutputPort:
    for stage in range(delay):
        source = Delay(source, name=f"{label}[{stage + 1}]")
    return source.source


def _lms_filter(
    taps: int,
    block_size: int,
    delay: int,
    update: _LMSUpdate,
    name: str | None,
    initial_weights: Sequence[complex] | None,
    *,
    fft: bool,
) -> SFG:
    _positive_int(block_size, "block_size")
    if isinstance(delay, bool) or not isinstance(delay, int):
        raise TypeError("delay must be an integer")
    if delay < 0:
        raise ValueError("delay must be nonnegative")
    arithmetic = update.arithmetic
    coefficients = _coefficients(taps, initial_weights, real=arithmetic.real)
    scalar = block_size == 1 and not fft

    def port_name(label: str, i: int) -> str:
        return label if scalar else f"{label}[{i}]"

    x = [arithmetic.input(port_name("x", i)) for i in range(block_size)]
    d = [arithmetic.input(port_name("d", i)) for i in range(block_size)]
    weights = [
        Delay(initial_value=v, name=f"w[{k}]") for k, v in enumerate(coefficients)
    ]
    # Each delay shifts a lane by a whole block. Extend the same history
    # for the update rather than delaying every overlapping tap vector.
    newest: list[SignalSourceProvider] = list(reversed(x))
    history_name = "x" if scalar else "history"
    for k in range(taps - 1):
        newest.append(Delay(newest[k], name=f"{history_name}[{k + 1}]"))
    window = newest[::-1]
    spectrum = None
    if fft:
        size = 1 << (len(window) - 1).bit_length()
        spectrum = _fft(window, size)
        coefficients_fft = _fft(weights, size)
        y = _ifft_slice(
            [a * b for a, b in zip(spectrum, coefficients_fft, strict=True)],
            taps - 1,
            block_size,
        )
        if arithmetic.real:
            y = [ComplexToReal(value).output(0) for value in y]
    elif scalar:
        products = [
            Multiplication(w, u, name=f"tap[{k}]")
            for k, (w, u) in enumerate(zip(weights, newest, strict=True))
        ]
        y = [reduce(add, products)]
    else:
        y = [_dot(weights, window[i : i + taps][::-1]) for i in range(block_size)]
    errors = [
        Subtraction(target, value, name=port_name("error", i))
        for i, (target, value) in enumerate(zip(d, y, strict=True))
    ]
    update_errors = [
        _delay_blocks(e, delay, port_name("e", i)) for i, e in enumerate(errors)
    ]
    if delay:
        # FFT correlation reuses the saved input spectrum. Normalization,
        # sign-data rules and callbacks also need the aligned time samples.
        if (
            not fft
            or callable(update.method)
            or update.method in ("nlms", "pnlms", "sign_data", "sign_sign")
        ):
            for k in range(taps - 1, taps - 1 + delay * block_size):
                newest.append(Delay(newest[k], name=f"{history_name}[{k + 1}]"))
            window = newest[delay * block_size :][::-1]
        if (
            spectrum is not None
            and not callable(update.method)
            and update.method not in ("sign_data", "sign_sign")
        ):
            spectrum = [
                _delay_blocks(v, delay, f"X[{i}]") for i, v in enumerate(spectrum)
            ]
    update.connect(weights, window, update_errors, spectrum)
    outputs = [arithmetic.output(v, port_name("y", i)) for i, v in enumerate(y)]
    outputs.extend(
        arithmetic.output(v, port_name("e", i)) for i, v in enumerate(errors)
    )
    default_name = "Frequency-domain LMS" if fft else "Adaptive FIR filter"
    return arithmetic.graph(
        x + d,
        outputs,
        name=default_name if name is None else name,
        take_ownership=not callable(update.method),
    )


def _check_rls(forgetting_factor: float, delta: float) -> None:
    if not 0 < _finite_real(forgetting_factor, "forgetting_factor") <= 1:
        raise ValueError("forgetting_factor must be in (0, 1]")
    if _finite_real(delta, "delta") <= 0:
        raise ValueError("delta must be finite and positive")


def rls(
    taps: int,
    forgetting_factor: float = 0.99,
    name: str | None = None,
    *,
    delta: float = 1.0,
    initial_weights: Sequence[complex] | None = None,
    data_type: Literal["real", "complex", "split"] = "real",
) -> SFG:
    r"""
    Generate a recursive least-squares FIR filter for real or complex data.

    For the newest-first sample vector :math:`u`, predict :math:`y=u^T w` and
    form the a priori error :math:`e=d-y`. Update the weights and inverse
    covariance by

    .. math::

        v=P\overline{u},\qquad g=\frac{v}{\lambda+u^T v},\qquad
        w^+=w+g e,\qquad P^+=\frac{P-gv^H}{\lambda}.

    Only the upper triangle of the Hermitian matrix :math:`P` is stored.

    Parameters
    ----------
    taps : int
        Positive number of coefficients :math:`M`.
    forgetting_factor : float, default: 0.99
        Exponential weighting factor :math:`0<\lambda\le 1`. One retains all data.
    name : str, optional
        Graph name. Defaults to ``"RLS"``.
    delta : float, default: 1
        Positive regularization. The initial inverse covariance is :math:`I/\delta`.
    initial_weights : sequence of numbers, optional
        Prior coefficients, newest tap first. Defaults to zero.
    data_type : {"real", "complex", "split"}, default: "real"
        Use real samples, native complex samples, or complex samples with
        real arithmetic and adjacent ``_real``, ``_imag`` ports for each sample.
        Initial weights must be real in real mode.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs ``x`` then ``d``; outputs prediction ``y`` and a priori error ``e``.
    """
    _check_rls(forgetting_factor, delta)
    arithmetic = _FilterArithmetic(data_type)
    coefficients = _coefficients(taps, initial_weights, real=arithmetic.real)
    x, d = arithmetic.input("x"), arithmetic.input("d")
    u = _history(x, taps)
    weights = [
        Delay(initial_value=v, name=f"w[{i}]") for i, v in enumerate(coefficients)
    ]
    y = _dot(weights, u)
    error = d - y
    covariance = {
        (i, j): Delay(initial_value=1 / delta if i == j else 0, name=f"P[{i},{j}]")
        for i in range(taps)
        for j in range(i, taps)
    }
    conjugates = [arithmetic.conjugate(v) for v in u]
    v = []
    for i in range(taps):
        row = [
            arithmetic.conjugate(covariance[j, i]) if j < i else covariance[i, j]
            for j in range(taps)
        ]
        v.append(_dot(row, conjugates))
    scale = Reciprocal(forgetting_factor + _dot(u, v), real_valued=True)
    gain = [scale * value for value in v]
    for w, g in zip(weights, gain, strict=True):
        w.input(0).connect(w + g * error)
    vh = [arithmetic.conjugate(value) for value in v]
    for (i, j), p in covariance.items():
        p.input(0).connect((1 / forgetting_factor) * (p - gain[i] * vh[j]))
    return arithmetic.scalar_graph(x, d, y, error, "RLS" if name is None else name)


def qrd_rls(
    taps: int,
    forgetting_factor: float = 0.99,
    name: str | None = None,
    *,
    delta: float = 1.0,
    initial_weights: Sequence[complex] | None = None,
    data_type: Literal["real", "complex", "split"] = "real",
) -> SFG:
    r"""
    Generate a square-root RLS filter using incremental QR decomposition.

    Each sample appends the row :math:`[u^T, d]` to the stored upper
    triangular factor and transformed target scaled by :math:`\sqrt{\lambda}`.
    Givens rotations eliminate the appended row. Back substitution on the
    previous factor gives the same a priori prediction as :func:`rls`.

    Parameters
    ----------
    taps : int
        Positive number of coefficients :math:`M`.
    forgetting_factor : float, default: 0.99
        Exponential weighting factor :math:`0<\lambda\le 1`.
    name : str, optional
        Graph name. Defaults to ``"QRD-RLS"``.
    delta : float, default: 1
        Regularization. The initial triangular factor is :math:`\sqrt{\delta} I`.
    initial_weights : sequence of numbers, optional
        Prior coefficients, newest tap first. Defaults to zero.
    data_type : {"real", "complex", "split"}, default: "real"
        Use real samples, native complex samples, or complex samples with
        real arithmetic and adjacent ``_real``, ``_imag`` ports for each sample.
        Real mode requires real initial weights and uses Givens rotations.
        Both complex modes use unitary rotations.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs ``x`` then ``d``; outputs prediction ``y`` and a priori error ``e``.
    """
    _check_rls(forgetting_factor, delta)
    arithmetic = _FilterArithmetic(data_type)
    real = arithmetic.real
    coefficients = _coefficients(taps, initial_weights, real=real)
    x, d = arithmetic.input("x"), arithmetic.input("d")
    samples = _history(x, taps)
    row: list[SignalSourceProvider] = [*samples, d]
    root = sqrt(delta)
    scale = sqrt(forgetting_factor)
    # The last column stores the transformed desired response.
    factor = {}
    for i, w in enumerate(coefficients):
        for j in range(i, taps):
            factor[i, j] = Delay(
                initial_value=root if i == j else 0, name=f"R[{i},{j}]"
            )
        factor[i, taps] = Delay(initial_value=root * w, name=f"z[{i}]")
        a, b = scale * factor[i, i], row[i]
        radius = Hypot(a, b if real else Absolute(b))
        factor[i, i].input(0).connect(radius)
        inv = Reciprocal(radius, real_valued=True)
        c, s = a * inv, b * inv
        conjugate_s = None if real else ComplexConjugate(s)
        for j in range(i + 1, taps + 1):
            previous = scale * factor[i, j]
            if conjugate_s is None:
                updated, row[j] = GivensRotation(previous, row[j], c, s).outputs
            else:
                updated = c * previous + conjugate_s * row[j]
                row[j] = c * row[j] - s * previous
            factor[i, j].input(0).connect(updated)

    weights: dict[int, SignalSourceProvider] = {}
    for i in reversed(range(taps)):
        rhs = factor[i, taps]
        for j in range(i + 1, taps):
            rhs = rhs - factor[i, j] * weights[j]
        weights[i] = rhs / factor[i, i]
    y = _dot([weights[i] for i in range(taps)], samples)
    return arithmetic.scalar_graph(x, d, y, d - y, "QRD-RLS" if name is None else name)


def _predictor(
    target: SignalSourceProvider,
    sample: SignalSourceProvider,
    gain: SignalSourceProvider,
    name: str,
) -> SignalSourceProvider:
    """Return a lattice prediction error and adapt its reflection coefficient."""
    coefficient = Delay(name=name)
    residual = target - coefficient * sample
    coefficient.input(0).connect(coefficient + gain * residual)
    return residual


def _ladder(
    prediction: SignalSourceProvider | None,
    target: Input,
    backward: SignalSourceProvider,
    gain: SignalSourceProvider,
    index: int,
) -> tuple[SignalSourceProvider, SignalSourceProvider]:
    """Accumulate the prediction independently of the current target."""
    weight = Delay(name=f"w[{index}]")
    term = weight * backward
    prediction = term if prediction is None else prediction + term
    error = target - prediction
    weight.input(0).connect(weight + gain * error)
    return prediction, error


def lattice_lms(
    taps: int,
    step_size: float = 0.01,
    name: str | None = None,
    *,
    reflection_step_size: float | None = None,
    data_type: Literal["real", "complex", "split"] = "real",
) -> SFG:
    """
    Generate an unnormalized gradient adaptive lattice with an LMS ladder.

    Start with :math:`f_0[n]=b_0[n]=x[n]`. Each of the :math:`M-1`
    lattice stages predicts the forward error from the previous backward
    error and vice versa, using separate LMS reflection coefficients.
    Each ladder section predicts the remaining desired signal from
    :math:`b_k[n]` and updates its coefficient with its own residual.
    All coefficients and delay states start at zero.

    Parameters
    ----------
    taps : int
        Number :math:`M` of ladder coefficients, including the direct input.
    step_size : float, default: 0.01
        Nonnegative ladder adaptation step.
    name : str, optional
        Graph name. Defaults to ``"Lattice LMS"``.
    reflection_step_size : float, optional
        Nonnegative reflection adaptation step. Defaults to ``step_size``.
    data_type : {"real", "complex", "split"}, default: "real"
        Use real samples, native complex samples, or complex samples with
        real arithmetic and adjacent ``_real``, ``_imag`` ports for each sample.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs ``x`` then ``d``; outputs prediction ``y`` and a priori error ``e``.
    """
    _positive_int(taps, "taps")
    _nonnegative(step_size, "step_size")
    mu = step_size if reflection_step_size is None else reflection_step_size
    _nonnegative(mu, "reflection_step_size")
    arithmetic = _FilterArithmetic(data_type)
    x, d = arithmetic.input("x"), arithmetic.input("d")
    forward = backward = x
    prediction = None
    for i in range(taps):
        prediction, error = _ladder(
            prediction, d, backward, step_size * arithmetic.conjugate(backward), i
        )
        if i < taps - 1:
            previous = Delay(backward, name=f"b[{i}]")
            backward = _predictor(
                previous, forward, mu * arithmetic.conjugate(forward), f"kb[{i}]"
            )
            # The last ladder section needs only the backward error.
            if i < taps - 2:
                forward = _predictor(
                    forward, previous, mu * arithmetic.conjugate(previous), f"kf[{i}]"
                )
    return arithmetic.scalar_graph(
        x, d, prediction, error, "Lattice LMS" if name is None else name
    )


def lattice_rls(
    taps: int,
    forgetting_factor: float = 0.99,
    name: str | None = None,
    *,
    delta: float = 1.0,
    data_type: Literal["real", "complex", "split"] = "real",
) -> SFG:
    r"""
    Generate an order-recursive least-squares lattice with a prediction ladder.

    Use a priori forward, backward and ladder errors. A conversion factor
    at each stage accounts for projecting the current sample onto earlier
    taps. The number of operations and delays grows as :math:`O(M)`.
    The zero-weight prior has diagonal information matrix entries
    :math:`\delta\lambda^{-k}` for zero-based tap :math:`k`. This accounts
    for the time shift between adjacent stages. At unit forgetting factor
    the prior is identical to that of :func:`rls`.

    Parameters
    ----------
    taps : int
        Number :math:`M` of ladder coefficients, including the direct input.
    forgetting_factor : float, default: 0.99
        Exponential weighting factor :math:`0<\lambda\le 1`.
    name : str, optional
        Graph name. Defaults to ``"Lattice RLS"``.
    delta : float, default: 1
        Positive initial forward prediction energy.
    data_type : {"real", "complex", "split"}, default: "real"
        Use real samples, native complex samples, or complex samples with
        real arithmetic and adjacent ``_real``, ``_imag`` ports for each sample.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs ``x`` then ``d``; outputs prediction ``y`` and a priori error ``e``.
    """
    _positive_int(taps, "taps")
    _check_rls(forgetting_factor, delta)
    arithmetic = _FilterArithmetic(data_type)
    x, d = arithmetic.input("x"), arithmetic.input("d")
    forward = backward = x
    prediction = None
    gamma = Constant(1)
    for i in range(taps):
        energy = Delay(initial_value=delta / forgetting_factor**i, name=f"B[{i}]")
        prior = forgetting_factor * energy
        scaled_b = gamma * arithmetic.conjugate(backward)
        updated = prior + scaled_b * backward
        energy.input(0).connect(updated)
        inv = Reciprocal(updated, real_valued=True)
        prediction, error = _ladder(prediction, d, backward, scaled_b * inv, i)
        if i < taps - 1:
            # Both predictions condition on the intervening samples, so use
            # the previous sample's conversion factor and backward energy.
            previous = Delay(backward, name=f"b[{i}]")
            old_gamma = (
                Delay(gamma, initial_value=1, name=f"gamma[{i}]") if i else gamma
            )
            f_energy = Delay(initial_value=delta, name=f"F[{i}]")
            scaled_f = old_gamma * arithmetic.conjugate(forward)
            new_f_energy = forgetting_factor * f_energy + scaled_f * forward
            f_energy.input(0).connect(new_f_energy)
            backward = _predictor(
                previous, forward, scaled_f / new_f_energy, f"kb[{i}]"
            )
            if i < taps - 2:
                forward = _predictor(
                    forward,
                    previous,
                    old_gamma * arithmetic.conjugate(previous) / energy,
                    f"kf[{i}]",
                )
            gamma = gamma * prior * inv
    return arithmetic.scalar_graph(
        x, d, prediction, error, "Lattice RLS" if name is None else name
    )
