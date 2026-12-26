"""
Discrete-time controllers, compensators, and state observers.

All interfaces and coefficients are real-valued. PID-family controllers and
lead-lag compensators contain unit delays and advance once per simulated sample.
State-feedback and observer kernels have explicit state ports and no hidden state.
"""

from collections.abc import Sequence
from typing import Literal

from b_asic.core_operations import (
    Addition,
    Constant,
    ConstantMultiplication,
    Max,
    Min,
    Multiplication,
    Subtraction,
)
from b_asic.port import SignalSourceProvider
from b_asic.sfg import SFG
from b_asic.sfg_generators._validation import (
    _finite_real,
    _positive_int,
    _validate_choice,
)
from b_asic.special_operations import Delay, Input, MemoryRead, MemoryWrite, Output


def pid_controller(
    kp: float = 1.0,
    ki: float = 0.0,
    kd: float = 0.0,
    name: str | None = None,
    *,
    sample_time: float = 1.0,
    integrator: Literal[
        "forward_euler", "backward_euler", "trapezoidal"
    ] = "backward_euler",
    derivative_filter: float = 0.0,
    derivative_on_measurement: bool = True,
    setpoint_weight: float = 1.0,
    output_limits: tuple[float | None, float | None] | None = None,
    anti_windup_gain: float = 0.0,
    initial_integral: float = 0.0,
) -> SFG:
    r"""
    Generate a parallel discrete PID regulator with two-degree-of-freedom weighting.

    Let :math:`e_k=r_k-y_k`, :math:`\beta` be the setpoint weight and
    :math:`\tilde e_k` the error selected by the integrator. Each step computes

    .. math::

        \begin{aligned}
        I_k &= I_{k-1}+K_i T_s\tilde e_k
               +K_{\mathrm{aw}}T_s(u_{k-1}-v_{k-1}),\\
        D_k &= \frac{T_f D_{k-1}+K_d(d_k-d_{k-1})}{T_f+T_s},\\
        v_k &= K_p(\beta r_k-y_k)+I_k+D_k,\qquad
        u_k = \operatorname{clip}(v_k).
        \end{aligned}

    Without output limits :math:`u_k=v_k`. The integral includes the
    current increment; back-calculation uses the previous tracking error.

    Parameters
    ----------
    kp, ki, kd : float, default: 1, 0, 0
        Finite parallel gains :math:`K_p,K_i,K_d`. The graph scales the
        continuous-time integral and derivative gains by the sample period.
        Negative gains are allowed.
    name : str, optional
        Graph name. Defaults to ``"PID controller"``.
    sample_time : float, default: 1
        Positive sample period :math:`T_s`.
    integrator : {"forward_euler", "backward_euler", "trapezoidal"}
        Use :math:`\tilde e_k=e_{k-1}`, :math:`\tilde e_k=e_k` (default) or
        :math:`\tilde e_k=(e_k+e_{k-1})/2`, respectively. Set :math:`e_{-1}=0`.
    derivative_filter : float, default: 0
        Nonnegative time constant :math:`T_f`. A zero value gives an
        unfiltered backward difference.
    derivative_on_measurement : bool, default: True
        Use :math:`d_k=-y_k` to avoid derivative kick on a setpoint change.
        Otherwise use :math:`d_k=e_k`. The initial values :math:`d_{-1}=D_{-1}=0`
        can cause a transient for nonzero initial measurement.
    setpoint_weight : float, default: 1
        Finite proportional setpoint weight :math:`\beta`. The integral uses
        :math:`r_k-y_k`.
    output_limits : tuple[float or None, float or None], optional
        Lower/upper output limits. ``None`` disables the corresponding bound.
        Finite supplied bounds must satisfy :math:`u_{\min}<u_{\max}`.
    anti_windup_gain : float, default: 0
        Back-calculation gain :math:`K_{\mathrm{aw}}\ge 0`. A nonzero gain
        requires :math:`K_i\ne 0` and at least one output limit. The tracking
        error starts at zero.
    initial_integral : float, default: 0
        Initial integral contribution, in output units. With :math:`K_i=0` it acts as
        a constant bias and creates no integrator delay.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs are setpoint ``r`` then measurement ``y``. The output is command ``u``.

    Notes
    -----
    Disabled integral and derivative terms introduce no delays. Use
    :class:`~b_asic.simulation.Simulation` or retain the delay map between
    successive calls to ``evaluate_outputs``.
    """
    kp, ki, kd = (
        _finite_real(value, label)
        for value, label in ((kp, "kp"), (ki, "ki"), (kd, "kd"))
    )
    Ts = _positive(sample_time, "sample_time")
    Tf = _nonnegative(derivative_filter, "derivative_filter")
    weight = _finite_real(setpoint_weight, "setpoint_weight")
    Kaw = _nonnegative(anti_windup_gain, "anti_windup_gain")
    initial_integral = _finite_real(initial_integral, "initial_integral")
    _validate_choice(
        integrator, "integrator", ("forward_euler", "backward_euler", "trapezoidal")
    )
    lower, upper = _limits(output_limits)
    if Kaw and (ki == 0 or (lower is None and upper is None)):
        raise ValueError("anti_windup_gain requires nonzero ki and an output limit")

    reference, measurement = (
        Input(name="r", real_valued=True),
        Input(name="y", real_valued=True),
    )
    error = (
        Subtraction(reference, measurement, name="error")
        if ki or (kd and not derivative_on_measurement)
        else None
    )
    proportional = ConstantMultiplication(
        kp,
        Subtraction(ConstantMultiplication(weight, reference), measurement),
        name="proportional",
    )
    raw: SignalSourceProvider = proportional
    tracking = Delay(name="anti_windup_state") if Kaw else None
    if ki:
        assert error is not None
        integral_state = Delay(initial_value=initial_integral, name="integral_state")
        integral_error: SignalSourceProvider = error
        if integrator != "backward_euler":
            previous_error = Delay(error, name="previous_error")
            integral_error = (
                previous_error
                if integrator == "forward_euler"
                else ConstantMultiplication(0.5, Addition(error, previous_error))
            )
        increment = ConstantMultiplication(
            ki * Ts, integral_error, name="integral_increment"
        )
        if tracking is not None:
            increment = Addition(increment, ConstantMultiplication(Kaw * Ts, tracking))
        integral = Addition(integral_state, increment, name="integral")
        integral_state.input(0).connect(integral)
        raw = Addition(raw, integral)
    elif initial_integral:
        raw = Addition(raw, Constant(initial_integral))

    if kd:
        if derivative_on_measurement:
            derivative_input = ConstantMultiplication(-1, measurement)
        else:
            assert error is not None
            derivative_input = error
        difference = Subtraction(
            derivative_input, Delay(derivative_input, name="previous_derivative_input")
        )
        derivative = ConstantMultiplication(
            kd / (Tf + Ts), difference, name="derivative_difference"
        )
        if Tf:
            derivative_state = Delay(name="derivative_state")
            derivative = Addition(
                derivative,
                ConstantMultiplication(Tf / (Tf + Ts), derivative_state),
                name="derivative",
            )
            derivative_state.input(0).connect(derivative)
        raw = Addition(raw, derivative)
    command = _clip(raw, lower, upper)
    if tracking is not None:
        tracking.input(0).connect(Subtraction(command, raw, name="tracking_error"))
    return SFG(
        [reference, measurement],
        [Output(command, name="u", real_valued=True)],
        name="PID controller" if name is None else name,
        _take_ownership=True,
    )


def pi_controller(
    kp: float = 1.0,
    ki: float = 1.0,
    name: str | None = None,
    *,
    sample_time: float = 1.0,
    integrator: Literal[
        "forward_euler", "backward_euler", "trapezoidal"
    ] = "backward_euler",
    setpoint_weight: float = 1.0,
    output_limits: tuple[float | None, float | None] | None = None,
    anti_windup_gain: float = 0.0,
    initial_integral: float = 0.0,
) -> SFG:
    r"""
    Generate a PI regulator.

    With the default backward Euler integrator and no output limits,

    .. math::

        I_k=I_{k-1}+K_i T_s(r_k-y_k),\qquad
        u_k=K_p(\beta r_k-y_k)+I_k.

    This is :func:`pid_controller` with :math:`K_d=0`. Other integrators,
    output limits and back-calculation follow the same conventions.

    Parameters
    ----------
    kp, ki : float, default: 1, 1
        Finite parallel proportional and integral gains.
    name : str, optional
        Graph name. Defaults to ``"PI controller"``.
    sample_time : float, default: 1
        Positive sample period :math:`T_s`.
    integrator : {"forward_euler", "backward_euler", "trapezoidal"}
        Integral discretization; defaults to backward Euler.
    setpoint_weight : float, default: 1
        Proportional setpoint weight :math:`\beta`.
    output_limits : tuple[float or None, float or None], optional
        Lower/upper command bounds; ``None`` disables a bound.
    anti_windup_gain : float, default: 0
        Delayed back-calculation gain; see :func:`pid_controller` for its recurrence.
    initial_integral : float, default: 0
        Initial integral contribution in output units.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs are setpoint ``r`` then measurement ``y``. The output is command ``u``.

    Notes
    -----
    The graph stores the integral state in an internal delay when :math:`K_i\ne 0`.
    """
    return pid_controller(
        kp,
        ki,
        sample_time=sample_time,
        integrator=integrator,
        setpoint_weight=setpoint_weight,
        output_limits=output_limits,
        anti_windup_gain=anti_windup_gain,
        initial_integral=initial_integral,
        name="PI controller" if name is None else name,
    )


def pd_controller(
    kp: float = 1.0,
    kd: float = 1.0,
    name: str | None = None,
    *,
    sample_time: float = 1.0,
    derivative_filter: float = 0.0,
    derivative_on_measurement: bool = True,
    setpoint_weight: float = 1.0,
    output_limits: tuple[float | None, float | None] | None = None,
) -> SFG:
    r"""
    Generate a PD regulator.

    For derivative input :math:`d_k` and filter time constant :math:`T_f`,

    .. math::

        D_k=\frac{T_fD_{k-1}+K_d(d_k-d_{k-1})}{T_f+T_s},\qquad
        u_k=\operatorname{clip}\bigl(K_p(\beta r_k-y_k)+D_k\bigr).

    This is :func:`pid_controller` with :math:`K_i=0`. Without output limits,
    clipping leaves the command unchanged.

    Parameters
    ----------
    kp, kd : float, default: 1, 1
        Finite parallel proportional and derivative gains.
    name : str, optional
        Graph name. Defaults to ``"PD controller"``.
    sample_time : float, default: 1
        Positive sample period :math:`T_s`.
    derivative_filter : float, default: 0
        Nonnegative filter time constant; see :func:`pid_controller` for its recurrence.
    derivative_on_measurement : bool, default: True
        Differentiate :math:`-y_k` instead of :math:`r_k-y_k`.
    setpoint_weight : float, default: 1
        Proportional setpoint weight :math:`\beta`.
    output_limits : tuple[float or None, float or None], optional
        Lower/upper command bounds; ``None`` disables a bound.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs are setpoint ``r`` then measurement ``y``. The output is command ``u``.

    Notes
    -----
    The derivative history starts at zero.
    """
    return pid_controller(
        kp,
        kd=kd,
        sample_time=sample_time,
        derivative_filter=derivative_filter,
        derivative_on_measurement=derivative_on_measurement,
        setpoint_weight=setpoint_weight,
        output_limits=output_limits,
        name="PD controller" if name is None else name,
    )


def lead_lag_controller(
    gain: float = 1.0,
    zero_time_constant: float = 1.0,
    pole_time_constant: float = 1.0,
    name: str | None = None,
    *,
    sample_time: float = 1.0,
    method: Literal["bilinear", "backward_euler"] = "bilinear",
) -> SFG:
    r"""
    Generate a discrete lead-lag compensator.

    Discretize the continuous compensator and apply the recurrence

    .. math::

        H(s)=K\frac{1+T_zs}{1+T_ps},\qquad
        H(z)=\frac{b_0+b_1z^{-1}}{1+a_1z^{-1}},\qquad
        u_k=b_0 e_k+b_1 e_{k-1}-a_1 u_{k-1}.

    For the bilinear method the coefficients are

    .. math::

        (b_0,b_1,a_1)=\frac{(K(T_s+2T_z),K(T_s-2T_z),T_s-2T_p)}{T_s+2T_p}.

    For backward Euler they are

    .. math::

        (b_0,b_1,a_1)=\frac{(K(T_s+T_z),-KT_z,-T_p)}{T_s+T_p}.

    Parameters
    ----------
    gain : float, default: 1
        Finite DC gain :math:`K`.
    zero_time_constant : float, default: 1
        Nonnegative :math:`T_z`. Zero gives a first-order low-pass compensator.
    pole_time_constant : float, default: 1
        Positive :math:`T_p`. Use :math:`T_z>T_p` for lead or :math:`T_z<T_p` for lag.
    name : str, optional
        Graph name. Defaults to ``"Lead-lag controller"``.
    sample_time : float, default: 1
        Positive sample period :math:`T_s`.
    method : {"bilinear", "backward_euler"}, default: "bilinear"
        Substitute :math:`s=2(1-z^{-1})/(T_s(1+z^{-1}))` or
        :math:`s=(1-z^{-1})/T_s`, respectively.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        One error input ``e`` and one command output ``u``. Both histories start at zero.
    """
    gain = _finite_real(gain, "gain")
    Tz = _nonnegative(zero_time_constant, "zero_time_constant")
    Tp = _positive(pole_time_constant, "pole_time_constant")
    Ts = _positive(sample_time, "sample_time")
    _validate_choice(method, "method", ("bilinear", "backward_euler"))
    if method == "bilinear":
        denominator = Ts + 2 * Tp
        b0, b1, a1 = (
            gain * (Ts + 2 * Tz) / denominator,
            gain * (Ts - 2 * Tz) / denominator,
            (Ts - 2 * Tp) / denominator,
        )
    else:
        denominator = Ts + Tp
        b0, b1, a1 = (
            gain * (Ts + Tz) / denominator,
            -gain * Tz / denominator,
            -Tp / denominator,
        )
    error = Input(name="e", real_valued=True)
    previous_output = Delay(name="previous_output")
    result = Subtraction(
        Addition(
            ConstantMultiplication(b0, error, name="b0"),
            ConstantMultiplication(b1, Delay(error, name="previous_input"), name="b1"),
        ),
        ConstantMultiplication(a1, previous_output, name="a1"),
    )
    previous_output.input(0).connect(result)
    return SFG(
        [error],
        [Output(result, name="u", real_valued=True)],
        name="Lead-lag controller" if name is None else name,
        _take_ownership=True,
    )


def state_feedback_controller(
    N: int,
    M: int | None = None,
    name: str | None = None,
    *,
    reference: bool = True,
    mem: bool = False,
) -> SFG:
    r"""
    Generate full-state feedback.

    Given a runtime gain matrix :math:`K\in\mathbb R^{M\times N}`, compute

    .. math::

        u=r-Kx,\qquad u_i=r_i-\sum_{j=0}^{N-1}K_{ij}x_j.

    With ``reference=False``, the graph uses :math:`r=0`.

    Parameters
    ----------
    N : int
        Positive state dimension.
    M : int, optional
        Positive control-output dimension. Defaults to :math:`N`.
    name : str, optional
        Graph name. Defaults to ``"State-feedback controller"``.
    reference : bool, default: True
        Include an :math:`M`-element feedforward command :math:`r`. Apply a reference
        prefilter externally to express the command in control-output units.
    mem : bool, default: False
        Use named memory groups instead of Input/Output. Each group starts at zero.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs are ``x`` (:math:`N`), ``K`` (:math:`M\times N`, row-major) and
        optionally ``r`` (:math:`M`). Output ``u`` contains :math:`M` commands
        in index order.

    Notes
    -----
    The graph has no delays. Design :math:`K` externally, for example by
    pole placement or linear-quadratic regulation.
    """
    _positive_int(N, "N")
    M = N if M is None else M
    _positive_int(M, "M")
    interface = _ControlInterface(mem)
    state = interface.vector("x", N)
    gain = interface.matrix("K", M, N)
    command = interface.vector("r", M) if reference else [Constant(0) for _ in range(M)]
    feedback = _matvec(gain, state)
    result = [Subtraction(r, kx) for r, kx in zip(command, feedback, strict=True)]
    return interface.graph(
        [("u", result)], "State-feedback controller" if name is None else name
    )


def luenberger_observer(
    N: int,
    M: int | None = None,
    U: int = 1,
    name: str | None = None,
    *,
    mem: bool = False,
) -> SFG:
    r"""
    Generate a discrete Luenberger predictor-observer step.

    For a discrete plant with no direct feedthrough and observer gain :math:`L`,

    .. math::

        \hat y_k=C\hat x_k,\qquad
        \hat x_{k+1}=A\hat x_k+B u_k+L(y_k-\hat y_k).

    Parameters
    ----------
    N : int
        Positive state dimension.
    M : int, optional
        Positive measurement dimension. Defaults to :math:`N`.
    U : int, default: 1
        Positive plant-input dimension.
    name : str, optional
        Graph name. Defaults to ``"Luenberger observer"``.
    mem : bool, default: False
        Use named memory groups, each starting at address zero.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs are ``x_hat`` (:math:`N`), ``A`` (:math:`N\times N`), ``B``
        (:math:`N\times U`), ``C`` (:math:`M\times N`), ``L`` (:math:`N\times M`),
        ``u`` (:math:`U`) and ``y`` (:math:`M`), in that order. Outputs are
        ``x_hat_next`` (:math:`N`) then ``y_hat`` (:math:`M`). Matrices are
        row-major and vectors are in index order.

    Notes
    -----
    All matrices are runtime inputs. Store ``x_hat_next`` externally for
    the next step. The output ``y_hat`` uses the current estimate, not the
    updated one.
    """
    _positive_int(N, "N")
    M = N if M is None else M
    _positive_int(M, "M")
    _positive_int(U, "U")
    interface = _ControlInterface(mem)
    state = interface.vector("x_hat", N)
    A, B, C, L = (
        interface.matrix(group, rows, cols)
        for group, rows, cols in (("A", N, N), ("B", N, U), ("C", M, N), ("L", N, M))
    )
    u, y = interface.vector("u", U), interface.vector("y", M)
    prediction = _matvec(C, state)
    innovation = [
        Subtraction(value, predicted)
        for value, predicted in zip(y, prediction, strict=True)
    ]
    result = [
        Addition(Addition(ax, bu), correction)
        for ax, bu, correction in zip(
            _matvec(A, state), _matvec(B, u), _matvec(L, innovation), strict=True
        )
    ]
    return interface.graph(
        [("x_hat_next", result), ("y_hat", prediction)],
        "Luenberger observer" if name is None else name,
    )


def _positive(value, label):
    value = _finite_real(value, label)
    if value <= 0:
        raise ValueError(f"{label} must be positive")
    return value


def _nonnegative(value, label):
    value = _finite_real(value, label)
    if value < 0:
        raise ValueError(f"{label} must be nonnegative")
    return value


def _limits(limits):
    if limits is None:
        return None, None
    if not isinstance(limits, (tuple, list)):
        raise TypeError("output_limits must be a tuple or list")
    if len(limits) != 2:
        raise ValueError("output_limits must contain lower and upper bounds")
    lower, upper = (
        None if value is None else _finite_real(value, "output_limits")
        for value in limits
    )
    if lower is not None and upper is not None and lower >= upper:
        raise ValueError("output_limits lower bound must be less than upper bound")
    return lower, upper


def _clip(source, lower, upper):
    if lower is not None:
        source = Max(Constant(lower), source)
    if upper is not None:
        source = Min(Constant(upper), source)
    return source


def _matvec(matrix, vector):
    result = []
    for row in matrix:
        terms = [Multiplication(a, b) for a, b in zip(row, vector, strict=True)]
        value = terms[0]
        for term in terms[1:]:
            value = Addition(value, term)
        result.append(value)
    return result


class _ControlInterface:
    """Named real vector/matrix ports in row-major order."""

    def __init__(self, mem):
        self.mem = mem
        self.inputs = []

    def _input(self, group, suffix, address):
        source = (
            MemoryRead(
                address, memory_name=group, name=f"{group}{suffix}", real_valued=True
            )
            if self.mem
            else Input(name=f"{group}{suffix}", real_valued=True)
        )
        self.inputs.append(source)
        return source

    def vector(self, group, size):
        return [self._input(group, f"[{i}]", i) for i in range(size)]

    def matrix(self, group, rows, cols):
        return [
            [self._input(group, f"[{i},{j}]", i * cols + j) for j in range(cols)]
            for i in range(rows)
        ]

    def graph(self, groups: Sequence[tuple[str, Sequence[SignalSourceProvider]]], name):
        outputs = [
            MemoryWrite(
                i, value, memory_name=group, name=f"{group}[{i}]", real_valued=True
            )
            if self.mem
            else Output(value, name=f"{group}[{i}]", real_valued=True)
            for group, values in groups
            for i, value in enumerate(values)
        ]
        return SFG(self.inputs, outputs, name=name, _take_ownership=True)
