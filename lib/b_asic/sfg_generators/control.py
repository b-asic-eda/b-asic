"""
Discrete-time controllers, compensators, and state observers.

All interfaces and coefficients are real-valued. PID-family controllers and
lead-lag compensators contain unit delays and advance once per simulated sample.
State-feedback and observer kernels have explicit state ports and no hidden state.
"""

from collections.abc import Sequence
from math import isfinite
from numbers import Real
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
from b_asic.special_operations import Delay, Input, MemoryRead, MemoryWrite, Output


def pid_controller(
    kp: float = 1.0,
    ki: float = 0.0,
    kd: float = 0.0,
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
    name: str | None = None,
) -> SFG:
    r"""
    Generate a parallel discrete PID regulator with two-degree-of-freedom weighting.

    Inputs are setpoint ``r`` and measurement ``y``; output is command ``u``.
    With error ``e = r - y``, the unconstrained output is
    ``v = kp * (setpoint_weight * r - y) + I + D``. The integral contribution
    includes the current integration increment before v is computed.

    Parameters
    ----------
    kp, ki, kd : float, default: 1, 0, 0
        Finite parallel gains. ki and kd are continuous-time gains, scaled by
        sample_time in the generated graph. Negative gains are allowed.
    sample_time : float, default: 1
        Positive sample period Ts.
    integrator : {"forward_euler", "backward_euler", "trapezoidal"}
        Integrate ki*Ts times the previous error, current error, or their mean.
        Defaults to backward Euler. Previous error starts at zero.
    derivative_filter : float, default: 0
        Nonnegative derivative-filter time constant Tf. Backward Euler gives
        ``D[k] = Tf/(Tf+Ts)*D[k-1] + kd/(Tf+Ts)*(d[k]-d[k-1])``.
        Tf=0 gives an unfiltered backward difference.
    derivative_on_measurement : bool, default: True
        Use d=-y to avoid a setpoint derivative kick. Otherwise use d=e.
        Previous d and D start at zero; nonzero initial measurement can cause
        a startup derivative transient.
    setpoint_weight : float, default: 1
        Finite proportional setpoint weight. Integral error remains r-y.
    output_limits : tuple[float or None, float or None], optional
        Lower/upper output limits. None disables the corresponding bound.
        Finite supplied bounds must satisfy lower < upper.
    anti_windup_gain : float, default: 0
        Nonnegative back-calculation gain Kaw. Add
        ``Kaw*Ts*(u[k-1]-v[k-1])`` to the integral increment. This explicit
        one-sample feedback avoids an algebraic loop. Requires nonzero ki and
        at least one output limit when enabled. Tracking error starts at zero.
    initial_integral : float, default: 0
        Initial integral contribution, in output units. With ki=0 it acts as
        a constant bias and creates no integrator delay.
    name : str, optional
        Graph name. Defaults to "PID controller".

    Returns
    -------
    SFG
        Stateful graph with input order r, y and output u. Disabled integral
        and derivative terms introduce no delays. Use Simulation, or retain
        the delay map between successive evaluate_outputs calls.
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
    if integrator not in ("forward_euler", "backward_euler", "trapezoidal"):
        raise ValueError(
            "integrator must be forward_euler, backward_euler, or trapezoidal"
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
    *,
    sample_time: float = 1.0,
    integrator: Literal[
        "forward_euler", "backward_euler", "trapezoidal"
    ] = "backward_euler",
    setpoint_weight: float = 1.0,
    output_limits: tuple[float | None, float | None] | None = None,
    anti_windup_gain: float = 0.0,
    initial_integral: float = 0.0,
    name: str | None = None,
) -> SFG:
    """
    Generate a PI regulator (pid_controller with kd=0).

    Parameters
    ----------
    kp, ki : float, default: 1, 1
        Finite parallel proportional and integral gains.
    sample_time : float, default: 1
        Positive sample period.
    integrator : {"forward_euler", "backward_euler", "trapezoidal"}
        Integral discretization; defaults to backward Euler.
    setpoint_weight : float, default: 1
        Proportional setpoint weight.
    output_limits : tuple[float or None, float or None], optional
        Lower/upper command bounds; None disables a bound.
    anti_windup_gain : float, default: 0
        Delayed back-calculation gain; see pid_controller for its recurrence.
    initial_integral : float, default: 0
        Initial integral contribution in output units.
    name : str, optional
        Graph name. Defaults to "PI controller".

    Returns
    -------
    SFG
        Inputs r, y; output u. Integral state uses internal delays.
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
    *,
    sample_time: float = 1.0,
    derivative_filter: float = 0.0,
    derivative_on_measurement: bool = True,
    setpoint_weight: float = 1.0,
    output_limits: tuple[float | None, float | None] | None = None,
    name: str | None = None,
) -> SFG:
    """
    Generate a PD regulator (pid_controller with ki=0).

    Parameters
    ----------
    kp, kd : float, default: 1, 1
        Finite parallel proportional and derivative gains.
    sample_time : float, default: 1
        Positive sample period.
    derivative_filter : float, default: 0
        Nonnegative filter time constant; see pid_controller for its recurrence.
    derivative_on_measurement : bool, default: True
        Differentiate -y instead of r-y.
    setpoint_weight : float, default: 1
        Proportional setpoint weight.
    output_limits : tuple[float or None, float or None], optional
        Lower/upper command bounds; None disables a bound.
    name : str, optional
        Graph name. Defaults to "PD controller".

    Returns
    -------
    SFG
        Inputs r, y; output u. Derivative history uses internal delays.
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
    *,
    sample_time: float = 1.0,
    method: Literal["bilinear", "backward_euler"] = "bilinear",
    name: str | None = None,
) -> SFG:
    r"""
    Generate a discrete lead-lag compensator for K*(1+Tz*s)/(1+Tp*s).

    Parameters
    ----------
    gain : float, default: 1
        Finite DC gain K.
    zero_time_constant : float, default: 1
        Nonnegative Tz. Zero gives a first-order low-pass compensator.
    pole_time_constant : float, default: 1
        Positive Tp. Tz>Tp provides lead; Tz<Tp provides lag.
    sample_time : float, default: 1
        Positive sample period Ts.
    method : {"bilinear", "backward_euler"}, default: "bilinear"
        Substitute s=2/Ts*(1-z^-1)/(1+z^-1), or s=(1-z^-1)/Ts.
    name : str, optional
        Graph name. Defaults to "Lead-lag controller".

    Returns
    -------
    SFG
        Input e; output u. Implements u[k]=b0*e[k]+b1*e[k-1]-a1*u[k-1]
        with zero initial histories. Bilinear coefficients are
        b0=K*(Ts+2*Tz)/(Ts+2*Tp), b1=K*(Ts-2*Tz)/(Ts+2*Tp),
        a1=(Ts-2*Tp)/(Ts+2*Tp). Backward Euler replaces the factors of two
        by one and uses b1=-K*Tz/(Ts+Tp), a1=-Tp/(Ts+Tp).
    """
    gain = _finite_real(gain, "gain")
    Tz = _nonnegative(zero_time_constant, "zero_time_constant")
    Tp = _positive(pole_time_constant, "pole_time_constant")
    Ts = _positive(sample_time, "sample_time")
    if method == "bilinear":
        denominator = Ts + 2 * Tp
        b0, b1, a1 = (
            gain * (Ts + 2 * Tz) / denominator,
            gain * (Ts - 2 * Tz) / denominator,
            (Ts - 2 * Tp) / denominator,
        )
    elif method == "backward_euler":
        denominator = Ts + Tp
        b0, b1, a1 = (
            gain * (Ts + Tz) / denominator,
            -gain * Tz / denominator,
            -Tp / denominator,
        )
    else:
        raise ValueError("method must be bilinear or backward_euler")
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
    *,
    reference: bool = True,
    mem: bool = False,
    name: str | None = None,
) -> SFG:
    """
    Generate full-state feedback u = r - K*x (or u = -K*x).

    Parameters
    ----------
    N : int
        Positive state dimension.
    M : int, optional
        Positive control-output dimension. Defaults to N.
    reference : bool, default: True
        Include an M-element feedforward command r. This command is already
        in control-output units; a reference prefilter must be applied externally.
    mem : bool, default: False
        Use named memory groups instead of Input/Output. Each group starts at zero.
    name : str, optional
        Graph name. Defaults to "State-feedback controller".

    Returns
    -------
    SFG
        Input groups: x (N), K (MxN, row-major), and optionally r (M).
        Output u (M). K is supplied at runtime and may come from an offline
        LQR or pole-placement design; no gain-design algorithm is included.
        There are no delays or internal state.
    """
    _dimension(N, "N")
    M = N if M is None else M
    _dimension(M, "M")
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
    *,
    mem: bool = False,
    name: str | None = None,
) -> SFG:
    """
    Generate a discrete Luenberger predictor-observer step.

    Compute y_hat = C*x_hat and x_hat_next = A*x_hat + B*u + L*(y-y_hat).
    A, B, C are already-discretized plant matrices, and L is a discrete
    predictor-observer gain. The plant is assumed to have no direct feedthrough.

    Parameters
    ----------
    N : int
        Positive state dimension.
    M : int, optional
        Positive measurement dimension. Defaults to N.
    U : int, default: 1
        Positive plant-input dimension.
    mem : bool, default: False
        Use named memory groups, each starting at address zero.
    name : str, optional
        Graph name. Defaults to "Luenberger observer".

    Returns
    -------
    SFG
        Inputs: x_hat (N), A (NxN), B (NxU), C (MxN), L (NxM), u (U), y (M).
        Outputs: x_hat_next (N), y_hat (M). Matrices are row-major; vectors are
        in index order. Gains and matrices are runtime inputs. There are no
        delays: feed x_hat_next back through external state storage. The
        returned y_hat corresponds to the input estimate, not x_hat_next.
    """
    _dimension(N, "N")
    M = N if M is None else M
    _dimension(M, "M")
    _dimension(U, "U")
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


def _finite_real(value, label):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{label} must be a finite real number")
    return float(value)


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


def _dimension(value, label):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be a positive integer")


def _limits(limits):
    if limits is None:
        return None, None
    if not isinstance(limits, (tuple, list)) or len(limits) != 2:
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
