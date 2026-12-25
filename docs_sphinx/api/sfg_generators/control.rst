******************
Control algorithms
******************

.. currentmodule:: b_asic.sfg_generators

The control generators produce real-valued SFGs that can be connected to plant
models, estimators, and other controller graphs.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Generator
     - Description
   * - :func:`pid_controller`
     - Parallel PID with proportional setpoint weighting, optional derivative
       filtering, saturation, and delayed back-calculation anti-windup.
   * - :func:`pi_controller`
     - PI specialization with the same integration and anti-windup options.
   * - :func:`pd_controller`
     - PD specialization with derivative filtering and optional output limits.
   * - :func:`lead_lag_controller`
     - First-order lead/lag compensation using bilinear or backward-Euler
       discretization.
   * - :func:`state_feedback_controller`
     - Full-state feedback using a supplied gain, with optional feedforward
       command.
   * - :func:`luenberger_observer`
     - A discrete predictor-observer step using supplied model matrices and
       observer gain.

API reference
=============

.. autofunction:: pid_controller

.. autofunction:: pi_controller

.. autofunction:: pd_controller

.. autofunction:: lead_lag_controller

.. autofunction:: state_feedback_controller

.. autofunction:: luenberger_observer

PID-family regulators
---------------------

The PID, PI, and PD generators take setpoint ``r`` and measurement ``y`` and return
control command ``u``. Gains are generator parameters. The parallel-form integral
and derivative gains include their continuous-time units; ``sample_time`` supplies
the discretization scaling. All histories start at zero, except for an optional
``initial_integral`` contribution specified in output units.

The integral method can be ``"forward_euler"``, ``"backward_euler"`` (default), or
``"trapezoidal"``. The derivative uses backward Euler, with time constant
``derivative_filter``; zero gives an unfiltered backward difference. By default it
differentiates the negative measurement, avoiding a derivative kick when only the
setpoint changes. Set ``derivative_on_measurement=False`` to differentiate error.
``setpoint_weight`` affects only the proportional setpoint term.

.. code-block:: python

   from b_asic import Simulation, pid_controller

   controller = pid_controller(
       kp=2.0, ki=0.5, kd=0.1,
       sample_time=0.01,
       derivative_filter=0.02,
       output_limits=(-10.0, 10.0),
       anti_windup_gain=2.0,
   )
   simulation = Simulation(controller, [[1.0] * 100, [0.0] * 100])
   simulation.run()
   commands = simulation.results["out0"]

An output-limit entry of ``None`` disables that bound. Anti-windup requires an
active integral gain and at least one finite bound. For unconstrained command v,
the integral receives the additional increment
``anti_windup_gain * sample_time * (u[k-1] - v[k-1])``. This explicitly delayed
back-calculation starts with zero tracking error and introduces no algebraic loop.
With ``ki=0``, ``initial_integral`` is a constant bias. Disabled integral and
derivative terms create no delays.

PID-family and lead-lag graphs store histories in :class:`~b_asic.special_operations.Delay`
operations. Advance them with :class:`~b_asic.simulation.Simulation`, or preserve a
delay map when evaluating samples manually. Repeated stateless evaluations restart
from the initial histories. When closing a plant feedback loop, include the plant's
sample delay or other state storage so there is no direct algebraic cycle.

State-space control and observation
-----------------------------------

``state_feedback_controller(N, M)`` computes ``u = r - K*x``. Inputs are state x
(N entries), gain K (MxN, row-major), and feedforward command r (M entries).
``reference=False`` removes r and computes ``u = -K*x``. The supplied command is
already in actuator units; reference scaling and gain design are external.

``luenberger_observer(N, M, U)`` computes
``x_hat_next = A*x_hat + B*u + L*(y - C*x_hat)`` and ``y_hat = C*x_hat``.
Inputs are x_hat, A, B, C, L, u, y, in that order. Their dimensions are N, NxN,
NxU, MxN, NxM, U, M; matrices use row-major order. Outputs are x_hat_next (N),
then y_hat (M), where y_hat uses the input estimate. A, B, C must describe the
discrete plant, with no direct feedthrough, and L must be a predictor-observer gain.

These state-space kernels have explicit state ports and no delays. Matrices and
gains are runtime inputs, compatible with externally designed LQR/pole-placement
gains and time-varying models. Use ``mem=True`` for separate named memories for each
input/output group, starting at address zero. The observer's next-state output
must pass through state storage before reuse.

The PID discretizations use the parallel-form conventions described in
`MathWorks' discrete-time PID representations
<https://www.mathworks.com/help/control/ug/discrete-time-proportional-integral-derivative-pid-controller.html>`_.
