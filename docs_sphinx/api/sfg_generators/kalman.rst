****************************
Kalman filters and smoothers
****************************

.. currentmodule:: b_asic.sfg_generators

The Kalman generators produce real-valued arithmetic graphs for one time step.
The caller supplies the previous state and covariance and carries the returned
posterior into the next invocation. Model matrices are runtime inputs, allowing
time-varying models. No initial conditions or feedback delays are hidden in a graph.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Generator
     - Description
   * - :func:`kalman_filter`
     - Linear prediction and correction; Joseph (default) or simple covariance
       update.
   * - :func:`sequential_kalman_filter`
     - Sequential scalar corrections for independent measurement noise
       (diagonal R).
   * - :func:`information_filter`
     - Recursion in precision and information-vector form.
   * - :func:`steady_state_kalman_filter`
     - State correction with an externally computed fixed gain; no Riccati
       solver.
   * - :func:`extended_kalman_filter`
     - Additive-noise EKF kernel with explicit nonlinear model values and
       Jacobians.
   * - :func:`rts_smoother`
     - One backward RTS step using saved predictions and cross-covariance.

API reference
=============

.. autofunction:: kalman_filter

.. autofunction:: sequential_kalman_filter

.. autofunction:: information_filter

.. autofunction:: steady_state_kalman_filter

.. autofunction:: extended_kalman_filter

.. autofunction:: rts_smoother

Inputs and outputs
==================

N is the state dimension; M is the measurement dimension and defaults to N.
Vectors use index order, dense matrices use row-major order, and symmetric matrices
use packed lower-triangular row order: (0,0), (1,0), (1,1), (2,0), (2,1), (2,2), ... .
The function docstrings specify the exact input and output group order. For example,
the scalar linear filter accepts ``x, P, F, H, Q, R, z`` and returns ``x_new, P_new``:

.. code-block:: python

   from b_asic import kalman_filter

   graph = kalman_filter(1)
   x_new, P_new = graph.evaluate_outputs([0, 1, 1, 1, 0.1, 0.2, 1])
   # x_new = 0.846153846..., P_new = 0.169230769...

``pe=None``, ``pe="addsub"``, and ``pe="mads"`` select the same arithmetic
implementations as the matrix generators. ``mem=True`` uses separate named
memories for each input and output group, starting at address zero in port order.
Innovation covariances must be positive definite. Information form additionally
requires positive definite input precision and measurement-noise covariance.
Solves use unpivoted LDLT factors without regularization.

For the EKF, supply ``f(x_previous)`` and its Jacobian F evaluated at the previous
posterior, and ``h(f(x_previous))`` and its Jacobian H evaluated at the predicted
mean. Model and Jacobian SFGs can connect directly to these inputs; the kernel does
not evaluate or differentiate a nonlinear model itself.

Optional backward smoothing
---------------------------

``smoother=True`` on the covariance, sequential, extended, or information filter
appends forward-pass data; it does not run a backward pass. Covariance and extended
filters append ``x_pred, P_pred, C`` after their filtered outputs. Information form
also returns filtered moments ``x_new, P_new`` before those extra groups.

The cross-covariance ``C = P_previous F.T`` belongs to the transition from the
*input* posterior to this step's prediction. To smooth time k, use the filtered
posterior from step k together with the saved prediction and C from step k+1.
Initialize the final smoothed state and covariance from the final filtered result.
This scalar example performs both passes:

.. code-block:: python

   from b_asic import kalman_filter, rts_smoother

   forward = kalman_filter(1, smoother=True)
   backward = rts_smoother(1)
   x, P = 0.0, 1.0
   history = []
   for z in [0.2, -0.7, 0.6, 1.3]:
       result = forward.evaluate_outputs([x, P, 1, 1, 0.1, 0.2, z])
       history.append(result)  # x_new, P_new, x_pred, P_pred, C
       x, P = result[:2]

   smoothed = [(x, P)]
   for current, following in zip(
       reversed(history[:-1]), reversed(history[1:]), strict=True
   ):
       x, P = backward.evaluate_outputs([*current[:2], *following[2:], x, P])
       smoothed.append((x, P))
   smoothed.reverse()

The same RTS kernel supports extended smoothing with Jacobian-based
cross-covariances. Supplying a cross-covariance from a sigma-point predictor also
permits a corresponding Gaussian backward step. Retaining and reprocessing a
finite window implements fixed-lag smoothing; window storage and traversal are
the caller's responsibility.

The filtering and smoothing recursions follow Chapters 4, 5, and 8 of
`Simo Särkkä, Bayesian Filtering and Smoothing (2013)
<https://users.aalto.fi/~ssarkka/pub/cup_book_online_20131111.pdf>`_.
