*************************
``b_asic.sfg_generators``
*************************

Schur-complement matrix inversion
=================================

``schur_matrix_inverse`` supports balanced recursion by default, using analytical
inverses for terminal blocks of size one or two. The partition is fixed when the
SFG is generated. The selected pivot blocks and their Schur complements must be
nonsingular; the generator does not perform dynamic pivoting.

For simple schemes, select a preset and maximum leaf size::

    from b_asic.sfg_generators import Leaf, schur_matrix_inverse

    balanced = schur_matrix_inverse(8)
    leading_blocks = schur_matrix_inverse(
        10, partition="top", block_size=3, leaf_method="qr",
        leaf_options={"method": "givens", "mode": "implicitq"},
    )

``"balanced"`` recursively halves the current block, ``"top"`` splits off a
leading block, and ``"bot"`` leaves a trailing block. Every preset stops when the
current dimension is at most ``block_size``; unequal remainders are supported.

A list specifies exact block sizes eliminated from left to right. Nested pairs
specify the recursion tree, with integers representing terminal blocks::

    unequal = schur_matrix_inverse(
        8, partition=[2, 3, 3], leaf_method="qr",
    )
    custom_tree = schur_matrix_inverse(
        8, partition=((2, 2), 4), leaf_method="qr",
    )

In each pair the left child inverts the leading block A, and the right child
inverts its Schur complement S. In particular, the right child does not invert
the original trailing block D. Explicit leaf dimensions must sum to N and are
independent of ``block_size``.

``leaf_method`` and ``leaf_options`` apply to all integer leaves. Use ``Leaf``
to override either at a particular terminal block::

    mixed = schur_matrix_inverse(
        8,
        partition=(
            Leaf(3, method="qr", options={"mode": "mult"}),
            Leaf(5, method="cholesky"),
        ),
    )

An inherited method also inherits global leaf options, with local options taking
precedence. An explicitly selected method starts with that method's defaults.
QR leaves accept ``method`` and ``mode``; LDLT and Cholesky accept ``mode``.
Analytical leaves accept no options and must have size one or two. Cholesky
leaves require positive definiteness and LDLT leaves require nonzero scalar
pivots. Arithmetic settings (``pe``, ``data_type``, and
``multiplication_method``) propagate to every leaf. Only the outer graph has
input/output interfaces, controlled by ``mem``.

``structure="hermitian"`` is the default. It uses packed lower-triangular
interfaces and real diagonals. ``structure="symmetric"`` uses the same packed
layout with transpose symmetry, allowing complex diagonals.
``structure="general"`` uses full row-major interfaces and permits analytical
or QR leaves. LDLT supports symmetric and Hermitian leaves; Cholesky supports
real symmetric or Hermitian leaves. Structure is a caller-provided assumption.

Native complex and split real arithmetic are supported. Split components are
interleaved at each matrix-entry address. Scalar inversion and normalization
use reciprocal and reciprocal-square-root operations.

Toeplitz and Vandermonde inversion
==================================

The specialized generators use compact inputs rather than a full matrix::

    from b_asic.sfg_generators import (
        toeplitz_matrix_inverse, vandermonde_matrix_inverse,
    )

    toeplitz = toeplitz_matrix_inverse(4, pe="mads")
    hermitian = toeplitz_matrix_inverse(
        4, structure="hermitian", data_type="split", pe="addsub",
    )
    vandermonde = vandermonde_matrix_inverse(4, method="lagrange", pe="mads")

``toeplitz_matrix_inverse`` defaults to general Toeplitz matrices. Supply the
first column followed by the first row without its shared diagonal entry:
``c[0], ..., c[N-1], r[1], ..., r[N-1]``. Outputs are the full inverse in
row-major order. ``structure="symmetric"`` and ``structure="hermitian"`` take
only the first column and output the inverse in packed lower-triangular row
order. The Hermitian diagonal is real, while complex symmetric matrices may
have complex diagonals. The default ``method="levinson"`` uses quadratic
recurrences and requires every leading principal submatrix to be nonsingular.
``method="qr"`` expands the Toeplitz matrix and applies Householder QR; it
supports nonsingular matrices with zero leading principal minors.

``vandermonde_matrix_inverse`` takes ``N`` pairwise distinct nodes and outputs
the full inverse in row-major order. By default, the matrix is
``V[i,j] = x[i]**j``; set ``increasing=False`` for descending powers, matching
``numpy.vander``'s default. ``method="lagrange"`` uses a node polynomial,
synthetic division, and Lagrange normalization in quadratic arithmetic.
``method="newton"`` instead uses divided differences and converts each Newton
basis solution to monomial coefficients, with cubic arithmetic.

Both generators support ``pe=None``, ``"addsub"``, and ``"mads"``, native real
or complex arithmetic, and split arithmetic with the existing multiplication
methods. With ``mem=True``, input and output addresses start at zero in the
default unnamed memory, in the orders above. Split components use consecutive
real and imaginary addresses at twice each scalar address.

Structure and nonsingularity are caller assumptions; no dynamic pivoting or
runtime input validation is generated. Levinson recurrences may be unstable
for indefinite matrices, and Vandermonde inversion may suffer severe
ill-conditioning or cancellation in polynomial expansion.

Hankel, tridiagonal, bidiagonal, and triangular inversion
==========================================================

These generators share ``pe``, ``mem``, ``data_type``, and
``multiplication_method`` with the other inversion generators::

    from b_asic.sfg_generators import (
        hankel_matrix_inverse, tridiagonal_matrix_inverse,
        bidiagonal_matrix_inverse, triangular_matrix_inverse,
    )

    hankel = hankel_matrix_inverse(4, method="levinson", pe="mads")
    tridiagonal = tridiagonal_matrix_inverse(
        4, structure="hermitian", data_type="split", pe="addsub",
    )
    bidiagonal = bidiagonal_matrix_inverse(4, lower=False, pe="mads")
    triangular = triangular_matrix_inverse(4, lower=True, unit_diagonal=True)

``hankel_matrix_inverse`` takes ``h[0], ..., h[2*N-2]``, where
``H[i,j] = h[i+j]``. These are the first column followed by the remaining
last-row entries. Reversing columns converts H into a Toeplitz matrix T;
reversing rows of T inverse then gives H inverse. ``method="levinson"`` uses
quadratic arithmetic and requires nonsingular leading principal submatrices
of **T**, rather than H. ``method="qr"`` requires only nonsingularity of H.
Hankel matrices and their inverses are symmetric, including for complex
inputs: output is packed lower-triangular row order, and complex diagonal
entries are preserved.

``tridiagonal_matrix_inverse`` takes the main diagonal ``d[0:N]``, followed
by the subdiagonal ``l[0:N-1]``, followed by the superdiagonal ``u[0:N-1]``.
The convention is ``A[i+1,i] = l[i]`` and ``A[i,i+1] = u[i]``. The default
``structure="general"`` returns the full dense inverse in row-major order.
``structure="symmetric"`` and ``"hermitian"`` omit superdiagonal inputs and
return packed lower-triangular inverse entries. Hermitian diagonals are real;
complex symmetric diagonals may be complex. Leading and trailing determinant
recurrences compute the inverse in quadratic arithmetic, inverting only the
full determinant. Zero intermediate principal minors and zero off-diagonal
entries are supported. The recurrences are unscaled, so large determinants
may overflow or small ones may underflow.

``bidiagonal_matrix_inverse`` takes the main diagonal followed by the adjacent
diagonal, each ordered by increasing row. ``lower=True`` selects subdiagonal
entries ``A[i+1,i]``; ``lower=False`` selects superdiagonal entries
``A[i,i+1]``. Product recurrences compute the inverse in quadratic arithmetic.
The inverse generally fills the selected triangle; output includes that whole
triangle in packed row order.

``triangular_matrix_inverse`` takes and returns the selected triangle in
packed row order. ``lower=True`` selects lower triangular matrices and
``lower=False`` selects upper triangular matrices. Substitution uses cubic
arithmetic. For example, upper-triangular order for N=3 is
``(0,0), (0,1), (0,2), (1,1), (1,2), (2,2)``.

Both bidiagonal and triangular inversion accept ``unit_diagonal=True``:
diagonals are assumed to be one, their inputs are omitted, and no reciprocals
are generated. Outputs still include the diagonal ones. For N=1 the graph
has no inputs and returns one. Otherwise, all main-diagonal entries must be
nonzero; complex main diagonals are supported.

For all four generators, memory addresses start at zero in the default unnamed
memory and follow the documented input and output orders independently.
Split arithmetic interleaves real and imaginary components, using addresses
``2*k`` and ``2*k+1`` for scalar entry k. Unit-diagonal inputs occupy no memory
locations. Input structure and nonsingularity are caller assumptions.

Block Toeplitz and block tridiagonal inversion
============================================================

``block_toeplitz_matrix_inverse`` uses ordered block Levinson recurrences;
``block_tridiagonal_matrix_inverse`` uses block Thomas elimination followed
by backward inverse recurrences. Both compute dense inverse entries in
``O(M**2 * B**3)`` arithmetic for M blocks of size B, preserving matrix
multiplication order for noncommuting blocks::

    from b_asic.sfg_generators import (
        block_toeplitz_matrix_inverse, block_tridiagonal_matrix_inverse,
    )

    # N is the total scalar dimension: three 2x2 blocks per block row.
    toeplitz = block_toeplitz_matrix_inverse(
        6, block_size=2, leaf_method="analytical", pe="mads",
    )
    tridiagonal = block_tridiagonal_matrix_inverse(
        6, block_size=2, structure="hermitian", data_type="split",
        leaf_method="cholesky", leaf_options={"mode": "mult"}, pe="addsub",
    )

``N`` must be a positive multiple of ``block_size`` (default 2). With B=1,
the algorithms reduce to scalar Toeplitz/block-elimination recurrences.
With M=1, they invert a single dense block using the selected leaf method.

For block Toeplitz input, supply first-column blocks
``C[0], ..., C[M-1]``, then, for general matrices, first-row blocks
``R[1], ..., R[M-1]``. The block at (i,j) is C[i-j] for i >= j and
R[j-i] otherwise. For block tridiagonal input, supply main-diagonal blocks
``D[0], ..., D[M-1]``, then lower blocks ``L[0], ..., L[M-2]``, then,
for general matrices, upper blocks ``U[0], ..., U[M-2]``. L[i] is block
(i+1,i), and U[i] is block (i,i+1).

Each input block uses scalar row-major order. For ``structure="symmetric"``
or ``"hermitian"``, diagonal blocks (C[0] or every D[i]) instead use packed
lower-triangular row order, and upper off-diagonal blocks are inferred by
transpose or conjugate transpose. **Off-diagonal blocks remain full:** they
have no internal symmetry requirement, and their internal diagonal entries
may be complex even for Hermitian matrices.

Outputs use full scalar row-major order for ``structure="general"`` and
the scalar packed lower triangle for symmetric/Hermitian matrices, following
the existing dense inverse convention. Output is not ordered block by block.
Both inverses are generally dense and are not assumed to retain the input
block Toeplitz or block tridiagonal pattern.

``leaf_method`` selects the small block inverses: ``"qr"`` (default),
``"analytical"`` (block sizes 1 or 2), ``"ldlt"``, or ``"cholesky"``.
``leaf_options`` follows ``schur_matrix_inverse``: QR accepts ``method`` and
``mode``; LDLT/Cholesky accept ``mode``; analytical accepts no options.
LDLT requires symmetric or Hermitian structure, while Cholesky requires real
symmetric or Hermitian positive definite matrices. These algorithms share
the leaf implementations with Schur inversion. Block pivots and all inner
operations inherit ``pe``, ``data_type``, and ``multiplication_method``.

Every leading block principal submatrix must be nonsingular. There is no
dynamic block pivoting: a QR leaf can handle zero scalar pivots inside a
nonsingular block, but cannot repair a singular block Schur pivot. LDLT
additionally requires nonzero scalar pivots. Block Levinson recurrences
can be numerically unstable for indefinite or poorly conditioned matrices.

With ``mem=True``, addresses start at zero independently for the compact
input sequence and the inverse output sequence, in the default unnamed
memory. Split real/imaginary components are interleaved at addresses 2*k and
2*k+1. Hermitian scalar diagonal inputs have unused imaginary components and
their inverse diagonal imaginary outputs are zero. Complex symmetric scalar
diagonals are preserved.

.. _svd-evd-methods:

Choosing an SVD or EVD method
=============================

Use :func:`~b_asic.sfg_generators.singular_value_decomposition` (SVD) for
a general matrix, or :func:`~b_asic.sfg_generators.eigenvalue_decomposition`
(EVD) for a symmetric or Hermitian matrix. Both generators use
``data_type="real"`` for real entries or ``data_type="split"`` for complex
entries represented by consecutive real and imaginary signals. The methods
below use only real operations. All dimensions must be positive integers.

.. list-table:: Singular value decomposition
   :header-rows: 1
   :widths: 26 23 51

   * - ``method``
     - Size and input type
     - Typical properties and trade-offs
   * - ``jacobi_one_sided`` (default)
     - Any :math:`m \times n`, real or complex; best suited to :math:`m \ge n`.
     - Rotates columns of A and V. Recomputes both squared norms and one
       cross product per pair. Final ``hypot`` norms avoid cancellation in
       tracked values. Prefer this method for small singular values or
       rank-deficient inputs.
   * - ``jacobi_one_sided_tracked`` (Hestenes)
     - :math:`m \times n`, :math:`m \ge n`, real or complex.
     - Computes each squared norm once, then only one inner product per
       pair. Saves the most dot-product work on tall matrices. Subtractive
       updates can lose accuracy near rank deficiency; negative squared
       norms are clamped to zero before taking square roots.
   * - ``jacobi_two_sided``
     - :math:`n \times n`, real or complex, including singular matrices.
     - Rotates rows and columns and accumulates both factors. Useful when
       a full orthonormal basis is needed even for zero singular values.
       Real blocks use two half angles. Complex blocks use a local Gram
       rotation and a unitary left rotation built from the longer column.

SVD reads all of A in row-major order. With ``values_only=True`` it returns
only :math:`n` unsorted real singular values and omits the vector arithmetic
and output memories. By default these values are followed by
:math:`U` of size :math:`m \times n` and :math:`V`
of size :math:`n \times n`, both row-major. Reconstruct with
``(U * sigma) @ V.conj().T``. On wide inputs there are at most :math:`m`
nonzero singular values, and U cannot have :math:`n` orthonormal columns.
One-sided methods zero the U column when its singular value is below
``eps_safe``; they do not complete a null-space basis.

.. list-table:: Eigenvalue decomposition
   :header-rows: 1
   :widths: 26 23 51

   * - ``method``
     - Size and input type
     - Typical properties and trade-offs
   * - ``jacobi_two_sided`` (default)
     - :math:`n \times n`, real symmetric or complex Hermitian.
     - Keeps the lower triangle and applies unitary similarity rotations.
       Preserves signed eigenvalues. Use for indefinite or singular inputs,
       or when only eigenvalues are needed and V can be omitted.
   * - ``jacobi_one_sided``
     - :math:`n \times n`, real symmetric or complex Hermitian positive definite.
     - Recomputes column norms and returns normalized final columns as
       eigenvectors. Avoids tracked-norm cancellation at the cost of more
       dot products. Does not recover signs for indefinite inputs.
   * - ``jacobi_one_sided_tracked`` (Hestenes)
     - :math:`n \times n`, real symmetric or complex Hermitian positive definite.
     - Maintains squared norms while rotating columns. Fewer inner products
       than the preceding method, but small eigenvalues are more sensitive
       to roundoff. No separate eigenvector accumulator is needed.
   * - ``block_power``
     - :math:`n \times n`, real symmetric or complex Hermitian, positive
       definite after shifting.
     - Orthogonal iteration from the identity using dense matrix products,
       Cholesky QR and triangular solves. Best for well-separated eigenvalues.
       Clustered spectra slow convergence; forming the Gram matrix squares
       the condition number and may cause Cholesky breakdown.

EVD reads the packed lower triangle in row order, ignoring imaginary diagonal
inputs. It returns :math:`n` real eigenvalues in column order and, unless
``values_only=True``, the row-major eigenvector matrix V. For block
power, **supply the shifted matrix** :math:`A + \mathrm{shift}\,I`; the
generator subtracts ``shift`` from each final Rayleigh quotient. Use the
smallest shift that gives a comfortably positive-definite input, since a
large shift makes the eigenvalue ratios closer to one.

Graph size and precision
------------------------

These are fully unrolled graphs, not adaptive solvers. There is no fixed
dimension cutoff. A Jacobi sweep visits :math:`n(n-1)/2` pairs, so a
4-column matrix requires 6 rotations per sweep, an 8-column matrix 28,
and a 16-column matrix 120. One-sided SVD work per sweep grows as
:math:`O((m+n)n^2)`; square Jacobi sweeps and block-power iterations grow
as :math:`O(n^3)`. Start with small matrices and compare
``graph.operation_counter()`` before increasing the dimensions. Split
arithmetic and additional sweeps or iterations increase graph size.

Jacobi uses ``sweeps`` (default 6); block power uses ``iterations`` (default
20). Check residuals for the intended spectrum and precision. ``eps_safe``
is an absolute threshold on the off-diagonal entries for two-sided methods
and on column inner products for one-sided methods. One-sided methods also
use it to guard normalization. Choose a representable value for the data
scale and arithmetic, for example ``1e-6`` for FP16 or ``1e-15`` for BF16.
The designer or processing element determines product and accumulator precision.

.. code-block:: python

   from b_asic.sfg_generators import (
       eigenvalue_decomposition,
       singular_value_decomposition,
   )

   tall = singular_value_decomposition(8, 3, method="jacobi_one_sided_tracked")
   hermitian = eigenvalue_decomposition(4, data_type="split")
   # Supply the packed lower triangle of A + 2*I, not A.
   shifted = eigenvalue_decomposition(3, method="block_power", iterations=20, shift=2)


API reference
=============

.. automodule:: b_asic.sfg_generators
   :members:

Transforms and correlations
===========================

The Walsh-Hadamard generator accepts power-of-two block lengths and uses natural
(Sylvester/Hadamard) ordering. Set ``normalize=True`` for an orthonormal transform.
The correlation generators process complete blocks, support real and complex
samples, and return unnormalized full linear correlations in increasing lag order,
matching ``numpy.correlate(..., mode="full")``.

.. code-block:: python

   from b_asic import (
       auto_correlation,
       cross_correlation,
       walsh_hadamard_transform,
   )

   transform = walsh_hadamard_transform(4)
   transform.evaluate_outputs([1, 2, 3, 4])  # [10, -2, -4, 0]

   auto = auto_correlation(3)
   auto.evaluate_outputs([1, 2, 3])  # [3, 8, 14, 8, 3], lags -2 through 2

   cross = cross_correlation(3, 2)
   # Inputs contain the first block followed by the second block.
   cross.evaluate_outputs([1, 2, 3, 4, 5])  # [5, 14, 23, 12], lags -1 through 2

All three generators accept ``mem=True`` to use memory read/write ports.

Kalman filters and smoothers
============================

The Kalman generators produce real-valued arithmetic graphs for one time step.
The caller supplies the previous state and covariance and carries the returned
posterior into the next invocation. Model matrices are runtime inputs, allowing
time-varying models. No initial conditions or feedback delays are hidden in a graph.

.. list-table:: Available variants
   :header-rows: 1
   :widths: 30 70

   * - Generator
     - Behavior
   * - :func:`~b_asic.sfg_generators.kalman_filter`
     - Linear prediction and correction; Joseph (default) or simple covariance update.
   * - :func:`~b_asic.sfg_generators.sequential_kalman_filter`
     - Sequential scalar corrections for independent measurement noise (diagonal R).
   * - :func:`~b_asic.sfg_generators.information_filter`
     - Recursion in precision and information-vector form.
   * - :func:`~b_asic.sfg_generators.steady_state_kalman_filter`
     - State correction with an externally computed fixed gain; no Riccati solver.
   * - :func:`~b_asic.sfg_generators.extended_kalman_filter`
     - Additive-noise EKF kernel with explicit nonlinear model values and Jacobians.
   * - :func:`~b_asic.sfg_generators.rts_smoother`
     - One backward RTS step using saved predictions and cross-covariance.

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

Control algorithms
==================

The control generators produce real-valued SFGs that can be connected to plant
models, estimators, and other controller graphs.

.. list-table:: Controllers and observers
   :header-rows: 1
   :widths: 30 70

   * - Generator
     - Behavior
   * - :func:`~b_asic.sfg_generators.pid_controller`
     - Parallel PID with proportional setpoint weighting, optional derivative
       filtering, saturation, and delayed back-calculation anti-windup.
   * - :func:`~b_asic.sfg_generators.pi_controller`
     - PI specialization with the same integration and anti-windup options.
   * - :func:`~b_asic.sfg_generators.pd_controller`
     - PD specialization with derivative filtering and optional output limits.
   * - :func:`~b_asic.sfg_generators.lead_lag_controller`
     - First-order lead/lag compensation using bilinear or backward-Euler discretization.
   * - :func:`~b_asic.sfg_generators.state_feedback_controller`
     - Full-state feedback using a supplied gain, with optional feedforward command.
   * - :func:`~b_asic.sfg_generators.luenberger_observer`
     - A discrete predictor-observer step using supplied model matrices and observer gain.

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
