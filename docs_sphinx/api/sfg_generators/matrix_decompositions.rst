*********************
Matrix decompositions
*********************

.. currentmodule:: b_asic.sfg_generators

Choose a factorization based on the input matrix and the factors you
need. QR accepts rectangular and square matrices. LU accepts general square
matrices, while Cholesky and LDLT exploit symmetry or Hermitian structure.
For singular values or eigenvalues,
see :ref:`svd-evd-methods` for the available methods and their assumptions.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Generator
     - Description
   * - :func:`lu_decomposition`
     - Factor a general square matrix as :math:`PA=LU` with partial pivoting.
       Return both triangular factors and the final row permutation.
   * - :func:`qr_decomposition`
     - Factor a general matrix into a matrix with orthonormal columns and
       an upper trapezoidal factor, optionally with a column permutation.
   * - :func:`cholesky_decomposition`
     - Factor a positive-definite matrix as :math:`A = LL^H`.
   * - :func:`ldlt_decomposition`
     - Factor a matrix as :math:`A = LDL^H` without pivoting.
   * - :func:`singular_value_decomposition`
     - Estimate singular values and, optionally, singular vectors using Jacobi
       sweeps.
   * - :func:`eigenvalue_decomposition`
     - Estimate eigenvalues and, optionally, eigenvectors of a symmetric or
       Hermitian matrix.
   * - :func:`tridiagonal_eigenvalue_decomposition`
     - Solve a symmetric or Hermitian tridiagonal eigenproblem directly
       from its diagonal and subdiagonal.
   * - :func:`tridiagonalization`
     - Reduce a symmetric or Hermitian matrix to tridiagonal form, optionally
       returning the orthogonal or unitary transformation.

API reference
=============

.. autofunction:: lu_decomposition

.. autofunction:: qr_decomposition

.. autofunction:: cholesky_decomposition

.. autofunction:: ldlt_decomposition

.. autofunction:: singular_value_decomposition

.. autofunction:: eigenvalue_decomposition

.. autofunction:: tridiagonal_eigenvalue_decomposition

.. autofunction:: tridiagonalization

.. _qr-methods:

QR methods and column pivoting
==============================

Pass the row and column counts to ``qr_decomposition(M, N)``. The row count
``M`` is required. For a square matrix, omit ``N`` and pass any graph name
by keyword, e.g. ``qr_decomposition(8, name="QR")``. With :math:`K=\min(M,N)`,
the decomposition modes are:

.. list-table::
   :header-rows: 1

   * - ``mode``
     - Q
     - R
   * - ``"reduced"`` (default)
     - :math:`M\times K`
     - :math:`K\times N`
   * - ``"complete"``
     - :math:`M\times M`
     - :math:`M\times N`
   * - ``"r"``
     - Not output
     - :math:`K\times N`

For tall inputs, reduced Householder and Givens QR apply the stored
transformations in reverse from the right to the first :math:`K` rows
of the identity to form :math:`Q^H`. This avoids building the remaining
columns of Q. For wide and square matrices, reduced and complete QR have
the same shapes.

:func:`qr_matrix_inverse` still requires a square matrix and uses ``mode``
to select the inverse recovery algorithm. Both generators support the
following methods. Householder is the default unless ``pe="givens"``
selects sequential Givens.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - ``method``
     - Factorization
   * - ``"householder"``
     - One reflector per column. With pivoting the reflector reuses the
       winning column norm.
   * - ``"givens"``
     - Rotate each remaining row against the pivot row in sequence.
   * - ``"tree_givens"``
     - Rotate disjoint row pairs, then pair their survivors. For eight
       active rows this takes three rounds of four, two and one rotations.
       An unpaired row advances to the next round.
   * - ``"fast_givens"``
     - Use scaled, nonunitary row updates. Normalize the resulting rows
       of :math:`Q^H` and :math:`R` once for decomposition. Inversion
       cancels the scaling and needs no square roots.
   * - ``"cholesky"``
     - Form the lower triangle of :math:`A^H A`, factor it as :math:`R^H R`
       and solve :math:`QR=A` row by row. No triangular inverse is formed.
   * - ``"cholesky2"``
     - Repeat Cholesky QR on :math:`Q_1` to improve orthogonality.
       Return :math:`Q_2` and :math:`R_2 R_1`, multiplying only the upper triangles.
   * - ``"cgs"``, ``"cgs2"``
     - Classical Gram-Schmidt. All projections in a pass use the same
       input column, so their dot products can run in parallel.
   * - ``"mgs"``, ``"mgs2"``
     - Modified Gram-Schmidt. Each dot product uses the residual from
       the preceding projection.

Gram-Schmidt supports all three output modes and both pivoting strategies.
The first :math:`K` columns after any pivoting must be independent.
Pivoting compares residual norms before the optional second pass.
``"cgs2"`` and ``"mgs2"`` repeat the projections on the residual, add the
corrections to R and normalize once. R-only graphs still compute the
basis columns needed by subsequent projections. Complete QR of a tall
matrix extends Q by orthogonalizing coordinate vectors against the basis.
For example::

    from b_asic.sfg_generators import qr_decomposition

    factors = qr_decomposition(8, 3, method="mgs2", pivoting="index")

Cholesky QR requires full column rank, :math:`M\ge N` and ``pivoting="none"``.
For tall inputs choose ``"reduced"`` or ``"r"``; square inputs also support
``"complete"``. With ``mode="r"`` the last solve is omitted. CholeskyQR2
still forms :math:`Q_1` for its second Gram matrix. For example::

    from b_asic.sfg_generators import qr_decomposition

    factors = qr_decomposition(8, 3, method="cholesky2")
    r_only = qr_decomposition(8, 3, method="cholesky", mode="r")

Forming the Gram matrix squares the 2-norm condition number. The second
pass cannot repair a failed first Cholesky factorization. Use Householder
QR when the input may be rank deficient or ill-conditioned.

Only ``"givens"`` and ``"tree_givens"`` support the dedicated ``pe="givens"``
rotation. Fast Givens trades normalization for comparisons, swaps and
row-scale updates. Its name does not imply a shorter scheduled latency.

Outputs are Q in row-major order (unless omitted), then packed R. All
modes emit the same :math:`KN-K(K-1)/2` entries of R, in row order at
positions :math:`i\le j`. Zero rows in complete QR are implicit.
With ``pivoting="index"`` or ``"tournament"`` the graph appends a vector
of zero-based column indices. Both choose the largest remaining column
norm below and including the current diagonal. Ties favor the first
current column. Only index routing preserves the positions of all
nonparticipating columns. For example::

    import numpy as np
    from b_asic.sfg_generators import qr_decomposition

    A = np.array([[1., 4.], [0., 1.], [2., 0.]])
    m, n = A.shape
    k = min(m, n)
    graph = qr_decomposition(m, n, method="tree_givens", pivoting="index")
    values = np.asarray(graph.evaluate_outputs(A.ravel()))
    Q = values[:m*k].reshape(m, k)
    R = np.zeros((k, n))
    R[np.triu_indices(k, m=n)] = values[m*k:-n]
    p = values[-n:].astype(int)
    np.testing.assert_allclose(Q.T @ Q, np.eye(k), atol=1e-12)
    np.testing.assert_allclose(A[:, p], Q @ R, atol=1e-12)

The permutation has one real signal per index even for split complex
arithmetic. The factorization does not determine a numerical rank.

.. _svd-evd-methods:

Choosing an SVD or EVD method
=============================

Use :func:`~b_asic.sfg_generators.singular_value_decomposition` (SVD) for
a general matrix, or :func:`~b_asic.sfg_generators.eigenvalue_decomposition`
(EVD) for a symmetric or Hermitian matrix. All dimensions must be positive
integers. Both generators, tridiagonalization and the tridiagonal eigensolver
support three representations:

* ``data_type="real"`` (default) uses one real signal per matrix entry.
* ``data_type="complex"`` uses one native complex signal per entry, with
  real Hermitian diagonals. Vector updates use complex arithmetic.
* ``data_type="split"`` represents each complex entry with consecutive real
  and imaginary signals and uses only real operations.

Native complex graphs use :class:`~b_asic.core_operations.Absolute` for scalar
magnitudes. To lower just these operations, use ``graph.complex_to_real(Absolute)``.
Each complex magnitude then uses :class:`~b_asic.utility_operations.ComplexToReal`
followed by :class:`~b_asic.core_operations.Hypot`. Split graphs apply
``Hypot`` directly to the two components.

Eigenvalues and singular values always use one real signal each. For example,
a native complex Hermitian EVD reads the packed lower triangle and returns
the eigenvalues followed by the eigenvector matrix in row-major order:

.. code-block:: python

   from b_asic.sfg_generators import eigenvalue_decomposition

   graph = eigenvalue_decomposition(2, data_type="complex")
   d0, d1, v00, v01, v10, v11 = graph.evaluate_outputs([4, 1 + 2j, 3])

.. list-table:: Singular value decomposition
   :header-rows: 1
   :widths: 26 23 51

   * - ``method``
     - Size and input type
     - Typical properties and trade-offs
   * - ``jacobi_one_sided`` (default)
     - Any :math:`M \times N`, real or complex; best suited to :math:`M \ge N`.
     - Rotates columns of A and V. Recomputes both squared norms and one
       cross product per pair. Final ``hypot`` norms avoid cancellation in
       tracked values. Prefer this method for small singular values or
       rank-deficient inputs.
   * - ``jacobi_one_sided_tracked`` (Hestenes)
     - :math:`M \times N`, :math:`M \ge N`, real or complex.
     - Computes each squared norm once, then only one inner product per
       pair. Saves the most dot-product work on tall matrices. Subtractive
       updates can lose accuracy near rank deficiency; negative squared
       norms are clamped to zero before taking square roots.
   * - ``jacobi_two_sided``
     - :math:`N \times N`, real or complex, including singular matrices.
     - Rotates rows and columns and accumulates both factors. Useful when
       a full orthonormal basis is needed even for zero singular values.
       Real blocks use two half angles. Complex blocks use a local Gram
       rotation and a unitary left rotation built from the longer column.

SVD reads all of A in row-major order. With ``values_only=True`` it returns
only :math:`N` unsorted real singular values and omits the vector arithmetic
and output memories. By default these values are followed by
:math:`U` of size :math:`M \times N` and :math:`V`
of size :math:`N \times N`, both row-major. Reconstruct with
``(U * sigma) @ V.conj().T``. On wide inputs there are at most :math:`M`
nonzero singular values, and U cannot have :math:`N` orthonormal columns.
One-sided methods zero the U column when its singular value is below
``eps_safe``; they do not complete a null-space basis.

.. list-table:: Eigenvalue decomposition
   :header-rows: 1
   :widths: 26 23 51

   * - ``method``
     - Size and input type
     - Typical properties and trade-offs
   * - ``jacobi_two_sided`` (default)
     - :math:`N \times N`, real symmetric or complex Hermitian.
     - Keeps the lower triangle and applies unitary similarity rotations.
       Preserves signed eigenvalues. Use for indefinite or singular inputs,
       or when only eigenvalues are needed and V can be omitted.
   * - ``divide_and_conquer``
     - :math:`N \times N`, real symmetric or complex Hermitian.
     - Reduces the matrix to tridiagonal form using Givens rotations.
       Solves independent subproblems and merges their signed eigenpairs.
       Applies the inverse rotations to recover the original eigenvectors.
   * - ``jacobi_one_sided``
     - :math:`N \times N`, real symmetric or complex Hermitian positive definite.
     - Recomputes column norms and returns normalized final columns as
       eigenvectors. Avoids tracked-norm cancellation at the cost of more
       dot products. Does not recover signs for indefinite inputs.
   * - ``jacobi_one_sided_tracked`` (Hestenes)
     - :math:`N \times N`, real symmetric or complex Hermitian positive definite.
     - Maintains squared norms while rotating columns. Fewer inner products
       than the preceding method, but small eigenvalues are more sensitive
       to roundoff. No separate eigenvector accumulator is needed.
   * - ``block_power``
     - :math:`N \times N`, real symmetric or complex Hermitian, positive
       definite after shifting.
     - Orthogonal iteration from the identity using dense matrix products,
       Cholesky QR and triangular solves. Best for well-separated eigenvalues.
       Clustered spectra slow convergence; forming the Gram matrix squares
       the condition number and may cause Cholesky breakdown.

EVD reads the packed lower triangle in row order, ignoring imaginary diagonal
inputs. It returns :math:`N` real eigenvalues in column order and, unless
``values_only=True``, the row-major eigenvector matrix V. For block
power, **supply the shifted matrix** :math:`A + \mathrm{shift}\,I`; the
generator subtracts ``shift`` from each final Rayleigh quotient. Use the
smallest shift that gives a comfortably positive-definite input, since a
large shift makes the eigenvalue ratios closer to one.

Parallel cyclic Jacobi
----------------------

The ``ordering`` keyword controls the pivot sequence for all one- and
two-sided Jacobi EVD and SVD methods. Every sweep visits each pair of
columns once. The default ``"lexicographic"`` visits (0, 1), (0, 2), and
so on before moving to (1, 2). Two alternative orderings expose rounds
of disjoint pivots:

* ``"round_robin"`` fixes one index and circulates the others. For even
  :math:`N` it takes :math:`N-1` rounds, each with :math:`N/2` pairs.
  For odd :math:`N` it takes :math:`N` rounds with one idle column per round.
* ``"systolic"`` alternately pairs neighboring slots starting at slot 0 or 1,
  exchanging each pair after its rotation. The line reverses in :math:`N`
  rounds. Empty rounds are omitted. Exchanges are wiring permutations,
  not extra arithmetic or a requirement on physical PE placement.

For four columns the schedules are:

.. code-block:: text

   round_robin: (0,3) (1,2) | (0,2) (1,3) | (0,1) (2,3)
   systolic:    (0,1) (2,3) | (0,3)       | (1,3) (0,2) | (1,2)

One-sided rotations in each round operate on independent columns.
Two-sided rotations have independent pivot blocks, but the off-diagonal
blocks connecting two pairs need both transformations. Round counts are
not clock cycles. Changing the ordering can change convergence at a fixed
sweep count and the order of the output values.

.. code-block:: python

   from b_asic.sfg_generators import (
       eigenvalue_decomposition,
       singular_value_decomposition,
   )

   evd = eigenvalue_decomposition(4, ordering="round_robin")
   svd = singular_value_decomposition(6, 4, ordering="systolic")

Givens rotation processing elements
-----------------------------------

Set ``pe="givens"`` in any Jacobi EVD or SVD method to use
:class:`~b_asic.core_operations.GivensRotation` for paired updates.
For a real pair, feeding :math:`(h, g, c, s)` to the operation gives
:math:`(h', g') = (ch + sg, cg - sh)`. Native complex updates use
complex data inputs with real coefficient pairs, whereas split-complex
updates combine all-real rotations. Real two-sided SVD also uses rotations
to combine its two half angles.

Identity entries and cleared pivots remain explicit constants, and unused
rotation outputs go to sinks. This leaves simplification to constant or
sink propagation. The choice of rotation PE is independent of the pivot
and parameter operations.

.. code-block:: python

   from b_asic import GivensRotation, eigenvalue_decomposition

   graph = eigenvalue_decomposition(4, pe="givens", use_jacobi_pivot_params=True)
   expanded = graph.expand(GivensRotation)

Jacobi pivot and parameter operations
-------------------------------------

The generators always use
:class:`~b_asic.special_arithmetic_operations.ConditionalNegation` with
``zero_at_zero=False`` to multiply a real value by the sign bit of a control
signal, including for signed zero. A negative control reverses
the value's sign rather than forcing the value to be negative. To restore
the separate sign copy and multiplication, use:

.. code-block:: python

   from b_asic import ConditionalNegation

   expanded = evd.expand(ConditionalNegation)

By default the generators expose the rest of the rotation arithmetic.
Set ``use_jacobi_pivot=True`` to combine the magnitude, threshold comparison
and output selection in :class:`~b_asic.special_arithmetic_operations.JacobiPivot`.
Its threshold is an operation parameter, not a second signal input.
By default, when :math:`|x|` is below ``eps_safe`` the outputs are
:math:`(x, 0)`, so a later rotation can still read the original pivot. Otherwise they are
:math:`(0, |x|)`. The operation is used even when only its magnitude is needed.
Complex pivots are tested on their combined magnitude. Two-sided SVD
activates a block if either off-diagonal entry meets the threshold.

Set ``retain_small_pivots=False`` to discard skipped pivots instead. The
first output is then always zero and the magnitude output is unchanged.
Two-sided EVD and SVD omit the retention logic even when
``use_jacobi_pivot=False``. They also omit products by the cleared zeros
unless ``pe="givens"`` keeps the full rotation. Clearing can change the
result when nonzero pivots fall below the threshold. One-sided methods
never store their Gram pivots.

Alternatively, set ``check_pivot_threshold=False`` to pass every magnitude
to the rotation, regardless of ``eps_safe``. This is not truncation: even
a tiny nonzero pivot can trigger a 45-degree rotation at equal diagonals.
The pivot outputs are then :math:`(0, |x|)` regardless of
``retain_small_pivots``. Exact-zero guards and the one-sided normalization
threshold remain in place. The unfused tangent and complex pivot phase use
direct division in this mode: a tiny divisor can overflow a separate
reciprocal even when the quotient is bounded.

The options are independent.
Set ``use_jacobi_parameters=True`` to schedule the cosine, signed sine and
diagonal shift as three outputs of one
:class:`~b_asic.special_arithmetic_operations.JacobiParameters` operation.
The shift can have an earlier latency offset than the rotation coefficients.

.. code-block:: python

   from b_asic import JacobiParameters, JacobiPivot, eigenvalue_decomposition

   graph = eigenvalue_decomposition(
       4, ordering="round_robin", use_jacobi_pivot=True,
       use_jacobi_parameters=True, retain_small_pivots=False, pe="mads"
   )
   expanded = graph.expand(JacobiPivot).expand(JacobiParameters)

The diagonal difference and pivot magnitude remain separate signals.
This keeps the subtraction available for resource sharing and lets the
same magnitude drive the pivot test and complex phase normalization.
The generators pass zero for a skipped pivot. The ``pe`` setting applies
to the surrounding arithmetic; ``double_with_addition`` only controls the
unfused path.

Real two-sided SVD uses one parameter operation for each of its two half angles.
The divide-and-conquer eigensolvers use these options only in their 2-by-2
leaves, with a zero pivot threshold independent of the merge tolerance.
Block power does not use Jacobi rotations and rejects the operation flags.

Combined pivot and rotation
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Set ``use_jacobi_pivot_params=True`` to schedule the pivot test, parameter
calculation and real sign correction together. This takes precedence over
the individual operation flags at each rotation. The two inputs of
:class:`~b_asic.special_arithmetic_operations.JacobiPivotParams` are the
diagonal difference and the **signed** lower pivot. The four outputs are
cosine, signed sine, diagonal shift and retained pivot. Only the sine
changes sign when the pivot changes sign.

.. code-block:: python

   from b_asic import JacobiPivotParams, eigenvalue_decomposition

   graph = eigenvalue_decomposition(4, use_jacobi_pivot_params=True)
   separate = graph.expand(JacobiPivotParams)

The port layout stays fixed. The generator connects unused outputs to
:class:`~b_asic.utility_operations.Sink`, including the retained pivot
when no later rotation reads it. Complex pivots supply their
magnitude and apply the phase externally. Two-sided SVD still tests both
off-diagonal entries together before computing its rotations.

Tridiagonal divide and conquer
------------------------------

For a dense input, :func:`tridiagonalization` computes :math:`A = Q T Q^H`
using Householder reflectors (default) or Givens rotations. Its first
:math:`2N-1` entries describe T; Q follows in row-major order. Split mode
interleaves real and imaginary signals for every entry. With ``form_q=False``
the entire output can be passed directly to the tridiagonal solver:

.. code-block:: python

   from b_asic.sfg_generators import (
       tridiagonal_eigenvalue_decomposition,
       tridiagonalization,
   )

   reduce_a = tridiagonalization(3, form_q=False)
   solve_t = tridiagonal_eigenvalue_decomposition(3, values_only=True)
   packed_a = [4, 1, 3, 2, -1, 2]
   values = solve_t.evaluate_outputs(reduce_a.evaluate_outputs(packed_a))

To recover eigenvectors of A, retain Q and multiply it by the eigenvector
matrix of T. The dense ``method="divide_and_conquer"`` path does this
implicitly using the stored Givens rotations.

If the matrix is already tridiagonal, skip the dense reduction by using
:func:`tridiagonal_eigenvalue_decomposition`. Supply the main diagonal
first, then the lower off-diagonal, as in the symmetric case of
:func:`tridiagonal_matrix_inverse`. For example:

.. code-block:: python

   from b_asic.sfg_generators import tridiagonal_eigenvalue_decomposition

   graph = tridiagonal_eigenvalue_decomposition(3, values_only=True)
   # Main diagonal [2, 2, 2], subdiagonal [-1, -1].
   values = graph.evaluate_outputs([2, 2, 2, -1, -1])

Both the dense and tridiagonal eigensolvers use the
`Dongarra–Sorensen algorithm <https://doi.org/10.1137/0908018>`_.
Each split removes one coupling, modifying the two adjacent diagonal
entries. Each merge restores that coupling as a rank-one update in the
child eigenbases. The graph solves the resulting secular equation for
each root independently, with ``iterations`` rational corrections (default
20). This is graph parallelism, not a threaded Python evaluator.

Deflation keeps negligible couplings and nearly coincident poles out of
the secular equation. The tolerance is the larger of ``eps_safe`` and
eight times binary64 machine epsilon times a local spectral bound.
Choose an absolute floor appropriate for the target precision. Deflation
masks arithmetic rather than shrinking the graph at runtime. Even with
``values_only=True``, each merge needs boundary rows of its child eigenvectors.
The output order is not guaranteed to be sorted.

Graph size and precision
------------------------

These are fully unrolled graphs, not adaptive solvers. There is no fixed
dimension cutoff. A Jacobi sweep visits :math:`N(N-1)/2` pairs, so a
4-column matrix requires 6 rotations per sweep, an 8-column matrix 28,
and a 16-column matrix 120. One-sided SVD work per sweep grows as
:math:`O((M+N)N^2)`; square Jacobi sweeps and block-power iterations grow
as :math:`O(N^3)`. Start with small matrices and compare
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

   tall = singular_value_decomposition(M=8, N=3, method="jacobi_one_sided_tracked")
   hermitian = eigenvalue_decomposition(4, data_type="split")
   # Supply the packed lower triangle of A + 2*I, not A.
   shifted = eigenvalue_decomposition(3, method="block_power", iterations=20, shift=2)
