*********************
Matrix decompositions
*********************

.. currentmodule:: b_asic.sfg_generators

Choose a factorization based on the input matrix and the factors you
need. QR accepts general square matrices, while Cholesky and LDLT exploit
symmetry or Hermitian structure. For singular values or eigenvalues,
see :ref:`svd-evd-methods` for the available methods and their assumptions.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Generator
     - Description
   * - :func:`qr_decomposition`
     - Factor a square matrix into an orthogonal or unitary factor and an
       upper triangular factor.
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

API reference
=============

.. autofunction:: qr_decomposition

.. autofunction:: cholesky_decomposition

.. autofunction:: ldlt_decomposition

.. autofunction:: singular_value_decomposition

.. autofunction:: eigenvalue_decomposition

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
