***************************
Structured matrix inversion
***************************

.. currentmodule:: b_asic.sfg_generators

When the input has a known structure, these generators use only the
entries needed to specify it, such as a set of diagonals or a sequence
of blocks. The inverse need not have the same structure as the input.
For matrices without these patterns, see :doc:`dense_matrix_inversion`.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Generator
     - Description
   * - :func:`toeplitz_matrix_inverse`
     - Invert a matrix with constant diagonals using Levinson recurrences or QR.
   * - :func:`vandermonde_matrix_inverse`
     - Construct the inverse from distinct nodes using Lagrange or Newton
       interpolation.
   * - :func:`hankel_matrix_inverse`
     - Reduce a matrix with constant anti-diagonals to Toeplitz form before
       inversion.
   * - :func:`tridiagonal_matrix_inverse`
     - Use determinant recurrences for a matrix with three adjacent diagonals.
   * - :func:`bidiagonal_matrix_inverse`
     - Use product recurrences for a lower or upper bidiagonal matrix.
   * - :func:`triangular_matrix_inverse`
     - Invert a lower or upper triangular matrix by substitution, recursion
       or both, with configurable A, B and D recursive merges.
   * - :func:`block_toeplitz_matrix_inverse`
     - Apply block Levinson recurrences to a matrix with constant block
       diagonals.
   * - :func:`block_tridiagonal_matrix_inverse`
     - Apply block Thomas elimination followed by backward recurrences.

API reference
=============

.. autofunction:: toeplitz_matrix_inverse

.. autofunction:: vandermonde_matrix_inverse

.. autofunction:: hankel_matrix_inverse

.. autofunction:: tridiagonal_matrix_inverse

.. autofunction:: bidiagonal_matrix_inverse

.. autofunction:: triangular_matrix_inverse

.. autofunction:: block_toeplitz_matrix_inverse

.. autofunction:: block_tridiagonal_matrix_inverse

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
    recursive = triangular_matrix_inverse(
        7, lower=False, method="recursive", merge_method="BA"
    )
    hybrid = triangular_matrix_inverse(7, method="hybrid", hybrid_split=3)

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
``lower=False`` selects upper triangular matrices. For example, upper-triangular
order for N=3 is
``(0,0), (0,1), (0,2), (1,1), (1,2), (2,2)``.

The default ``method="substitution"`` solves one row at a time.
``method="recursive"`` halves the diagonal into independent blocks down to
scalar entries, then merges them. Odd dimensions use blocks differing
by one in size.
``method="hybrid"`` inverts the leading block recursively, then solves
the remaining rows by substitution (columns for upper input). Its
``hybrid_split`` is the leading block size, from 1 to N inclusive, and
defaults to ``max(1, N // 2)``. It is only valid for the hybrid method.

.. _triangular-merge-methods:

For ``"recursive"`` and the recursive part of ``"hybrid"``, read
``merge_method`` from the root down and repeat the last letter at deeper
levels. For example, ``"BA"`` uses B at the root and A below. The same
choices apply to LDLT and Cholesky inversion. For lower triangular blocks
:math:`L=\begin{bmatrix}B&0\\C&D\end{bmatrix}`, the lower-left inverse
block :math:`Z` can be computed in three ways:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Merge
     - Computation
   * - A (default)
     - Two products: :math:`Z=-D^{-1}(CB^{-1})`.
   * - B
     - Product and forward solve: :math:`DZ=-CB^{-1}`.
   * - D
     - Product and right solve: :math:`ZB=-D^{-1}C`.

Upper triangular inputs use the transpose. All methods use cubic work.
With A throughout, balanced sums in the fully recursive graph give
:math:`O(\log^2 N)` arithmetic depth before resource constraints. B and D
introduce substitution dependencies. Rounding can differ between methods.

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
``leaf_options`` follows :func:`schur_matrix_inverse`: QR accepts ``method`` and
``mode``; LDLT/Cholesky accept ``mode`` and, where applicable, ``merge_method``
and ``hybrid_split``; analytical accepts no options.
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
