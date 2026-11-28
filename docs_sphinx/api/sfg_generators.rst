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

API reference
=============

.. automodule:: b_asic.sfg_generators
   :members:
