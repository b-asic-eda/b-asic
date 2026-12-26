**********************
Dense matrix inversion
**********************

.. currentmodule:: b_asic.sfg_generators

These generators compute the inverse of a dense square matrix. Most
use the packed lower triangle of a symmetric or Hermitian matrix. For a
general matrix, use Schur-complement inversion with ``structure="general"``.
For matrices with a known diagonal or block pattern, see
:doc:`structured_matrix_inversion`.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Generator
     - Description
   * - :func:`qr_matrix_inverse`
     - Use QR factorization for nonsingular symmetric or Hermitian matrices.
   * - :func:`cholesky_matrix_inverse`
     - Invert a positive-definite matrix using Cholesky factors.
   * - :func:`ldlt_matrix_inverse`
     - Invert a matrix using an unpivoted LDLT factorization.
   * - :func:`block_cholesky_matrix_inverse`
     - Apply Cholesky inversion to a matrix partitioned into blocks.
   * - :func:`block_ldlt_matrix_inverse`
     - Compute the inverse using a block LDLT factorization.
   * - :func:`tile_ldlt_matrix_inverse`
     - Organize LDLT inversion as operations on matrix tiles.
   * - :func:`analytical_block_matrix_inverse`
     - Invert small blocks analytically using a preset partitioning scheme.
   * - :func:`schur_matrix_inverse`
     - Recursively invert leading blocks and their Schur complements with
       configurable leaf methods.

API reference
=============

.. autofunction:: qr_matrix_inverse

.. autofunction:: cholesky_matrix_inverse

.. autofunction:: ldlt_matrix_inverse

.. autofunction:: block_cholesky_matrix_inverse

.. autofunction:: block_ldlt_matrix_inverse

.. autofunction:: tile_ldlt_matrix_inverse

.. autofunction:: analytical_block_matrix_inverse

.. autofunction:: schur_matrix_inverse

.. autoclass:: Leaf

LDLT and Cholesky inversion modes
================================

:func:`ldlt_matrix_inverse` and :func:`cholesky_matrix_inverse` support
four ways to compute the inverse after factorization::

    from b_asic.sfg_generators import cholesky_matrix_inverse, ldlt_matrix_inverse

    ldlt = ldlt_matrix_inverse(8, mode="recursive")
    chol = cholesky_matrix_inverse(8, mode="recursive", data_type="split")
    hybrid = cholesky_matrix_inverse(8, mode="hybrid", hybrid_split=3)

* ``"eqs"`` (default) solves directly for the inverse entries without forming
  the full triangular inverse.
* ``"mult"`` forms the inverse of the lower triangular factor by substitution,
  then multiplies the inverse factors.
* ``"recursive"`` forms the same product using the recursive method of
  :func:`triangular_matrix_inverse`. LDLT has a unit triangular factor;
  Cholesky reuses the reciprocal square roots from the factorization.
  Neither needs additional reciprocals.
* ``"hybrid"`` recursively inverts the leading ``hybrid_split`` rows and
  columns of the triangular factor, then solves all remaining rows by
  substitution. The sums start with a negative term, so a late diagonal
  scaling need not be followed by a negation.

Set ``hybrid_split`` only in hybrid mode. It is fixed when the graph is
generated and defaults to ``max(1, N // 2)``. A split of 1 leaves all
off-diagonal entries to substitution; a split of N gives full recursion.

The recursive method exposes independent diagonal blocks and balanced
sums, but the factorization produces columns of the triangular factor at
different times. Substitution can overlap more effectively with it. Compare
the complete graphs for the intended arithmetic and resource limits.
The separate block and tiled generators retain their existing modes.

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

``leaf_method`` and ``leaf_options`` apply to all integer leaves. Use :class:`Leaf`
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
QR leaves accept ``method`` and ``mode``; LDLT and Cholesky accept ``mode``,
including ``leaf_options={"mode": "hybrid", "hybrid_split": 2}`` for triangular
inversion inside each leaf. The split must fit each affected leaf. Omit
it to choose half of each leaf independently, or override it in :class:`Leaf`.
This does not change the outer Schur partition.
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
