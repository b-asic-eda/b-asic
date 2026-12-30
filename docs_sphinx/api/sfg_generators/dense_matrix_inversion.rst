**********************
Dense matrix inversion
**********************

.. currentmodule:: b_asic.sfg_generators

These generators compute the inverse of a dense square matrix. Most
use the packed lower triangle of a symmetric or Hermitian matrix. For a
general matrix, use :func:`lu_matrix_inverse` or
:func:`gauss_jordan_matrix_inverse`, or set ``structure="general"``
in :func:`qr_matrix_inverse` or :func:`schur_matrix_inverse`.
For matrices with a known diagonal or block pattern, see
:doc:`structured_matrix_inversion`.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Generator
     - Description
   * - :func:`lu_matrix_inverse`
     - Invert a general matrix using pivoted LU and either a triangular
       solve or a product of inverses. Uses full row-major input and output.
   * - :func:`gauss_jordan_matrix_inverse`
     - Invert a general matrix with tournament or index-based partial
       pivoting, or without pivoting. Uses full row-major input and output.
   * - :func:`qr_matrix_inverse`
     - Use Householder, Givens, Gram-Schmidt or Cholesky QR for nonsingular
       general, symmetric or Hermitian matrices.
   * - :func:`cholesky_matrix_inverse`
     - Invert a positive-definite matrix using Cholesky factors, with
       direct equations, substitution, recursive or hybrid inversion.
   * - :func:`ldlt_matrix_inverse`
     - Use unpivoted LDLT with direct equations, substitution, recursive
       or hybrid inversion.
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

.. autofunction:: lu_matrix_inverse

.. autofunction:: gauss_jordan_matrix_inverse

.. autofunction:: qr_matrix_inverse

.. autofunction:: cholesky_matrix_inverse

.. autofunction:: ldlt_matrix_inverse

.. autofunction:: block_cholesky_matrix_inverse

.. autofunction:: block_ldlt_matrix_inverse

.. autofunction:: tile_ldlt_matrix_inverse

.. autofunction:: analytical_block_matrix_inverse

.. autofunction:: schur_matrix_inverse

.. autoclass:: Leaf

QR inversion and column pivoting
================================

All four inverse modes support the Householder and Givens methods
with or without :ref:`column pivoting <qr-methods>`.
For :math:`AP=QR`, the graph computes :math:`R^{-1}Q^H`
and replays column exchanges in reverse as row exchanges, returning
:math:`A^{-1}=PR^{-1}Q^H`. Pivoted graphs restore row order before
packing and do not output a separate permutation.

Only ``mode="mult"`` and ``mode="implicitq"`` explicitly invert :math:`R`.
By default, ``upper_method="backward"`` starts at the last diagonal entry
and works up by rows. With ``upper_method="substitution"``, the first columns
of the inverse can be computed while QR is still producing later columns.
Recursive and hybrid inversion use the same merge rules on :math:`R^T` as
on :math:`U^T` in LU. For example, invert the leading four columns recursively
with merge B and finish the remaining columns by substitution::

    from b_asic.sfg_generators import qr_matrix_inverse

    graph = qr_matrix_inverse(
        8, structure="general", mode="implicitq",
        upper_method="hybrid", upper_hybrid_split=4, upper_merge_method="B",
    )

Omit these options for ``"eqs"`` and ``"implicitq_eqs"``, which solve triangular
systems directly.

Gram-Schmidt (``"cgs"``, ``"cgs2"``, ``"mgs"`` and ``"mgs2"``) also supports
column pivoting. Choose ``mode="eqs"`` or ``mode="mult"``: these methods
construct the basis directly and have no implicit rotations or reflectors
to replay. Both modes reuse the reciprocal diagonal from normalization.

``method="cholesky"`` and ``method="cholesky2"`` support ``mode="eqs"``
and ``mode="mult"`` without column pivoting. Both reuse the reciprocal
diagonal from each Cholesky pass. Unlike :func:`cholesky_matrix_inverse`,
these methods factor the Gram matrix, not the input itself. The input need
not be Hermitian or positive definite, but the computed Gram matrix must
be positive definite.

:func:`qr_matrix_inverse` defaults to ``structure="hermitian"``, with
packed lower-triangular input and output. For complex symmetric matrices
use ``structure="symmetric"`` to reflect entries without conjugation and
preserve complex diagonals.

For general matrices, supply all entries in row-major order. All four
inverse modes return the full inverse in that same order::

    import numpy as np
    from b_asic.sfg_generators import qr_matrix_inverse

    matrix = np.array([[1., 2.], [3., 4.]])
    graph = qr_matrix_inverse(
        2, structure="general", method="givens", pivoting="tournament",
    )
    inverse = np.reshape(graph.evaluate_outputs(matrix.ravel()), (2, 2))
    np.testing.assert_allclose(inverse, np.linalg.inv(matrix))

LU and Gauss-Jordan pivoting
============================

:func:`lu_decomposition` and :func:`lu_matrix_inverse` use the same
row-routing choices as :func:`gauss_jordan_matrix_inverse`. For
:math:`PA=LU`, the LU inverse graph computes :math:`Y=U^{-1}L^{-1}`
and returns :math:`YP`. All three recovery modes reuse the pivot
reciprocals and replay the row exchanges in reverse order on the columns.
No mode forms a permutation matrix.

* ``mode="eqs"`` (default) inverts :math:`U` and solves :math:`YL=U^{-1}`.
* ``mode="eqs_left"`` inverts :math:`L` and solves :math:`UY=L^{-1}`.
* ``mode="mult"`` forms both inverses independently and multiplies them.
  Entry :math:`Y_{ij}` only needs terms with :math:`k \geq \max(i,j)`.

The order in which the factors become available can affect graph depth.
For example, the first row of :math:`U` is fixed after the first pivot,
but later pivots can still reorder entries in the first column of :math:`L`.
Use ``lower_method`` and ``upper_method`` to select the dependency order
for each explicit inverse. This example uses a recursive merge for
:math:`L` and a recursive leading block followed by substitution for
:math:`U`::

    from b_asic.sfg_generators import lu_matrix_inverse

    graph = lu_matrix_inverse(
        8, mode="mult",
        lower_method="recursive", lower_merge_method="D",
        upper_method="hybrid", upper_hybrid_split=4, upper_merge_method="B",
    )

Each pivoting strategy uses a fixed graph. Run-time pivot choices change
the values passed by multiplexers, not the memory addresses or the
number of stages.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - ``pivoting``
     - Row routing
   * - ``"tournament"`` (default)
     - Compare pairs of rows in a tree. Advance winners and retain losers
       for elimination. Other rows may change order.
   * - ``"index"``
     - Route the winner to the pivot position. Combine the Boolean comparison
       results down the tree to route the old pivot to the winning row only,
       without encoding or comparing integer row indices. All other rows
       retain their positions.
   * - ``"none"``
     - Skip comparisons and row exchanges. Requires nonzero pivots even
       when the input itself is nonsingular.

Both trees choose the greatest magnitude in the active column, breaking
ties by the lowest current row index. Tournament routing uses one
``ConditionalSwap`` per pair of variable entries. When one or both branches
are known identity entries, the graph uses
``ConstantSemiSelect`` or ``ConstantSelect`` instead.

For example, this matrix needs a row swap in the first stage::

    from b_asic.sfg_generators import gauss_jordan_matrix_inverse, lu_matrix_inverse

    for generator in (lu_matrix_inverse, gauss_jordan_matrix_inverse):
        graph = generator(2, pivoting="index", singular_output=True)
        *inverse, failed = graph.evaluate_outputs([0, 1, 1, 0])
        assert inverse == [0, 1, 1, 0] and failed == 0

In both inverse graphs, each pivot uses a single-output ``SafeReciprocal``
by default.
With ``singular_output=True``, ``SafeReciprocalWithIndicator`` also flags
zero pivots. Discard the matrix if the final flag is 1.
The flag reports an exactly zero computed pivot, not a condition estimate.
It occupies one real output even with ``data_type="split"``, after all
interleaved real and imaginary components.

LDLT and Cholesky inversion modes
=================================

:func:`ldlt_matrix_inverse` and :func:`cholesky_matrix_inverse` support
four ways to compute the inverse after factorization::

    from b_asic.sfg_generators import cholesky_matrix_inverse, ldlt_matrix_inverse

    ldlt = ldlt_matrix_inverse(8, mode="recursive", merge_method="B")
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

In both recursive and hybrid modes, ``merge_method`` selects the
:ref:`triangular merge at each level <triangular-merge-methods>`.
The default A exposes independent diagonal blocks and balanced sums.
B can start the forward solve before the trailing block inverse is ready,
which can improve overlap with factorization. Compare complete graphs for
the intended arithmetic and resource limits.
The separate block and tiled generators retain their existing modes.

Schur-complement matrix inversion
=================================

``schur_matrix_inverse`` supports balanced recursion by default, using analytical
inverses for terminal blocks of size one or two. The partition is fixed when the
SFG is generated. The selected pivot blocks and their Schur complements must be
nonsingular. Pivoting within QR leaves never changes the outer partition.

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
QR leaves accept ``method``, ``pivoting``, ``mode`` and, when forming :math:`R^{-1}`,
``upper_method``, ``upper_merge_method`` and ``upper_hybrid_split``.
LDLT and Cholesky accept ``mode``
and the corresponding ``merge_method`` and ``hybrid_split`` options,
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
