*********************
Matrix multiplication
*********************

.. currentmodule:: b_asic.sfg_generators

For a product :math:`AB`, the conventional algorithm computes each output
independently. Strassen's algorithm trades block multiplications for
additions and subtractions, but padding can offset the savings. For
:math:`A^H A`, the Gram matrix generator needs only one input matrix and
computes each distinct column inner product once.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Generator
     - Description
   * - :func:`matrix_multiplication`
     - Compute each output as the dot product of a row and a column.
   * - :func:`gram_matrix`
     - Compute the symmetric or Hermitian product :math:`G=A^H A`,
       returning the packed lower triangle or the full matrix.
   * - :func:`strassen_matrix_multiplication`
     - Recursively combine seven block products per split, padding dimensions
       as needed.

Gram matrix layout
==================

For an :math:`M \times N` input, :func:`gram_matrix` computes
:math:`N(N+1)/2` dot products of length :math:`M` instead of :math:`N^2`.
For real inputs, this takes :math:`MN(N+1)/2` multiplications. Full output
reuses the lower triangle, conjugating reflected entries for complex data.

The default packed order matches :func:`cholesky_decomposition`. For example,
the columns of this matrix have squared lengths 10 and 20 and inner product
14::

    from b_asic.sfg_generators import gram_matrix

    values = [1, 2, 3, 4]
    packed = gram_matrix(2)
    full = gram_matrix(2, packed=False)
    assert packed.evaluate_outputs(values) == [10, 14, 20]
    assert full.evaluate_outputs(values) == [10, 14, 14, 20]

API reference
=============

.. autofunction:: matrix_multiplication

.. autofunction:: gram_matrix

.. autofunction:: strassen_matrix_multiplication
