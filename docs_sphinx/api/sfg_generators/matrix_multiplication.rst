*********************
Matrix multiplication
*********************

.. currentmodule:: b_asic.sfg_generators

Both generators multiply an :math:`M \times N` matrix by an
:math:`N \times P` matrix. The conventional algorithm computes each
output independently. Strassen's algorithm trades block multiplications
for additions and subtractions, but padding can offset the savings.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Generator
     - Description
   * - :func:`matrix_multiplication`
     - Compute each output as the dot product of a row and a column.
   * - :func:`strassen_matrix_multiplication`
     - Recursively combine seven block products per split, padding dimensions
       as needed.

API reference
=============

.. autofunction:: matrix_multiplication

.. autofunction:: strassen_matrix_multiplication
