***************************
Transforms and correlations
***************************

.. currentmodule:: b_asic.sfg_generators

These graphs process complete blocks of samples. Use a transform to
express a block in a different basis, or a correlation to measure
similarity at each lag. Both transforms require a power-of-two block
length and return outputs in natural order.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Generator
     - Description
   * - :func:`radix_2_dif_fft`
     - Compute the discrete Fourier transform with radix-2 decimation in
       frequency.
   * - :func:`walsh_hadamard_transform`
     - Compute the fast Walsh-Hadamard transform with optional normalization.
   * - :func:`auto_correlation`
     - Correlate a block with itself over all linear lags.
   * - :func:`cross_correlation`
     - Correlate two blocks of potentially different lengths over all linear
       lags.

API reference
=============

.. autofunction:: radix_2_dif_fft

.. autofunction:: walsh_hadamard_transform

.. autofunction:: auto_correlation

.. autofunction:: cross_correlation

Block ordering and examples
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

All four generators accept ``mem=True`` to use memory read/write ports.
