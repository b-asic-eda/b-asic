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

The correlation generators return unnormalized full linear correlations in
increasing lag order, matching ``numpy.correlate(..., mode="full")``. Choose
the sample representation when building the graph:

* ``data_type="real"`` (default) omits conjugations.
* ``data_type="complex"`` uses one complex port per sample or lag. Select
  this explicitly when passing complex values directly.
* ``data_type="split"`` uses real arithmetic and two ports per sample or lag,
  real part first. For example, ``x[0]`` becomes ``x[0]_real, x[0]_imag``.
  With ``mem=True``, address ``i`` becomes addresses ``2*i`` and ``2*i+1``.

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

   # The same two complex samples in native and split form.
   native = auto_correlation(2, data_type="complex")
   native.evaluate_outputs([1 + 2j, 3 + 4j])  # [11 + 2j, 30, 11 - 2j]
   split = auto_correlation(2, data_type="split")
   split.evaluate_outputs([1, 2, 3, 4])  # [11, 2, 30, 0, 11, -2]

All four generators accept ``mem=True`` to use memory read/write ports.
