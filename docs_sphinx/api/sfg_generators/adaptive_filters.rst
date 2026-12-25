****************
Adaptive filters
****************

.. currentmodule:: b_asic.sfg_generators

Adaptive filters adjust their coefficients from one sample to the next.
The graph compares the filter output with a desired response and uses
the resulting error to update the weights. Unlike the fixed coefficients
in :doc:`digital_filters`, these weights are part of the graph's state.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Generator
     - Description
   * - :func:`adaptive_fir`
     - Build an FIR filter with least mean squares (LMS), normalized LMS or a
       custom weight update.

API reference
=============

.. autofunction:: adaptive_fir
