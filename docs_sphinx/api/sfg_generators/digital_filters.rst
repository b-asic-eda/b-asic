***************
Digital filters
***************

.. currentmodule:: b_asic.sfg_generators

Choose a filter structure to match the coefficients you have. FIR filters
use an impulse response, direct-form IIR filters use numerator and
denominator coefficients, and wave digital filters (WDFs) use adaptor
coefficients. For integer sample-rate changes, a CIC filter needs no
coefficient multipliers. For coefficients that change during operation,
see :doc:`adaptive_filters`.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Generator
     - Description
   * - :func:`fir`
     - Build a direct or transposed FIR filter, optionally exploiting symmetry.
   * - :func:`direct_form_1_iir`
     - Use separate delay lines for input and output samples (direct form I).
   * - :func:`direct_form_2_iir`
     - Share one delay line between the feedback and feedforward paths (direct
       form II).
   * - :func:`cic`
     - Decimate or interpolate with cascaded integrators and combs.
   * - :func:`richards`
     - Build a Richards section from symmetric two-port adaptors.
   * - :func:`wdf_allpass`
     - Cascade Richards sections to form a wave digital allpass filter.
   * - :func:`lattice_wdf`
     - Combine two allpass branches in a lattice wave digital filter.

API reference
=============

.. autofunction:: fir

.. autofunction:: direct_form_1_iir

.. autofunction:: direct_form_2_iir

.. autofunction:: cic

.. autofunction:: richards

.. autofunction:: wdf_allpass

.. autofunction:: lattice_wdf
