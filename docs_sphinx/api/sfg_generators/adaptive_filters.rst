****************
Adaptive filters
****************

.. currentmodule:: b_asic.sfg_generators

Adaptive filters learn from an input ``x`` and a desired response ``d``.
Each graph returns the prediction ``y`` and the error ``e = d - y`` **before**
applying the current update. Unlike the filters in :doc:`digital_filters`,
these graphs carry the adaptation state between samples or blocks.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Generator
     - Description
   * - :func:`lms`
     - Time-domain FIR with sample-wise, delayed, block or delayed block
       adaptation. Choose a :ref:`weight update <lms-update-methods>`.
   * - :func:`frequency_domain_lms`
     - Implement the same block update using FFT convolution and correlation.
   * - :func:`rls`
     - Recursive least squares (RLS) with an inverse covariance matrix.
   * - :func:`qrd_rls`
     - Solve the same least-squares problem using incremental QR rotations.
   * - :func:`lattice_lms`
     - Adapt forward and backward predictors and an output ladder using LMS.
   * - :func:`lattice_rls`
     - Use a least-squares lattice with storage linear in the number of taps.

Choosing a data type
====================

All six generators use ``data_type="real"`` by default. Choose the mode
when building the graph, before supplying samples to the simulator:

* ``"real"`` uses real samples and real initial weights. The time-domain
  updates omit conjugations. :func:`frequency_domain_lms` still uses complex
  spectra internally but keeps predictions and weight corrections real.
* ``"complex"`` uses one native complex port per sample and conjugates the
  appropriate terms in the update. Select this mode explicitly for existing
  simulations that supply complex samples on single ports.
* ``"split"`` implements the same complex filter with real arithmetic. Each
  port becomes an adjacent real/imaginary pair. For example,
  ``rls(4, data_type="split")`` takes ``x_real, x_imag, d_real, d_imag`` and
  returns ``y_real, y_imag, e_real, e_imag``. Block ports follow the same
  pattern: ``x[0]_real, x[0]_imag, x[1]_real, x[1]_imag, ...``.

In both complex modes, supply one complex initial weight per tap, not
separate real and imaginary values. Custom LMS updates also receive one
port per complex value. In split mode the graph is converted after the
callback runs, so its operations must support
:meth:`~b_asic.sfg.SFG.complex_to_real`.

.. _lms-update-methods:

LMS weight updates
==================

Use the same ``update_method`` with :func:`lms` and
:func:`frequency_domain_lms`. The table gives the
correction added to weight :math:`w_k` for one sample. Write
:math:`u_k=x[n-k]`, :math:`\mu` for ``step_size``, and
:math:`c_k=\mu e u_k^*` for the ordinary LMS correction.

.. list-table::
   :header-rows: 1
   :widths: 20 32 48

   * - ``update_method``
     - Correction
     - Description
   * - ``"lms"``
     - :math:`c_k`
     - **Least mean squares** (default). Use a fixed step chosen for the
       input power.
   * - ``"nlms"``
     - :math:`c_k/(\epsilon+\sum_j |u_j|^2)`
     - **Normalized LMS** scales the step by the input energy.
       ``epsilon`` keeps the denominator positive during silence.
   * - ``"leaky"``
     - :math:`c_k-\mu\lambda w_k`
     - **Leaky LMS** gradually decays the weights to limit drift.
       ``leakage`` sets :math:`\lambda`.
   * - ``"sign_error"``
     - :math:`\mu\,\mathrm{sign}(e)u_k`
     - **Sign-error LMS** keeps the direction of the error but discards
       its magnitude.
   * - ``"sign_data"``
     - :math:`\mu e\,\mathrm{sign}(u_k)`
     - **Sign-data LMS** uses each input sign to select the direction
       of the scaled error.
   * - ``"sign_sign"``
     - :math:`\mu\,\mathrm{sign}(e)\mathrm{sign}(u_k)`
     - **Sign-sign LMS** adds or subtracts a fixed step, or makes no
       change if either operand is zero.
   * - ``"vss"``
     - :math:`c_k |e|^2/(T+|e|^2)`
     - **Variable-step LMS** reduces the effective step for small errors.
       At error power ``vss_threshold`` (:math:`T`), the step is half of
       ``step_size``.
   * - ``"pnlms"``
     - :math:`g_k c_k/(\epsilon+\sum_j g_j |u_j|^2)`
     - **Proportionate NLMS** gives larger weights more of the update
       for sparse responses. Floor each magnitude at ``proportionate_floor``,
       then normalize these values to sum to one to obtain :math:`g_k`.
   * - ``"za_lms"``
     - :math:`c_k-\mu\rho\,\mathrm{sign}(w_k)`
     - **Zero-attracting LMS** encourages sparse weights with an L1
       penalty. ``attraction`` sets :math:`\rho`. The sign is the unit phase
       :math:`w_k/|w_k|` above magnitude ``epsilon`` and zero otherwise,
       so FFT roundoff cannot trigger a full attraction step.
   * - ``"lmf"``
     - :math:`c_k |e|^2`
     - **Least mean fourth** emphasizes large errors. The correction grows
       cubically with error magnitude, so choose the step accordingly.
   * - Callable
     - :math:`w'_k-w_k`
     - **Custom update**. Return proposed weights :math:`w'_k` from
       ``update(weights, samples, error, step_size)``. See :func:`lms`
       for a graph-building example.

The three sign-based LMS rules require real data. They use
:class:`~b_asic.special_arithmetic_operations.ConditionalNegation` directly,
with :math:`\mathrm{sign}(0)=0` for both signed zeros. Expanding it produces
two comparisons and two nested selectors, without a multiplier.
The other built-in rules support complex data.
The sign operations apply only to adaptation, not to the FIR prediction.

Choosing a graph
================

Set ``block_size`` to the number of samples processed together and ``delay``
to the number of **additional blocks** in the adaptation path. The default
is one sample per block with no extra delay.

.. list-table::
   :header-rows: 1
   :widths: 23 37 40

   * - Structure
     - Example
     - Data used to update the current weights
   * - Ordinary LMS
     - ``lms(8)``
     - Current sample and error.
   * - Delayed LMS
     - ``lms(8, delay=2)``
     - Sample vector and error from two samples ago.
   * - Block LMS
     - ``lms(8, block_size=4)``
     - Four sample vectors and errors from the current block.
   * - Delayed block LMS
     - ``lms(8, block_size=4, delay=1)``
     - Four sample vectors and errors from the previous block.

For example, compare the time-domain and FFT implementations of delayed
block NLMS with the same input streams:

.. code-block:: python

    from b_asic.sfg_generators import frequency_domain_lms, lms

    direct = lms(8, block_size=4, delay=1, update_method="nlms")
    transformed = frequency_domain_lms(8, block_size=4, delay=1, update_method="nlms")
    for graph in (direct, transformed):
        print(graph.operation_counter())

The delay affects only adaptation. Both graphs still predict the current
block and report its errors. Sample and error histories start at zero.

For block processing, one graph iteration consumes consecutive samples
on parallel ports. With ``block_size=2``, connect inputs in the order
``x[0], x[1], d[0], d[1]`` and read ``y[0], y[1], e[0], e[1]``.
Both block generators hold the weights fixed and sum the table's
corrections, including penalties, without dividing by the block size.
Normalization is per sample. A custom callback runs once per position at
graph construction, always with the same weight ports. The FFT graph uses
time-domain ports for callbacks and applies built-in sign operations
before transforming the samples or errors. A block size of one gives
the corresponding sample-by-sample update.

API reference
=============

.. autofunction:: lms

.. autofunction:: frequency_domain_lms

.. autofunction:: rls

.. autofunction:: qrd_rls

.. autofunction:: lattice_lms

.. autofunction:: lattice_rls
