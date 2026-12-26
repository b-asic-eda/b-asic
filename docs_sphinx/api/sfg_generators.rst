SFG Generators
==============

.. module:: b_asic.sfg_generators

Each generator builds a signal flow graph (:class:`~b_asic.sfg.SFG`) for
a specific algorithm. Choose a topic below to compare the available
generators and see their parameters, inputs and outputs.

For example, to build a two-tap moving average filter::

    from b_asic.sfg_generators import fir

    graph = fir([0.5, 0.5])

Every generator accepts an optional ``name``. Omit it or pass ``None`` to
use the generator's default, or pass an empty string for an unnamed graph.
Implementation options such as ``mem``, ``pe`` and ``data_type`` are keyword-only
where supported. For example::

    from b_asic.sfg_generators import radix_2_dif_fft

    fft = radix_2_dif_fft(8)  # Named "8-point R2 DIF FFT".
    memory_fft = radix_2_dif_fft(8, name="Channel FFT", mem=True)

Matrix dimensions use uppercase letters such as :math:`M`, :math:`N` and
:math:`P`; indices start at zero.
Dimensions must be positive integers. A non-integer (including a Boolean)
raises ``TypeError``; an invalid size or unknown option value raises
``ValueError``.

.. toctree::
    :maxdepth: 1

    sfg_generators/digital_filters.rst
    sfg_generators/adaptive_filters.rst
    sfg_generators/transforms.rst
    sfg_generators/sorting.rst
    sfg_generators/matrix_multiplication.rst
    sfg_generators/matrix_decompositions.rst
    sfg_generators/dense_matrix_inversion.rst
    sfg_generators/structured_matrix_inversion.rst
    sfg_generators/kalman.rst
    sfg_generators/control.rst
