SFG Generators
==============

.. module:: b_asic.sfg_generators

Each generator builds a signal flow graph (:class:`~b_asic.sfg.SFG`) for
a specific algorithm. Choose a topic below to compare the available
generators and see their parameters, inputs and outputs.

For example, to build a two-tap moving average filter::

    from b_asic.sfg_generators import fir

    graph = fir([0.5, 0.5])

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
