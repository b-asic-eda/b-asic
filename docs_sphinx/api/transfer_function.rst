Transfer functions
==================

:meth:`~b_asic.sfg.SFG.to_tf` returns a
:class:`~b_asic.transfer_function.TransferFunction` with a numerator for
each input and a shared denominator. For example, inspect the coefficients
and roots of a first-order filter:

.. code-block:: python

    from b_asic.sfg_generators import direct_form_2_iir

    graph = direct_form_2_iir([1, 0.25], [1, -0.5])
    tf = graph.to_tf()
    numerator, denominator = tf["in0"]
    zeros, poles, gain = tf.zpk()["in0"]  # Zero at -0.25, pole at 0.5, gain 1

If you only need the zeros, poles, and gain, call
:meth:`~b_asic.sfg.SFG.to_zpk` directly. For a symbolic transfer matrix,
see :doc:`symbolic`.

.. automodule:: b_asic.transfer_function
   :members:
   :undoc-members:
   :show-inheritance:
