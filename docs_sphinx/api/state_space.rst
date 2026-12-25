State-space models
==================

:meth:`~b_asic.sfg.SFG.to_ss` returns a :class:`~b_asic.state_space.StateSpace`
model with one state per delay. The matrices relate the current state
:math:`x[n]` and input :math:`u[n]` to the next state and output:

.. math::

    x[n+1] &= A x[n] + B u[n] \\
    y[n]   &= C x[n] + D u[n].

Use :attr:`~b_asic.state_space.StateSpace.equations` to display these
equations in SymPy. To keep coefficients symbolic from the start, use
``graph.to_sympy(coefficients="name").to_ss()`` instead (see :doc:`symbolic`).

.. automodule:: b_asic.state_space
   :members:
   :undoc-members:
   :show-inheritance:
