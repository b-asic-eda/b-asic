**************************
``b_asic.wdf_operations``
**************************

Use :meth:`~b_asic.sfg.SFG.normalize_wdf_adaptors` to return a normalized
graph, or call ``adaptor.normalize()`` on a series or parallel adaptor to
normalize it in place. The largest coefficient becomes the dependent one,
computed as ``2 - sum(stored)``. For example, a three-port adaptor with
``value=(1.25, 0.5)`` swaps input and output pair 0 with pair 2 and stores
``(0.25, 0.5)``. Existing connections follow the port pairs.

Reflection-free three-port adaptors keep port 1 fixed and store the smaller
of ``value`` and ``1 - value``. Symmetric two-port adaptors are unchanged.

.. inheritance-diagram:: b_asic.wdf_operations
   :parts: 1
   :top-classes: b_asic.graph_component.GraphComponent, b_asic.port.SignalSourceProvider

.. automodule:: b_asic.wdf_operations
   :members:
   :undoc-members:
   :show-inheritance:
