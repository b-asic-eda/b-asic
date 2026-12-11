*****************************
``b_asic.utility_operations``
*****************************

Named simulation observations
=============================

Attach a :class:`~b_asic.utility_operations.Probe` to a signal before constructing
the SFG to give that observation a name independent of its producing operation::

    from b_asic import SFG, Input, Output, Probe, Simulation

    source = Input()
    value = source + source
    Probe(value, name="accumulator")
    graph = SFG(source, Output(value))
    simulation = Simulation(graph, [[1, 2, 3]])
    simulation.run()
    key, = graph.find_result_keys_by_name("accumulator")
    trace = simulation.results[key]  # [2, 4, 6]

Probes have one input and no outputs. Both ``Simulation`` and ``FastSimulation``
record the input without additional arithmetic or quantization when
``save_results=True``. Several probes may observe the same signal, and duplicate
names return several result keys. Use ``recursive=True`` with
``find_result_keys_by_name`` to search nested SFGs and obtain hierarchical keys.
For observations on disconnected branches, explicitly provide their roots with
``SFG(..., probes=[probe])``. Saved Python graphs preserve these roots too.

Copying, flattening, and algebraic simplification retain probes and their observed
branches. Complex-to-real conversion preserves a probe's name and complex-valued
trace. Multirate ``Simulation`` records each probe at its input's sample rate;
normalize with ``to_single_rate()`` before using ``FastSimulation`` on such graphs.

``Schedule`` automatically removes probes and computations used only by probes
from an internal copy. Observations therefore introduce no scheduling constraints
or hardware resources. To obtain this graph explicitly, use
:meth:`~b_asic.sfg.SFG.without_probes`.

.. inheritance-diagram:: b_asic.utility_operations
   :parts: 1
   :top-classes: b_asic.graph_component.GraphComponent, b_asic.port.SignalSourceProvider

.. automodule:: b_asic.utility_operations
   :members:
   :undoc-members:
   :show-inheritance:
