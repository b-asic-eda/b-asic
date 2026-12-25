SFG analysis
============

Use :meth:`~b_asic.sfg.SFG.to_sympy` to derive and simplify expressions for
the outputs and delay updates of a signal flow graph (SFG). To prove
properties of the graph over the real numbers, export it to Lean 4 with
:meth:`~b_asic.sfg.SFG.to_lean`.

For a linear, single-rate graph, :meth:`~b_asic.sfg.SFG.to_ss` gives the
state-space matrices, :meth:`~b_asic.sfg.SFG.to_tf` gives the transfer
function coefficients, and :meth:`~b_asic.sfg.SFG.to_zpk` gives the zeros,
poles, and gain. For a multirate graph, first use
:meth:`~b_asic.sfg.SFG.to_single_rate` and retain the phase mappings to
interpret the inputs and outputs of the normalized graph.

.. toctree::
    :maxdepth: 1

    symbolic.rst
    lean.rst
    state_space.rst
    transfer_function.rst

Graph structure and timing
--------------------------

* **Feedback:** Check :attr:`~b_asic.sfg.SFG.is_recursive` to detect cycles
  or inspect :attr:`~b_asic.sfg.SFG.loops` to see which ports each loop traverses.
* **Parallelism:** :meth:`~b_asic.sfg.SFG.get_precedence_list` groups output
  ports by dependency level. :meth:`~b_asic.sfg.SFG.precedence_histogram`
  plots the number of operations at each level, ignoring latencies and
  resource limits.
* **Timing:** With operation latencies set, use
  :meth:`~b_asic.sfg.SFG.critical_path_time` for the critical path and
  :meth:`~b_asic.sfg.SFG.iteration_period_bound` for the lower bound on the
  iteration period imposed by feedback.
* **Resources:** :meth:`~b_asic.sfg.SFG.operation_counter` counts operations
  by type. With execution times set, :meth:`~b_asic.sfg.SFG.resource_lower_bound`
  gives a lower bound on the number of resources of a given type needed
  to meet a target schedule time.
