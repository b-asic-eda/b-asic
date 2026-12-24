Writing custom operations
=========================

To add a node to a signal flow graph (SFG), subclass
:class:`~b_asic.operation.AbstractOperation`. Define its ports, give it a type
name, and implement numerical evaluation. You can then use it in a graph
without registering it in B-ASIC.

Methods with a leading underscore are hooks: implement them on the operation
and call the corresponding public method on the graph. For example, call
``graph.to_sympy()``, not ``op._sympy(...)``. The graph supplies the inputs,
selects the output and handles shared nodes and delay state.

An operation with one parameter
-------------------------------

This example computes :math:`y = k x` for an integer coefficient :math:`k`.
The coefficient is a parameter, not a second signal. The methods after
``evaluate`` are optional; they let us display, export and rewrite the node.

.. code-block:: python

    from operator import index

    from b_asic import Input, Negation, Output, SFG, SignalType
    from b_asic.operation import AbstractOperation
    from b_asic.types import TypeName


    class Gain(AbstractOperation):
        is_linear = True
        _polymorphic_signal_types = frozenset(
            {SignalType.ALGORITHM, SignalType.INTEGER}
        )

        def __init__(self, k: int, in0=None, name="", signal_type=None):
            super().__init__(
                input_count=1, output_count=1, input_sources=[in0], name=name
            )
            self.set_param("k", index(k))
            self.signal_type = signal_type

        @classmethod
        def type_name(cls) -> TypeName:
            return TypeName("gain")

        def evaluate(self, x, data_type=None):
            return self.param("k") * x

        def _expr(self, recursive=False):
            (x,) = self._get_input_representations(recursive)
            return f"{self.param('k')} * {x}"

        def _sympy(self, inputs, output_index, context):
            return context.number(self.param("k")) * inputs[0]

        def _lean(self, inputs, output_index=0):
            return f"({self.param('k')} * {inputs[0]})"

        def _rewrite_Negation(self):
            if self.param("k") != -1:
                return None
            return Negation(name=self.name, signal_type=self.signal_type)

        @classmethod
        def _from_Negation(cls, op):
            return cls(-1, name=op.name, signal_type=op.signal_type)

Try the operation on its own and in a graph:

.. code-block:: python

    x = Input()
    gain = Gain(3, x, name="amplify")
    assert gain.evaluate_output(0, [4]) == 12
    graph = SFG(x, Output(gain))
    assert graph.evaluate(-2) == -6
    assert graph.find_by_type(Gain)[0].param("k") == 3

* **Ports and parameters.** Supply one source per logical input, in port
  order. Allow ``None`` for inputs that will be wired later. Graph construction
  copies operations. Store parameters with ``set_param`` and read them with
  ``param``; the copy constructor can recover required arguments such as ``k``
  by matching their names to parameter keys. Ordinary attributes are not
  automatically copied.
* **Identity.** Choose a short, distinct ``type_name()`` for graph IDs such as
  ``gain0``. The instance name (``"amplify"``) and Python class name (``Gain``)
  serve different purposes.
* **Evaluation.** Accept one argument per input and the ``data_type`` keyword.
  Return a scalar for one output or a sequence in output-port order.
  ``evaluate_output(index, input_values, ...)`` validates the result and by
  default applies output quantization when a data type is supplied. Avoid
  rounding intermediate values unless the operation requires it.
* **Algebraic properties.** The gain is linear because its coefficient is
  fixed. If linearity depends on a mode, implement ``is_linear`` as a
  property instead. Only set ``is_swappable`` if swapping the ports preserves
  the operation's behavior.
* **Signal types.** By default all ports share the algorithm signal type.
  Here either algorithm or integer signals are allowed, with one common type
  for all ports. For mixed interfaces, override ``_signal_type_constraints()``
  to return pairs of port groups and their allowed types. See
  :class:`~b_asic.comparison_operations.Comparison` for separate input and
  output groups. Inspect ``op.port_types`` for the resolved types.

.. _operation-rewrite-hooks:

Rewriting one operation
-----------------------

In :meth:`graph.rewrite(Substitute, target) <b_asic.sfg.SFG.rewrite>`,
``target`` selects the **original** operations and ``Substitute`` is the
**replacement** class. For each selected instance of ``Source``, B-ASIC
looks for the following methods in order. The suffix is the exact Python
class name, **not** the result of ``type_name()``.

1. **On the original operation:** ``op._rewrite_Substitute()``. Return a fresh
   operation or SFG. Return ``None`` to leave this instance alone; B-ASIC does
   not try the other hook in that case.
2. **On the replacement class:** ``Substitute._from_Source(op)``. This is
   called only if the first method is absent. Use a class method to construct
   and return a replacement. This lets a new class accept existing operations
   without editing them. Unlike the first hook, it must return a replacement.

If neither method exists, B-ASIC warns and skips the operation. For example,
``Gain._from_Negation`` converts a negation to a gain of :math:`-1`. In the
other direction, ``Gain._rewrite_Negation`` leaves the gain of three alone:

.. code-block:: python

    x = Input()
    original = SFG(x, Output(Negation(Gain(3, x), name="invert")))
    gains = original.rewrite(Gain, Negation)
    assert len(gains.find_by_type(Gain)) == 2
    restored = gains.rewrite(Negation, Gain)
    assert len(restored.find_by_type(Gain)) == 1
    assert restored.find_by_type(Negation)[0].name == "invert"
    assert original.evaluate(2) == gains.evaluate(2) == restored.evaluate(2) == -6

The graph builds replacements from the original operations and rewires a
copy. Do not mutate the source or connect the replacement to its neighbours.
Match the original input and output counts **and port order**. For several
nodes, return an independent SFG with fresh ``Input`` and ``Output`` boundaries;
the graph inlines it. Copy meaningful settings such as the name and signal
type explicitly. Revisit timing if the implementation changes.

For another example, :class:`~b_asic.special_arithmetic_operations.AbsNeg`
implements both ``_from_Negation`` and ``_from_Absolute``. To match a pattern
of **several original nodes**, use :doc:`api/rewrites` instead.

.. _operation-export-hooks:

Displaying and exporting expressions
------------------------------------

``_expr(self, recursive=False)``
    Return the right-hand side as text. Use
    ``self._get_input_representations(recursive)`` for graph IDs or nested
    expressions. The ``expression`` property adds the assignment. The default
    renders a call using the class name.

``_sympy(self, inputs, output_index, context)``
    Return **one** SymPy scalar expression or Boolean predicate, not a
    string or a list. Use ``context.sp`` for SymPy functions and
    ``context.number(value)`` for numerical parameters. See
    :doc:`api/symbolic` for installation and the symbolic model.

``_lean(self, inputs, output_index=0)``
    Return a Lean term as a string, using the supplied input terms rather
    than graph IDs. Parenthesize compound expressions. The exporter supplies
    the bindings and models exact real arithmetic; comparison operations
    produce propositions. See :meth:`~b_asic.sfg.SFG.to_lean`.

Both exporters pass inputs in port order and request one zero-based output
at a time. For example, a two-output butterfly can return a sum for index
zero and a difference for index one. Check the gain model with:

.. code-block:: python

    model = graph.to_sympy()
    assert model.outputs[0] == 3 * model.inputs[0]
    print(graph.to_lean())

If a hook is absent, these exporters try to expand a composite operation
through ``to_sfg()``. The default implementation calls ``evaluate`` with
``Input`` nodes, so arithmetic written with overloaded operators can already
provide a decomposition. A graph containing only a copy of the same primitive
does not provide an expansion. An unsupported primitive raises
``NotImplementedError`` on export.

Conversion and simplification
-----------------------------

These hooks have different return conventions. In particular, sign
propagation changes connections on a working copy, unlike ``rewrite``.

``_complex_to_real(self, inputs, sinks, **kwargs)``
    Build the real graph for ``complex_to_real()``. Each input is a
    ``_ComplexPair`` from ``b_asic.operation`` with ``.re`` and ``.im`` signal
    sources. Return one pair per output. Append sinks for discarded branches
    to ``sinks`` and forward conversion options to nested conversions. The
    default expands composite operations through ``to_sfg()``. For example,
    ``Gain`` needs no special hook: its multiplication expands into a built-in
    operation that already supports conversion.

    .. code-block:: python

        # The real and imaginary inputs represent 2 + 4j.
        assert graph.complex_to_real().evaluate(2, 4) == [6, 12]

``_constant_propagation(self)`` and ``_sink_propagation(self)``
    Return an SFG with matching ports, or ``None`` for no change. The defaults
    fold operations fed entirely by constants and discard operations whose
    outputs are all unused, respectively. Extend them for identities such as
    a zero gain or for partially unused outputs. A stateful operation must
    not assume constant inputs imply constant outputs across iterations.

``_negation_propagation(self, *, direction, input_indices, propagate)``
    Rewire adjacent signs on the graph copy and return whether anything
    changed. With ``propagate=False``, only cancel redundant signs. Otherwise
    move signs forward to the output or backward to selected inputs when
    algebraically valid. Preserve other consumers of shared signals.

Scheduling and VHDL
-------------------

Set latency and execution time before scheduling, either on the graph or by
passing timing arguments through to the base constructor. Latency describes
when the result is available; execution time describes when the hardware can
accept another operation. Use ``latency_offsets`` for individual port timing
and see :doc:`api/operation` for physical port sharing.

Numerical evaluation does not generate a hardware implementation. If no
built-in printer handles your operation, define a static ``_vhdl(pe, dt)``
method on the class. A format-specific hook such as
``_vhdl_fixed_point_real(pe)`` takes precedence over the generic hook.
Return ``(output_widths, (declarations, statements))``; the printer applies
casts for the listed outputs. The hook receives the entire processing
element, so account for all parameter values scheduled on it, not just
the first operation. See
:ref:`sphx_glr_examples_architecture_custom_multimode_operation.py` for a
complete example with a shared control signal and an output register.
