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
``evaluate`` are optional; they let us display, export, rewrite and join the node.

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

        def _join(self, other, *, output_index=0, input_index=0):
            if type(other) is not Negation or output_index != 0 or input_index != 0:
                return None
            x = Input()
            fused = Gain(
                -self.param("k"),
                x,
                name=other.name or self.name,
                signal_type=self.signal_type,
            )
            return SFG(x, Output(fused))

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

.. note::

   To use ``Gain`` in the :doc:`SFG GUI <sfg_gui>`, save the imports and
   class definition above in a ``.py`` file. Give ``k`` a default such as
   ``k: int = 1``, since the GUI creates operations without arguments.
   Choose **File → Load operations**, select the file, then click **Gain**
   in the **Custom operation** palette to add it to the canvas. Loading
   the file executes its top-level code.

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
implements both ``_from_Negation`` and ``_from_Absolute``. To combine two
adjacent operations, see :ref:`operation-conversion-hooks`. For larger
patterns, see :doc:`api/rewrites`.

.. _operation-export-hooks:

Displaying and exporting expressions
------------------------------------

``_expr(self, recursive=False)``
    Return the right-hand side as text. Use
    ``self._get_input_representations(recursive)`` for graph IDs or nested
    expressions. The ``expression`` property adds the assignment. The default
    renders a call using the class name.

``_sympy(self, inputs, output_index, context)``
    ``inputs`` is a sequence of SymPy :class:`expressions <sympy.core.expr.Expr>`
    in input-port order. The exporter converts :class:`~sympy.logic.boolalg.Boolean`
    predicates to :class:`~sympy.functions.elementary.piecewise.Piecewise` expressions
    (1 for true, 0 for false) unless they drive the condition port of
    ``Select``, where they remain symbolic predicates.

    Return **one** SymPy scalar expression or Boolean predicate for the
    output port specified by ``output_index`` (zero-based), not a string
    or a list. Use ``context.sp`` for SymPy functions and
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

.. _operation-conversion-hooks:

Conversion and simplification
-----------------------------

Use :meth:`~b_asic.sfg.SFG.rewrite` to replace one operation and
:meth:`~b_asic.sfg.SFG.join` to combine a producer with a direct consumer.
Both methods rewire a copy of the graph. Their hooks must not modify the
original operations or connect the replacement to the original graph.

``_rewrite_Substitute(self)``
    Define this on the **source** operation. Return a fresh operation or
    SFG with the same ports in the same order. Return ``None`` to skip this
    instance without trying the fallback. For example, ``Gain._rewrite_Negation``
    accepts only a gain of :math:`-1`.

``_from_Source(cls, op)``
    Define this as a ``@classmethod`` on the **replacement** class. B-ASIC
    calls it only when the source has no ``_rewrite_Substitute`` method.
    It must return a fresh operation or SFG with matching ports. Both
    suffixes are Python class names, not graph IDs or ``type_name()`` values.
    See :ref:`operation-rewrite-hooks` for both directions of the conversion.

``_join(self, other, *, output_index=0, input_index=0)``
    Define this on the **producer**, even for a backward join. The edge runs
    from ``self.output(output_index)`` to ``other.input(input_index)``.
    Return ``None`` if the pair, ports or parameter settings are unsupported.
    Otherwise return an independent, combinational, single-rate SFG, even
    when the replacement contains only one operation.

    Start with the consumer's input list and replace the connected input
    with all producer inputs in port order. Keep the consumer's output
    order. For example, joining a product into the second input of
    :math:`c - a b` requires replacement inputs ``[c, a, b]``, whereas
    :math:`a b - c` requires ``[a, b, c]``.

    The ``Gain`` hook above folds a following negation into the coefficient:

    .. code-block:: python

        x = Input()
        original = SFG(x, Output(Negation(Gain(3, x))))
        assert len(original.find_joins(Gain, other=Negation)) == 1
        joined = original.join(Gain, other=Negation)
        backward = original.join(Negation, "backward", other=Gain)
        assert joined.find_by_type(Gain)[0].param("k") == -3
        assert joined.evaluate(2) == backward.evaluate(2) == -6

    The graph preserves other uses of the producer. Pass
    ``allow_duplication=False`` to skip shared producers. A join can remove
    an intermediate rounding step, so check finite-precision behavior and
    set timing for the new operations before scheduling.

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

Scheduling
----------

Set latency and execution time before scheduling, either on the graph or by
passing timing arguments through to the base constructor. For example,
``latency=3, execution_time=1`` means that the result is available three
cycles after the inputs arrive, but the hardware can accept new inputs
every cycle. Execution time does not add pipeline stages.

Setting a single latency places all inputs at offset zero and all outputs
at that latency. Use ``latency_offsets`` for individual port timing and see
:doc:`api/operation` for physical port sharing. Operations sharing a processing
element (PE) must have the same latency and compatible port mappings.

VHDL generation
---------------

If no built-in printer handles your operation, add a static ``_vhdl`` method
to the class. It generates the arithmetic core for **all** operations
scheduled on one PE. The printer builds the surrounding entity, generates
the controls and inserts the pipeline registers. For most operations,
the hook only needs to describe combinational logic.

Consider a selector with two inputs and one output of the same type.
Its constructor stores a Boolean parameter with
``self.set_param("use_left", flag)``. The printer supplies the operands
``op_0`` and ``op_1`` and the control ``use_left``. The hook declares and
drives the result:

.. code-block:: python

    @staticmethod
    def _vhdl(pe, dt, **kwargs):
        result_type = dt.for_port(pe, 0, output=True).type_str
        declarations = f"    signal res_overflow_0 : {result_type};\n"
        entry = pe.control_table["use_left"]
        if kwargs.get("specialize_selector", False) and entry.is_static:
            result = "op_0" if entry.get_static_value() else "op_1"
        else:
            result = "op_0 when use_left = '1' else op_1"
        statements = f"    res_overflow_0 <= {result};\n"
        return [], (declarations, statements)

The hook returns ``(output_widths, (declarations, statements))``. The printer
places the declarations before the architecture's ``begin`` and the concurrent
statements after it. Here ``[]`` means the result already has the output type.

Accept ``**kwargs`` and ignore options you do not use. For example, passing
``specialize_selector=True`` to ``printer.print(...)`` or
``printer.print_ProcessingElement(pe, ...)`` lets this hook wire a fixed
choice directly. Otherwise the same conditional assignment works whether
the choice is fixed or changes each cycle.

See :ref:`sphx_glr_examples_architecture_custom_multimode_operation.py` for
a complete three-mode selector with a shared control signal and an output
register.

Operands and results
~~~~~~~~~~~~~~~~~~~~

In the signal names below, replace ``i`` with the zero-based **physical**
port number. Read ``op_0``, ``op_1``, etc. after the input registers, or
:ref:`read an earlier stage <custom-operation-input-taps>`.
The printer connects ``res_overflow_0`` to ``p_0_out`` through any output
registers, and likewise for each other output. Do not drive the entity
ports directly.

There are two ways to handle quantization and overflow:

* **In the hook:** return ``[]`` for ``output_widths``, as in the selector.
  Declare and drive each ``res_overflow_i`` in its final port type.
* **Delegate to the printer:** declare and drive each full-precision
  ``res_arith_i`` signal in the hook. Return the widths in output-port order.
  The printer generates the casts and declares and drives ``res_overflow_i``.

For fixed point, each width is ``(integer_bits, fractional_bits)`` **before**
casting. For example, multiplying two signed ``(1, 7)`` operands produces a
16-bit ``res_arith_0`` and ``output_widths = [(2, 14)]``. For a complex
fixed-point result, supply ``res_arith_0_re`` and ``res_arith_0_im`` with the
same width and return one width pair for the port.

Hook variants and data types
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The generic hook receives the VHDL data type ``dt``. For mixed ports, use
``dt.for_port(pe, i).type_str`` for input ``i`` and
``dt.for_port(pe, i, output=True).type_str`` for output ``i``.

A matching format-specific hook takes precedence over the generic hook.
Its signature is ``(pe, **kwargs)``, without ``dt``. The printer's
``vhdl_2008`` setting changes the VHDL types, not the hook name.

.. list-table:: Operand and result types inside the PE
   :header-rows: 1

   * - Hook
     - ``vhdl_2008=False`` (default)
     - ``vhdl_2008=True``
   * - ``_vhdl_fixed_point_real``
     - ``signed`` or ``unsigned``
     - ``sfixed`` or ``ufixed`` (``fixed_pkg``)
   * - ``_vhdl_fixed_point_complex``
     - ``complex`` with ``signed`` or ``unsigned`` fields
     - ``complex`` with ``sfixed`` or ``ufixed`` fields
   * - ``_vhdl_floating_point_real``
     - Packed ``std_logic_vector``
     - ``float`` (``float_pkg``)
   * - ``_vhdl_floating_point_complex``
     - ``complex`` with ``std_logic_vector`` fields
     - ``complex`` with ``float`` fields
   * - ``_vhdl_integer``
     - ``signed`` or ``unsigned``
     - ``signed`` or ``unsigned``
   * - ``_vhdl_boolean``
     - ``std_logic``
     - ``std_logic``

The first four hooks handle ``SignalType.ALGORITHM``. The last two handle
``SignalType.INTEGER`` and ``SignalType.BOOLEAN`` independently of the algorithm
format. Integer ports use the printer's ``integer_bits`` and ``integer_signed``
settings.

For example, with ``DataType((1, 7), is_complex=True)`` and the default
printer settings, B-ASIC generates this VHDL package:

.. code-block:: vhdl

    library ieee;
    use ieee.std_logic_1164.all;
    use ieee.numeric_std.all;

    package types is
        type complex is record
            re : signed(7 downto 0);
            im : signed(7 downto 0);
        end record;
    end package types;

Read the real and imaginary parts as ``op_0.re`` and ``op_0.im``. With
``vhdl_2008=True``, both fields use ``sfixed(0 downto -7)`` instead.
The printer imports the package for the PE; do not redeclare the record
in the hook.

Generated control tables
~~~~~~~~~~~~~~~~~~~~~~~~

For each control parameter, B-ASIC builds a table from the operations
scheduled on the PE. In the selector, ``entry = pe.control_table["use_left"]``
gives the Python table. In VHDL, read ``use_left`` directly. Do not redeclare
it, decode ``schedule_cnt`` or read internal ROM bits. Choose parameter names
that are valid VHDL identifiers and do not clash with the printer's names.

* **Static:** if ``entry.is_static`` is true, ``entry.get_static_value()``
  returns the shared value. The printer declares a VHDL constant.
* **Dynamic:** the printer supplies a locally decoded signal or, with
  centralized control, a PE input driven by the top-level decoder.
  ``entry.get_static_value()`` raises ``ValueError``. See
  :ref:`custom-operation-control-timing` for when to read the signal.

``entry.values`` maps operation start cycles to values.
``entry.get_used_values()`` returns a new set of distinct values. For example,
scheduled gains of ``0.5``, ``-0.25`` and ``0.5`` give ``{0.5, -0.25}``. A
static entry gives a one-element set.

**Control types are independent of the data path.** Boolean controls use
``std_logic``. Numeric controls use ``signed`` or ``unsigned`` vectors even
when the operands use ``sfixed``, ``ufixed`` or ``float``. For example, a
Python gain of ``0.5`` with one fractional bit is encoded as the integer
``1``, not as a floating-point bit pattern. Inspect ``entry.bits``,
``entry.frac_bits`` and ``entry.is_signed`` when interpreting the vector.
Complex parameters have separate ``_real`` and ``_imag`` entries, not record
fields.

Enumerated controls
^^^^^^^^^^^^^^^^^^^

Use an ``IntEnum`` with explicit hardware codes. A custom ``StrEnum`` has no
automatic hardware encoding. If your Python API accepts strings, map them
to codes before calling ``set_param``. Here the two enums share member names:

.. code-block:: python

    from enum import IntEnum, StrEnum

    class Channel(IntEnum):
        MUTE = 0
        LEFT = 1
        RIGHT = 2

    class ChannelName(StrEnum):
        MUTE = "mute"
        LEFT = "left"
        RIGHT = "right"

    def channel_code(channel):
        if isinstance(channel, str):
            return Channel[ChannelName(channel).name]
        return Channel(channel)

    assert channel_code(ChannelName.LEFT) == channel_code("left") == Channel.LEFT

In the constructor, call ``self.set_param("channel", channel_code(channel))``.
The table retains the ``IntEnum`` members. For example, with
``entry = pe.control_table["channel"]``, test
``Channel.LEFT in entry.get_used_values()`` or, for a static entry,
``entry.get_static_value() == Channel.LEFT``.

Use the same codes in ``evaluate`` and the VHDL hook. For instance,
``f"channel = {Channel.LEFT.value}"`` emits ``channel = 1``. The code is the
member's integer value, not its position in the enum. The printer infers
the width from the scheduled values, not from every member of the enum.

The built-in ``StrEnum`` types ``ComparisonType``, ``AbsNegMode`` and
``AddSubMinMaxMode`` are exceptions: B-ASIC maps their members to zero-based
indices in declaration order. Their control tables contain those integers,
not the strings or enum members.

Pipeline registers and control timing
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

By default, **insert no registers in the hook**. For latency ``L > 0``, the
wrapper inserts ``L - 1`` input stages and one output stage. At zero latency
it inserts neither. All stages, including any you implement, must advance
only on a rising edge of ``clk`` when ``en = '1'``. The ``schedule_cnt`` input
gives the current cycle in the repeating schedule.

.. _custom-operation-input-taps:

Reading inputs at different pipeline stages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The wrapper uses the same input depth for every port. You can read each input
at any existing stage. For example, with two input stages, a sample
arriving at port 0 in cycle ``t`` follows this path:

* ``t``: ``p_0_in`` is the unregistered input.
* ``t + 1``: ``p_0_in_reg_0`` holds the sample after one enabled clock edge.
* ``t + 2``: ``p_0_in_reg_1`` and ``op_0`` both hold the sample.

For port ``i`` and delay ``d`` from its arrival, use ``f"p_{i}_in"`` for
``d == 0`` and ``f"p_{i}_in_reg_{d - 1}"`` for ``1 <= d <= input_stages``.
With no input stages, ``op_0`` reads ``p_0_in`` directly.

If input 1 arrives one cycle later than input 0, read ``op_0`` and
``p_1_in_reg_0`` together at ``t + 2`` for the same operation. Reading an
earlier stage does not retime controls or output registers.

Placing registers inside the core
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

To move stages into the core, use ``pe_registers`` to specify the stages
left **outside** it as ``(input_stages, output_stages)``. The PE entity name
takes precedence over the operation type name. The hook receives the
options, not a resolved register count. For uniform port timing, calculate
the number of internal stages as follows:

.. code-block:: python

    latency = pe.processes[0].operation.latency
    splits = kwargs.get("pe_registers", {})
    split = splits.get(pe.entity_name, splits.get(pe.operation_type.type_name()))
    internal_stages = 0 if split is None else latency - sum(split)

The printer rejects a split that exceeds the latency and warns if the
split accounts for fewer stages. In the latter case the hook must implement
the remaining stages. The printer does not infer them from the VHDL.

.. _custom-operation-control-timing:

Aligning controls with data
^^^^^^^^^^^^^^^^^^^^^^^^^^^

For an operation starting at ``t`` with ``n`` wrapper input stages, dynamic
controls arrive at ``t + n`` by default, alongside operands with input
offset zero. They may change on the next enabled cycle. Static controls
are always available.

To change when a control arrives, set its ``control_cycle`` to an integer
``k`` from zero through the operation latency. The control arrives at
``t + k``, not ``t + n + k``. Include any input offset in ``k``. This option
does not move the data or change the latency.

For example, suppose you modify the selector hook to register both
operands once before selecting. For a latency of three, leave one stage
on each side of the core and request ``use_left`` at cycle two:

.. code-block:: python

    vhdl = printer.print_ProcessingElement(
        pe,
        pe_registers={pe.entity_name: (1, 1)},
        control_cycle={pe.entity_name: {"use_left": 2}},
    )

* ``t``: the operands arrive at ``p_0_in`` and ``p_1_in``.
* ``t + 1``: the wrapper presents ``op_0`` and ``op_1``. Without the override,
  ``use_left`` would arrive here.
* ``t + 2``: the selector reads the internally registered operands and the
  matching ``use_left`` value.
* ``t + 3``: the output register presents the result at ``p_0_out``.

``pipeline_pe_control=True`` registers the control itself. The printer
decodes it one cycle earlier, wrapping around the schedule if needed, so
the control still reaches the core in the requested cycle.
