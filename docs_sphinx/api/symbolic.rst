Symbolic analysis with SymPy
============================

Install the optional dependency with ``pip install 'b-asic[symbolic]'``.
The :meth:`~b_asic.sfg.SFG.to_sympy` method returns a
:class:`~b_asic.symbolic.SymbolicSFG` containing one-step output expressions,
input symbols, and coefficient metadata. Graphs with delays return the subclass
:class:`~b_asic.symbolic.StatefulSymbolicSFG`, which additionally contains
simultaneous delay updates, current states, initial values, and state IDs.
Stateless results omit these state-only attributes. This uses ideal arithmetic;
finite-wordlength quantization and scheduling latency are not part of the
mathematical model.

For example, the following graph implements
``y[n] = a*y[n-1] + b*u[n]``:

.. code-block:: python

    import sympy as sp
    from b_asic import ConstantMultiplication, Delay, Input, Output, SFG

    u = Input()
    state = Delay(initial_value=3)
    y = (ConstantMultiplication(0.5, state, name="a")
         + ConstantMultiplication(2, u, name="b"))
    state.input(0).connect(y)
    graph = SFG(u, Output(y))

    model = graph.to_sympy(coefficients="name")
    model.outputs[0]       # a*x0 + b*u0
    model.next_state[0]    # a*x0 + b*u0
    model.initial_state[0] # 3
    ss = model.to_ss()     # A=[[a]], B=[[b]], C=[[a]], D=[[b]]
    H = model.to_tf()      # Matrix([[b*z/(z - a)]])
    H.subs(model.parameter_values)
    numerical_ss = ss.to_numeric()

Coefficient policies
--------------------

``"value"`` (the default) uses stored numbers, ``"name"`` uses operation names
with graph IDs as a fallback, and ``"graph_id"`` uses qualified graph IDs.
Integers and rational values remain exact; floats are not rationalized.
Constant, ConstantMultiplication, ConstantGivensRotation, and WDF adaptors
participate. ConstantGivensRotation uses suffixes ``_0`` and ``_1`` for the
cosine and sine, respectively, even when constructed from an angle. Two-port and
reflection-free three-port adaptors use one shared coefficient. General
three- and four-port adaptors use two and three independent coefficients,
respectively. Their names and qualified graph IDs have zero-based suffixes,
for example ``k_0``, ``k_1``, and ``k_2`` for a four-port adaptor named ``k``.
The dependent coefficient is derived from the same symbols, in this case
``2-k_0-k_1-k_2``. Equal numerical values do not imply shared parameters.
Duplicate names and names conflicting with input/state symbols are
disambiguated.

A mapping selects individual coefficients using their qualified graph IDs:

.. code-block:: python

    model = graph.to_sympy(coefficients={"cmul0": sp.Symbol("gain")})

For general three- and four-port adaptors, mappings use the suffixed IDs, for example
``{"ser3p0_0": sp.Symbol("alpha"), "ser3p0_1": sp.Symbol("beta")}``.

Unspecified coefficients keep their numbers. An explicit mapping can share
symbols or use expressions such as ``2*sp.Symbol("gain")``. Shared symbols must
have consistent stored values. For arbitrary expressions, provide numerical
substitutions for their symbols explicitly. ``model.parameters`` maps qualified
graph IDs to resolved expressions; ``model.parameter_values`` maps directly
assigned/generated coefficient symbols to their stored numbers.

Nested graph IDs have the form ``sfg0.cmul0`` and are preserved without changing
the source graph. Constants introduced by automatic composite expansion keep
their numerical values.

States and transfer functions
-----------------------------

All expression vectors are
:class:`immutable SymPy column matrices <sympy.matrices.immutable.ImmutableDenseMatrix>`.
Inputs and outputs follow graph interface order, with ``input_ids`` and
``output_ids`` identifying their graph nodes. In stateful results, states
follow qualified graph ID order and ``state_ids`` identifies their graph nodes.
A stateless result contains no
``states``, ``next_state``, ``initial_state``, or ``state_ids`` attributes. Explicit
``to_ss()`` conversion still provides the correctly shaped empty A, B, and C
matrices for a stateless system, with D holding its direct response.

Inputs marked ``real_valued=True`` produce :class:`symbols <sympy.core.symbol.Symbol>`
with the SymPy assumption ``real=True``. ``False`` and ``None`` leave it unspecified, so
the inputs may be real or complex. The split input and output interfaces from
``complex_to_real()`` are marked real-valued, and symbolic export preserves those
input assumptions. Real-valued operation modes assume their operands are
already real; they do not add ``re(...)`` projections. RealToComplex similarly
assembles its already-real operands directly. Explicit ComplexToReal operations
retain the necessary real/imaginary projections, which SymPy simplifies when
its input is known to be real.

Comparison predicates and their named subclasses can drive Select operations.
Select and ReplaceZero produce SymPy
:class:`~sympy.functions.elementary.piecewise.Piecewise` expressions. Intermediate
comparison results remain predicates for selection; comparisons exposed as graph
outputs, delay updates, or arithmetic inputs use 0/1 ``Piecewise`` indicators.
Select conditions are assumed to come from Comparison operations or subclasses.

CopySign uses ``Piecewise((-Abs(a), b < 0), (Abs(a), True))``: the magnitude
comes from the first input and the sign from the second. Real arithmetic does
not distinguish signed zeros, so both zero sign inputs select the positive
magnitude in SymPy and Lean. Numerical simulation still follows
``math.copysign``, including signed zeros. ReciprocalSquareRoot exports as
``1/sqrt(x)`` and as ``1 / Real.sqrt x`` in Lean, using the existing square-root
and reciprocal conventions of each backend.

Hypot exports as ``sqrt(a**2 + b**2)`` for two real inputs. Numerical
simulation uses ``hypot`` directly to avoid overflow or underflow in the
intermediate squares.

DontCare exports as SymPy :class:`nan <sympy.core.numbers.NaN>`.
It disappears when an operation ignores that input and remains visible
if it reaches an output. Lean omits unused inputs during composite expansion;
a DontCare that is still referenced cannot be
represented as a Lean real value and raises NotImplementedError.

Nonlinear graphs retain their expressions, but ``to_ss()`` and ``to_tf()``
require equations affine in inputs and states. Affine offsets are preserved as
``ss.state_offset`` and ``ss.output_offset``. The output-by-input transfer matrix
is ``C*(z*I - A)**(-1)*B + D``; it describes the input-dependent response with
zero initial state. ``ss.zero_input_response()`` separately returns the
unilateral Z transform of the response to initial values and constant offsets.
The numerical StateSpace class cannot retain nonzero affine offsets, so
``ss.to_numeric()`` rejects them.

Use ``model.to_tf(z=sp.Symbol("q"))`` to select a transform variable. With no
states the transfer matrix is simply D. Multiple inputs/outputs and graphs
without inputs are supported. Combinational algebraic loops are rejected;
feedback through delays is supported. Multirate graphs require explicit
:meth:`~b_asic.sfg.SFG.to_single_rate` normalization; retain its phase mappings
to interpret the resulting transfer matrix over one common period.

Transforming symbolic results
-----------------------------

The graph and state-space result classes support immutable, elementwise SymPy
transformations. Each call returns the same result type with its mathematical
members transformed, retaining graph IDs and matrix shapes:

.. code-block:: python

    simplified = model.simplify()             # also sp.simplify(model)
    replaced = model.replace(sp.sin, sp.cos)
    substituted = model.subs({sp.Symbol("a"): sp.Rational(1, 2)})
    ss = model.to_ss().subs(model.parameter_values).simplify()

These operations apply to outputs, state updates, initial values, state-space
matrices, affine offsets, coefficient expressions, and stored default values.
``subs``, ``xreplace``, ``replace``, ``simplify``, ``expand``, ``factor``,
``cancel``, ``together``, ``evalf`` (also ``n``), ``doit``, and ``rewrite`` are
available. Use ``applyfunc(function)`` for other scalar transformations.
``replace(..., map=True)`` also returns the combined expression replacement map.

Input and state declarations follow symbol-to-symbol renamings. Substituting a
number for an input or state evaluates its occurrences while retaining the
interface slot. Coefficient defaults follow renaming and substitution; if
differently valued coefficients are merged into one symbol, supply its numerical
value explicitly. ``free_symbols``, ``has(...)``, and ``atoms(...)`` inspect the
mathematical expressions, excluding unused declarations and graph metadata.

Custom operations
-----------------

Implement ``_sympy`` (see :ref:`operation-export-hooks`) to return a SymPy scalar for
the requested output using the supplied symbolic inputs. ``context.sp`` exposes
SymPy and ``context.number(value)`` converts numerical parameters. Composite
operations without a hook are expanded through ``to_sfg()`` when possible;
unsupported primitives raise NotImplementedError. Arithmetic, scaled AddSub
operations, shifts, complex conjugation and conversions, min/max/comparators,
and common nonlinear functions have built-in hooks. Complex conjugation and
real/imaginary projections are not complex-linear and therefore generally
require a real/imaginary graph conversion before state-space extraction.

.. automodule:: b_asic.symbolic
   :members:
   :undoc-members:
   :show-inheritance:
