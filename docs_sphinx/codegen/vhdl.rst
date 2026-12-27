************
VHDL printer
************

:class:`~b_asic.code_printer.vhdl.vhdl_printer.VhdlPrinter` takes an
:class:`~b_asic.architecture.Architecture` and a
:class:`~b_asic.data_type.DataType` and writes a VHDL implementation.
The architecture defines the processing elements (PEs), memories and their
interconnections. The data type specifies the numeric formats for inputs,
computations and outputs.

Generating VHDL and testbenches
===============================

Call ``print`` to write the design to the ``hdl`` directory, then use
``get_compile_order`` to list the files in compilation order::

    from b_asic.code_printer import VhdlPrinter

    printer = VhdlPrinter(arch=architecture, dt=data_type, path="hdl")
    printer.print()
    files = printer.get_compile_order(architecture)

The printer writes one VHDL file per memory and PE, plus a top-level file
that connects them. Complex designs also include a shared ``types.vhdl``
package, which must be compiled first.

Reusing printer settings
------------------------

See :meth:`~b_asic.code_printer.vhdl.vhdl_printer.VhdlPrinter.print` for the
full list of generation options. Set defaults when constructing the printer,
then override them for individual variants::

    printer = VhdlPrinter(
        arch=architecture, dt=data_type, path="hdl/default", vhdl_ls=True, ip_xact="2014",
        centralize_control=True, reciprocal_method="auto",
    )
    printer.print()
    printer.print(
        path="hdl/distributed", centralize_control=False,
        ip_xact=None,
    )
    printer.print()  # Uses the constructor defaults again.
    printer.print(arch=other_architecture, dt=other_data_type, path="hdl/other")

All generation keyword arguments can be supplied in the constructor. Explicit
values passed to ``print`` take precedence, including ``False`` and ``None``
where the option supports them. ``dt``, ``vhdl_2008``, ``integer_bits``, and
``integer_signed`` can also be overridden for a single print call. Overrides
leave the printer's defaults unchanged, including when generation fails.
All arguments to the constructor and ``print`` are keyword-only. The architecture
and data type must each be supplied in at least one of the two calls; a printer
can also be constructed without either and configured entirely in ``print``.

Generating testbenches
----------------------

For a synchronous design, simulate ``schedule.sfg`` and use the results to
generate a matching cocotb or VHDL testbench::

    printer = VhdlPrinter(
        arch=architecture, dt=data_type, path="hdl", io_registers=True,
    )
    printer.print()
    printer.print_cocotb(sim_results=sim.results, waves=True)
    printer.print_vhdl_tb(sim_results=sim.results, vunit=True)

The helpers reuse the architecture, data type (for VHDL), output directory,
I/O register settings, and enable-pin setting from the most recent successful
``print`` call. Before the first print, they use constructor defaults. Failed
prints leave the previous successful settings available to the helpers.

Only simulation results and testbench-specific options can be passed to these
methods; design settings such as ``arch``, ``dt``, ``path``, and ``io_registers``
cannot be overridden there. The helpers write testbench files without running
a simulator.

Supported operations and data formats
=====================================

**Both** means the printer supports real and complex data. **No** means
there is no built-in PE implementation: rewrite the graph using supported
operations or supply your own VHDL. For comparisons, use the operand format;
for selectors, use the data output, not the condition.

For entries marked **IP**, set ``fp_backend="amd"`` and supply the matching
AMD floating-point cores. The printer generates the connections, not the cores.

=========================================  ===========  ==============  =======  =======
Operation                                  Fixed-point  Floating-point  Integer  Boolean
=========================================  ===========  ==============  =======  =======
Input, Output, Constant, DontCare, Select  Both         Both            Yes      Yes
ConstantSelect, ConstantSemiSelect         Both         Both            Yes      Yes
ConditionalSwap                            Both         Both            Yes      Yes
Boolean gates, Not, TwoInputBoolean        No           No              No       Yes
MemoryRead, MemoryWrite                    Both         Both            Yes      Yes
Addition, Subtraction, AddSub              Both         Both (IP)       Yes      No
Negation                                   Both         Both            Yes      No
AbsNeg                                     Real         Real            Yes      No
Absolute, Min, Max, Comparator             Real         Real            No       No
CopySign                                   Real         Real            No       No
ComplexConjugate                           Both         Both            No       No
Equal, NotEqual                            Real         Real            Yes      Yes
LessThan, LessThanOrEqual                  Real         Real            Yes      No
GreaterThan, GreaterThanOrEqual            Real         Real            Yes      No
AddSubMinMax                               Real         No              Yes      No
Multiplication                             Both         Both (IP)       No       No
ConstantMultiplication                     Both         No              No       No
MAD                                        Both         Real (IP)       No       No
MADS                                       Both         Real (IP)       No       No
Reciprocal                                 Real         Real (IP)       No       No
ReciprocalSquareRoot                       Real         Real (IP)       No       No
ConditionalNegation, JacobiPivot           Real         Real            No       No
ReplaceZero, ReplaceZeroWithIndicator      Both         Both            No       No
GivensRotation, ConstantGivensRotation     Both         No              No       No
SymmetricTwoportAdaptor                    Real         No              No       No
Division, SquareRoot                       No           Real (IP)       No       No
Hypot                                      No           No              No       No
ImaginaryMultiplication                    Complex      Complex         No       No
LeftShift, RightShift, Shift               No           No              No       No
SafeReciprocal                             No           No              No       No
SafeReciprocalWithIndicator                No           No              No       No
JacobiParameters, JacobiPivotParams        No           No              No       No
ComplexToReal, RealToComplex               No           No              No       No
FFT rotations, butterflies and Winograd    No           No              No       No
Other wave digital filter adaptors         No           No              No       No
=========================================  ===========  ==============  =======  =======

``Expansion`` and ``Compression`` model sample-rate changes in the algorithm.
They are not hardware operations and do not require handwritten PEs.

``Comparison`` follows the row for its predicate. Boolean operands support
only equality and inequality. In a complex floating-point design, the AMD
backend can also generate ``ReciprocalSquareRoot`` if every operation on the
PE has ``real_valued=True``. It uses the real component and returns a zero
imaginary component.

Integer and Boolean columns refer to separate signal types, not to the
algorithm's ``DataType``. Set ``integer_bits`` and ``integer_signed`` on the
printer to configure integer signals. Boolean signals use ``std_logic``.
Floating-point I/O format conversion requires ``vhdl_2008=True``.

If no printer or operation hook is found, the printer warns and leaves the
arithmetic body empty. Some invalid combinations are rejected outright.
For a custom operation, define a static ``_vhdl(pe, dt, **kwargs)`` method
to generate the body instead of editing the output after each print.

Control ROMs
============

By default, each PE and memory generates its own control signals. Set
``centralize_control=True`` to move schedule-dependent control into the
top-level design, or pass a list of units or entity names to centralize
only those units. Top-level interconnect multiplexers always share a ROM.

With fully centralized control and one schedule counter, a single ROM holds
the PE, memory and interconnect mux controls. With unfolded memory, PE
controls use one ROM and memory and mux controls use a second. The printer
compresses each ROM separately.

Sharing columns
---------------

Control ROMs always share identical and complementary columns, such as
``01--`` and ``10--``. Bits that are constant across their specified cycles
(for example, ``0-0-``) need no ROM column.

By default, a greedy first-fit pass also merges bits whose specified values
agree directly or after inversion wherever both are specified. For example,
``01--`` and ``0-10`` can share ``0110``. Set ``compress_control_columns=False``
to skip this pass and require matching don't-care positions. This avoids
the potentially quadratic search over distinct patterns in wide ROMs.

Use entity names to mix modes in one design::

    printer.print(
        centralize_control=True,
        compress_control_columns={"*": False, "mult": True},
    )

Each setting follows the unit's controls and its input muxes, whether or not
the unit is centralized. If an exact match is shared across units, a single
``False`` prevents filling that column's don't-cares for all its consumers.
The optional ``"*"`` entry sets the default for unlisted units (otherwise
``True``).

Compression strategies
----------------------

Choose how to search for don't-care merges with ``control_compression_strategy``:

* ``"greedy"`` (default) visits columns in generation order. It tries a direct
  match before an inverted match and never revisits a placement.
* ``"heuristic"`` also tries first-fit with the most specified columns first,
  breaking ties by the zero and one masks. It keeps the original packing on
  ties. Both passes are deterministic for the same input.
* ``"hybrid"`` starts with the heuristic and uses CP-SAT to search for a
  narrower packing, choosing the stored column and polarity together. It
  keeps the heuristic if no improvement is found.

All strategies respect the per-unit settings. By default,
``control_compression_time_limit=None`` lets the hybrid search
run without a time limit. A positive value limits the search in seconds per
ROM, including model construction. With a time limit, the result can vary
and need not be optimal. Use ``0`` to keep just the heuristic. For example::

    printer.print(
        centralize_control=True,
        control_compression_strategy="hybrid",
        control_compression_time_limit=0.25,
    )

To trace merges, call ``b_asic.logger.getLogger("DEBUG")`` before printing.
Each merge reports the two control bits, the shared ROM column, the polarity
and whether the match was exact or relied on don't-cares.

Processing element arithmetic
=============================

Choose the hardware implementation through printer defaults or print options.
Each operation reads only the generation keywords it knows.

Real floating-point division and square root
--------------------------------------------

With ``fp_backend="amd"``, supply non-blocking ``fp_div`` and ``fp_sqrt``
cores for ``Division(x, y)`` and ``SquareRoot(x)``, respectively. Configure
each core for the computation format and exclude its latency from
``pe_registers``.

Real multiply-add
-----------------

``MAD(x, y, z)`` computes ``x*y + z``. Set ``do_add=False`` to ignore ``z``
and return the product. Both modes can share one PE. Fixed-point designs
retain the full product and apply quantization and overflow handling only
after addition. For floating point, set ``fp_backend="amd"`` and provide a
non-blocking ``fp_fma`` core in the computation format.

For staggered inputs, reserve enough input registers in ``pe_registers`` to
cover the gap between the first and last arrivals. Exclude the latency of
the floating-point core from the register count.

Reciprocal and reciprocal square root
-------------------------------------

For real fixed-point inputs, select the two implementations independently::

    printer.print(
        arch=architecture, path="hdl",
        reciprocal_method="auto",
        reciprocal_sqrt_method="digit_recurrence",
        reciprocal_lut_bits=6,
    )

Both methods accept ``"lut"``, ``"digit_recurrence"``, ``"auto"``, or a custom
callable. With ``"auto"``, the printer uses a full lookup table (LUT) when the
**total computation width** is at most ``reciprocal_lut_bits`` (six bits means
at most 64 entries). At larger widths, ``"auto"`` selects the same
shift-and-subtract recurrence as ``"digit_recurrence"``. Forcing a LUT above
the limit raises an error.

At execution time one, the recurrence is unrolled and pipelined to accept a
new sample on each enabled clock. For longer execution times, it automatically
folds the recurrence, reusing one group of digit steps across enabled clocks.
For example, ten digits with execution time and latency both three use one
four-step group for three passes. The PE schedule counter selects when to
load each operand. The shortest initiation interval on a shared PE and the
available input registers limit folding, so scheduled latency is unchanged.
Without an available input register the recurrence stays combinational.

Both methods honor the computation format's rounding and overflow settings.
Zero inputs and negative real reciprocal-square-root inputs produce zero.
Without an override, real fixed-point reciprocal retains the divider
(``"divider"``) and real fixed-point reciprocal square root uses the automatic
generator (eight-bit LUT threshold).

Custom reciprocal cores
~~~~~~~~~~~~~~~~~~~~~~~

For your own IP, pass a function as ``reciprocal_method`` or
``reciprocal_sqrt_method``. Its signature is ``generate(pe, dt, input_registers)``.
It can select an implementation for each PE using
``dt.wl``, ``pe.processes[0].operation.latency``, and the available register
budget. Return
``GeneratedCore(declarations, statements, input_stages=...)`` from
``b_asic.code_printer``. Read ``op_0``, etc., and declare and drive the final
port-typed ``res_overflow_0``, etc.; the core owns quantization and overflow.
Report only the pipeline stages moved inside the core from the input register
budget. They must stall with ``en``; the wrapper emits the remaining registers.

Conditional negation, zero detection and Jacobi pivots
------------------------------------------------------

The following operations generate fixed-point or floating-point VHDL
directly, without a vendor arithmetic core:

* ``ConditionalNegation(x, control)`` passes or negates a real input. A zero
  or NaN control gives zero by default. With ``zero_at_zero=False``, only
  the control sign bit matters, so negative zero negates the input.
* ``ReplaceZero(value, x)`` returns the replacement constant at zero and
  otherwise passes the input through. The constant uses the computation
  format. Complex inputs require both components to be zero unless
  ``real_valued=True`` discards the imaginary component.
* ``ReplaceZeroWithIndicator(x)`` shares one zero test between two numeric
  outputs. It returns ``(1, 1)`` at either signed zero and ``(x, 0)`` otherwise.
  The same complex zero test applies. Choose a format that can represent one:
  signed Q1.7 wraps it to -1 or saturates it to 127/128.
* ``JacobiPivot(x, threshold=t)`` returns ``(0, abs(x))`` for real inputs with
  magnitude at least ``t``. Smaller inputs give ``(x, 0)``, or ``(0, 0)`` with
  ``retain_small_pivots=False``. The comparator uses the first representable
  magnitude at or above the threshold, before output overflow handling.
  A PE with only zero thresholds omits the comparator.

Operations sharing a PE may use different parameter values but must have
matching port offsets. Staggered inputs and distinct output latencies use
enable-controlled registers. The two-output operations require separate
physical outputs.

Fixed-point Givens rotations
----------------------------

The VHDL printer implements both outputs of ``GivensRotation(x, y, c, s)``
and ``ConstantGivensRotation((c, s), x, y)`` directly, without expanding the
graph. It computes ``x*c + y*s`` and ``y*c - x*s`` at full product precision
with guard bits, then quantizes and applies overflow handling once per
output. Complex operands use the same equations without conjugation.

Constant rotations use signed ``cosine`` and ``sine`` controls with a common
binary point across all rotations sharing a PE. An angle is converted to
coefficients when the operation is constructed. To limit multiplier widths,
supply a pair rounded to the desired coefficient precision instead.

For simultaneous inputs and the default register split, latency two puts
one register between each multiplier and its adder or subtracter and one
at each output. With complex coefficient inputs, latency three also separates
the two levels of addition. Internal stages consume the input register
budget in ``pe_registers`` and stall with ``en``. Staggered inputs use part of
that budget for alignment. Both outputs must be scheduled together.

Complex multiplication
----------------------

``ImaginaryMultiplication(a + jb)`` produces ``-b + ja`` by swapping components
and negating one of them. It needs no multiplier or floating-point IP.

Use ``multiplication_method`` for complex fixed-point ``Multiplication``, ``MAD``
and ``MADS``, or for complex floating-point ``Multiplication`` with the AMD
backend. Select one method for the design or give a dictionary keyed by PE
entity name. Unlisted PEs use ``"four"``::

    printer.print(multiplication_method="threealt")
    printer.print(multiplication_method={"mul0": "three", "mads0": "four"})

For inputs ``a + jb`` and ``c + jd``, the methods match the decompositions in
``SFG.complex_to_real``:

* ``"four"`` (default) computes ``ac - bd`` and ``ad + bc``.
* ``"three"`` computes ``ac - bd`` and ``(a+b)(c+d) - (ac+bd)``.
* ``"threealt"`` shares ``k = d(a+b)`` between ``a(c+d) - k`` and ``k + b(c-d)``.

Fixed-point pre-adds, products, recombination and accumulation retain full
precision. Each component is quantized and overflow-checked only at the PE
output. By default a positive latency reserves one output register when
possible. The first available internal stage registers the real products.
Further stages separate accumulation, pre-adds, the extra adder in ``"three"``
and the final cast, where applicable. Remaining cycles use input registers.
Accumulator data and control follow the selected pipeline, including when
the accumulator arrives later than the factors.

With ``fp_backend="amd"``, supply non-blocking ``fp_mul`` and ``fp_addsub`` IPs
in the computation format. Each IP rounds separately, so the three methods
can differ numerically. As with other AMD operators, use ``pe_registers`` to
specify the register budget **excluding** IP latency. Each path includes
one multiplier and, respectively, one (``"four"``), three (``"three"``) or
two (``"threealt"``) add/subtract latencies. Set ``fp_addsub_latency`` (default
zero) to the latency of one adder so bypass paths are delayed accordingly.
For example, with a two-cycle multiplier and one-cycle adders, this schedules
an eight-cycle product with three generated register stages::

    printer.print(
        fp_backend="amd", multiplication_method="three",
        fp_addsub_latency=1, pe_registers={"mul0": (2, 1)},
    )

Generated registers stall on ``en``. The AMD interface drives input valid
signals rather than a clock enable; keep ``en`` asserted while samples are
in flight through internally pipelined IP.

Streaming interfaces
====================

The printer uses fixed-interval synchronous ports by default. To use
AXI4-Stream or Avalon-ST instead, select the interface when generating VHDL.
This leaves the SFG and its Input/Output operations unchanged.

Stream configuration and port names
-----------------------------------

For example, to combine two input PEs into a single AXI4-Stream input::

    from b_asic.code_printer.vhdl.streaming import StreamInterface

    printer.print(
        arch=architecture,
        path="hdl",
        interface=StreamInterface(
            protocol="axi4_stream",       # or "avalon_st", "synchronous"
            clock_mode="asynchronous",   # or "synchronous" (shared core clock)
            fifo_depth=64,
            startup_threshold=32,
            stallable=True,
            frame_length=1024,
        ),
        stream_inputs={"samples": ["input0", "input1"]},
        stream_outputs={"results": ["output0"]},
    )

Group members are **processing-element entity names**, not operation names.
Multiple operations already assigned to one input/output PE naturally share its
stream. Grouping several PEs combines their transfers in increasing schedule
order; each group must require at most one transfer per core cycle. The input
stream must supply samples in that order; there is no stream-ID routing.
Unlisted I/O PEs each receive a separate stream named after the PE.

Each stream has data, valid, ready, and TLAST/endofpacket ports. AXI names use
``<stream>_tdata``, ``_tvalid``, ``_tready``, and ``_tlast``. Avalon names use
``<stream>_data``, ``_valid``, ``_ready``, and ``_endofpacket``; Avalon ready
latency is zero. AXI data is padded to whole bytes with zero high bits; input
padding is ignored. Complex samples pack real bits below imaginary bits.
The sample widths follow the printer's input/output data types.

FIFO clocks and reset
---------------------

Each group gets its own input or output FIFO. A shared-clock interface uses a
synchronous FIFO (any positive depth). Independent-clock interfaces add a
``<stream>_clk`` port per stream and use Gray-coded pointers with two-stage
synchronizers; depth must be a power of two, at least four. The core always uses
``clk``. ``rst`` resets both sides, discards buffered data and framing state,
and clears errors. Assert reset across both clocks; release in the FIFO is
synchronized locally. Both clocks must run during reset recovery. Occupancy
flags in independent-clock mode include pointer synchronization delay. The
generated RAM uses show-ahead asynchronous reads; device-specific block RAM
inference is not guaranteed. Constrain Gray-pointer crossings with the target
tool's bus-skew/max-delay constraints and mark clocks as asynchronous; the
generator supplies synchronizer attributes, but does not generate device timing
constraints.

Startup and backpressure
------------------------

The core waits until **every input FIFO** reaches ``startup_threshold``. With
``stallable=True``, unavailable input samples or full output FIFOs disable the
entire core, including its schedule counter, memories, and enabled pipelines.
FIFO bus transfers continue during pauses, including when external ``en`` is
low. ``core_active`` indicates enabled core cycles. Custom arithmetic IP must
honor its enable for this mode to be safe. Optional top-level I/O registers
cannot be combined with streaming; the FIFOs provide the interface buffering.

With ``stallable=False``, the core runs at fixed intervals after startup. Empty
input FIFOs at scheduled reads or full output FIFOs at scheduled writes latch
``stream_error`` and stop further core execution until reset. Data from the
faulting cycle is invalid. Size the input threshold for a bounded source gap
and the output FIFO for the maximum downstream stall: no finite FIFO can
guarantee operation through an unlimited stall or sustained rate mismatch.
External ``en`` remains available for deliberate pauses; ``enable_pin=False``
removes it while retaining internal startup/fault/stall control.

Packet framing
--------------

Input TLAST/EOP is stored in the FIFO word. ``<stream>_core_last`` is meaningful
when ``<stream>_core_valid`` is high, identifying the sample consumed on the next
core rising edge. These signals expose framing to surrounding logic; the
arithmetic SFG does not itself interpret packet metadata. Output framing counts
successful core-to-FIFO writes and marks every ``frame_length``-th sample.
It stays aligned with data under backpressure. When ``frame_length=None``, the
output frame marker is always low; variable input packet boundaries are not
automatically propagated through arithmetic transformations.

API reference
=============

.. toctree::
   :maxdepth: 1

   vhdl_api
