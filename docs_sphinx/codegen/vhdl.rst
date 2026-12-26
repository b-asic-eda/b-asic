****************************
``b_asic.code_printer.vhdl``
****************************

.. automodule:: b_asic.code_printer.vhdl
   :members:
   :undoc-members:

``vhdl_printer`` module
-----------------------

.. autoclass:: b_asic.code_printer.vhdl.vhdl_printer.VhdlPrinter
   :members: print, print_cocotb, print_vhdl_tb, get_compile_order, print_vhdl_ls_toml
   :undoc-members:
   :no-index:

Reusing printer settings
-----------------------

Set shared generation options when constructing the printer, then override any
of them for individual variants::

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

Control ROM sharing
-------------------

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

Choose how to search for don't-care merges with ``control_compression_strategy``:

* ``"greedy"`` (default) visits columns in generation order. It tries a direct
  match before an inverted match and never revisits a placement.
* ``"heuristic"`` also tries first-fit with the most specified columns first,
  breaking ties by the zero and one masks. It keeps the original packing on
  ties. Both passes are deterministic for the same input.
* ``"hybrid"`` starts with the heuristic and uses CP-SAT to search for a
  narrower packing, choosing the stored column and polarity together. It
  keeps the heuristic if no improvement is found.

With fully centralized control and one schedule counter, a single search
packs all PE, memory and interconnect mux controls together. With unfolded
memory, PE controls use one ROM and memory and mux controls use a second.
Each local ROM in a distributed design is packed separately. All searches
respect the per-unit settings above.

By default, ``control_compression_time_limit=None`` lets the hybrid search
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

Generating testbenches
---------------------

Generate a matching testbench directly from the VHDL printer::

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
cannot be overridden there. The helpers support synchronous interfaces and
write testbench files without running a simulator. Simulation results must
come from ``schedule.sfg``.

Replacing PE arithmetic
-----------------------

Choose the hardware implementation through printer defaults or print options.
Each operation reads only the generation keywords it knows::

    printer.print(
        arch=architecture, path="hdl",
        reciprocal_method="auto",
        reciprocal_sqrt_method="digit_recurrence",
        reciprocal_lut_bits=6,
    )

These are real fixed-point options. Both methods accept ``"lut"``,
``"digit_recurrence"``, ``"auto"``, or a custom callable. Auto uses a full
lookup table up to the configured **total computation width** (six bits means
at most 64 entries). Forcing a LUT above this limit raises an error. At larger
widths auto selects the same shift-and-subtract recurrence as
``"digit_recurrence"``.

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
--------------------

Interface selection belongs to code generation. It does not change the SFG or
its Input/Output operations. The default retains the fixed-interval synchronous
ports. For example::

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

Input TLAST/EOP is stored in the FIFO word. ``<stream>_core_last`` is meaningful
when ``<stream>_core_valid`` is high, identifying the sample consumed on the next
core rising edge. These signals expose framing to surrounding logic; the
arithmetic SFG does not itself interpret packet metadata. Output framing counts
successful core-to-FIFO writes and marks every ``frame_length``-th sample.
It stays aligned with data under backpressure. When ``frame_length=None``, the
output frame marker is always low; variable input packet boundaries are not
automatically propagated through arithmetic transformations.

``common`` module
-----------------

.. automodule:: b_asic.code_printer.vhdl.common
   :members:
   :undoc-members:

``memory_storage`` module
-------------------------

.. automodule:: b_asic.code_printer.vhdl.memory_storage
   :members:
   :undoc-members:

``processing_element`` module
-----------------------------

.. automodule:: b_asic.code_printer.vhdl.processing_element
   :members:
   :undoc-members:

``register_storage`` module
---------------------------

.. automodule:: b_asic.code_printer.vhdl.register_storage
   :members:
   :undoc-members:

``test_bench`` module
---------------------

.. automodule:: b_asic.code_printer.vhdl.test_bench
   :members:
   :undoc-members:

``top_level`` module
--------------------

.. automodule:: b_asic.code_printer.vhdl.top_level
   :members:
   :undoc-members:

``util`` module
---------------

.. automodule:: b_asic.code_printer.vhdl.util
   :members:
   :undoc-members:
