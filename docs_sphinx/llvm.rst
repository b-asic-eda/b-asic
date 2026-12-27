Importing C, C++, Rust, and LLVM IR
===================================

The :mod:`b_asic.llvm` module converts a static LLVM function into an
:class:`~b_asic.sfg.SFG`. Clang can serve as a frontend for both C and C++:
constant expressions, templates, local variables, and loops are resolved by the
compiler before B-ASIC reads the resulting IR.

For a downloadable C file and its rendered SFG, see the
:doc:`C-to-SFG gallery example <examples/creating_and_transforming_sfgs/c_to_sfg>`.

Installation
------------

Install the optional LLVM reader::

    pip install "b-asic[llvm]"

For C/C++, also install `Clang <https://releases.llvm.org/>`_ separately and put
it on your executable search path, or pass its path as ``clang=...``. Its emitted
LLVM IR must be compatible with the LLVM version bundled with llvmlite. Check
``clang --version`` and ``llvmlite.binding.llvm_version_info`` when investigating
parser errors; installing llvmlite does not install a C/C++ compiler.

For Rust, install ``rustc`` separately. Check the LLVM version reported by
``rustc -vV``, or pass a compatible compiler as ``rustc=...``.

Writing code that becomes a static SFG
--------------------------------------

* Use scalar floating-point inputs/returns or explicitly configured arrays. Both
  LLVM ``float`` and ``double`` are accepted. Their conversions are wires,
  so do not depend on intermediate rounding in mixed-precision code.
* Loops must have a fixed, compile-time trip count and be fully unrolled by
  the compiler or importer. Bind scalar bounds with ``specialize`` if they
  are not fixed in the source. Integer loop counters are fine if optimization removes them. A
  constant bound alone does not guarantee successful unrolling. Nested loops
  can produce very large graphs.
* ``if``/``else`` and the conditional operator may use runtime comparisons.
  Acyclic branches, phi nodes, and selectors become static dataflow. Both
  arithmetic branches execute, and loops must still be fully unrolled.
  Integer switches may select paths at runtime, but jump tables with dynamic
  memory accesses are not supported.
* Configure pointer arguments and mutable globals with ``LLVMArray`` or enable
  ``infer_arrays=True``. Keep their
  addresses constant after loop unrolling, and distinguish input/output buffers
  from persistent state. Fixed-size local temporaries need no configuration.
  Initialize each element before reading it and keep its address inside the
  kernel (see :ref:`llvm-local-allocations`).
* Small helper functions must inline. Avoid recursion depending on runtime
  values and external calls. ``sqrtf`` and ``fabsf`` can work when Clang lowers
  them to the supported LLVM intrinsics; inspect the IR if a call remains.
* Keep device/file I/O, assertions that survive optimization, heap allocation, and other side
  effects outside the imported function. Use ``extra_args`` for include paths
  and compile-time definitions, e.g. ``["-Iinclude", "-DCOUNT=4"]``. These paths
  are relative to the Python process's current working directory.

The helper requests ``-O3``, loop unrolling with a high threshold, and aggressive
inlining. It disables automatic loop/SLP vectorization and floating-point contraction and
allows math intrinsics without preserving C ``errno`` effects. These flags are
requests to the optimizer, not a guarantee of acceptable IR. No fast-math flags
are enabled by default. Custom compiler options can affect numerical behavior;
the importer always checks the final result.

Compile-time parameter specialization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``specialize`` to turn a runtime parameter into a constant before the
importer optimizes LLVM IR. For example, an FIR filter can keep its ordinary
C interface without a preprocessor definition for the number of taps:

.. code-block:: c

    // fir.c
    double fir(const double *x, const double *h, int length) {
        double sum = 0.0;
        for (int i = 0; i < length; i++)
            sum += x[i] * h[i];
        return sum;
    }

.. code-block:: python

    from b_asic import c_to_sfg

    graph = c_to_sfg(
        "fir.c", "fir", specialize={"length": 16}, infer_arrays=True,
    )
    assert graph.input_count == 32

The importer unrolls the loop and infers 16 inputs each for ``x`` and ``h``.
``length`` is no longer an input. To fix the coefficients as well, pass
``arrays={"h": LLVMArray("constant", 16, initial_values=taps, element_type="double")}``
with 16 values in ``taps``. Only the sample inputs remain.

The same option works with C++, Rust, textual LLVM IR, LLVM files and
``analyze_llvm``. Use the LLVM argument name without ``%``, or ``argN`` for
an unnamed argument at its original zero-based position. Bind ``i1`` to a
boolean or 0/1, other integers to a signed value or unsigned bit pattern
that fits the LLVM width, and ``float`` or ``double`` to a number. Floating
values are encoded at the parameter's declared precision. Pointers use
``arrays``, not ``specialize``.

Bindings apply only to the selected function. They can also resolve branches
and array indices. Remaining loops and dynamic addresses are still rejected.
``save_ir`` retains the compiler output **before** binding, so the same file
can be imported again with a different length.

A C example
-----------

Write a pure function with scalar ``float`` inputs and one ``float`` return.
Use ``f`` suffixes on constants to keep the C arithmetic single precision:

.. code-block:: c

    // kernel.c
    float kernel(float x, float gain) {
        float result = x;
        for (int i = 0; i < 4; ++i) {
            if (i % 2 == 0)
                result = result * gain;
            else
                result = result + x;
        }
        return result;
    }

The loop count and each ``if`` condition depend only on compile-time values.
After unrolling and constant folding the function contains only arithmetic:

.. code-block:: python

    from b_asic import c_to_sfg

    sfg = c_to_sfg("kernel.c", function_name="kernel")
    assert sfg.evaluate(2.0, 3.0) == 26.0

Unbound inputs follow the original argument order, including arguments optimized out
by Clang. The return value becomes the graph's single output. LLVM value names
are used as operation names where available.

Runtime if/else and conditional expressions
-------------------------------------------

Simple runtime conditions can select between values. For example:

.. code-block:: c

    float gate(float x, float threshold) {
        if (x > threshold)
            return 2.0f * x;
        else
            return x + 1.0f;
    }

.. code-block:: python

    from b_asic import Comparison, Select, c_to_sfg

    sfg = c_to_sfg("gate.c", "gate")
    assert sfg.evaluate(3.0, 2.0) == 6.0
    assert sfg.evaluate(1.0, 2.0) == 2.0
    assert sfg.find_by_type(Comparison)
    assert sfg.find_by_type(Select)

All six C comparisons (``<``, ``<=``, ``>``, ``>=``, ``==``, ``!=``), boolean
conditions, and the ternary operator are supported. Boolean logic and
comparisons between ``i1`` values use single-bit gates. LLVM ``select``
instructions with a constant Boolean arm simplify to gates or wires;
data selection uses :class:`~b_asic.comparison_operations.Select`.
Acyclic branches and phi nodes are converted to a fixed dataflow graph using
path predicates and selectors. This includes if-without-else, nested and
successive conditionals, and multiple return statements. Floating-point
predicates retain their ordered/unordered NaN comparison behavior.

Both arithmetic branches execute in the resulting SFG; selection chooses their
result. Conditions do not guard invalid arithmetic or provide short-circuit
evaluation. For example, ``x != 0 ? 1 / x : 0`` can still raise division by zero
in Python simulation. An acyclic ``switch`` selects among case destinations
and a default, including multiple labels for the same destination. Runtime
loops and exceptions remain unsupported. Constant-address loads and stores can cross
acyclic branches. The importer tracks each element's current value and merges
different incoming values using selectors. A store after a merge, such as
``sum[i] = s``, uses the merged scalar directly. Later loads see the latest
stored value, including sequential in-place updates such as
``A[i + 1] = A[i] + q * q * q``.

On a branch without a store, an ``inout`` element retains its invocation input,
or the most recent preceding store; persistent state retains its previous
value. An ``output`` element has no initial input value: analysis must prove it
has been written on every incoming control-flow path before a load and on every
return path if it is exposed as an output. Otherwise the import is rejected;
use ``inout`` when preserving an incoming value is intended.

Clang may keep branches around larger arithmetic expressions instead of emitting
``select`` instructions. Its branch-folding cost threshold can be raised through
``extra_args`` without changing the C source:

.. code-block:: python

    sfg = c_to_sfg(
        "kernel.c", "kernel",
        extra_args=["-mllvm", "-two-entry-phi-node-folding-threshold=100"],
        infer_arrays=True,
    )

This compiler-specific option can reduce remaining branches, but is not required
for acyclic array updates and does not guarantee branch elimination. As with
other selectors, both arithmetic paths execute in the resulting SFG.

Array interfaces: memory or streams
-----------------------------------

Automatic defaults
~~~~~~~~~~~~~~~~~~

Pass ``infer_arrays=True`` to ``c_to_sfg``, ``cpp_to_sfg``, ``rust_to_sfg``,
``llvm_to_sfg``, or ``llvm_file_to_sfg`` to infer state and array I/O without
naming each variable:

.. code-block:: python

    sfg = c_to_sfg("accumulate.c", "accumulate", infer_arrays=True)

Scalar arguments and return values always become ordinary SFG I/O. The
importer distinguishes storage by its lifetime and where its values come from:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Storage
     - B-ASIC representation
   * - Immutable LLVM global definition (``constant``)
     - :class:`~b_asic.core_operations.Constant` from the initializer
   * - Mutable global or static definition (``global``)
     - :class:`~b_asic.special_operations.Delay` reset to the initializer
   * - External input
     - :class:`~b_asic.special_operations.Input` or :class:`~b_asic.special_operations.MemoryRead`
   * - External output
     - :class:`~b_asic.special_operations.Output` or :class:`~b_asic.special_operations.MemoryWrite`
   * - Local temporary promoted to SSA
     - Internal signal, with no persistent storage
   * - Fixed coefficient table
     - One :class:`~b_asic.core_operations.Constant` per accessed element

Defined floating-point constants are available even without ``infer_arrays``.
Enable inference to map mutable definitions to state and classify pointer
arguments and external declarations by their loads and stores. An
``external constant`` declaration has no initializer, so it needs an input
unless you supply its values. Inferred array I/O uses the ``"memory"`` interface.

LLVM erases C pointer lengths. The inferred pointer extent covers the observed
constant element accesses, including holes; it does not recover unused trailing
elements of the original declaration. Nested global arrays retain their shape.
When typed pointer accesses describe consistent, complete array blocks, inference
also preserves those dimensions. Otherwise the inferred pointer is flat.
Read/write pointer arrays default to
inout, so their contents are supplied anew each iteration. They do not become
persistent state automatically. Different pointers/globals are assumed disjoint,
as with explicit array mappings.

An ``arrays`` entry overrides inference for that variable. Use it to select
``interface="stream"``, supply a larger extent, override reset values, or mark a
pointer argument as persistent state. Unused pointers, dynamic addresses,
unsupported initializers, and ambiguous element types still require explicit
configuration or are rejected.

Explicit interfaces
~~~~~~~~~~~~~~~~~~~

Pointer syntax does not specify whether an algorithm's arrays belong in a
memory or on ordinary SFG ports. For example, the same FFT can use either
interface. Supply an ``arrays`` mapping to any of the import helpers to make
the interpretation explicit. Keys are LLVM argument names; prefix global
symbols with ``@``. Specify a flat ``size`` or a multidimensional ``shape``.
Both count scalar elements, not bytes.

Consider a two-point FFT butterfly operating in place:

.. code-block:: c

    void butterfly(float data[2]) {
        float a = data[0];
        float b = data[1];
        data[0] = a + b;
        data[1] = a - b;
    }

.. code-block:: python

    from b_asic import LLVMArray, c_to_sfg

    memory_sfg = c_to_sfg(
        "butterfly.c", "butterfly",
        arrays={"data": LLVMArray("inout", 2, interface="memory")},
    )
    stream_sfg = c_to_sfg(
        "butterfly.c", "butterfly",
        arrays={"data": LLVMArray("inout", 2, interface="stream")},
    )
    assert memory_sfg.evaluate(3.0, 1.0) == [4.0, 2.0]
    assert stream_sfg.evaluate(3.0, 1.0) == [4.0, 2.0]

``interface="memory"`` creates named
:class:`~b_asic.special_operations.MemoryRead` and
:class:`~b_asic.special_operations.MemoryWrite` operations with constant element
addresses. These operations behave as SFG inputs and outputs during simulation;
the importer does not allocate a Python RAM or feed outputs back automatically.

``interface="stream"`` creates ordinary :class:`~b_asic.special_operations.Input`
and :class:`~b_asic.special_operations.Output` ports. Each array element has a
separate scalar port in the same SFG iteration. This is the ordinary B-ASIC
dataflow interface; a serialized, one-sample-per-clock protocol is not inferred.
Different input/output arrays may independently choose either interface.

The ``role`` controls lifetime and access permissions:

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Role
     - Interpretation
   * - ``input``
     - Fresh values supplied each iteration. Stores are rejected.
   * - ``output``
     - Final stored values become outputs. Reads require an earlier store
       to the same location in the current invocation.
   * - ``inout``
     - Fresh input values and final output values share the same array name.
       This models an in-place transform without introducing persistent state.
   * - ``state``
     - Internal values persist across SFG iterations through Delay operations.
       There are no external array ports.
   * - ``constant``
     - Fixed, read-only values. No external ports or delays are created.
       Supply one value per element in ``initial_values``.

All input/inout array elements become input ports, in ascending address order.
Pointer arguments are expanded at their position in the function signature;
scalar arguments keep their original positions. Configured global inputs follow
arguments, ordered by global symbol name. A scalar return, when present, is the
first output; output/inout arrays then follow argument/global order and ascending
written address. Only locations actually written produce output ports.

Within one invocation, loads after stores use the latest value, repeated loads
share an input, and repeated stores to a location expose only its final value.
Thus the graph models the computed transform, not a bus trace of every access.
Untouched output locations are not overwritten. C functions with array outputs
can return ``void``.

All indices must resolve to constant addresses after optimization.
Clang's constant byte-offset GEPs are accepted
when they land on whole elements. Set ``element_type="double"`` for arrays of
LLVM doubles; it defaults to ``"float"``. The importer validates access widths
and bounds against the configured size. Values still use B-ASIC's generic data
type, and reset values and constants are Python floats.

Different configured names denote disjoint storage. Use C ``restrict`` or C++
``__restrict`` where appropriate to express the same non-aliasing contract to
Clang. An in-place algorithm should use one ``inout`` array rather than two
names for overlapping buffers. Dynamic addresses, partial-element accesses,
pointer reinterpretation to other element widths, volatile/atomic accesses,
and overlapping copies between different starting addresses are unsupported.

.. _llvm-local-allocations:

Local allocations
~~~~~~~~~~~~~~~~~

A local array can hold intermediate results without adding graph ports or
delays. For example, each call below computes two values, replaces one, and
returns their sum:

.. code-block:: c

    float kernel(float x, float y, int replace) {
        float tmp[2];
        tmp[0] = x + y;
        tmp[1] = x - y;
        if (replace)
            tmp[1] = y;
        return tmp[0] + tmp[1];
    }

The last store to each element supplies the next load. Here the two possible
values of ``tmp[1]`` merge through a selector. Removing the first assignment
to ``tmp[1]`` would leave it undefined when ``replace`` is zero. Every element
read must be initialized on **every incoming path**. Unused elements need
not be written. For a value that must survive until the next invocation,
use persistent state instead (for example, a C ``static`` variable).

LLVM often promotes these temporaries to SSA values. For remaining ``alloca``
instructions, B-ASIC tracks the elements as internal signals. It accepts
fixed-size scalars, fixed vectors and dense nested arrays of ``float``,
``double``, ``i8``, ``i16``, ``i32`` or ``i64``, as well as scalar and array
``i1`` values. Packed boolean vectors and arrays of padded vectors are not
supported as local storage. The allocation count and addresses must resolve
at compile time. Use ``specialize`` for a count supplied as a scalar parameter.

Constant-index ``getelementptr``, loads, stores and whole-element
``llvm.memcpy`` and ``llvm.memset`` transfers use the same address and type
checks as external arrays. A copy reads its source at the point of the call.
Whole-object ``llvm.lifetime.start`` and ``llvm.lifetime.end`` markers delimit
storage reuse; a new lifetime starts uninitialized. Do not return or store a
local pointer, pass it to an uninlined helper, or use volatile or atomic accesses.

Multidimensional arrays
~~~~~~~~~~~~~~~~~~~~~~~

Use ``shape`` to describe a dense matrix or higher-dimensional array. For
example, a 4-by-8 matrix of doubles has 32 scalar elements. In row-major
order (the default), the last index varies fastest. In column-major order,
the first index varies fastest:

.. code-block:: python

    from b_asic import LLVMArray

    rows = LLVMArray("input", shape=(4, 8), element_type="double")
    columns = LLVMArray(
        "input", shape=(4, 8), element_type="double", layout="column-major",
    )
    assert rows.size == columns.size == 32
    assert rows.flat_index(1, 2) == 10
    assert columns.flat_index(1, 2) == 9
    assert columns.coordinates(9) == (1, 2)

Pass either description in the usual ``arrays`` mapping, for example
``arrays={"a": columns}``. Port names, constants and delays use logical
coordinates such as ``a[1][2]``. Both memory and stream ports remain ordered
by physical address. For the column-major example, the first three input
ports are ``a[0][0]``, ``a[1][0]`` and ``a[2][0]``.

The compiler has already encoded the physical offsets in the LLVM IR.
``layout`` describes that storage; it does not transpose the kernel or
rewrite pointer arithmetic. A column-major 4-by-8 matrix may therefore
appear in LLVM as ``[8 x [4 x double]]`` or simply as a pointer. Inference
uses LLVM's row-major nesting. Supply an explicit shape and layout to
recover source-level dimensions when the compiler reverses or erases them.

For constants and persistent state, nested ``initial_values`` must match
the logical shape. A flat sequence is already in physical address order:

.. code-block:: python

    table = LLVMArray(
        "constant", shape=(2, 3), layout="column-major",
        initial_values=[[1, 2, 3], [4, 5, 6]],
    )
    assert table.initial_values == (1, 4, 2, 5, 3, 6)

The analysis report retains shape and layout in ``report.arrays``.
Sparse ``indices`` remain physical addresses; use ``coordinates`` to convert
them back to logical indices.

Block copies and fills
~~~~~~~~~~~~~~~~~~~~~~

Nonvolatile ``llvm.memcpy`` and ``llvm.memset`` become assignments, not new
memory operations. Both require static addresses and a constant byte count
covering whole elements. Copy endpoints must have the same element type.
A fill repeats the constant byte across the representation of each float
or double: byte zero gives 0.0, but byte one does **not** give 1.0.
The same bounds, store forwarding, initialization and state rules apply as
for scalar accesses. A zero-byte transfer does nothing.

Opaque pointers alone do not describe the element width. Inference uses
typed accesses, globals and explicit mappings, and propagates the width
between copy endpoints. If a copy is the only access to two pointer
arguments, supply at least one mapping, for example
``arrays={"src": LLVMArray("input", 4)}, infer_arrays=True`` for four floats.

Constant coefficient tables
~~~~~~~~~~~~~~~~~~~~~~~~~~~

For example, specialize a filter's ``const float *coeff`` argument at import
time without recompiling the source:

.. code-block:: python

    arrays = {
        "coeff": LLVMArray(
            "constant", 4, initial_values=[0.125, 0.375, 0.375, 0.125]
        ),
    }
    graph = c_to_sfg("filter.c", "filter", arrays=arrays, infer_arrays=True)

The pointer alone does not provide the coefficients. Without the mapping,
inference treats a read-only pointer as an external input. In contrast, a
defined LLVM ``constant`` table already supplies its values. Repeated reads
of the same element share a constant operation. Stores and memory intrinsics
that write to constant arrays are rejected.

Persistent state with delays
----------------------------

Use ``role="state"`` when values belong to the algorithm across calls, rather
than arriving in a new input buffer. For example:

.. code-block:: c

    float accumulate(float x, float *state) {
        *state = *state + x;
        return *state;
    }

.. code-block:: python

    from b_asic import LLVMArray, Simulation, c_to_sfg

    state_sfg = c_to_sfg(
        "accumulate.c", "accumulate",
        arrays={"state": LLVMArray("state", 1, initial_values=[0.0])},
    )
    simulation = Simulation(state_sfg, [2.0])
    assert [simulation.step()[0] for _ in range(3)] == [2.0, 4.0, 6.0]

The state pointer is removed from the external interface. A
:class:`~b_asic.special_operations.Delay` holds each used state element's
previous-iteration value, with its input connected to the final store for that
element. A location without a store retains its value. Stores are visible to
later loads in the same invocation, while delay updates take effect together
at the iteration boundary. Use :class:`~b_asic.simulation.Simulation` to retain
state across iterations; standalone ``sfg.evaluate`` starts from reset values.

Mutable global and static variables use the same state mapping. Conditional
assignments retain the previous value on paths without a write:

.. code-block:: c

    // accumulate.c
    float accumulate(float x) {
        static float history = 1.5f;
        if (x > 0.0f)
            history += x;
        return history;
    }

.. code-block:: python

    state_sfg = c_to_sfg(
        "accumulate.c", "accumulate",
        arrays={"@accumulate.history": LLVMArray("state", 1, initial_values=[1.5])},
    )
    simulation = Simulation(state_sfg, [[2.0, -1.0, 3.0]])
    assert [simulation.step()[0] for _ in range(3)] == [3.5, 3.5, 6.5]

For a global ``float history``, use ``"@history"`` instead. The importer merges
state from branch paths through selectors and connects the resulting next value
to the delay. Alternatively, ``c_to_sfg("accumulate.c", "accumulate",
infer_arrays=True)`` infers the static variable and its 1.5 reset value without
an explicit mapping.

Pointer state defaults to zero initialization. ``initial_values`` can specify
one reset value per element. Without inference, a mapped C global or static
variable requires explicit reset values. For example,
Clang may emit a local static named ``@kernel.history``; configure it with
``arrays={"@kernel.history": LLVMArray("state", 1, initial_values=[1.5])}``.
Use the exact emitted LLVM symbol, including any C++ name mangling. The supplied
reset values define the SFG initialization independently of the C initializer.
With inference enabled, supported scalar, explicit floating-point array, and
all-zero LLVM initializers supply these values automatically. Unknown or partial
initializers are never silently treated as zero.

State arrays and external input/output/inout arrays can be combined in one
imported function. Without inference, unknown or unconfigured pointer accesses
produce warnings and are rejected rather than guessed to be state.

The :doc:`array gallery example <examples/creating_and_transforming_sfgs/c_arrays_to_sfg>`
shows the same butterfly with memory and ordinary ports, plus a separate
stateful accumulator and its delay feedback.

C++ and constexpr
-----------------

C++17 is enabled for C++ files. ``constexpr``, templates, and ``if constexpr``
are useful for generating arithmetic with a fixed structure:

.. code-block:: cpp

    // kernel.cpp
    constexpr float gain(int n) {
        return n == 0 ? 1.0f : 2.0f * gain(n - 1);
    }

    template<bool Scale>
    float transform(float x) {
        constexpr float scale = gain(3);
        if constexpr (Scale)
            return x * scale;
        else
            return x;
    }

    extern "C" float kernel(float x) {
        return transform<true>(x) + 1.0f;
    }

.. code-block:: python

    from b_asic import cpp_to_sfg

    sfg = cpp_to_sfg("kernel.cpp", "kernel")
    assert sfg.evaluate(2.0) == 17.0

``c_to_sfg`` also detects C++ from any suffix other than ``.c``; ``language="c++"``
overrides this. ``cpp_to_sfg`` always selects C++. Use ``extra_args=["-std=c++20"]``
for a newer language standard. ``extern "C"`` avoids name mangling on entry
points. Otherwise, supply the exact mangled LLVM symbol as ``function_name``.
The compiler still needs to emit a definition: unused templates and functions
evaluated exclusively at compile time may have no standalone LLVM definition.

``constexpr`` permits compile-time evaluation; it does not force every call to
be evaluated at compile time. Store computed coefficients in ``constexpr``
variables, as above, to require constant evaluation. Calls that depend on runtime inputs must inline
and reduce to supported arithmetic. C++ runtime machinery such as allocation,
exceptions, virtual dispatch, and remaining library calls is unsupported.

A Rust example
--------------

Export the kernel with an unmangled symbol so it can be selected by name:

.. code-block:: rust

    // kernel.rs
    #[unsafe(no_mangle)]
    pub extern "C" fn kernel(x: f32, gain: f32) -> f32 {
        x * gain + 1.0
    }

.. code-block:: python

    from b_asic import rust_to_sfg

    sfg = rust_to_sfg("kernel.rs", "kernel", extra_args=["--edition=2024"])
    assert sfg.evaluate(2.0, 3.0) == 7.0

The file is compiled directly as a library, not built with Cargo. As with C
and C++, only the supported LLVM operations may remain after optimization;
for example, a runtime bounds check that calls a panic routine is unsupported.

.. _rust-array-state:

Rust arrays, memory ports, and persistent state
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use references to fixed-size arrays (``&[f32; N]`` or ``&mut [f64; N]``, for
example) and index them at constant positions. This gives rustc a known length
and lets it eliminate bounds checks. Separate mapped buffers must not overlap.
A slice (``&[T]``) carries a runtime length; a ``Vec<T>`` or an array passed by
value is not a substitute for this pointer interface. Runtime-indexed loads
and stores are unsupported even when the index is known to be in bounds.

Save these two kernels as :download:`rust_arrays.rs <../test/fixtures/rust_arrays.rs>`:

.. literalinclude:: ../test/fixtures/rust_arrays.rs
   :language: rust

**External memory.** For ``butterfly``, inference sees only loads from ``src``
and only stores to ``dst``. It creates two ``MemoryRead`` input ports and two
``MemoryWrite`` output ports, with element addresses 0 and 1 in each memory.
Pass the element values separately, not as a Python list:

.. code-block:: python

    from b_asic import LLVMArray, Simulation, rust_to_sfg

    graph = rust_to_sfg("rust_arrays.rs", "butterfly", infer_arrays=True)
    assert graph.evaluate(3.0, 1.0) == [4.0, 2.0]  # sum, difference

**Stream ports.** To get ordinary SFG inputs and outputs instead of addressed
memory operations, configure the same kernel by its LLVM argument names.
Use ``element_type="double"`` for Rust ``f64``; the default ``"float"`` is for
``f32``. An explicit size can also preserve unused trailing input elements that
inference cannot see.

.. code-block:: python

    graph = rust_to_sfg("rust_arrays.rs", "butterfly", arrays={
        "src": LLVMArray("input", 2, element_type="double", interface="stream"),
        "dst": LLVMArray("output", 2, element_type="double", interface="stream"),
    })
    assert graph.evaluate(3.0, 1.0) == [4.0, 2.0]

**Persistent state.** In ``filter``, rustc emits both loads and stores for
``history``. With inference alone it becomes ``inout``: the caller supplies
``x, history[0], history[1]`` on *each* step and gets the scalar return followed
by the two updated elements. To keep history inside the graph, map that same
argument to ``state``. Only ``x`` and the scalar return remain external:

.. code-block:: python

    graph = rust_to_sfg("rust_arrays.rs", "filter", arrays={
        "history": LLVMArray("state", 2, initial_values=[1.0, -1.0]),
    })
    sim = Simulation(graph, [[2.0, 4.0, 8.0]])
    assert [sim.step()[0] for _ in range(3)] == [3.0, 9.0, 18.0]

Each history element is a delay: the first step reads the reset values, and
the next step reads the previous step's writes. Keep the same ``Simulation``
to advance state. Prefer a state argument over a Rust ``static mut``: rustc can
emit even a floating-point static as a byte array, which the importer does not
recognize as floating-point global state.

Supported LLVM and diagnostics
------------------------------

After normalization the selected function must have an acyclic control-flow graph.
Arguments and results can be ``float``, ``double``, integer, boolean ``i1`` or
fixed collections of these values. Configured pointer arguments and ``void``
returns are also supported. Supported arithmetic
instructions are ``fadd``, ``fsub``, ``fmul``, ``fdiv``, ``fneg``, and calls to the
``f32`` and ``f64`` variants of ``llvm.sqrt``, ``llvm.fabs``, ``llvm.copysign``,
``llvm.fma``, ``llvm.fmuladd``, ``llvm.minnum``, ``llvm.maxnum``, ``llvm.minimum``,
and ``llvm.maximum``. Multiply-add calls become a single MAD operation; simulation
does not guarantee fused rounding.
All scalar floating-point ``fcmp`` and integer ``icmp`` predicates,
``select``, ``br``, ``switch``, ``phi``, and boolean ``i1``
``and``/``or``/``xor`` are supported. Unreachable blocks are rejected.
Configured arrays support constant-address ``getelementptr`` and contiguous
``load`` and ``store`` of scalars, fixed vectors and dense arrays of scalars.
Floating-point constants become Python
``float`` constants. Scalar integers (``iN``, with ``i1`` reserved for booleans)
use :attr:`~b_asic.signal_type.SignalType.INTEGER` and support setting values,
``add``, and ``sub``, including assignment through ``select`` and ``phi``.
Integer constants become signed Python integers, preserving their exact values.
Supply integers using signed representatives, including for unsigned comparisons:
for ``i8``, -1 represents the bit pattern 255. Unsigned ordering places negative
representatives above nonnegative ones. For ``i1``, true is signed -1 or unsigned 1.
LLVM bit widths and overflow wrapping are not reproduced in simulation.
``fpext`` and ``fptrunc`` between float and double do not round or add operations.

Fixed vectors, structs and by-value arrays flatten in field/lane order,
recursively. Return ports precede array writes. ``extractvalue``, ``insertvalue``,
``extractelement``, ``insertelement`` and ``shufflevector`` route existing signals
using constant indices or masks. Undefined or poison lanes can be discarded
or overwritten, but not read as scalars, reduced, returned or stored. Scalable
vectors, integer memory arrays, other integer arithmetic and casts, and
arbitrary external calls remain unsupported.

Each unsupported construct in the selected function produces an
:class:`~b_asic.llvm.LLVMImportWarning`, followed by
:class:`~b_asic.llvm.UnsupportedLLVMError`. No partial graph is returned.
Instructions with unused results are also checked; side effects cannot silently
disappear. Other functions in the module are outside the import scope.
Compiler warnings are forwarded, and compiler errors include Clang's diagnostic
text. Malformed or unverifiable LLVM raises ``ValueError``.

The graph represents arithmetic using B-ASIC operations and its generic data
type. LLVM widths, rounding at individual instructions, fast-math assumptions,
poison semantics, and C exception/``errno`` behavior are not reproduced as a
bit-exact model. Select a B-ASIC simulation data type later as appropriate.
Array roles and interfaces follow explicit mappings or the opt-in inference
defaults; the frontend does not infer a hardware
bus protocol, memory arbitration, or serialization schedule.

Fixed-vector scalarization
~~~~~~~~~~~~~~~~~~~~~~~~~~

The importer splits fixed-width vector operations into ordinary scalar B-ASIC
operations. For example, a four-lane floating-point multiply creates four
independent multiplications. Lane zero comes first. The same rules apply to
explicit vector types in source code and to vectors already present in LLVM IR.

.. code-block:: llvm

    declare float @llvm.vector.reduce.fadd.v4f32(float, <4 x float>)

    define float @dot(<4 x float> %x, <4 x float> %h) {
      %products = fmul <4 x float> %x, %h
      %sum = call float @llvm.vector.reduce.fadd.v4f32(
          float 0.0, <4 x float> %products)
      ret float %sum
    }

This dot product has eight scalar inputs and one output. The reduction adds
the four products to the initial value in lane order.

* Floating-point arithmetic, math intrinsics, precision casts, integer
  addition and subtraction, comparisons and boolean logic use the same
  operations and limitations as their scalar forms.
* A vector ``select`` can use one boolean for the whole vector or a boolean
  per lane. Vector ``phi`` nodes merge corresponding lanes on incoming paths.
* Supported ``llvm.vector.reduce.*`` operations are floating-point ``fadd``,
  ``fmul``, ``fmin``, ``fmax``, ``fminimum`` and ``fmaximum``; integer ``add``,
  ``smin``, ``smax``, ``umin`` and ``umax``; and boolean ``and``, ``or`` and ``xor``.
* Floating-point vector loads and stores access consecutive scalar elements.
  Stepping between vectors with ``getelementptr`` accounts for padding in the
  LLVM data layout. Nested arrays of vectors must be densely packed.

Importing LLVM directly
-----------------------

.. code-block:: python

    from b_asic import llvm_file_to_sfg, llvm_to_sfg

    sfg = llvm_file_to_sfg("kernel.ll", function_name="kernel")
    identity = llvm_to_sfg(
        "define float @identity(float %x) { ret float %x }"
    )

Omit ``function_name`` only when the module contains exactly one function
definition; declarations of intrinsics or external functions do not count.
All entry points use the same normalization pipeline. It requests inlining of
``alwaysinline`` helpers, promotion of local storage (SROA), loop simplification
and unrolling. A second SROA pass can remove allocations whose indices became
constant during unrolling and propagation. For local allocations the importer
also checks an unpromoted form, since promotion can hide uninitialized reads.
The importer validates the result before dead-code removal.
It then tries constant propagation, instruction combining, control-flow
simplification, dead-code elimination and switch lowering. If cleanup changes
memory accesses, precision casts or integer arithmetic, or introduces unsupported
instructions, the importer uses the validated form instead.

To inspect compiler output manually, start with::

    clang -O3 -S -emit-llvm -fno-vectorize -fno-slp-vectorize -ffp-contract=off -fno-math-errno -funroll-loops -mllvm -unroll-threshold=1000000 -mllvm -inline-threshold=1000000 kernel.c -o kernel.ll

Use ``clang -x c++ -std=c++17`` with the same optimization flags for C++.

Inspecting a kernel before conversion
--------------------------------------

Use :func:`~b_asic.llvm.list_llvm_functions` to see the definitions and LLVM
signatures in a module, excluding declarations. :func:`~b_asic.llvm.analyze_llvm`
runs the same normalization, inference and validation as conversion without
building an SFG:

.. code-block:: python

    from b_asic import analyze_llvm, list_llvm_functions, llvm_to_sfg

    ir = """
    define float @gain(ptr %samples, float %scale) {
      %p = getelementptr float, ptr %samples, i64 3
      %x = load float, ptr %p
      %y = fmul float %x, %scale
      ret float %y
    }
    """
    print(list_llvm_functions(ir))  # {'gain': 'float (ptr, float)'}
    report = analyze_llvm(ir, "gain", specialize={"scale": 0.5}, infer_arrays=True)
    print(report)
    assert report.inferred_arrays["samples"].size == 4
    if report.supported:
        graph = llvm_to_sfg(
            ir, "gain", specialize=report.specialize, arrays=report.arrays,
        )

The report keeps the original LLVM signatures and lists bound arguments
in ``specialize``. It groups the remaining scalar and array ports, persistent state (``state``) and
fixed storage (``constants``) and remaining local temporaries (``locals``)
separately. Locals are not included in ``arrays`` or ``inferred_arrays``, and
their storage does not add operations to the graph size estimate.
Each group has a ``count`` of scalar
elements; ``indices`` identifies sparse writes, state or coefficient accesses.
``arrays`` contains the effective configuration,
including explicit overrides, while ``inferred_arrays`` contains only inferred
entries. Instruction and block counts describe the selected normalized plan.
``estimated_graph_size`` counts interface operations, delays, constants and
approximate arithmetic and selector costs. It is not a bound: shared values,
discarded operations and path merges can change the final count.

For unsupported IR, inspect ``report.diagnostics``, ``report.unsupported_instructions``
(counts by opcode, once per instruction) and ``report.suggestions``. For example,
a remaining loop can have a runtime-dependent exit or an explicit directive
disabling unrolling. When the IR does not establish a cause, the report lists
things to check rather than guessing the optimizer's decision. Analysis does
not emit import warnings. Invalid IR, selection errors and invalid explicit
configuration still raise exceptions. Conversion retains the warnings and
exposes the same report as ``UnsupportedLLVMError.report``.

Saving IR and tracing operations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The C, C++ and Rust helpers accept ``save_ir``. They save the compiler's
output **before** importer normalization, even if the subsequent import fails.
They request source line tables by default. All conversion entry points accept
a ``source_map`` dictionary, populated on success with graph IDs and available
source locations:

.. code-block:: python

    from pathlib import Path
    from b_asic import UnsupportedLLVMError, analyze_llvm, c_to_sfg

    locations = {}
    try:
        graph = c_to_sfg("kernel.c", "kernel", save_ir="kernel.ll",
                         source_map=locations)
    except UnsupportedLLVMError as error:
        print(error.report)
    else:
        for operation_id, location in locations.items():
            print(operation_id, location)

    report = analyze_llvm(Path("kernel.ll").read_text(encoding="utf-8"), "kernel")
    print(report.compiler_version, report.llvm_version)
    for index, location in report.source_locations.items():
        print(location, report.instructions[index])

The LLVM reader version comes from llvmlite. Compiler identity is read from
the module and may be absent. Debug information may be missing or optimized
away; operations synthesized during lowering do not necessarily correspond to
a single source line. Unavailable mappings are omitted.

Instruction registry
~~~~~~~~~~~~~~~~~~~~

The importer uses the same instruction handlers for analysis and conversion.
Each entry in the internal ``INSTRUCTIONS`` registry in
``b_asic.llvm._instructions`` validates an LLVM instruction and returns the
function that will lower it. Analysis stops after validation. Conversion runs
the selected plan only if every instruction and memory access passed validation.

For example, ``"fadd": _operation(Addition)`` specifies both the floating-point
type check and the B-ASIC operation for scalar and fixed-vector addition.
Instructions such as ``switch`` instead use a dedicated handler that decodes
the case labels once and reuses them when building the graph. An unregistered
opcode produces an unsupported-instruction diagnostic.
