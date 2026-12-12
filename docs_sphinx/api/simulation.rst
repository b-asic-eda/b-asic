*********************
``b_asic.simulation``
*********************

``b_asic.FastSimulation`` evaluates built-in arithmetic, comparisons, conditional
selection, complex conversions, FFT butterflies, and WDF adaptors in C++ using
complex double precision. This includes scaled adders, multiply-add variants,
shifts, reciprocals, and operations marked ``real_valued=True``. Ordered
comparisons, sorting, and sign copying require real inputs. MemoryRead and
MemoryWrite use the same external input and output providers as Input and Output.
Custom operations and the random-valued DontCare operation retain Python
evaluation.

Expansion and Compression are normalized automatically. As with Simulation, one
iteration processes a common period, input callables receive local sample
indices, and saved results contain consecutive samples at each signal's rate.
The ``input_samples_per_iteration`` and ``output_samples_per_iteration`` tuples
describe the period. Finite input arrays must contain whole periods of matching
duration. Run methods return the last sample of each output in the last period.

Pass ``data_type=DataType(...)`` to FastSimulation for APyTypes arithmetic.
Real and complex fixed-point and floating-point scalars use the bundled APyTypes
C++ core for supported arithmetic operations. Fixed-point operations retain
intermediate precision and quantize at each operation's output using the data
type's rounding and overflow modes. Floating-point operators round automatically
and follow the active ``APyFloatQuantizationContext``. Custom operations and
operations without a native scalar implementation use Python evaluation with
APyTypes inputs. Saved numeric results are APyTypes arrays; comparison results
remain boolean NumPy arrays.

The bundled core is APyTypes **0.5.1**, pinned by release and source checksum in
``subprojects/apytypes.wrap``. Currently, finite arithmetic requires Python
APyTypes **0.5.1** too; an unsupported version raises ``ValueError`` when a
simulation with ``data_type`` is constructed. This restriction does not apply to
double precision simulation. Inspect both versions with::

    import apytypes
    import b_asic

    print(apytypes.__version__)
    print(b_asic.apytypes_cpp_version)

Python and C++ values are exchanged through exact bit patterns, so the installed
APyTypes wheel need not share B-ASIC's compiler or nanobind ABI. Compatibility
with another APyTypes release must be validated with
``test/unit/test_fast_simulation_apytypes.py`` before relaxing the version check;
matching version numbers alone do not replace the arithmetic tests.

.. automodule:: b_asic.simulation
   :members:
   :undoc-members:
   :show-inheritance:
