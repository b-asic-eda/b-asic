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

Use Simulation with a ``data_type`` for arbitrary-precision finite arithmetic.
FastSimulation retains its ``bits_override`` and ``quantize`` controls.

.. automodule:: b_asic.simulation
   :members:
   :undoc-members:
   :show-inheritance:
