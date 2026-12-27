****************************************
``b_asic.special_arithmetic_operations``
****************************************

Guarded reciprocals
===================

``SafeReciprocal(x)`` now has one output: one if the input is zero, otherwise
its reciprocal. For the former two-output interface use
``inverse, is_zero = SafeReciprocalWithIndicator(x).outputs``. The second
output is numeric, one at zero and zero elsewhere.

To share the two-output implementation with sites needing only the inverse,
use ``graph.rewrite(SafeReciprocalWithIndicator, SafeReciprocal)``. The
returned graph connects each unused indicator to a ``Sink`` and preserves
all consumers of the inverse. For code generation expand the guarded
operations into a zero replacement followed by a reciprocal.

Operations
==========

.. automodule:: b_asic.special_arithmetic_operations
   :members:
   :show-inheritance:
