Lean 4 export
=============

:meth:`~b_asic.sfg.SFG.to_lean` returns Lean 4 source code, not a proof.
The exported graph uses exact real arithmetic and ignores quantization and
scheduling. Include ``import Mathlib`` at the top of the Lean file.

A graph without delays produces a single expression. A graph with delays
defines ``State``, ``initialState``, and a function ``step`` that returns the
outputs and the next state. All delay updates read the same current state.

For example, export a running sum with an initial value of three:

.. code-block:: python

    from b_asic import Delay, Input, Output, SFG

    x = Input()
    previous = Delay(initial_value=3)
    total = x + previous
    previous.input(0).connect(total)
    graph = SFG(x, Output(total))
    print(graph.to_lean())

Append the following to the generated declarations to prove that the first
output is the input plus three. The proof follows by unfolding the definitions:

.. code-block:: lean4

    example (x : Real) : (step initialState x).1 = x + 3 := by
      rfl

See :meth:`~b_asic.sfg.SFG.to_lean` for supported operations and arithmetic
conventions, and :ref:`operation-export-hooks` for custom operations.
