***************************
``b_asic.signal_generator``
***************************

.. inheritance-diagram:: b_asic.signal_generator
   :parts: 1
   :top-classes: b_asic.signal_generator.SignalGenerator

.. automodule:: b_asic.signal_generator
   :members:
   :show-inheritance:

Expressions in the SFG GUI
==========================

Choose **Expression** as an input type in the simulation dialog to combine
generators with ``+``, ``-``, ``*``, ``/``, and parentheses. For example::

    0.5 * Sinusoid(0.1) + Gaussian(seed=42, scale=0.01)
    Delay(Periodic([1, 0, -1, 0]), delay=2)
    Upsample(ComplexExponential(0.25), factor=2)

Every public generator in this module is available. Numeric constants, complex
literals such as ``1 + 2j``, lists, tuples, and keyword arguments are supported.
Frequencies and phases follow the individual generators' conventions.

Select a generator below the expression to configure its arguments, then click
**Add** to insert its constructor at the text cursor or replace selected text.
Argument fields accept expressions too, allowing nested generators. If inserting
after an operand, Add inserts ``+`` automatically; to multiply instead, type
``*`` before clicking Add. Use **Check** to validate the expression. Invalid
expressions show an error and prevent simulation from starting.

**Save expression** and **Load expression** use UTF-8 text files and preserve
the exact expression, including unfinished edits. Loading only reads the text;
Check and simulation construct the generators. Expressions support only the
listed syntax, not arbitrary Python code. ``FromFile('input.txt')`` reads the
named data file when constructing the generator; that data is not embedded in
the saved expression, and relative paths are resolved from the working directory.
Seeds reproduce noise sequences in subsequent simulations; generator state is
not saved.
