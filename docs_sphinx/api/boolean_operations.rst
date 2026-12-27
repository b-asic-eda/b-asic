*****************************
``b_asic.boolean_operations``
*****************************

Boolean gates use single-bit inputs and outputs, independent of the
algorithm word length. For example, combine two comparison results to
select a sample only if it is inside a half-open interval::

    from b_asic import (
        AndNot, Constant, ConstantSemiSelect, GreaterThanOrEqual,
        Input, Output, SFG, TwoInputBoolean,
    )

    x = Input()
    inside = AndNot(GreaterThanOrEqual(x, Constant(0)),
                    GreaterThanOrEqual(x, Constant(4)))
    graph = SFG(x, Output(ConstantSemiSelect(0, inside, x, constant_on_true=False)))
    shared = graph.rewrite(TwoInputBoolean, AndNot)

The named binary gates are ``And``, ``Or``, ``Xor``, ``Nand``, ``Nor``, ``Xnor``,
``AndNot``, ``NotAnd``, ``OrNot``, and ``NotOr``. The position of ``Not`` identifies
the inverted operand: ``NotAnd(a, b)`` is ``(not a) and b``, whereas
``Nand(a, b)`` is ``not (a and b)``.

``TwoInputBoolean`` supports all 16 truth tables. In addition to the ten
binary functions, it can return a constant, pass either input through, or
invert either input. Rewriting ``Not`` connects a ``DontCare`` to the second
port. The operation has no dependency on that port.

VHDL generation emits only the functions scheduled on each processing
element. One function needs no mode control. For :math:`k > 1` distinct
functions the control table uses :math:`\lceil\log_2 k\rceil` bits per
mode code, regardless of how often the functions occur.

.. automodule:: b_asic.boolean_operations
   :members:
   :show-inheritance:
