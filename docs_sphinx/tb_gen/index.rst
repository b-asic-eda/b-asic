.. _tb_gen:

Testbench Generation
********************

Generation of testbenches.

Two testbench printers are available:

- :class:`~b_asic.tb_printer.CocotbPrinter` — generates a `cocotb <https://www.cocotb.org/>`_ testbench (Python).
- :class:`~b_asic.tb_printer.VhdlTbPrinter` — generates a VHDL testbench.

Both printers take simulation results produced by simulating ``schedule.sfg`` and drive the
generated architecture with the correct input stimuli, optionally asserting expected output values.

``CocotbPrinter``
=================

All arguments are keyword-only and may be supplied in the constructor or in
``print``. Constructor settings provide defaults for subsequent calls::

    printer = CocotbPrinter(
        arch=architecture, sim_results=sim.results, path="generated", waves=True,
    )
    printer.print()
    printer.print(path="generated/variant", waves=False, csv=True)
    printer.print()  # Uses the constructor defaults again.

``arch`` and ``sim_results`` must each be supplied in at least one of the two
calls. Either can also be overridden for a single call. Overrides leave the
constructor defaults unchanged, including when generation fails.

.. autoclass:: b_asic.tb_printer.cocotb.cocotb_printer.CocotbPrinter
   :members: print
   :undoc-members:

``VhdlTbPrinter``
=================

The VHDL printer uses the same keyword-only defaults and per-call overrides::

    printer = VhdlTbPrinter(
        arch=architecture, dt=data_type, sim_results=sim.results,
        path="generated", vunit=True, abs_tol=0.01,
    )
    printer.print()
    printer.print(path="generated/standalone", vunit=False, abs_tol=None)
    printer.print()  # Uses the constructor defaults again.

``arch``, ``dt``, and ``sim_results`` must each be supplied in the constructor or
in ``print``. Explicit ``None`` clears a tolerance for that call; ``False`` and
``0`` also override constructor settings. Overrides leave the defaults unchanged,
including when generation fails.

.. autoclass:: b_asic.tb_printer.vhdl.vhdl_tb_printer.VhdlTbPrinter
   :members: print
   :undoc-members:
