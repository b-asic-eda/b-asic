"""Template for cocotb testbench."""

import csv
import sys
from contextlib import nullcontext
from pathlib import Path

import cocotb
import pytest
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge
from cocotb_tools.runner import get_runner


def test_start():
    if SIMULATOR == "yavs":
        from yavs_runner import YavsRunner  # noqa: PLC0415

        runner = YavsRunner()
    else:
        runner = get_runner(SIMULATOR)
    runner.build(sources=SOURCES, hdl_toplevel=ENTITY_NAME)
    runner.test(hdl_toplevel=ENTITY_NAME, test_module="tb", waves=WAVES, gui=GUI)


SOURCES = []
SIMULATOR = ""
WAVES = False
GUI = False
CSV = False
ASSERTS = True
ENABLE_PIN = True
ENTITY_NAME = ""
SEQUENCE = {}


@cocotb.test()
async def test_one(dut):
    clk = Clock(dut.clk, 2, unit="ns")
    cocotb.start_soon(clk.start())

    max_cycle = max(SEQUENCE.keys())

    dut.rst.value = 1
    if ENABLE_PIN:
        dut.en.value = 0
        await FallingEdge(dut.clk)
    dut.rst.value = 0
    if ENABLE_PIN:
        dut.en.value = 1

    # Context manager that does nothing if CSV is False
    csv_context = Path("waveform.csv").open("w", newline="") if CSV else nullcontext()  # noqa: SIM115

    with csv_context as f:
        writer = csv.writer(f) if CSV else None
        if CSV:
            writer.writerow(["port_name", "cycle", "value"])

        for cycle in range(max_cycle + 1):
            if cycle in SEQUENCE:
                step = SEQUENCE[cycle]
                # Drive inputs and check outputs based on the sequence map
                for signal_name, value in step.items():
                    if CSV:
                        hw_val = getattr(dut, signal_name).value
                    if signal_name.endswith(("_in", "_in_re", "_in_im")):
                        writer.writerow([signal_name, cycle, value]) if CSV else None
                        getattr(dut, signal_name).value = value
                    else:
                        hw_val = getattr(dut, signal_name).value
                        if CSV and hw_val.is_resolvable:
                            writer.writerow([signal_name, cycle, int(hw_val)])
                        if hw_val.is_resolvable:
                            if ASSERTS:
                                assert hw_val == value, (
                                    f"Cycle {cycle}: Expected {signal_name} to be {value}, "
                                    f"but got {int(hw_val)}"
                                )
                                cocotb.log.info(
                                    f"Cycle {cycle}: {signal_name} = {int(hw_val)} OK"
                                )
                        else:
                            # Skip assertion if value is 'x' (unknown/undefined)
                            cocotb.log.warning(
                                f"Cycle {cycle}: Skipping check for {signal_name} - "
                                f"value is unresolvable (x/z/u)"
                            )

            await FallingEdge(dut.clk)


if __name__ == "__main__":
    # forward command-line pytest options (e.g. -k, -q, -s) to allow running this file directly
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
