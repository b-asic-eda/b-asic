"""Command lines for the VHDL simulators used by the tests."""

import os
import shutil

import pytest


def vhdl_commands(sources, toplevel=None, *, simulate=True, stop_time=None):
    """Analyze VHDL-2008 sources, optionally elaborate and simulate a top level."""
    simulator = os.environ.get("SIM")
    if simulator is None:
        simulator = next(
            (name for name in ("ghdl", "nvc", "yavs") if shutil.which(name)), None
        )
    if simulator is None or shutil.which(simulator) is None:
        pytest.skip(
            f"{simulator or 'GHDL, NVC or YAVS'} is required for VHDL simulation"
        )

    if simulator == "ghdl":
        flags = ["--std=08"]
        analyze = [simulator, "-a", *flags, *sources]
        elaborate = [simulator, "-e", *flags, toplevel]
        run = [simulator, "-r", *flags, toplevel, "--assert-level=error"]
    elif simulator == "nvc":
        flags = ["--std=2008"]
        analyze = [simulator, *flags, "-a", *sources]
        elaborate = [simulator, *flags, "-e", toplevel]
        run = [simulator, *flags, "-r", toplevel, "--exit-severity=error"]
    elif simulator == "yavs":
        flags = ["--std=2008", "--work=work:work"]
        analyze = [simulator, "analyze", *flags, *sources]
        elaborate = [simulator, "elab", *flags, toplevel]
        run = [simulator, "run", *flags, toplevel, "--exit-severity=error"]
    else:
        raise ValueError(f"Unsupported VHDL simulator: {simulator}")

    if toplevel is None:
        return (analyze,)
    if not simulate:
        return analyze, elaborate
    if stop_time is not None:
        run.append(f"--stop-time={stop_time}")
    return analyze, elaborate, run
