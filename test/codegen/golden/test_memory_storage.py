"""Golden models for standalone RAM address generation."""

import pytest

from b_asic.architecture import Memory
from b_asic.code_printer.vhdl import common, memory_storage
from b_asic.data_type import _VhdlDataType
from b_asic.process import PlainMemoryVariable
from b_asic.resources import ProcessCollection


@pytest.mark.parametrize(
    "registered", [False, True], ids=["combinational", "registered"]
)
def test_memory_address_roms(tmp_path, assert_golden, registered):
    # Overlapping lifetimes require two addresses; the one-cycle read bypasses RAM.
    variables = [
        PlainMemoryVariable(0, 0, {0: 3}, "stored"),
        PlainMemoryVariable(1, 0, {0: 1}, "forwarded"),
    ]
    memory = Memory(
        ProcessCollection(variables, schedule_time=5, cyclic=True),
        entity_name="storage",
        assign=True,
    )
    dt = _VhdlDataType(8)
    with (tmp_path / "storage.vhdl").open("w", encoding="utf-8", newline="\n") as f:
        common.b_asic_preamble(f)
        common.ieee_header(f)
        memory_storage.entity(f, memory, dt)
        # Unlike VhdlPrinter, supply no decoded controls or local control table.
        memory_storage.architecture(
            f,
            memory,
            dt,
            controls=(),
            external_control=False,
            pipeline_control_signals=registered,
        )

    mode = "registered" if registered else "combinational"
    assert_golden(f"memory/address_roms/{mode}", tmp_path)
