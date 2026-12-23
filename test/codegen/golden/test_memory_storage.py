"""Golden models for standalone RAM and register storage."""

import pytest

from b_asic.architecture import Memory
from b_asic.code_printer.vhdl import common, control, memory_storage, register_storage
from b_asic.data_type import _VhdlDataType
from b_asic.process import PlainMemoryVariable
from b_asic.resources import ProcessCollection


@pytest.mark.parametrize(
    "registered", [False, True], ids=["combinational", "registered"]
)
@pytest.mark.parametrize("shared", [False, True], ids=["separate", "shared"])
def test_memory_address_roms(tmp_path, assert_golden, registered, shared):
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
        # Both layouts derive the same schedule without caller-supplied controls.
        memory_storage.architecture(
            f,
            memory,
            dt,
            share_memory_control=shared,
            pipeline_control_signals=registered,
        )

    mode = "registered" if registered else "combinational"
    layout = "shared_address_roms" if shared else "address_roms"
    assert_golden(f"memory/{layout}/{mode}", tmp_path)


@pytest.mark.parametrize(
    ("mode", "shared"),
    [
        ("fixed_delay", None),
        ("combinational", False),
        ("registered", False),
        ("combinational", True),
        ("registered", True),
    ],
)
def test_standalone_register_storage(tmp_path, assert_golden, mode, shared):
    # A fixed delay needs no selector. The longer schedule exercises both
    # the back-edge and output muxes, including a back edge at cycle zero.
    schedule = [(0, 1)] if mode == "fixed_delay" else [(0, 1), (2, 2), (4, 6)]
    pipeline = {
        "pipeline_back_edge_mux": mode == "registered",
        "pipeline_output_mux": mode == "registered",
    }
    variables = [
        PlainMemoryVariable(t, 0, {0: delay}, f"v{t}") for t, delay in schedule
    ]
    memory = Memory(
        ProcessCollection(variables, schedule_time=8, cyclic=True),
        memory_type="register",
        entity_name="storage",
        assign=True,
    )
    assert memory._forward_backward_table is not None
    dt = _VhdlDataType(8)
    with (tmp_path / "storage.vhdl").open("w", encoding="utf-8", newline="\n") as f:
        common.b_asic_preamble(f)
        common.ieee_header(f)
        register_storage.entity(f, memory, dt)
        # Override both defaults: infer shared fields, or bypass supplied fields
        # and decode the two selectors directly from the counter.
        controls = () if shared else control.memory_controls(memory, pipeline)
        register_storage.architecture(
            f,
            memory._forward_backward_table,
            memory,
            dt,
            controls=controls,
            share_memory_control=shared,
            **pipeline,
        )

    layout = "shared_register_storage" if shared else "register_storage"
    assert_golden(f"memory/{layout}/{mode}", tmp_path)
