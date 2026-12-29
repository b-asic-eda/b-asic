"""Native design persistence and executable Python exports."""

import json
import runpy

import apytypes as apy
import numpy as np
import pytest

from b_asic import (
    SFG,
    Addition,
    Architecture,
    Constant,
    ConstantMultiplication,
    Input,
    Memory,
    Output,
    Probe,
    ProcessingElement,
    Schedule,
    SignalType,
    register_operation_codec,
)
from b_asic.save_load_structure import python_to_sfg


def test_nested_graph_round_trip(tmp_path):
    source = Input("source", signal_type=SignalType.ALGORITHM)
    gain = ConstantMultiplication(np.complex64(2 + 3j), source)
    gain.graph_id = "custom_gain"
    gain.input(0).signals[0].name = "to gain"
    adder = Addition(
        gain, gain, latency_offsets={"in0": 0, "in1": 1, "out0": 3}, execution_time=2
    )
    adder.set_port_mapping({"in0": 0, "in1": 0})
    child = SFG([source], [Output(adder)], id_number_offset=7, name="nested")
    x = Input()
    child.input(0).connect(x)
    graph = SFG(
        [x], [Output(child)], probes=[Probe(Constant(1), name="probe")], name="outer"
    )
    path = graph.save(tmp_path / "example")
    assert path == tmp_path / "example.bsfg"
    loaded = SFG.load(path)
    assert loaded.has_probes
    assert loaded.evaluate_outputs([2]) == graph.evaluate_outputs([2])
    nested = loaded.find_by_type(SFG)[0]
    assert nested.id_number_offset == 7
    gain = nested.find_by_id("custom_gain")
    assert isinstance(gain.value, np.complex64)
    assert gain.input(0).signals[0].name == "to gain"
    assert gain.input(0).connected_source.operation.signal_type is SignalType.ALGORITHM
    restored = nested.find_by_type(Addition)[0]
    assert restored.port_mapping == adder.port_mapping
    assert restored.latency_offsets == adder.latency_offsets
    assert restored.execution_time == 2
    assert restored.input(0).connected_source is restored.input(1).connected_source
    assert loaded.save(path) == path


@pytest.mark.parametrize(
    "cls", [apy.APyFixed, apy.APyCFixed, apy.APyFloat, apy.APyCFloat]
)
def test_precise_constants(tmp_path, cls):
    value = cls.from_float(-0.25, 4, 7)
    graph = SFG([], [Output(Constant(value))])
    graph.save(tmp_path / "constant")
    restored = SFG.load(tmp_path / "constant").find_by_type(Constant)[0].value
    assert type(restored) is cls
    assert restored.to_bits() == value.to_bits()


def test_custom_operation_registration(tmp_path):
    class CustomGain(ConstantMultiplication):
        pass

    source = Input()
    graph = SFG([source], [Output(CustomGain(2, source))])
    with pytest.raises(ValueError, match="Unregistered operation"):
        graph.save(tmp_path / "custom")
    register_operation_codec(CustomGain, lambda op: op.value, CustomGain)
    loaded = SFG.load(graph.save(tmp_path / "custom"))
    assert loaded.find_by_type(CustomGain)[0].value == 2
    assert loaded.evaluate_outputs([3]) == [6]


def test_sfg_python_export(tmp_path, sfg_simple_filter):
    path = tmp_path / "filter.py"
    sfg_simple_filter.export(path)
    graph, _ = python_to_sfg(path)
    assert graph.evaluate([2]) == sfg_simple_filter.evaluate([2])


def test_schedule_round_trip(tmp_path, secondorder_iir_schedule, monkeypatch):
    schedule = secondorder_iir_schedule
    schedule.set_y_location("in0", 8)
    path = schedule.save(tmp_path / "filter")
    assert path.suffix == ".bsched"
    script = tmp_path / "filter.py"
    schedule.export(script)
    monkeypatch.setattr(
        type(schedule._scheduler),
        "apply_scheduling",
        lambda *_: pytest.fail("rescheduled"),
    )
    for loaded in (Schedule.load(path), runpy.run_path(str(script))["schedule"]):
        assert loaded.schedule_time == schedule.schedule_time
        assert loaded.cyclic == schedule.cyclic
        assert loaded.start_times == schedule.start_times
        assert dict(loaded.laps) == dict(schedule.laps)
        assert loaded._y_locations["in0"] == 8
        assert str(loaded.sfg) == str(schedule.sfg)


def test_wrong_stage_and_invalid_data(tmp_path, schedule_simple_loop):
    path = schedule_simple_loop.save(tmp_path / "filter.bsched")
    with pytest.raises(ValueError, match=r"Expected SFG.*Schedule"):
        SFG.load(path)
    renamed = path.rename(tmp_path / "filter.bsfg")
    with pytest.raises(ValueError, match=r"Expected SFG.*Schedule"):
        SFG.load(renamed)
    data = json.loads(renamed.read_text())
    data["schema_version"] += 1
    renamed.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="schema"):
        Schedule.load(renamed)
    data["schema_version"] = 1
    data["design"]["laps"]["missing"] = 1
    renamed.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Unknown signal"):
        Schedule.load(renamed)


def test_failed_save_keeps_checkpoint(tmp_path, sfg_simple_filter):
    path = sfg_simple_filter.save(tmp_path / "design")
    original = path.read_bytes()
    sfg_simple_filter.input_operations[0].set_param("unsupported", object())
    with pytest.raises(TypeError, match="unsupported"):
        sfg_simple_filter.save(path)
    assert path.read_bytes() == original


def test_replace_failure_cleans_up(tmp_path, sfg_simple_filter, monkeypatch):
    path = sfg_simple_filter.save(tmp_path / "design")
    original = path.read_bytes()

    def fail(*args):
        raise PermissionError("locked")

    monkeypatch.setattr(type(path), "replace", fail)
    with pytest.raises(PermissionError, match="locked"):
        sfg_simple_filter.save(path)
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    "fixture", ["arch_simple", "arch_r2bf", "arch_first_order_iir"]
)
def test_architecture_round_trip(tmp_path, request, fixture, monkeypatch):
    arch = request.getfixturevalue(fixture)
    path = arch.save(tmp_path / "implementation")
    assert path.suffix == ".barch"
    for cls in (ProcessingElement, Memory):
        monkeypatch.setattr(cls, "assign", lambda *_: pytest.fail("reassigned"))
    loaded = Architecture.load(path)
    assert loaded.entity_name == arch.entity_name
    assert loaded.schedule_time == arch.schedule_time
    assert loaded.memory_schedule_time == arch.memory_schedule_time
    assert loaded.save(tmp_path / "second").read_bytes() == path.read_bytes()
    for before, after in zip(arch.memories, loaded.memories, strict=True):
        assert after.is_assigned == before.is_assigned
        assert [(p.name, d, i) for (p, d), i in after.port_assignment.items()] == [
            (p.name, d, i) for (p, d), i in before.port_assignment.items()
        ]
    loaded.validate_ports()
