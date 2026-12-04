"""Cycle-level checks on the control ROMs for operators with internal pipelines."""

import re

import pytest

from b_asic.architecture import Architecture, Memory, ProcessingElement
from b_asic.code_printer import VhdlPrinter
from b_asic.code_printer.vhdl import control
from b_asic.core_operations import MADS, ConstantMultiplication
from b_asic.data_type import DataType, NumRepresentation
from b_asic.process import OperatorProcess, PlainMemoryVariable
from b_asic.resources import ProcessCollection
from b_asic.utility_operations import DontCare
from b_asic.wdf_operations import SymmetricTwoportAdaptor


def shared_pe(ops):
    for i, op in enumerate(ops):
        op.graph_id = f"op{i}"
        op.execution_time = 1
        for port in op.inputs:
            port.connect(DontCare().output(0))
    return ProcessingElement(
        ProcessCollection([OperatorProcess(i, op) for i, op in enumerate(ops)], 8),
        entity_name="shared_pe",
    )


def scheduled_rows(code, prefix="local_"):
    rom = code.split(f"constant {prefix}control_rom :", 1)[1].split(");", 1)[0]
    return {int(t): bits for t, bits in re.findall(r'(\d+) => "([01-]+)"', rom)}


def generate_control(pe, printer, **options):
    options["compress_control_columns"] = False
    local = printer.print_ProcessingElement(pe, **options)
    arch = Architecture(
        [pe], [], direct_interconnects=ProcessCollection([], pe.schedule_time)
    )
    top = printer.print_Architecture(arch, centralize_control=[pe], **options)
    assert scheduled_rows(local) == scheduled_rows(top, "")
    return local


@pytest.mark.parametrize(
    ("inputs", "stage"), [(0, 0), (1, 1), (2, 1), (3, 1), (4, 2), (5, 3)]
)
@pytest.mark.parametrize("registered", [False, True])
def test_adaptor_coefficient_stage(inputs, stage, registered):
    pe = shared_pe(
        [SymmetricTwoportAdaptor(value, latency=inputs + 1) for value in (0.25, 0.5)]
    )
    printer = VhdlPrinter(DataType(8))
    code = generate_control(pe, printer, pipeline_pe_control=registered)
    rows = scheduled_rows(code)
    start = stage - int(registered)
    assert rows.keys() == {start % 8, (start + 1) % 8}
    assert int(rows[start % 8], 2) == 1
    assert int(rows[(start + 1) % 8], 2) == 2


@pytest.mark.parametrize(("a_offset", "stage"), [(0, 1), (3, 5)])
@pytest.mark.parametrize("override", [False, True])
def test_amd_mads_control_stage(a_offset, stage, override):
    offsets = {"in0": a_offset, "in1": 0, "in2": 0, "out0": 6}
    pe = shared_pe(
        [MADS(is_add=v, do_addsub=v, latency_offsets=offsets) for v in (False, True)]
    )
    options = {
        "fp_backend": {"shared_pe": "amd"},
        "pe_registers": {"shared_pe": (2, 4)},
    }
    if override:
        options["control_cycle"] = {"shared_pe": {"is_add": 0, "do_addsub": 0}}
        stage = 0
    printer = VhdlPrinter(DataType((8, 23), num_repr=NumRepresentation.FLOATING_POINT))
    rows = scheduled_rows(
        generate_control(pe, printer, pipeline_pe_control=True, **options)
    )
    assert rows == {(stage - 1) % 8: "00", stage: "11"}


@pytest.mark.parametrize(("split", "stage"), [((3, 1), 2), ((1, 3), 0), ((0, 4), 0)])
def test_shared_complex_multiplier_coefficient_stage(split, stage):
    pe = shared_pe([ConstantMultiplication(v, latency=4) for v in (1, 1j)])
    code = generate_control(
        pe, VhdlPrinter(DataType(8, is_complex=True)), pe_registers={"shared_pe": split}
    )
    rows = scheduled_rows(code)
    assert rows.keys() == {stage, stage + 1}
    assert rows[stage] != rows[stage + 1]
    assert (
        "if en = '1' then\n                op_a_re_reg <= op_a_re;" in code
    ) == bool(split[0])


@pytest.mark.parametrize("back_registered", [False, True])
@pytest.mark.parametrize("output_registered", [False, True])
def test_register_storage_selector_stages(back_registered, output_registered):
    variables = [
        PlainMemoryVariable(t, 0, {0: d}, f"v{t}") for t, d in ((0, 1), (2, 2), (4, 6))
    ]
    memory = Memory(
        ProcessCollection(variables, 8, cyclic=True),
        memory_type="register",
        entity_name="storage",
        assign=True,
    )
    reference = control.memory_controls(memory, {})
    scheduled = control.memory_controls(
        memory,
        {
            "pipeline_back_edge_mux": back_registered,
            "pipeline_output_mux": output_registered,
        },
    )
    for base, actual, registered in zip(
        reference, scheduled, [back_registered, output_registered], strict=True
    ):
        assert len(set(base.values)) > 1
        assert actual.registered == registered
        shift = int(registered)
        assert actual.values == base.values[shift:] + base.values[:shift]
