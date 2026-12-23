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
    printer = VhdlPrinter(dt=DataType(8))
    code = generate_control(pe, printer, pipeline_pe_control=registered)
    rows = scheduled_rows(code)
    start = stage - int(registered)
    assert rows.keys() == {start % 8, (start + 1) % 8}
    # The coefficients 001 and 010 need one bit and its complement.
    word = "local_control_word_reg" if registered else "local_control_word"
    assert f"local_decoded_word <= '0' & {word}(0) & (not {word}(0));" in code
    assert rows[start % 8] == "0"
    assert rows[(start + 1) % 8] == "1"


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
    printer = VhdlPrinter(
        dt=DataType((8, 23), num_repr=NumRepresentation.FLOATING_POINT)
    )
    code = generate_control(pe, printer, pipeline_pe_control=True, **options)
    assert (
        "local_decoded_word <= local_control_word_reg(0) & local_control_word_reg(0);"
        in code
    )
    assert scheduled_rows(code) == {(stage - 1) % 8: "0", stage: "1"}


@pytest.mark.parametrize(("split", "stage"), [((3, 1), 2), ((1, 3), 0), ((0, 4), 0)])
def test_shared_complex_multiplier_coefficient_stage(split, stage):
    pe = shared_pe([ConstantMultiplication(v, latency=4) for v in (1, 1j)])
    code = generate_control(
        pe,
        VhdlPrinter(dt=DataType(8, is_complex=True)),
        pe_registers={"shared_pe": split},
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

    # The wraparound at cycle 0 holds register 1; cycles 1 and 6 feed it
    # back to register 0. Check the encoding against the actual datapath.
    assert reference[0].values == ["10", "01", "00", "00", "00", "00", "01", "00"]
    assert reference[1].values == ["0", "0", "0", "0", "1", "0", "0", "0"]
    printer = VhdlPrinter(dt=DataType(8))
    for external in (False, True):
        code = printer.print_Memory(
            memory,
            _external_control=external,
            compress_control_columns=False,
            pipeline_back_edge_mux=back_registered,
            pipeline_output_mux=output_registered,
        )
        assert re.search(r"when 1 =>\s+shift_reg\(0\) <= shift_reg\(1\);", code)
        assert re.search(r"when 2 =>\s+shift_reg\(1\) <= shift_reg\(1\);", code)
        assert "shift_reg(0) when 0," in code
        assert "shift_reg(1) when 1," in code
        if not external:
            assert scheduled_rows(code) == {
                t: (back + output)[::-1]  # First logical bit is ROM bit zero.
                for t, (back, output) in enumerate(
                    zip(scheduled[0].values, scheduled[1].values, strict=True)
                )
            }


@pytest.mark.parametrize("delay", [0, 1])
@pytest.mark.parametrize("external", [False, True])
def test_register_storage_without_selectors(delay, external):
    memory = Memory(
        ProcessCollection([PlainMemoryVariable(0, 0, {0: delay}, "v")], 4),
        memory_type="register",
        entity_name="storage",
        read_ports=2,
        write_ports=1,
        assign=True,
    )
    assert control.memory_controls(memory, {}) == []
    code = VhdlPrinter(dt=DataType(8)).print_Memory(
        memory,
        _external_control=external,
        pipeline_back_edge_mux=True,
        pipeline_output_mux=True,
    )
    assert "ctrl_" not in code
    assert "mux_sel" not in code
    assert "schedule_cnt_int" not in code
    assert "control_rom" not in code
    assert "p_1_out <= p_0_in;" in code  # Unused read port keeps its bypass.
    if delay:
        assert "if en = '1' then" in code
        assert "shift_reg(0) <= p_0_in;" in code
        assert "p_0_out <= shift_reg(0);" in code
    else:
        assert "process(" not in code
        assert "shift_reg" not in code
        assert "p_0_out <= p_0_in;" in code
