"""Golden files for complete, scheduled architectures, without an HDL simulator."""

import pytest

from b_asic.architecture import Architecture, Memory, ProcessingElement
from b_asic.code_printer import VhdlPrinter
from b_asic.data_type import DataType
from b_asic.quantization import OverflowMode, QuantizationMode
from b_asic.resources import ProcessCollection

# Reuse the same complete algorithms as the HDL simulation tests. New examples
# only need an architecture fixture and an entry here.
EXAMPLES = ["arch_simple", "arch_first_order_iir", "arch_r2bf"]
FORMATS = {
    "real": DataType(
        (4, 12),
        input_wl=(2, 10),
        output_wl=(3, 9),
        quantization_mode=QuantizationMode.MAGNITUDE_TRUNCATION,
        overflow_mode=OverflowMode.SATURATION,
    ),
    "complex": DataType((2, 6), is_complex=True),
}
CONFIGURATIONS = {
    "central_ram": ("RAM", {"centralize_control": True}),
    "distributed_ram": ("RAM", {"centralize_control": False}),
    "pipelined_register": (
        "register",
        {"centralize_control": True, "pipeline_control": True, "io_registers": True},
    ),
}


def _ordered_architecture(original, storage):
    # Existing fixtures use sets for both PEs and their scheduled operations.
    # Give the generator ordered inputs, not sorted output: changes within a
    # generated file remain observable, including local control-table order.
    return Architecture(
        [
            ProcessingElement(
                ProcessCollection(sorted(pe.processes), pe.schedule_time, cyclic=True),
                entity_name=pe.entity_name,
            )
            for pe in sorted(
                original.processing_elements, key=lambda pe: pe.entity_name
            )
        ],
        [
            Memory(
                memory.collection,
                memory_type=storage,
                entity_name=memory.entity_name,
                read_ports=memory.output_count,
                write_ports=memory.input_count,
                assign=True,
            )
            for memory in sorted(original.memories, key=lambda mem: mem.entity_name)
        ],
        entity_name=original.entity_name,
        direct_interconnects=original.direct_interconnects,
    )


@pytest.mark.parametrize("example", EXAMPLES)
@pytest.mark.parametrize("format_name", list(FORMATS))
@pytest.mark.parametrize("configuration", list(CONFIGURATIONS))
def test_complete_example(
    tmp_path, request, assert_golden, example, format_name, configuration
):
    storage, options = CONFIGURATIONS[configuration]
    arch = _ordered_architecture(request.getfixturevalue(example), storage)
    printer = VhdlPrinter(dt=FORMATS[format_name])
    printer.print(arch=arch, path=tmp_path, vhdl_ls=True, **options)
    # Compile order is part of the output contract, including the complex types
    # package and all components. File-set comparison also detects added files.
    order = printer.get_compile_order(arch)
    assert set(order) == {path.name for path in tmp_path.glob("*.vhdl")}
    (tmp_path / "compile_order.txt").write_text(
        "\n".join(order) + "\n", encoding="utf-8", newline="\n"
    )
    assert_golden(f"examples/{example}/{format_name}/{configuration}", tmp_path)


@pytest.mark.parametrize("strategy", ["greedy", "heuristic", "hybrid"])
def test_mixed_control_columns(tmp_path, assert_golden, arch_first_order_iir, strategy):
    arch = _ordered_architecture(arch_first_order_iir, "RAM")
    # The identical adder selectors share without filling idle cycles.
    # The RAM can still merge a sparse write address with the multiplier.
    code = VhdlPrinter(dt=FORMATS["real"]).print_Architecture(
        arch,
        centralize_control=True,
        pipeline_control=True,
        compress_control_columns={"adder": False},
        control_compression_strategy=strategy,
    )
    (tmp_path / "first_order_iir.vhdl").write_text(code, encoding="utf-8")
    assert_golden("control/mixed_central", tmp_path)


def test_exact_memory_columns(tmp_path, assert_golden, arch_first_order_iir):
    arch = _ordered_architecture(arch_first_order_iir, "RAM")
    # The partially specified write address can no longer share with forward.
    code = VhdlPrinter(dt=FORMATS["real"]).print_Memory(
        next(iter(arch.memories)), compress_control_columns={"mem0": False}
    )
    (tmp_path / "mem0.vhdl").write_text(code, encoding="utf-8")
    assert_golden("control/exact_ram", tmp_path)
