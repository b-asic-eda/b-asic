import re

import pytest

from b_asic.code_printer import VhdlPrinter
from b_asic.code_printer.test import cocotb_test, get_runner
from b_asic.data_type import DataType


@pytest.mark.parametrize("centralized", [False, True])
@pytest.mark.parametrize("registered", [False, True])
@pytest.mark.parametrize("override", [False, True])
def test_registered_sum_scale_timing(
    tmp_path, arch_r2bf, centralized, registered, override
):
    pe = arch_r2bf.resource_from_name("addsub0")
    for process in pe.processes:
        process.operation.out0_scale = process.start_time % 2

    options = {
        "centralize_control": [pe] if centralized else False,
        "compress_control_columns": False,
        "pipeline_pe_control": registered,
    }
    if override:
        options["control_cycle"] = {pe.entity_name: {"out0_scale": 0}}
    printer = VhdlPrinter(dt=DataType(16))
    printer.print(arch=arch_r2bf, path=tmp_path, **options)
    if centralized:
        code = printer.print_Architecture(arch_r2bf, **options)
        field = "addsub0_out0_scale"
        rom = "control_rom"
    else:
        code = (tmp_path / "addsub0.vhdl").read_text()
        assert (
            "alias out0_scale : signed(1 downto 0) is local_decoded_word_signed(1 downto 0);"
            in code
        )
        field = "local_decoded_word"
        rom = "local_control_rom"

    # The sign bit is always zero. Locate the varying scale bit in the ROM.
    scale = re.search(rf"{field} <= .*'0' & (\(not )?\w+\((\d+)\)\)?;", code)
    assert scale is not None
    inverted = bool(scale[1])
    index = int(scale[2])
    rows = code.split(f"constant {rom} :", 1)[1].split(");", 1)[0]
    entries = re.findall(r'(\d+) => "([01-]+)"', rows)
    assert len(entries) == 2
    scale_delay = 0 if override else 1
    for cycle, word in entries:
        operation_cycle = (int(cycle) + int(registered) - scale_delay) % 2
        assert int(word[-1 - index]) ^ inverted == operation_cycle


@pytest.mark.vhdl
def test_r2bf_compile(tmp_path, arch_r2bf):
    runner = get_runner()
    dt = DataType(16)
    printer = VhdlPrinter(dt=dt)
    printer.print(arch=arch_r2bf, path=tmp_path)

    sources = [tmp_path / filename for filename in printer.get_compile_order(arch_r2bf)]

    runner.build(
        sources=sources,
        hdl_toplevel="r2bf",
        build_dir=tmp_path,
    )


@pytest.mark.vhdl
def test_r2bf_simulate(tmp_path, arch_r2bf):
    runner = get_runner()
    dt = DataType(16)
    printer = VhdlPrinter(dt=dt)
    printer.print(arch=arch_r2bf, path=tmp_path)

    sources = [tmp_path / filename for filename in printer.get_compile_order(arch_r2bf)]

    runner.build(
        sources=sources,
        hdl_toplevel="r2bf",
        build_dir=tmp_path,
    )

    runner.test(hdl_toplevel="r2bf", test_module="test_r2bf")


@cocotb_test()
async def r2bf_test(dut):
    import cocotb
    from cocotb.triggers import Timer

    cocotb.start_soon(_generate_clk(dut))

    dut.rst.value = 1
    dut.en.value = 0
    await Timer(2, "ns")
    dut.rst.value = 0
    dut.en.value = 1
    dut.input0_0_in.value = 5

    await Timer(2, "ns")
    dut.input0_0_in.value = 3

    await Timer(2, "ns")
    dut.input0_0_in.value = 19
    assert dut.output0_0_out.value == 8

    await Timer(2, "ns")
    dut.input0_0_in.value = 11
    assert dut.output0_0_out.value == 2

    await Timer(2, "ns")
    assert dut.output0_0_out.value == 30

    await Timer(2, "ns")
    assert dut.output0_0_out.value == 8


async def _generate_clk(dut):
    from cocotb.triggers import Timer

    for _ in range(100):
        dut.clk.value = 0
        await Timer(1, unit="ns")
        dut.clk.value = 1
        await Timer(1, unit="ns")
