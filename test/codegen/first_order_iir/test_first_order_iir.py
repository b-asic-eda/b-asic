import pytest

from b_asic.code_printer import VhdlPrinter
from b_asic.code_printer.test import cocotb_test, get_runner
from b_asic.data_type import DataType


@pytest.mark.vhdl
def test_first_order_iir_compile(tmp_path, arch_first_order_iir):
    runner = get_runner()
    dt = DataType(3)
    printer = VhdlPrinter(dt=dt)
    printer.print(arch=arch_first_order_iir, path=tmp_path)

    sources = [
        tmp_path / filename
        for filename in printer.get_compile_order(arch_first_order_iir)
    ]

    runner.build(
        sources=sources,
        hdl_toplevel="first_order_iir",
        build_dir=tmp_path,
    )


@pytest.mark.vhdl
def test_first_order_iir_simulate(tmp_path, arch_first_order_iir):
    runner = get_runner()
    dt = DataType(17)
    printer = VhdlPrinter(dt=dt)
    printer.print(arch=arch_first_order_iir, path=tmp_path)

    sources = [
        tmp_path / filename
        for filename in printer.get_compile_order(arch_first_order_iir)
    ]

    runner.build(
        sources=sources,
        hdl_toplevel="first_order_iir",
        build_dir=tmp_path,
    )

    runner.test(
        hdl_toplevel="first_order_iir",
        test_module="test_first_order_iir",
    )


@cocotb_test()
async def first_order_iir_test(dut):
    # Validate the impulse response of the first order IIR filter
    # Assume Q1.15 signed
    import cocotb
    from cocotb.triggers import Timer
    from cocotb.types import LogicArray

    cocotb.start_soon(_generate_clk(dut))
    dut.rst.value = 1
    dut.en.value = 0
    await Timer(2, "ns")
    dut.rst.value = 0
    dut.en.value = 1
    dut.input_0_in.value = LogicArray.from_signed(32768, 17)

    await Timer(2 * 2, "ns")
    dut.input_0_in.value = 0

    await Timer(2 * 3, "ns")

    await Timer(2 * 3, "ns")
    assert dut.output_0_out.value == 13572

    await Timer(2 * 3, "ns")
    assert dut.output_0_out.value == 5621

    await Timer(2 * 3, "ns")
    assert dut.output_0_out.value == 2327


async def _generate_clk(dut):
    from cocotb.triggers import Timer

    for _ in range(30):
        dut.clk.value = 0
        await Timer(1, unit="ns")
        dut.clk.value = 1
        await Timer(1, unit="ns")
