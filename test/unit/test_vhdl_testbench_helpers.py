"""Generate testbenches using the VHDL printer's effective design settings."""

from copy import copy

import pytest

from b_asic.code_printer import VhdlPrinter
from b_asic.code_printer.vhdl.streaming import StreamInterface
from b_asic.data_type import DataType
from b_asic.simulation import Simulation
from b_asic.tb_printer import CocotbPrinter, VhdlTbPrinter


@pytest.fixture(
    params=[
        (
            "print_cocotb",
            CocotbPrinter,
            {
                "simulator": "nvc",
                "waves": True,
                "gui": True,
                "csv": True,
                "asserts": False,
            },
            "tb.py",
        ),
        (
            "print_vhdl_tb",
            VhdlTbPrinter,
            {
                "asserts": True,
                "warmup_laps": 2,
                "abs_tol": 0.125,
                "rel_tol": 0.25,
                "vunit": True,
            },
            "tb.vhdl",
        ),
    ],
    ids=["cocotb", "vhdl"],
)
def helper(request):
    return request.param


@pytest.fixture
def simulation_data(schedule_simple_loop):
    dt = DataType((3, 7))
    sim = Simulation(schedule_simple_loop.sfg, [lambda n: n / 16], dt)
    sim.run_for(3)
    return dt, sim.results


def assert_matches_direct(printer, helper, design, results):
    """Compare a helper's files with explicit standalone testbench generation."""
    method, tb_class, tb_options, filename = helper
    getattr(printer, method)(sim_results=results, **tb_options)
    source = design["path"] / filename
    actual = source.read_text()
    options = dict(design)
    if tb_class is CocotbPrinter:
        options.pop("dt")
    tb_class(**options).print(sim_results=results, **tb_options)
    assert source.read_text() == actual
    return actual


@pytest.mark.parametrize(
    "registers",
    [{}, {"io_registers": True}, {"input_register": True}, {"output_register": True}],
)
def test_helpers_use_constructor_settings(
    tmp_path, arch_simple_loop, simulation_data, helper, registers
):
    dt, results = simulation_data
    design = {
        "arch": arch_simple_loop,
        "dt": dt,
        "path": tmp_path,
        "enable_pin": False,
        **registers,
    }
    printer = VhdlPrinter(**design)
    printer.print()
    assert_matches_direct(printer, helper, design, results)


def test_helpers_follow_successful_print_overrides(
    tmp_path, arch_simple_loop, simulation_data, helper
):
    dt, results = simulation_data
    defaults = {
        "arch": arch_simple_loop,
        "dt": dt,
        "path": tmp_path / "default",
        "io_registers": True,
        "enable_pin": False,
    }
    printer = VhdlPrinter(**defaults)
    printer.print()
    original = assert_matches_direct(printer, helper, defaults, results)

    variant_arch = copy(arch_simple_loop)
    variant_arch.set_entity_name("variant")
    variant = defaults | {
        "arch": variant_arch,
        "dt": DataType((5, 7)),
        "path": tmp_path / "variant",
        "io_registers": False,
        "input_register": True,
        "enable_pin": True,
    }
    printer.print(**variant)
    assert printer._dt.bits == dt.bits
    assert_matches_direct(printer, helper, variant, results)

    with pytest.raises(ValueError, match="pipeline_control requires"):
        printer.print(path=tmp_path / "failed", pipeline_control=True)
    assert_matches_direct(printer, helper, variant, results)
    assert not (tmp_path / "failed").exists()

    printer.print()
    assert assert_matches_direct(printer, helper, defaults, results) == original


def test_helpers_work_before_first_print(
    tmp_path, arch_simple_loop, simulation_data, helper
):
    dt, results = simulation_data
    design = {"arch": arch_simple_loop, "dt": dt, "path": tmp_path / "testbench"}
    printer = VhdlPrinter(**design)
    assert_matches_direct(printer, helper, design, results)
    assert not (design["path"] / f"{arch_simple_loop.entity_name}.vhdl").exists()


@pytest.mark.parametrize(
    "option",
    [
        "arch",
        "dt",
        "path",
        "io_registers",
        "input_register",
        "output_register",
        "enable_pin",
    ],
)
def test_helpers_do_not_accept_design_options(helper, option):
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        getattr(VhdlPrinter(), helper[0])(sim_results={}, **{option: None})


def test_helpers_require_known_architecture(helper):
    with pytest.raises(ValueError, match="architecture"):
        getattr(VhdlPrinter(dt=DataType(8)), helper[0])(sim_results={})


def test_vhdl_helper_requires_known_data_type(arch_simple_loop):
    with pytest.raises(ValueError, match="data type"):
        VhdlPrinter(arch=arch_simple_loop).print_vhdl_tb(sim_results={})


def test_helpers_reject_streaming_interfaces(
    tmp_path, arch_simple_loop, simulation_data, helper
):
    dt, results = simulation_data
    printer = VhdlPrinter(
        arch=arch_simple_loop,
        dt=dt,
        path=tmp_path,
        interface=StreamInterface("axi4_stream"),
    )
    with pytest.raises(NotImplementedError, match="synchronous interface"):
        getattr(printer, helper[0])(sim_results=results)
    assert not list(tmp_path.iterdir())
