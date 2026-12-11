"""Constructor defaults and per-call overrides for VHDL testbench generation."""

import re
from copy import copy
from itertools import combinations

import pytest

from b_asic.data_type import DataType
from b_asic.simulation import Simulation
from b_asic.tb_printer import VhdlTbPrinter


@pytest.fixture
def simulation_data(schedule_simple_loop):
    dt = DataType((3, 7))
    sim = Simulation(schedule_simple_loop.sfg, [lambda n: n / 16], dt)
    sim.run_for(3)
    return dt, sim.results


@pytest.mark.parametrize(
    "constructor_keys",
    [
        keys
        for count in range(4)
        for keys in combinations(("arch", "dt", "sim_results"), count)
    ],
)
def test_settings_in_either_call(
    tmp_path, arch_simple_loop, simulation_data, constructor_keys
):
    dt, results = simulation_data
    settings = {"arch": arch_simple_loop, "dt": dt, "sim_results": results}
    printer = VhdlTbPrinter(
        path=tmp_path,
        **{key: value for key, value in settings.items() if key in constructor_keys},
    )
    printer.print(
        **{key: value for key, value in settings.items() if key not in constructor_keys}
    )
    content = (tmp_path / "tb.vhdl").read_text()
    assert f"entity work.{arch_simple_loop.entity_name}" in content
    assert "std_logic_vector(9 downto 0)" in content
    assert "        -- Cycle 5" in content


def test_constructor_defaults_and_overrides(
    tmp_path, arch_simple_loop, simulation_data
):
    dt, results = simulation_data
    defaults = {
        "asserts": True,
        "io_registers": True,
        "input_register": True,
        "output_register": True,
        "enable_pin": False,
        "warmup_laps": 2,
        "abs_tol": 0.125,
        "rel_tol": 0.25,
        "vunit": True,
    }
    printer = VhdlTbPrinter(
        arch=arch_simple_loop, dt=dt, sim_results=results, path=tmp_path, **defaults
    )
    printer.print()
    original = (tmp_path / "tb.vhdl").read_text()
    assert "runner_cfg" in original
    assert "use ieee.float_pkg.all;" in original
    assert "en => en" not in original
    assert original.count("-- Warm-up cycle ") == 2 * arch_simple_loop.schedule_time

    overrides = {
        "asserts": False,
        "io_registers": False,
        "input_register": False,
        "output_register": False,
        "enable_pin": True,
        "warmup_laps": 0,
        "abs_tol": None,
        "rel_tol": None,
        "vunit": False,
    }
    variant = tmp_path / "variant"
    variant.mkdir()
    printer.print(path=str(variant), **overrides)
    content = (variant / "tb.vhdl").read_text()
    assert "runner_cfg" not in content
    assert "use ieee.float_pkg.all;" not in content
    assert "en => en" in content
    assert "-- Warm-up cycle" not in content
    assert "        assert " not in content
    assert "        stop(0);" in content

    reference = tmp_path / "reference"
    reference.mkdir()
    VhdlTbPrinter().print(
        arch=arch_simple_loop,
        dt=dt,
        sim_results=results,
        path=reference,
        **(defaults | overrides),
    )
    assert content == (reference / "tb.vhdl").read_text()
    printer.print()
    assert (tmp_path / "tb.vhdl").read_text() == original


@pytest.mark.parametrize("option", ["abs_tol", "rel_tol"])
def test_tolerance_can_be_cleared_or_zero(
    tmp_path, arch_simple_loop, simulation_data, option
):
    dt, results = simulation_data
    printer = VhdlTbPrinter(
        arch=arch_simple_loop,
        dt=dt,
        sim_results=results,
        path=tmp_path,
        **{option: 0.125},
    )
    printer.print()
    original = (tmp_path / "tb.vhdl").read_text()
    assert "use ieee.float_pkg.all;" in original

    printer.print(**{option: None})
    assert "use ieee.float_pkg.all;" not in (tmp_path / "tb.vhdl").read_text()
    printer.print(**{option: 0.0})
    content = (tmp_path / "tb.vhdl").read_text()
    assert "use ieee.float_pkg.all;" in content
    assert " <= 0.0 + 0.0 * abs(" in content
    printer.print()
    assert (tmp_path / "tb.vhdl").read_text() == original


@pytest.mark.parametrize(
    ("option", "last_cycle"),
    [("io_registers", 7), ("input_register", 6), ("output_register", 6)],
)
def test_register_option_can_be_disabled(
    tmp_path, arch_simple_loop, simulation_data, option, last_cycle
):
    dt, results = simulation_data
    printer = VhdlTbPrinter(
        arch=arch_simple_loop,
        dt=dt,
        sim_results=results,
        path=tmp_path,
        **{option: True},
    )
    printer.print()
    original = (tmp_path / "tb.vhdl").read_text()
    assert int(re.findall(r"-- Cycle (\d+)", original)[-1]) == last_cycle
    printer.print(**{option: False})
    content = (tmp_path / "tb.vhdl").read_text()
    assert int(re.findall(r"-- Cycle (\d+)", content)[-1]) == 5
    printer.print()
    assert (tmp_path / "tb.vhdl").read_text() == original


def test_required_setting_overrides_are_temporary(
    tmp_path, arch_simple_loop, simulation_data
):
    dt, results = simulation_data
    printer = VhdlTbPrinter(
        arch=arch_simple_loop, dt=dt, sim_results=results, path=tmp_path
    )
    printer.print()
    original = (tmp_path / "tb.vhdl").read_text()

    other_arch = copy(arch_simple_loop)
    other_arch.set_entity_name("variant")
    other_results = {gid: list(reversed(values)) for gid, values in results.items()}
    printer.print(arch=other_arch, dt=DataType((5, 7)), sim_results=other_results)
    content = (tmp_path / "tb.vhdl").read_text()
    assert "entity work.variant" in content
    assert "std_logic_vector(11 downto 0)" in content
    assert 'in0_0_in <= "000000010000";' in content

    with pytest.raises(KeyError):
        printer.print(arch=other_arch, dt=DataType(16), sim_results={}, vunit=True)
    printer.print()
    assert (tmp_path / "tb.vhdl").read_text() == original


@pytest.mark.parametrize("missing", ["arch", "dt", "sim_results"])
def test_required_settings(arch_simple_loop, simulation_data, missing):
    dt, results = simulation_data
    settings = {"arch": arch_simple_loop, "dt": dt, "sim_results": results}
    settings.pop(missing)
    with pytest.raises(ValueError, match=missing):
        VhdlTbPrinter(**settings).print()


def test_arguments_are_keyword_only(arch_simple_loop, simulation_data):
    dt, results = simulation_data
    with pytest.raises(TypeError, match="positional"):
        VhdlTbPrinter(results)
    with pytest.raises(TypeError, match="positional"):
        VhdlTbPrinter(sim_results=results).print(arch_simple_loop, dt)
