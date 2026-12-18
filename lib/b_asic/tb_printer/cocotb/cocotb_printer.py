"""Module for generating cocotb test benches."""

from collections import defaultdict
from pathlib import Path
from pprint import pformat

from apytypes import APyCFixed, APyCFloat

from b_asic.architecture import Architecture
from b_asic.code_printer.printer import _UNSET, _Unset
from b_asic.simulation import ResultArrayMap
from b_asic.special_operations import Input, Output


class CocotbPrinter:
    """
    Class for generating cocotb test benches.

    All arguments are keyword-only and may be supplied in the constructor or
    :meth:`print`. Constructor settings are defaults; explicit print options
    override them for that call only. See :meth:`print` for generation options.

    Parameters
    ----------
    arch : :class:`~b_asic.architecture.Architecture`, optional
        Default architecture. May instead be supplied to :meth:`print`.
    sim_results : :data:`~b_asic.simulation.ResultArrayMap`, optional
        Simulation results mapping graph IDs to their output values over iterations.
        Must be obtained by simulating ``schedule.sfg``, not the original SFG.
        May instead be supplied to :meth:`print`.
    """

    def __init__(
        self,
        *,
        arch: Architecture | None = None,
        sim_results: ResultArrayMap | None = None,
        path: str | Path = Path(),
        simulator: str = "ghdl",
        waves: bool = False,
        gui: bool = False,
        csv: bool = False,
        asserts: bool = True,
        io_registers: bool = False,
        input_register: bool = False,
        output_register: bool = False,
        enable_pin: bool = True,
    ) -> None:
        self._print_defaults = {
            "arch": arch,
            "sim_results": sim_results,
            "path": path,
            "simulator": simulator,
            "waves": waves,
            "gui": gui,
            "csv": csv,
            "asserts": asserts,
            "io_registers": io_registers,
            "input_register": input_register,
            "output_register": output_register,
            "enable_pin": enable_pin,
        }

    def print(
        self,
        *,
        arch: Architecture | _Unset = _UNSET,
        sim_results: ResultArrayMap | _Unset = _UNSET,
        path: str | Path | _Unset = _UNSET,
        simulator: str | _Unset = _UNSET,
        waves: bool | _Unset = _UNSET,
        gui: bool | _Unset = _UNSET,
        csv: bool | _Unset = _UNSET,
        asserts: bool | _Unset = _UNSET,
        io_registers: bool | _Unset = _UNSET,
        input_register: bool | _Unset = _UNSET,
        output_register: bool | _Unset = _UNSET,
        enable_pin: bool | _Unset = _UNSET,
    ) -> None:
        """
        Generate the cocotb test bench files.

        Omitted options retain their constructor settings. Explicit values,
        including ``False``, override them for this call only. Overrides leave
        constructor defaults unchanged, including when generation fails.

        Parameters
        ----------
        arch : :class:`~b_asic.architecture.Architecture`, optional
            The architecture to generate the testbench for, including its
            schedule period and the start times of its I/O processes.
            Must be supplied to the constructor or this method.
        sim_results : :data:`~b_asic.simulation.ResultArrayMap`, optional
            Simulation results obtained from ``schedule.sfg``. Must be supplied
            to the constructor or this method.
        path : str or Path, optional
            The output directory path. Defaults to the constructor setting,
            or the current directory if neither call supplies it.
        simulator : str, default "ghdl"
            The simulator to use (e.g., "ghdl", "nvc", "yavs").
            Running with YAVS requires the ``cocotbext-yavs`` package.
        waves : bool, default False
            Whether to dump waveforms when running the testbench.
        gui : bool, default False
            Whether to launch the simulator GUI when running the testbench.
            If the simulator lacks a GUI, a waveform viewer will be launched, if possible.
        csv : bool, default False
            Whether to dump input and output values to a CSV file during simulation.
        asserts : bool, default True
            Whether to include output assertions in the testbench.
        io_registers : bool, default False
            Whether the design was built with both input and output registers.
            Equivalent to setting both ``input_register`` and ``output_register``.
            When True, output assertions are offset by 2 cycles.
        input_register : bool, default False
            Whether the design was built with an input register.
        output_register : bool, default False
            Whether the design was built with an output register.
        enable_pin : bool, default True
            Whether the DUT has an ``en`` enable pin. When ``False``, no
            enable signal is driven in the testbench.
        """
        overrides = {
            "arch": arch,
            "sim_results": sim_results,
            "path": path,
            "simulator": simulator,
            "waves": waves,
            "gui": gui,
            "csv": csv,
            "asserts": asserts,
            "io_registers": io_registers,
            "input_register": input_register,
            "output_register": output_register,
            "enable_pin": enable_pin,
        }
        options = self._print_defaults | {
            key: value for key, value in overrides.items() if value is not _UNSET
        }
        if options["arch"] is None:
            raise ValueError(
                "An architecture must be supplied as arch to the constructor or print"
            )
        if options["sim_results"] is None:
            raise ValueError(
                "Simulation results must be supplied as sim_results to the constructor or print"
            )
        self._print(**options)

    def _print(
        self,
        *,
        arch: Architecture,
        sim_results: ResultArrayMap,
        path: str | Path,
        simulator: str,
        waves: bool,
        gui: bool,
        csv: bool,
        asserts: bool,
        io_registers: bool,
        input_register: bool,
        output_register: bool,
        enable_pin: bool,
    ) -> None:
        """Generate files using the resolved options without changing defaults."""
        path = Path(path)

        schedule_time = arch.schedule_time

        template_path = Path(__file__).parent / "template.py"
        with Path.open(template_path) as template_file:
            template = template_file.read()

        is_complex = any(
            isinstance(v[0], (complex, APyCFixed, APyCFloat))
            for v in sim_results.values()
        )

        # Map each I/O gid to (pe_name, is_input, start_time)
        gid_info: dict[str, tuple[str, bool, int]] = {}
        for pe in arch.processing_elements:
            if pe.operation_type not in (Input, Output):
                continue
            for pe_process in pe.collection:
                gid = pe_process.operation.graph_id
                gid_info[gid] = (
                    pe.entity_name,
                    pe.operation_type is Input,
                    pe_process.start_time,
                )

        input_register = input_register or io_registers
        output_register = output_register or io_registers

        seq_map = defaultdict(dict)
        output_offset = (1 if input_register else 0) + (1 if output_register else 0)

        for gid, (pe_name, is_input, start_time) in gid_info.items():
            values = sim_results[gid]

            for sample_idx, value in enumerate(values):
                time = start_time + sample_idx * schedule_time
                if not is_input:
                    time += output_offset

                if is_complex:
                    if is_input:
                        seq_map[time][f"{pe_name}_0_in_re"] = value.to_bits()[0]
                        seq_map[time][f"{pe_name}_0_in_im"] = value.to_bits()[1]
                    else:
                        seq_map[time][f"{pe_name}_0_out_re"] = value.to_bits()[0]
                        seq_map[time][f"{pe_name}_0_out_im"] = value.to_bits()[1]
                else:
                    if is_input:
                        seq_map[time][f"{pe_name}_0_in"] = value.to_bits()
                    else:
                        seq_map[time][f"{pe_name}_0_out"] = value.to_bits()

        seq_map = dict(seq_map)

        compile_order = self._get_compile_order(arch, path)

        # Replace the file docstring
        tb_content = template.replace(
            '"""Template for cocotb testbench."""',
            '"""cocotb testbench generated by B-ASIC."""',
        )

        # Replace placeholders in the template with actual values
        sources_str = "[" + ", ".join(f'Path("{file}")' for file in compile_order) + "]"
        tb_content = tb_content.replace("SOURCES = []", f"SOURCES = {sources_str}")
        tb_content = tb_content.replace(
            'SIMULATOR = ""',
            f'SIMULATOR = "{simulator}"',
        )
        tb_content = tb_content.replace(
            "SEQUENCE = {}",
            f"SEQUENCE = {pformat(seq_map, indent=4)}",
        )
        tb_content = tb_content.replace(
            'ENTITY_NAME = ""', f'ENTITY_NAME = "{arch.entity_name}"'
        )
        tb_content = tb_content.replace("WAVES = False", f"WAVES = {waves!s}")
        tb_content = tb_content.replace("GUI = False", f"GUI = {gui!s}")
        tb_content = tb_content.replace("CSV = False", f"CSV = {csv!s}")
        tb_content = tb_content.replace("ASSERTS = True", f"ASSERTS = {asserts!s}")
        tb_content = tb_content.replace(
            "ENABLE_PIN = True", f"ENABLE_PIN = {enable_pin!s}"
        )

        with Path.open(path / "tb.py", "w") as output_file:
            output_file.write(tb_content)

        with Path.open(path / "Makefile", "w") as makefile:
            makefile.write(f"SIM ?= {simulator}\n")
            makefile.write("TOPLEVEL_LANG ?= vhdl\n\n")
            # Make treats quotes in prerequisites as part of the filename.
            vhdl_sources = " ".join(f"$(CURDIR)/{file}" for file in compile_order)
            makefile.write(f"VHDL_SOURCES := {vhdl_sources}\n\n")

            makefile.write(f"COCOTB_TOPLEVEL ?= {arch.entity_name}\n")
            makefile.write("COCOTB_TEST_MODULES ?= tb\n\n")
            makefile.write("ifeq ($(SIM),yavs)\n")
            makefile.write("include $(shell python -m cocotbext.yavs --makefile)\n")
            makefile.write("else\n")
            makefile.write("include $(shell cocotb-config --makefiles)/Makefile.sim\n")
            makefile.write("endif\n")

    def _get_compile_order(self, arch: Architecture, path: Path) -> list[str]:
        order = []
        if (path / "types.vhdl").exists():
            order.append("types.vhdl")
        for mem in arch.memories:
            filename = f"{mem.entity_name}.vhdl"
            if (path / filename).exists():
                order.append(filename)
        for pe in arch.processing_elements:
            filename = f"{pe.entity_name}.vhdl"
            if (path / filename).exists():
                order.append(filename)
        arch_file = f"{arch.entity_name}.vhdl"
        if (path / arch_file).exists():
            order.append(arch_file)
        return order
