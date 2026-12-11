"""Module for generating VHDL test benches."""

from collections import defaultdict
from pathlib import Path

from apytypes import APyCFixed, APyCFloat

from b_asic.architecture import Architecture
from b_asic.code_printer.printer import _UNSET, _Unset
from b_asic.code_printer.util import bin_str
from b_asic.data_type import DataType
from b_asic.simulation import ResultArrayMap
from b_asic.special_operations import Input, Output


class VhdlTbPrinter:
    """
    Class for generating VHDL test benches.

    All arguments are keyword-only and may be supplied in the constructor or
    :meth:`print`. Constructor settings are defaults; explicit print options
    override them for that call only. See :meth:`print` for generation options.

    Parameters
    ----------
    arch : :class:`~b_asic.architecture.Architecture`, optional
        Default architecture. May instead be supplied to :meth:`print`.
    dt : :class:`~b_asic.data_type.DataType`, optional
        Default data type. May instead be supplied to :meth:`print`.
    sim_results : :data:`~b_asic.simulation.ResultArrayMap`, optional
        Simulation results mapping graph IDs to their output values over iterations.
        Must be obtained by simulating ``schedule.sfg``, not the original SFG.
        May instead be supplied to :meth:`print`.
    """

    def __init__(
        self,
        *,
        arch: Architecture | None = None,
        dt: DataType | None = None,
        sim_results: ResultArrayMap | None = None,
        path: str | Path = Path(),
        asserts: bool = True,
        io_registers: bool = False,
        input_register: bool = False,
        output_register: bool = False,
        enable_pin: bool = True,
        warmup_laps: int = 0,
        abs_tol: float | None = None,
        rel_tol: float | None = None,
        vunit: bool = False,
    ) -> None:
        self._print_defaults = {
            "arch": arch,
            "dt": dt,
            "sim_results": sim_results,
            "path": path,
            "asserts": asserts,
            "io_registers": io_registers,
            "input_register": input_register,
            "output_register": output_register,
            "enable_pin": enable_pin,
            "warmup_laps": warmup_laps,
            "abs_tol": abs_tol,
            "rel_tol": rel_tol,
            "vunit": vunit,
        }

    def print(
        self,
        *,
        arch: Architecture | _Unset = _UNSET,
        dt: DataType | _Unset = _UNSET,
        sim_results: ResultArrayMap | _Unset = _UNSET,
        path: str | Path | _Unset = _UNSET,
        asserts: bool | _Unset = _UNSET,
        io_registers: bool | _Unset = _UNSET,
        input_register: bool | _Unset = _UNSET,
        output_register: bool | _Unset = _UNSET,
        enable_pin: bool | _Unset = _UNSET,
        warmup_laps: int | _Unset = _UNSET,
        abs_tol: float | _Unset | None = _UNSET,
        rel_tol: float | _Unset | None = _UNSET,
        vunit: bool | _Unset = _UNSET,
    ) -> None:
        """
        Generate the VHDL test bench file.

        Omitted options retain their constructor settings. Explicit values,
        including ``False``, ``0``, and ``None`` where supported, override them
        for this call only. Overrides leave constructor defaults unchanged,
        including when generation fails.

        Parameters
        ----------
        arch : :class:`~b_asic.architecture.Architecture`, optional
            The architecture to generate the testbench for.
            Must be supplied to the constructor or this method.
        dt : :class:`~b_asic.data_type.DataType`, optional
            The data type used for port widths in signal declarations.
            Must be supplied to the constructor or this method.
        sim_results : :data:`~b_asic.simulation.ResultArrayMap`, optional
            Simulation results obtained from ``schedule.sfg``. Must be supplied
            to the constructor or this method.
        path : str or Path, optional
            The output directory path. Defaults to the constructor setting,
            or the current directory if neither call supplies it.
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
            ``en`` signal is declared and the port map omits the connection.
        warmup_laps : int, default 0
            The number of warm-up laps to include in the testbench.
        abs_tol : float or None, default None
            Absolute tolerance for output assertions. When set (together with
            or instead of *rel_tol*), assertions use ``ieee.float_pkg`` real
            comparisons instead of exact bit patterns. Pass ``None`` to clear
            the constructor's absolute tolerance for this call.
        rel_tol : float or None, default None
            Relative tolerance for output assertions. Combined with *abs_tol*
            as ``max(abs_tol, rel_tol * abs(expected))``. Pass ``None`` to clear
            the constructor's relative tolerance for this call.
        vunit : bool, default False
            Generate a VUnit testbench with a ``runner_cfg`` generic and test
            runner setup and cleanup instead of stopping the simulation directly.
        """
        overrides = {
            "arch": arch,
            "dt": dt,
            "sim_results": sim_results,
            "path": path,
            "asserts": asserts,
            "io_registers": io_registers,
            "input_register": input_register,
            "output_register": output_register,
            "enable_pin": enable_pin,
            "warmup_laps": warmup_laps,
            "abs_tol": abs_tol,
            "rel_tol": rel_tol,
            "vunit": vunit,
        }
        options = self._print_defaults | {
            key: value for key, value in overrides.items() if value is not _UNSET
        }
        if options["arch"] is None:
            raise ValueError(
                "An architecture must be supplied as arch to the constructor or print"
            )
        if options["dt"] is None:
            raise ValueError(
                "A data type must be supplied as dt to the constructor or print"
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
        dt: DataType,
        sim_results: ResultArrayMap,
        path: str | Path,
        asserts: bool,
        io_registers: bool,
        input_register: bool,
        output_register: bool,
        enable_pin: bool,
        warmup_laps: int,
        abs_tol: float | None,
        rel_tol: float | None,
        vunit: bool,
    ) -> None:
        """Generate files using the resolved options without changing defaults."""
        path = Path(path)

        is_complex = any(
            isinstance(v[0], (complex, APyCFixed, APyCFloat))
            for v in sim_results.values()
        )

        # Track which graph_ids have been marked as input/output and their schedule
        io_marked = {}
        for pe in arch.processing_elements:
            if pe.operation_type not in (Input, Output):
                continue
            for pe_process in pe.collection:
                gid = pe_process.operation.graph_id
                io_marked[gid] = {
                    "is_input": pe.operation_type is Input,
                    "pe_name": pe.entity_name,
                    "start_time": pe_process.start_time,
                }

        input_register = input_register or io_registers
        output_register = output_register or io_registers

        seq_map = defaultdict(dict)
        input_signal_names: set[str] = set()
        output_offset = (1 if input_register else 0) + (1 if output_register else 0)

        for gid in io_marked:
            values = sim_results[gid]
            pe_name = io_marked[gid]["pe_name"]
            is_input = io_marked[gid]["is_input"]
            start_time = io_marked[gid]["start_time"]
            schedule_time = arch.schedule_time

            for sample_idx in range(len(values)):
                value = values[sample_idx]
                time = start_time + sample_idx * schedule_time
                if not is_input:
                    time += output_offset

                if is_complex:
                    if is_input:
                        sig_re = f"{pe_name}_0_in_re"
                        sig_im = f"{pe_name}_0_in_im"
                        seq_map[time][sig_re] = (value.to_bits()[0], float(value.real))
                        seq_map[time][sig_im] = (value.to_bits()[1], float(value.imag))
                        input_signal_names.update([sig_re, sig_im])
                    else:
                        seq_map[time][f"{pe_name}_0_out_re"] = (
                            value.to_bits()[0],
                            float(value.real),
                        )
                        seq_map[time][f"{pe_name}_0_out_im"] = (
                            value.to_bits()[1],
                            float(value.imag),
                        )
                else:
                    if is_input:
                        sig = f"{pe_name}_0_in"
                        seq_map[time][sig] = (value.to_bits(), float(value))
                        input_signal_names.add(sig)
                    else:
                        seq_map[time][f"{pe_name}_0_out"] = (
                            value.to_bits(),
                            float(value),
                        )

        seq_map = dict(seq_map)

        warmup_cycles = warmup_laps * arch.schedule_time
        if warmup_cycles:
            seq_map = {k + warmup_cycles: v for k, v in seq_map.items()}

        vhdl_content = self._generate_vhdl(
            arch,
            dt,
            seq_map,
            input_signal_names,
            is_complex,
            asserts,
            enable_pin,
            warmup_cycles,
            abs_tol,
            rel_tol,
            vunit,
        )

        with (path / "tb.vhdl").open("w") as f:
            f.write(vhdl_content)

    @staticmethod
    def _vhdl_real_lit(v: float) -> str:
        s = repr(v)
        # VHDL real literals require a decimal point; Python omits it in scientific notation
        if "e" in s and "." not in s:
            s = s.replace("e", ".0e")
        return s

    def _generate_vhdl(
        self,
        arch: Architecture,
        dt: DataType,
        seq_map: dict,
        input_signal_names: set[str],
        is_complex: bool,
        asserts: bool = True,
        enable_pin: bool = True,
        warmup_cycles: int = 0,
        abs_tol: float | None = None,
        rel_tol: float | None = None,
        vunit: bool = False,
    ) -> str:
        use_real_asserts = asserts and (abs_tol is not None or rel_tol is not None)
        lines = []

        # Header
        float_pkg_line = "use ieee.float_pkg.all;" if use_real_asserts else None
        header = [
            "-- B-ASIC generated VHDL testbench",
            "library ieee;",
            "use ieee.std_logic_1164.all;",
            "use ieee.numeric_std.all;",
        ]
        if float_pkg_line:
            header.append(float_pkg_line)
        if vunit:
            header += ["library vunit_lib;", "context vunit_lib.vunit_context;"]
        else:
            header.append("use std.env.all;")
        lines += header
        lines += [
            "",
            "entity tb is",
        ]
        if vunit:
            lines += [
                "    generic (",
                "        runner_cfg : string",
                "    );",
            ]
        lines += [
            "end entity tb;",
            "",
            "architecture sim of tb is",
            "",
            "    constant CLK_PERIOD : time := 2 ns;",
            "",
            "    signal clk : std_logic := '0';",
            "    signal rst : std_logic := '1';",
        ]
        if enable_pin:
            lines.append("    signal en  : std_logic := '0';")
        lines.append("")

        # Signal declarations and port map entries
        input_port_maps = ["clk => clk", "rst => rst"]
        if enable_pin:
            input_port_maps.append("en => en")
        output_port_maps = []

        for pe in arch.processing_elements:
            if pe.operation_type is Input:
                if is_complex:
                    for suffix in ("re", "im"):
                        sig = f"{pe.entity_name}_0_in_{suffix}"
                        lines.append(
                            f"    signal {sig} : std_logic_vector("
                            f"{dt.input_bits - 1} downto 0) := (others => '0');"
                        )
                        input_port_maps.append(f"{sig} => {sig}")
                else:
                    sig = f"{pe.entity_name}_0_in"
                    lines.append(
                        f"    signal {sig} : std_logic_vector("
                        f"{dt.input_bits - 1} downto 0) := (others => '0');"
                    )
                    input_port_maps.append(f"{sig} => {sig}")
            elif pe.operation_type is Output:
                if is_complex:
                    for suffix in ("re", "im"):
                        sig = f"{pe.entity_name}_0_out_{suffix}"
                        lines.append(
                            f"    signal {sig} : std_logic_vector("
                            f"{dt.output_bits - 1} downto 0);"
                        )
                        output_port_maps.append(f"{sig} => {sig}")
                else:
                    sig = f"{pe.entity_name}_0_out"
                    lines.append(
                        f"    signal {sig} : std_logic_vector("
                        f"{dt.output_bits - 1} downto 0);"
                    )
                    output_port_maps.append(f"{sig} => {sig}")

        lines.append("")
        lines.append("begin")
        lines.append("")

        # DUT instantiation
        all_port_maps = input_port_maps + output_port_maps
        lines.append(f"    dut : entity work.{arch.entity_name}")
        lines.append("        port map (")
        for i, pm in enumerate(all_port_maps):
            sep = "," if i < len(all_port_maps) - 1 else ""
            lines.append(f"            {pm}{sep}")
        lines.append("        );")
        lines.append("")

        # Clock
        lines.append("    clk <= not clk after CLK_PERIOD / 2;")
        lines.append("")

        # Stimulus process
        stimulus_lines = [
            "    stimulus : process",
            "    begin",
        ]
        if vunit:
            stimulus_lines.append("        test_runner_setup(runner, runner_cfg);")
        stimulus_lines.append("        rst <= '1';")
        if enable_pin:
            stimulus_lines.append("        en  <= '0';")
        stimulus_lines += [
            "        wait until falling_edge(clk);",
            "        rst <= '0';",
        ]
        if enable_pin:
            stimulus_lines.append("        en  <= '1';")
        stimulus_lines.append("")
        lines += stimulus_lines

        max_cycle = max(seq_map.keys()) if seq_map else warmup_cycles

        for cycle in range(max_cycle + 1):
            if cycle < warmup_cycles:
                lines.append(f"        -- Warm-up cycle {cycle}")
            else:
                lines.append(f"        -- Cycle {cycle - warmup_cycles}")
            if cycle in seq_map:
                step = seq_map[cycle]

                # Check outputs first, then drive inputs
                for signal_name, (bits_val, real_val) in step.items():
                    if signal_name not in input_signal_names and asserts:
                        if use_real_asserts:
                            expected_lit = self._vhdl_real_lit(real_val)
                            abs_tol_lit = self._vhdl_real_lit(
                                abs_tol if abs_tol is not None else 0.0
                            )
                            rel_tol_lit = self._vhdl_real_lit(
                                rel_tol if rel_tol is not None else 0.0
                            )
                            conv = f"to_real(to_float({signal_name}, 8, 23))"
                            lines.append(
                                f"        assert abs({conv} - ({expected_lit}))"
                                f" <= {abs_tol_lit} + {rel_tol_lit} * abs({expected_lit})"
                                f'\n            report "Error detected at cycle {cycle - warmup_cycles}:'
                                f' {signal_name} expected {real_val}, got "'
                                f" & real'image({conv})"
                                f" severity failure;"
                            )
                        else:
                            bits = dt.output_bits
                            lines.append(
                                f'        assert {signal_name} = "{bin_str(bits_val, bits)}"'
                            )
                            lines.append(
                                f'            report "Error detected at cycle {cycle - warmup_cycles}: {signal_name}'
                                f' expected {bits_val}, got "'
                                f" & integer'image(to_integer(signed({signal_name})))"
                                f" severity failure;"
                            )

                for signal_name, (bits_val, _) in step.items():
                    if signal_name in input_signal_names:
                        bits = dt.input_bits
                        lines.append(
                            f'        {signal_name} <= "{bin_str(bits_val, bits)}";'
                        )

            lines.append("        wait until falling_edge(clk);")
            lines.append("")

        lines.append('        report "SUCCESS: All assertions passed" severity note;')
        if vunit:
            lines += ["        test_runner_cleanup(runner);", "        wait;"]
        else:
            lines.append("        stop(0);")
        lines += [
            "    end process stimulus;",
            "",
            "end architecture sim;",
            "",
        ]

        return "\n".join(lines)
