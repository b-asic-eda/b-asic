"""
Module for generating VHDL code for described architectures.
"""

import io
import warnings
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal

from b_asic.boolean_operations import TwoInputBooleanMode, _BooleanOperation
from b_asic.code_printer.printer import _UNSET, CODE, WLS, Printer, _Unset
from b_asic.code_printer.util import bin_str
from b_asic.code_printer.vhdl import (
    common,
    control,
    givens,
    guarded,
    memory_storage,
    processing_element,
    register_storage,
    streaming,
    top_level,
)
from b_asic.code_printer.vhdl.complex_product import (
    ProductPipeline,
    complex_product,
    plan_product,
)
from b_asic.code_printer.vhdl.generators import GeneratedCore, OperationGenerator
from b_asic.code_printer.vhdl.reciprocal import ReciprocalGenerator
from b_asic.code_printer.vhdl.util import signed_type
from b_asic.comparison_operations import (
    Comparison,
    ComparisonType,
    ConditionalSwap,
    ConstantSelect,
    ConstantSemiSelect,
)
from b_asic.core_operations import (
    MAD,
    MADS,
    Addition,
    AddSub,
    ConstantGivensRotation,
    ConstantMultiplication,
    Division,
    GivensRotation,
    Multiplication,
    Subtraction,
)
from b_asic.data_type import DataType, NumRepresentation, _VhdlDataType
from b_asic.quantization import OverflowMode, QuantizationMode
from b_asic.signal_type import SignalType
from b_asic.special_arithmetic_operations import (
    AbsNegMode,
    AddSubMinMax,
    AddSubMinMaxMode,
)
from b_asic.special_operations import MemoryRead, MemoryWrite, Output
from b_asic.wdf_operations import SymmetricTwoportAdaptor

if TYPE_CHECKING:
    from b_asic.architecture import Architecture, Memory, ProcessingElement
    from b_asic.simulation import ResultArrayMap


type IPXactVariant = Literal["2009", "2014", "2022"]


def _compression_options(options: dict) -> dict:
    """Forward the same ROM options to local and centralized generators."""
    return {
        key: options[key]
        for key in (
            "compress_control_columns",
            "control_compression_strategy",
            "control_compression_time_limit",
        )
        if key in options
    }


class VhdlPrinter(Printer):
    """
    Generate VHDL source files for an :class:`~b_asic.architecture.Architecture`.

    Parameters
    ----------
    arch : :class:`~b_asic.architecture.Architecture`, optional
        Default architecture. May instead be supplied to :meth:`print`.
    dt : :class:`~b_asic.data_type.DataType`, optional
        Data type configuration used for generated VHDL. Fixed-point inputs
        are extended exactly: neither integer nor fractional width may be
        reduced on Input or MemoryRead. A fixed-point output may not have more total bits
        or more fractional bits than the computation format. May instead be
        supplied to :meth:`print`.
    vhdl_2008 : bool, default: False
        Enable VHDL-2008 specific output where applicable.
    integer_bits : int, default: 32
        Integer width, including the sign bit when signed, shared by the whole
        design. Integer arithmetic always wraps modulo ``2**integer_bits``.
        Boolean data paths use ``std_logic``.
    integer_signed : bool, default: True
        Use signed integers throughout the design; False selects unsigned integers.
        Independent of the algorithm data format's signedness and overflow policy.
    path : str | Path, optional
        Default output directory. Defaults to the current directory.
    vhdl_ls : bool, default: False
        Write a VHDL Language Server configuration by default.
    ip_xact : {"2009", "2014", "2022"}, optional
        Write IP-XACT metadata using this edition by default.
    **kwargs
        Default code-generation settings; see :meth:`print`. Explicit print
        options override constructor settings for that call only.
    """

    _dt: _VhdlDataType

    CUSTOM_PRINTER_PREFIX = "_vhdl"

    def __init__(
        self,
        *,
        arch: "Architecture | None" = None,
        dt: DataType | None = None,
        vhdl_2008: bool = False,
        integer_bits: int = 32,
        integer_signed: bool = True,
        path: str | Path = Path(),
        vhdl_ls: bool = False,
        ip_xact: IPXactVariant | None = None,
        **kwargs,
    ) -> None:
        self._vhdl_2008 = vhdl_2008
        self._integer_bits = integer_bits
        self._integer_signed = integer_signed
        self._fp_backend = ""
        self._register_split: tuple[int, int] | None = None
        self._last_print_options: dict | None = None
        super().__init__(
            arch=arch, dt=dt, path=path, vhdl_ls=vhdl_ls, ip_xact=ip_xact, **kwargs
        )

    def set_data_type(self, dt: DataType) -> None:
        base = {
            k: v
            for k, v in dt.__dict__.items()
            if k
            not in {
                "vhdl_2008",
                "integer_bits",
                "integer_signed",
                "_algorithm_dt",
                "_is_boolean",
            }
        }
        self._dt = _VhdlDataType(
            **base,
            vhdl_2008=self._vhdl_2008,
            integer_bits=self._integer_bits,
            integer_signed=self._integer_signed,
        )

    @property
    def integer_bits(self) -> int:
        """Integer width used throughout the design."""
        return self._integer_bits

    @property
    def integer_signed(self) -> bool:
        """Whether the design's integer data paths are signed."""
        return self._integer_signed

    @contextmanager
    def _data_format(self, dt: _VhdlDataType) -> Iterator[None]:
        """Temporarily select the format used by the shared VHDL templates."""
        previous = self._dt
        self._dt = dt
        try:
            yield
        finally:
            self._dt = previous

    def print_operation(self, pe: "ProcessingElement", **kwargs) -> CODE:
        if issubclass(pe.operation_type, Comparison):
            input_kinds = {
                port.signal_type
                for process in pe.processes
                for port in process.operation.inputs
            }
            if SignalType.ALGORITHM in input_kinds:
                dt = self._dt.for_signal_type(SignalType.ALGORITHM)
                suffix = f"{dt.num_repr.name.lower()}_{'complex' if dt.is_complex else 'real'}"
            elif SignalType.INTEGER in input_kinds:
                dt = self._dt.for_signal_type(SignalType.INTEGER)
                suffix = "integer"
            else:
                dt = self._dt.for_signal_type(SignalType.BOOLEAN)
                suffix = "boolean"
            printer = getattr(
                self, f"print_{pe.operation_type.__name__}_{suffix}", None
            )
            if printer is None:
                printer = getattr(self, f"print_Comparison_{suffix}", None)
            with self._data_format(dt):
                wls, code = self._operation_body(pe, f"_{suffix}", printer, **kwargs)
            with self._data_format(dt.for_signal_type(SignalType.BOOLEAN)):
                return self._apply_output_casts(pe, wls, code, **kwargs)
        with self._data_format(self._dt.for_resource(pe)):
            inputs, outputs = pe.processes[0].operation.port_types
            # Selectors have a control input but always return the data type.
            kind = next(iter(outputs or inputs), SignalType.ALGORITHM)
            if kind == SignalType.ALGORITHM:
                return super().print_operation(pe, **kwargs)
            name = f"print_{pe.operation_type.__name__}_{kind.value}"
            printer = getattr(self, name, None)
            if printer is None and issubclass(pe.operation_type, _BooleanOperation):
                printer = self.print_TwoInputBoolean_boolean
            wls, code = self._operation_body(pe, f"_{kind.value}", printer, **kwargs)
            return self._apply_output_casts(pe, wls, code, **kwargs)

    def print(
        self,
        *,
        arch: "Architecture | _Unset" = _UNSET,
        path: str | Path | _Unset = _UNSET,
        vhdl_ls: bool | _Unset = _UNSET,
        ip_xact: IPXactVariant | _Unset | None = _UNSET,
        dt: DataType | None = None,
        vhdl_2008: bool | None = None,
        integer_bits: int | None = None,
        integer_signed: bool | None = None,
        **kwargs,
    ) -> None:
        r"""
        Write VHDL files for an :class:`~b_asic.architecture.Architecture`.

        Parameters
        ----------
        arch : :class:`~b_asic.architecture.Architecture`
            Architecture instance to generate code for. Defaults to the
            constructor setting. Must be supplied in one of the two calls.
        path : str | Path, optional
            Output directory. Defaults to the constructor setting.
        vhdl_ls : bool, optional
            Also write a ``vhdl_ls.toml`` configuration file for the VHDL
            Language Server alongside the generated VHDL files.
        ip_xact : {"2009", "2014", "2022"}, optional
            Also write ``<entity_name>.xml`` using the selected IEEE 1685 edition.
            Pass ``None`` to disable the constructor's IP-XACT setting.
        dt : :class:`~b_asic.data_type.DataType`, optional
            Data type override for this call only.
        vhdl_2008 : bool, optional
            Override the constructor's VHDL-2008 setting for this call only.
        integer_bits : int, optional
            Override the design-wide integer width for this call only.
        integer_signed : bool, optional
            Override the integer signedness for this call only.
        **kwargs
            Optional VHDL code-generation settings. Explicit values override
            constructor defaults for this call only. Custom operation hooks
            such as ``_vhdl(pe, dt, **kwargs)`` also receive user-defined
            options. See Notes for the built-in settings.

        Notes
        -----
        Omitted options retain their constructor settings. Explicit ``False``
        and ``None`` values override those settings where supported. Overrides
        do not change the defaults used by subsequent calls, even if printing fails.

        Recognised keyword arguments, grouped by the component they affect:

        **Top-level / architecture**

            **io_registers** : :class:`bool`, default ``False``
                Insert registers on all top-level I/O ports. Equivalent to
                setting both ``input_register`` and ``output_register``.
            **input_register** : :class:`bool`, default ``False``
                Insert registers on the top-level input ports only.
            **output_register** : :class:`bool`, default ``False``
                Insert registers on the top-level output ports only.
            **multiplexer_control_registered** : :class:`bool`, default ``False``
                Register multiplexer control signals in generated top-level.
            **enable_pin** : :class:`bool`, default ``True``
                Whether to include an enable pin on the top-level entity.
            **interface** : :class:`~b_asic.code_printer.vhdl.streaming.StreamInterface`, optional
                Select synchronous I/O (default), AXI4-Stream, or Avalon-ST,
                FIFO sizing, clock mode, and whether the core may stall.
            **stream_inputs**, **stream_outputs** : :class:`dict`, optional
                Map physical stream names to lists of input/output PE entity
                names. Scheduled transfers from grouped resources share one
                FIFO in schedule order. Unlisted resources get their own stream.
            **centralize_control** : bool or list, default ``False``
                Generate a shared schedule-indexed control ROM in the top-level
                architecture instead of distributed control generation. Pass a list
                of PE or memory objects or their entity names to centralize only
                those units. An empty list selects none. Time-invariant controls
                stay inside their unit. Top-level interconnect muxes always share
                a ROM, even when all unit control is distributed.
                When memory storage is unfolded, use separate PE and memory
                control ROMs indexed by their respective schedule counters.
            **compress_control_columns** : bool or dict, default ``True``
                Allow merging of columns with different don't-care
                positions when their specified bits agree directly or after
                inversion. With ``False``, require matching don't-care positions.
                Both settings fold constants and share identical or complementary
                columns within each ROM.

                A dict selects by PE or memory entity name, including the unit's
                top-level input muxes. Unlisted units use ``"*"`` or, if omitted,
                ``True``. For example, ``{"mem0": False}``. When multiple units
                use the same column, all must allow merging before its
                don't-care positions can be filled.
            **control_compression_strategy** : str, default ``"greedy"``
                Select the don't-care search for each ROM. ``"greedy"`` uses
                first-fit in generation order. ``"heuristic"`` also tries the
                most specified columns first and keeps the narrower result.
                ``"hybrid"`` then uses CP-SAT to look for further reductions.
            **control_compression_time_limit** : float or None, default ``None``
                The hybrid search has no time limit by default. A positive value
                limits seconds per ROM, including model building. Zero uses the
                deterministic heuristic alone.
            **pipeline_control** : :class:`bool`, default ``False``
                Register all outputs of the centralized control ROM. Component
                control pipeline options must agree with this setting when supplied.
                This option requires centralized control.

        **Processing elements**

            Each operation printer receives the print call's keyword arguments
            and interprets the options that apply to it. Custom operation hooks
            can also accept ``**kwargs``; hooks that take no options remain valid.

            **multiplication_method** : str or dict, default "four"
                Use four real products (``"four"``) or three (``"three"``, ``"threealt"``)
                for complex Multiplication (fixed point or AMD floating point)
                and complex fixed-point MAD and MADS. A dictionary selects by PE
                entity name, defaulting to ``"four"`` for other PEs.
            **fp_addsub_latency** : int, default 0
                Internal latency of each AMD fp_addsub IP. Used to balance bypass
                paths in three-product complex multipliers. Exclude IP cycles
                from ``pe_registers`` as for other AMD operators.
            **reciprocal_method**, **reciprocal_sqrt_method** : str or callable
                Real fixed-point implementation: ``"lut"``, ``"digit_recurrence"``,
                ``"auto"``, or a generator callable accepting the PE, its VHDL
                data type, and its input register budget and returning a GeneratedCore.
                Digit recurrence automatically folds for execution times above
                one when input registers are available.
                Reciprocal also accepts ``"divider"`` (its default); reciprocal
                square root defaults to ``"auto"``.
            **reciprocal_lut_bits** : int, default 8
                Maximum total input width for either lookup table. Auto uses
                digit recurrence above this limit; forcing a larger LUT raises
                ValueError rather than allocating an exponential table.

            **fp_backend** : :class:`str` or :class:`dict`\[:class:`str`, :class:`str`]
                Floating-point IP backend to use. Pass a string to apply
                the same backend to every PE, or a ``{entity_name: backend}``
                dict to select on a per-PE basis.
            **pe_registers** : :class:`dict`\[:class:`str`, :class:`tuple`\[:class:`int`, :class:`int`]]
                Register split ``(pre, post)`` inserted around the operator of a PE.
                Keys are either the PE entity name or the PE type name.
            **control_cycle** : :class:`dict`
                Override the cycle, relative to operation start, at which a control
                is consumed. By default controls follow their operand or internal
                pipeline stage. A registered control ROM decodes one cycle earlier.
            **pipeline_pe_control** : :class:`bool`, default ``False``
                Register PE control signals after generation.

        **Memories (RAM)**

            **output_sync** : :class:`bool`, default ``True``
                Place output registers after memory read.
            **external_schedule_counter** : :class:`bool`, default ``True``
                Use an external schedule counter signal.
                Ignored when `centralize_control` is ``True`` since no counter is needed.
            **std_logic_vector** : :class:`bool`, default ``False``
                Use ``std_logic_vector`` data instead of ``signed``/``unsigned``.
            **pipeline_mem_control** : :class:`bool`, default ``False``
                Register memory control signals after generation.

        **External memory I/O**

            :class:`~b_asic.special_operations.MemoryRead` and
            :class:`~b_asic.special_operations.MemoryWrite` generate one interface
            per memory name used by a PE. Names are sorted and numbered from zero;
            the generated PE comments record the mapping. Each interface has
            ``<pe>_memory_<index>_address`` and ``<pe>_memory_<index>_enable``
            outputs, and data ports following the normal I/O naming convention.
            Address widths use the largest address on that interface, with a
            minimum of one bit. Enables are low during reset, disabled cycles,
            and cycles without an access. Read requests occur at operation start;
            data is expected at start plus read latency. The latency belongs to
            the external memory; no additional PE or top-level I/O registers are
            inserted in these interfaces.

        **Memories (register-based)**

            **external_schedule_counter** : :class:`bool`, default ``True``
                Use an external schedule counter signal.
            **std_logic_vector** : :class:`bool`, default ``False``
                Use ``std_logic_vector`` data.
            **pipeline_output_mux** : :class:`bool`, default ``False``
                Register the output multiplexer select signal.
            **pipeline_back_edge_mux** : :class:`bool`, default ``False``
                Register the back-edge multiplexer select signal.
        """
        options = self._resolve_print_options(
            arch=arch, path=path, vhdl_ls=vhdl_ls, ip_xact=ip_xact, **kwargs
        )
        arch = options.pop("arch")
        if arch is None:
            raise ValueError(
                "An architecture must be supplied as arch to the constructor or print"
            )
        if dt is None and self._dt is None:
            raise ValueError(
                "A data type must be supplied as dt to the constructor or print"
            )
        previous = (
            self._dt,
            self._vhdl_2008,
            self._integer_bits,
            self._integer_signed,
        )
        try:
            if vhdl_2008 is not None:
                self._vhdl_2008 = vhdl_2008
            if integer_bits is not None:
                self._integer_bits = integer_bits
            if integer_signed is not None:
                self._integer_signed = integer_signed
            if any(
                value is not None
                for value in (dt, vhdl_2008, integer_bits, integer_signed)
            ):
                self.set_data_type(dt if dt is not None else self._dt)
            self._print(arch, **options)
            self._last_print_options = {"arch": arch, "dt": self._dt, **options}
        finally:
            (
                self._dt,
                self._vhdl_2008,
                self._integer_bits,
                self._integer_signed,
            ) = previous

    def _print(
        self,
        arch: "Architecture",
        *,
        path: str | Path,
        vhdl_ls: bool,
        ip_xact: IPXactVariant | None,
        **kwargs,
    ) -> None:
        """Write files using the resolved options and current data format."""
        kwargs = self._control_options(kwargs)
        selected = self._centralized_units(
            arch, kwargs.get("centralize_control", False)
        )
        self._stream_options(arch, kwargs)
        dir_path = Path(path)
        dir_path.mkdir(parents=True, exist_ok=True)

        # A rendering failure must not truncate an existing, working design.
        with TemporaryDirectory(dir=dir_path) as staging:
            staged = Path(staging)
            if self.is_complex:
                (staged / "types.vhdl").write_text(self.print_types())

            for pe in arch.processing_elements:
                inputs, outputs = pe.processes[0].operation.port_types
                kind = next(iter(outputs or inputs), SignalType.ALGORITHM)
                suffix = "" if kind == SignalType.ALGORITHM else f"_{kind.value}"
                printer = getattr(self, f"print_ProcessingElement{suffix}")
                source = printer(
                    pe, _external_control=pe.entity_name in selected, **kwargs
                )
                (staged / f"{pe.entity_name}.vhdl").write_text(source)

            for mem in arch.memories:
                kind = mem.signal_type or SignalType.ALGORITHM
                suffix = "" if kind == SignalType.ALGORITHM else f"_{kind.value}"
                printer = getattr(self, f"print_Memory{suffix}")
                source = printer(
                    mem, _external_control=mem.entity_name in selected, **kwargs
                )
                (staged / f"{mem.entity_name}.vhdl").write_text(source)

            (staged / f"{arch.entity_name}.vhdl").write_text(
                self.print_Architecture(arch, **kwargs)
            )
            if vhdl_ls:
                self.print_vhdl_ls_toml(arch, path=staged)
            if ip_xact is not None:
                self.print_ip_xact(arch, path=staged, ip_xact=ip_xact, **kwargs)
            for source in staged.iterdir():
                source.replace(dir_path / source.name)

    def _testbench_options(self) -> dict:
        """Select the design settings shared with the testbench printers."""
        options = self._last_print_options
        if options is None:
            options = {**self._print_defaults, "dt": self._dt}
        arch = options["arch"]
        if arch is None:
            raise ValueError(
                "An architecture must be supplied as arch to the constructor or print"
            )
        if streaming.endpoints(
            arch,
            options.get("interface"),
            options.get("stream_inputs"),
            options.get("stream_outputs"),
        ):
            raise NotImplementedError(
                "Testbench generation requires a synchronous interface"
            )
        return {
            "arch": arch,
            "dt": options["dt"],
            "path": options["path"],
            "io_registers": options.get("io_registers", False),
            "input_register": options.get("input_register", False),
            "output_register": options.get("output_register", False),
            "enable_pin": options.get("enable_pin", True),
        }

    def print_cocotb(
        self,
        *,
        sim_results: "ResultArrayMap",
        simulator: str = "ghdl",
        waves: bool = False,
        gui: bool = False,
        csv: bool = False,
        asserts: bool = True,
    ) -> None:
        """
        Write a cocotb testbench using this printer's design settings.

        The architecture, output directory, I/O registers, and enable pin come
        from the most recent successful :meth:`print`, or the constructor if
        no design has been printed. Only synchronous interfaces are supported.

        Parameters
        ----------
        sim_results : :data:`~b_asic.simulation.ResultArrayMap`
            Simulation results obtained by simulating ``schedule.sfg``.
        simulator : str, default "ghdl"
            Simulator used to run the generated testbench.
        waves : bool, default False
            Dump waveforms when running the testbench.
        gui : bool, default False
            Launch the simulator GUI or a waveform viewer.
        csv : bool, default False
            Dump input and output values to CSV during simulation.
        asserts : bool, default True
            Include assertions comparing outputs with the simulation results.
        """
        # Architecture imports this module during initialization.
        from b_asic.tb_printer import CocotbPrinter  # noqa: PLC0415

        options = self._testbench_options()
        options.pop("dt")
        Path(options["path"]).mkdir(parents=True, exist_ok=True)
        CocotbPrinter(**options).print(
            sim_results=sim_results,
            simulator=simulator,
            waves=waves,
            gui=gui,
            csv=csv,
            asserts=asserts,
        )

    def print_vhdl_tb(
        self,
        *,
        sim_results: "ResultArrayMap",
        asserts: bool = True,
        warmup_laps: int = 0,
        abs_tol: float | None = None,
        rel_tol: float | None = None,
        vunit: bool = False,
    ) -> None:
        """
        Write a VHDL testbench using this printer's design settings.

        The architecture, data type, output directory, I/O registers, and enable
        pin come from the most recent successful :meth:`print`, or the
        constructor if no design has been printed. Only synchronous interfaces
        are supported.

        Parameters
        ----------
        sim_results : :data:`~b_asic.simulation.ResultArrayMap`
            Simulation results obtained by simulating ``schedule.sfg``.
        asserts : bool, default True
            Include assertions comparing outputs with the simulation results.
        warmup_laps : int, default 0
            Number of schedule periods to wait before applying test stimuli.
        abs_tol : float or None, default None
            Absolute tolerance for output assertions. ``None`` uses exact bits
            unless a relative tolerance is supplied.
        rel_tol : float or None, default None
            Relative tolerance for output assertions.
        vunit : bool, default False
            Generate a VUnit testbench instead of a standalone testbench.
        """
        # Architecture imports this module during initialization.
        from b_asic.tb_printer import VhdlTbPrinter  # noqa: PLC0415

        options = self._testbench_options()
        if options["dt"] is None:
            raise ValueError(
                "A data type must be supplied as dt to the constructor or print"
            )
        Path(options["path"]).mkdir(parents=True, exist_ok=True)
        VhdlTbPrinter(**options).print(
            sim_results=sim_results,
            asserts=asserts,
            warmup_laps=warmup_laps,
            abs_tol=abs_tol,
            rel_tol=rel_tol,
            vunit=vunit,
        )

    def print_ip_xact(
        self,
        arch: "Architecture",
        *,
        path: str | Path = Path(),
        ip_xact: IPXactVariant = "2014",
        vendor: str = "b-asic",
        library: str = "work",
        version: str = "1.0",
        **kwargs,
    ) -> None:
        """
        Write an IP-XACT component to ``path/<entity_name>.xml``.

        ``ip_xact`` selects the IEEE 1685 edition: "2009", "2014" (default), or "2022".
        Vendor, library, the VHDL entity name, and version identify the component.
        Pass the same interface and enable-pin options as for VHDL generation.
        Source filenames are relative to the XML file; no HDL files are written.
        """
        if ip_xact == "2009":
            namespace = "http://www.spiritconsortium.org/XMLSchema/SPIRIT/1685-2009"
        elif ip_xact in ("2014", "2022"):
            namespace = f"http://www.accellera.org/XMLSchema/IPXACT/1685-{ip_xact}"
        else:
            raise ValueError(
                f"ip_xact must be '2009', '2014', or '2022', got {ip_xact!r}"
            )

        streams = self._stream_options(arch, kwargs)
        declarations = top_level.port_declarations(
            arch, self._dt, kwargs.get("enable_pin", True), streams
        )
        component = ET.Element("component", xmlns=namespace)
        ET.SubElement(component, "vendor").text = vendor
        ET.SubElement(component, "library").text = library
        ET.SubElement(component, "name").text = arch.entity_name
        ET.SubElement(component, "version").text = version

        model = ET.SubElement(component, "model")
        view = ET.SubElement(ET.SubElement(model, "views"), "view")
        ET.SubElement(view, "name").text = "rtl"
        ET.SubElement(view, "envIdentifier").text = "::"
        if ip_xact == "2009":
            ET.SubElement(view, "language").text = "VHDL"
            ET.SubElement(view, "modelName").text = f"{arch.entity_name}(rtl)"
            file_set_ref = ET.SubElement(view, "fileSetRef")
        else:
            ET.SubElement(view, "componentInstantiationRef").text = "vhdl"
            instance = ET.SubElement(
                ET.SubElement(model, "instantiations"), "componentInstantiation"
            )
            ET.SubElement(instance, "name").text = "vhdl"
            ET.SubElement(instance, "language").text = "VHDL"
            ET.SubElement(instance, "moduleName").text = arch.entity_name
            file_set_ref = ET.SubElement(instance, "fileSetRef")
        ET.SubElement(file_set_ref, "localName").text = "rtl"

        ports = ET.SubElement(model, "ports")
        for declaration in declarations:
            name, mode_and_type = declaration.split(" : ")
            mode, vhdl_type = mode_and_type.split(" ", 1)
            port = ET.SubElement(ports, "port")
            ET.SubElement(port, "name").text = name
            wire = ET.SubElement(port, "wire")
            ET.SubElement(wire, "direction").text = mode
            if "(" in vhdl_type:
                bounds = vhdl_type.split("(", 1)[1].removesuffix(")")
                left, right = bounds.split(" downto ")
                parent = wire if ip_xact == "2009" else ET.SubElement(wire, "vectors")
                vector = ET.SubElement(parent, "vector")
                ET.SubElement(vector, "left").text = left
                ET.SubElement(vector, "right").text = right

        file_set = ET.SubElement(ET.SubElement(component, "fileSets"), "fileSet")
        ET.SubElement(file_set, "name").text = "rtl"
        for filename in self.get_compile_order(arch):
            source = ET.SubElement(file_set, "file")
            ET.SubElement(source, "name").text = filename
            ET.SubElement(source, "fileType").text = "vhdlSource"

        dir_path = Path(path)
        dir_path.mkdir(parents=True, exist_ok=True)
        ET.indent(component)
        ET.ElementTree(component).write(
            dir_path / f"{arch.entity_name}.xml", encoding="utf-8", xml_declaration=True
        )

    def get_compile_order(self, arch: "Architecture") -> list[str]:
        """
        Return the file names for the VHDL code describing the provided architecture.

        Parameters
        ----------
        arch
            Architecture instance used to determine the compile order of the generated VHDL files.
        """
        order = []
        order.extend(["types.vhdl"] if self.is_complex else [])
        order.extend(f"{mem.entity_name}.vhdl" for mem in arch.memories)
        order.extend(f"{pe.entity_name}.vhdl" for pe in arch.processing_elements)
        order.append(f"{arch.entity_name}.vhdl")
        return order

    def print_vhdl_ls_toml(
        self,
        arch: "Architecture",
        *,
        path: str | Path = Path(),
        lib_name: str = "lib",
    ) -> None:
        """
        Write a ``vhdl_ls.toml`` configuration file for the VHDL Language Server.

        Parameters
        ----------
        arch : :class:`~b_asic.architecture.Architecture`
            Architecture instance used to determine the file list.
        path : str | Path, optional
            Output directory (same directory where VHDL files were written).
            Defaults to the current directory.
        lib_name : str, optional
            Library name used in the toml file. Defaults to ``"lib"``.
        """
        dir_path = Path(path)
        standard = "2008" if self._vhdl_2008 else "1993"
        files = self.get_compile_order(arch)

        lines = [
            f'standard = "{standard}"',
            "",
            "[libraries]",
            f"{lib_name}.files = [",
        ]
        lines.extend(f"    '{fname}'," for fname in files)
        lines.append("]")

        with (dir_path / "vhdl_ls.toml").open("w") as f:
            f.write("\n".join(lines) + "\n")

    def print_types(self) -> str:
        f = io.StringIO()
        common.b_asic_preamble(f)
        common.ieee_header(
            f,
            fixed_pkg=self.vhdl_2008,
            float_pkg=self.vhdl_2008
            and self._dt.num_repr == NumRepresentation.FLOATING_POINT,
        )

        common.write(f, 0, "package types is")
        common.write(f, 1, "type complex is record")
        common.write(f, 2, f"re : {self.scalar_type_str};")
        common.write(f, 2, f"im : {self.scalar_type_str};")
        common.write(f, 1, "end record;")
        common.write(f, 0, "end package types;")

        return f.getvalue()

    @staticmethod
    def _centralized_units(arch: "Architecture", selection) -> set[str]:
        units = [*arch.processing_elements, *arch.memories]
        names = {unit.entity_name for unit in units}
        if isinstance(selection, bool):
            return names if selection else set()
        if not isinstance(selection, list):
            raise TypeError("centralize_control must be a bool or a list of units")
        selected = set()
        for unit in selection:
            name = unit.entity_name if unit in units else unit
            if name not in names:
                raise ValueError(f"Unknown centralized control unit: {name!r}")
            selected.add(name)
        return selected

    @staticmethod
    def _control_options(options: dict) -> dict:
        options = dict(options)
        centralized = bool(options.get("centralize_control", False))
        registered = bool(options.get("pipeline_control", False))
        if not centralized:
            if registered:
                raise ValueError(
                    "pipeline_control requires centralize_control=True or a nonempty unit list"
                )
            return options

        if "pipeline_control" not in options:
            return options

        for name in (
            "pipeline_pe_control",
            "pipeline_mem_control",
            "pipeline_output_mux",
            "pipeline_back_edge_mux",
            "multiplexer_control_registered",
        ):
            if name in options and bool(options[name]) != registered:
                raise ValueError(
                    f"{name} conflicts with pipeline_control in centralized control mode"
                )
            options[name] = registered
        return options

    def print_Architecture(self, arch: "Architecture", **kwargs) -> str:
        kwargs = self._control_options(kwargs)
        selected = self._centralized_units(
            arch, kwargs.get("centralize_control", False)
        )
        streams = self._stream_options(arch, kwargs)
        io_registers = bool(kwargs.get("io_registers", False))
        input_register = bool(kwargs.get("input_register", False)) or io_registers
        output_register = bool(kwargs.get("output_register", False)) or io_registers
        multiplexer_control_registered = bool(
            kwargs.get("multiplexer_control_registered", False)
        )
        enable_pin = bool(kwargs.get("enable_pin", True))
        controls = {}
        local_reset_units = set()
        for pe in arch.processing_elements:
            if pe.entity_name in selected or kwargs.get("pipeline_pe_control"):
                split = self._resolve_pe_registers(pe, kwargs.get("pe_registers", {}))
                items = self._scheduled_pe_controls(pe, kwargs, split)
                if pe.entity_name in selected:
                    controls[pe.entity_name] = control.dynamic_controls(items)
                elif control.needs_reset(items):
                    local_reset_units.add(pe.entity_name)
        for mem in arch.memories:
            if mem.entity_name in selected or any(
                kwargs.get(key)
                for key in (
                    "pipeline_mem_control",
                    "pipeline_output_mux",
                    "pipeline_back_edge_mux",
                )
            ):
                items = control.memory_controls(mem, kwargs)
                if mem.entity_name in selected:
                    controls[mem.entity_name] = control.dynamic_controls(items)
                elif control.needs_reset(items):
                    local_reset_units.add(mem.entity_name)
        f = io.StringIO()
        if streams:
            f.write(streaming.fifo_source(arch.entity_name))
        common.b_asic_preamble(f)
        common.ieee_header(
            f,
            fixed_pkg=self.vhdl_2008,
            float_pkg=self.vhdl_2008
            and self._dt.num_repr == NumRepresentation.FLOATING_POINT,
        )
        if self.is_complex:
            common.package_header(f, "types")

        top_level.entity(f, arch, self._dt, enable_pin=enable_pin, streams=streams)
        top_level.architecture(
            f,
            arch,
            self._dt,
            input_register,
            output_register,
            multiplexer_control_registered,
            enable_pin=enable_pin,
            controls=controls,
            **_compression_options(kwargs),
            external_schedule_counter=kwargs.get("external_schedule_counter", True),
            streams=streams,
            std_logic_vector=kwargs.get("std_logic_vector", False),
            local_reset_units=frozenset(local_reset_units),
        )
        return f.getvalue()

    def _stream_options(
        self, arch: "Architecture", options: dict
    ) -> list[streaming.Endpoint]:
        streams = streaming.endpoints(
            arch,
            options.get("interface"),
            options.get("stream_inputs"),
            options.get("stream_outputs"),
        )
        if streams and any(
            kind != SignalType.ALGORITHM
            for ep in streams
            for pe in ep.pes
            for kinds in pe.processes[0].operation.port_types
            for kind in kinds
        ):
            raise NotImplementedError(
                "Streaming interfaces for boolean/integer data paths are not supported"
            )
        if streams and any(
            options.get(key, False)
            for key in (
                "io_registers",
                "input_register",
                "output_register",
            )
        ):
            raise ValueError(
                "Streaming FIFOs replace the optional top-level I/O registers"
            )
        self._validate_design_names(arch, streams)
        return streams

    def _validate_design_names(self, arch, streams) -> None:
        names = [
            arch.entity_name,
            *(unit.entity_name for unit in (*arch.processing_elements, *arch.memories)),
        ]
        if self.is_complex:
            names.append("types")
        if streams:
            names.append(f"{arch.entity_name}_stream_fifo")
        seen = set()
        for name in names:
            if not common.is_valid_vhdl_identifier(name):
                raise ValueError(f"Invalid VHDL design unit name: {name!r}")
            if name.lower() in seen:
                raise ValueError(f"Duplicate VHDL design unit name: {name!r}")
            seen.add(name.lower())

    def print_Memory(self, mem: "Memory", **kwargs) -> str:
        if self._dt.is_boolean:
            kwargs = {**kwargs, "std_logic_vector": False}
        f = io.StringIO()
        common.b_asic_preamble(f)
        common.ieee_header(
            f,
            fixed_pkg=self.vhdl_2008,
            float_pkg=self.vhdl_2008
            and self._dt.num_repr == NumRepresentation.FLOATING_POINT,
        )
        if self.is_complex:
            common.package_header(f, "types")

        external_control = bool(kwargs.get("_external_control", False))
        controls = control.memory_controls(mem, kwargs)
        control_reset = not external_control and control.needs_reset(controls)

        if mem._memory_type == "RAM":
            # Extract known kwargs for memory_storage, pass through others
            memory_kwargs = {
                "output_sync": kwargs.get("output_sync", True),
                "external_schedule_counter": kwargs.get(
                    "external_schedule_counter", True
                ),
                "std_logic_vector": kwargs.get("std_logic_vector", False),
                "pipeline_control_signals": kwargs.get("pipeline_mem_control", False),
                "external_control": external_control,
                "control_reset": control_reset,
                "controls": controls,
                **_compression_options(kwargs),
            }

            memory_storage.entity(
                f,
                mem,
                self._dt,
                external_schedule_counter=memory_kwargs["external_schedule_counter"],
                std_logic_vector=memory_kwargs["std_logic_vector"],
                controls=control.dynamic_controls(controls) if external_control else [],
                external_control=external_control,
                control_reset=control_reset,
            )
            memory_storage.architecture(f, mem, self._dt, **memory_kwargs)
        elif mem._memory_type == "register":
            if not mem.is_assigned or mem._forward_backward_table is None:
                raise ValueError(
                    "Memory assignment must be performed before generating register-based code. "
                    "Call memory.assign() first."
                )
            register_kwargs = {
                "std_logic_vector": kwargs.get("std_logic_vector", False),
                "pipeline_output_mux": kwargs.get("pipeline_output_mux", False),
                "pipeline_back_edge_mux": kwargs.get("pipeline_back_edge_mux", False),
                "external_control": external_control,
                "control_reset": control_reset,
                "controls": controls,
                **_compression_options(kwargs),
            }
            register_storage.entity(
                f,
                mem,
                self._dt,
                std_logic_vector=register_kwargs["std_logic_vector"],
                controls=control.dynamic_controls(controls) if external_control else [],
                external_control=external_control,
                control_reset=control_reset,
            )
            register_storage.architecture(
                f, mem._forward_backward_table, mem, self._dt, **register_kwargs
            )
        else:
            raise ValueError(f"Unknown memory type: {mem._memory_type}")

        return f.getvalue()

    def print_Memory_integer(self, mem: "Memory", **kwargs) -> str:
        """Print integer storage using the design-wide integer format."""
        with self._data_format(self._dt.for_signal_type(SignalType.INTEGER)):
            return self.print_Memory(mem, **kwargs)

    def print_Memory_boolean(self, mem: "Memory", **kwargs) -> str:
        """Print boolean storage using one unsigned bit."""
        with self._data_format(self._dt.for_signal_type(SignalType.BOOLEAN)):
            return self.print_Memory(mem, **kwargs)

    def print_ProcessingElement(self, pe: "ProcessingElement", **kwargs) -> str:
        # Check if a custom floating-point IP backend is specified for this PE
        self._fp_backend = self._fp_backend_for(pe, kwargs)

        # Check if a per-PE register split is specified via pe_registers
        pe_registers: dict[str, tuple[int, int]] = kwargs.get("pe_registers", {})
        split = self._resolve_pe_registers(pe, pe_registers)

        # Optional design-level flag to register PE control signals.
        pipeline_pe_control_signals = bool(kwargs.get("pipeline_pe_control", False))

        # Generate and return VHDL code for the PE
        f = io.StringIO()
        common.b_asic_preamble(f)
        common.ieee_header(
            f,
            fixed_pkg=self.vhdl_2008,
            float_pkg=self.vhdl_2008
            and self._dt.num_repr == NumRepresentation.FLOATING_POINT,
        )
        if self.is_complex:
            common.package_header(f, "types")
        external_control = bool(kwargs.get("_external_control", False))
        controls = self._scheduled_pe_controls(pe, kwargs, split)
        control_reset = not external_control and control.needs_reset(controls)
        previous_split = self._register_split
        self._register_split = split
        try:
            core_code = self.print_operation(pe, **kwargs)
            split = self._register_split
        finally:
            self._register_split = previous_split
        processing_element.entity(
            f,
            pe,
            self._dt,
            controls=control.dynamic_controls(controls) if external_control else [],
            control_reset=control_reset,
        )
        processing_element.architecture(
            f,
            pe,
            self._dt,
            core_code,
            register_split=split,
            pipeline_control_signals=pipeline_pe_control_signals,
            control_reset=control_reset,
            **_compression_options(kwargs),
            controls=controls,
            external_control=external_control,
        )
        return f.getvalue()

    def print_ProcessingElement_integer(self, pe: "ProcessingElement", **kwargs) -> str:
        """Print an integer PE using the design-wide integer format."""
        with self._data_format(self._dt.for_signal_type(SignalType.INTEGER)):
            return self.print_ProcessingElement(pe, **kwargs)

    def print_ProcessingElement_boolean(self, pe: "ProcessingElement", **kwargs) -> str:
        """Print a boolean PE using one unsigned bit."""
        with self._data_format(self._dt.for_signal_type(SignalType.BOOLEAN)):
            return self.print_ProcessingElement(pe, **kwargs)

    def print_default(self, **kwargs) -> tuple[WLS, CODE]:
        return [self._dt.wl], ("", "")

    def _use_generated_core(self, core: GeneratedCore) -> CODE:
        pre, post = self._register_split or (0, 0)
        if type(core.input_stages) is not int or not 0 <= core.input_stages <= pre:
            raise ValueError(
                f"Generator consumed {core.input_stages!r} input stages; "
                f"the available register budget is {pre}"
            )
        if core.input_stages:
            self._register_split = pre - core.input_stages, post
        return core.declarations, core.statements

    def _resolve_pe_registers(
        self,
        pe: "ProcessingElement",
        pe_registers: dict[str, tuple[int, int]],
    ) -> "tuple[int, int]":
        # Extract register split for this PE, entity-name takes prio over type-name
        split: tuple[int, int] | None = None
        matched_key: str | None = None
        if pe.entity_name in pe_registers:
            split = pe_registers[pe.entity_name]
            matched_key = pe.entity_name
        else:
            for key, val in pe_registers.items():
                if key == pe._type_name:
                    split = val
                    matched_key = key
                    break

        if split is None:
            if issubclass(pe.operation_type, (MemoryRead, MemoryWrite)):
                # The read latency belongs to the external memory, not PE registers.
                return (0, 0)
            if pe.operation_type in guarded.OPERATIONS:
                return guarded.register_split(pe)
            # Default to latency-based register insertion
            latency = pe._latency
            fixed = self._dt.num_repr == NumRepresentation.FIXED_POINT
            complex_product_pe = self.is_complex and (
                pe.operation_type is Multiplication
                or (fixed and pe.operation_type in (MAD, MADS))
            )
            rotation_pe = fixed and pe.operation_type in (
                GivensRotation,
                ConstantGivensRotation,
            )
            if (
                complex_product_pe
                or rotation_pe
                or pe.operation_type in (MAD, Division)
            ) and any(
                max(p.operation.input_latency_offsets)
                == p.operation.output_latency_offsets[0]
                for p in pe.processes
            ):
                # The last operand arrives on the output cycle itself.
                return latency, 0
            return (latency - 1, 1) if latency > 0 else (0, 0)

        n_in, n_out = split
        if issubclass(pe.operation_type, (MemoryRead, MemoryWrite)) and split != (0, 0):
            raise ValueError("External memory interfaces do not support PE registers")
        # Sanity check the provided split values
        if (
            not isinstance(n_in, int)
            or not isinstance(n_out, int)
            or n_in < 0
            or n_out < 0
        ):
            raise ValueError(
                f"pe_registers[{matched_key!r}] must be a tuple of two non-negative "
                f"integers (n_in, n_out), got {split!r}"
            )
        latency = pe._latency
        total = n_in + n_out
        if total > latency:
            raise ValueError(
                f"pe_registers[{matched_key!r}] requests {total} register(s) "
                f"({n_in} input + {n_out} output) but the operation latency of "
                f"{pe.entity_name!r} is only {latency}."
            )
        if total < latency:
            warnings.warn(
                f"pe_registers[{matched_key!r}] requests {total} register(s) "
                f"({n_in} input + {n_out} output) which is less than the operation "
                f"latency of {pe.entity_name!r} ({latency}). ",
                UserWarning,
                stacklevel=4,
            )
        return n_in, n_out

    def _fp_backend_for(self, pe, options) -> str:
        backend = options.get("fp_backend", self._print_defaults.get("fp_backend", ""))
        if isinstance(backend, dict):
            backend = backend.get(pe.entity_name, "")
        return str(backend).lower()

    @staticmethod
    def _adaptor_stages(n_in: int) -> tuple[bool, bool, bool]:
        """Locate the internal registers after subtraction, multiplication and addition."""
        return n_in >= 4, n_in >= 2, n_in >= 3

    @staticmethod
    def _coefficient_kinds(pe: "ProcessingElement") -> tuple[bool, bool, bool]:
        """Identify real-only, imaginary-only and general complex coefficients."""
        values = [process.operation.value for process in pe.collection]
        return (
            any(v.imag == 0 and v.real != 0 for v in values),
            any(v.real == 0 and v.imag != 0 for v in values),
            any(v.real != 0 and v.imag != 0 for v in values),
        )

    @staticmethod
    def _uses_fused_mads(pe: "ProcessingElement") -> bool:
        offsets = pe.processes[0].operation.input_latency_offsets
        delta = offsets[0] - min(offsets[1:])
        if delta < 0:
            raise NotImplementedError(
                "MADS where a arrives before b and c is not supported with AMD FP backend."
            )
        return delta == 0

    def _scheduled_pe_controls(
        self, pe: "ProcessingElement", options: dict, split: tuple[int, int]
    ) -> list[control.Control]:
        # Both the component and the top-level ROM must use the same physical
        # consumption stage, independent of which one owns the decoder.
        cycles = self._resolve_control_cycle(
            pe, options.get("control_cycle", {}), split
        )
        dt = self._dt.for_resource(pe)
        n_in = split[0]
        operand_ports = {}
        if pe.operation_type in guarded.OPERATIONS:
            n_in += min(pe.processes[0].operation.input_latency_offsets)
        if (
            pe.operation_type is ConstantGivensRotation
            and dt.num_repr == NumRepresentation.FIXED_POINT
        ):
            n_in = givens.multiplier_cycle(pe, n_in, dt.is_complex)
        elif (
            pe.operation_type is SymmetricTwoportAdaptor
            and not dt.is_complex
            and dt.num_repr == NumRepresentation.FIXED_POINT
        ):
            _, after_mul, after_add = self._adaptor_stages(n_in)
            cycles.setdefault("value", n_in - int(after_mul) - int(after_add))
        elif (
            pe.operation_type is ConstantMultiplication
            and dt.is_complex
            and dt.num_repr == NumRepresentation.FIXED_POINT
            and pe._latency > 2
            and n_in
            and self._coefficient_kinds(pe) == (True, True, False)
        ):
            n_in -= 1
        elif (
            pe.operation_type in (MAD, MADS)
            and dt.num_repr == NumRepresentation.FIXED_POINT
            and dt.is_complex
        ):
            n_in = self._product_pipeline(pe, options, n_in).control_cycle
        elif pe.operation_type is MAD and not dt.is_complex:
            # The addend is selected after the three operands are aligned.
            n_in += min(pe.processes[0].operation.input_latency_offsets)
        elif (
            pe.operation_type is MADS
            and dt.num_repr == NumRepresentation.FLOATING_POINT
            and not dt.is_complex
            and self._fp_backend_for(pe, options) == "amd"
        ):
            fused = self._uses_fused_mads(pe)
            if fused and n_in:
                n_in -= 1
            # FMA sign selection uses the multiplicand; chained mode applies
            # both controls at the adder when operand A arrives.
            operand_ports = {"is_add": 1 if fused else 0, "do_addsub": 0}
        return control.pe_controls(
            pe,
            n_in,
            cycles,
            bool(options.get("pipeline_pe_control", False)),
            data_type=dt,
            operand_ports=operand_ports,
        )

    def _register_addsub_sum(
        self, pe: "ProcessingElement", split: tuple[int, int]
    ) -> bool:
        """Whether the fixed-point arithmetic core registers before output scaling."""
        if split[1] == 0 or pe.operation_type not in (
            AddSub,
            AddSubMinMax,
            Subtraction,
            Addition,
        ):
            return False
        dt = self._dt.for_resource(pe)
        # Real Addition scales its combinational sum before the wrapper registers.
        return dt.num_repr == NumRepresentation.FIXED_POINT and (
            pe.operation_type != Addition or dt.is_complex
        )

    def _resolve_control_cycle(
        self,
        pe: "ProcessingElement",
        control_cycle: dict[str, dict[str, int]],
        split: tuple[int, int],
    ) -> dict[str, int]:
        """
        Resolve per-control absolute availability cycles for one PE.

        Cycle is absolute in PE-local timing and must be within [0, pe._latency].
        """
        pe_cycle: dict[str, int] | None = None
        matched_key: str | None = None

        if pe.entity_name in control_cycle:
            pe_cycle = control_cycle[pe.entity_name]
            matched_key = pe.entity_name
        else:
            for key, val in control_cycle.items():
                if key == pe._type_name:
                    pe_cycle = val
                    matched_key = key
                    break

        resolved: dict[str, int] = {}
        if self._register_addsub_sum(pe, split):
            resolved["out0_scale"] = split[0] + 1
        if pe_cycle is None:
            return resolved

        if not isinstance(pe_cycle, dict):
            raise ValueError(
                f"control_cycle[{matched_key!r}] must be a mapping from control name "
                f"to integer cycle, got {pe_cycle!r}"
            )

        for ctrl_name, cycle in pe_cycle.items():
            if ctrl_name not in control.pe_control_table(pe, self._dt):
                raise ValueError(
                    f"Unknown control name {ctrl_name!r} in control_cycle[{matched_key!r}] "
                    f"for processing element {pe.entity_name!r}."
                )
            if not isinstance(cycle, int) or isinstance(cycle, bool):
                raise ValueError(
                    f"control_cycle[{matched_key!r}][{ctrl_name!r}] must be an integer, "
                    f"got {cycle!r}"
                )
            if cycle < 0 or cycle > pe._latency:
                raise ValueError(
                    f"control_cycle[{matched_key!r}][{ctrl_name!r}] must be within "
                    f"[0, {pe._latency}] for processing element {pe.entity_name!r}, "
                    f"got {cycle}."
                )
            resolved[ctrl_name] = cycle

        return resolved

    # ------------------------------
    # Integer and boolean operation printers
    # ------------------------------

    def print_Addition_integer(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        self._validate_integer_arithmetic(pe)
        return self.print_Addition_fixed_point_real(pe, **kwargs)

    def print_Subtraction_integer(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        self._validate_integer_arithmetic(pe)
        return self.print_Subtraction_fixed_point_real(pe, **kwargs)

    def print_AddSub_integer(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        self._validate_integer_arithmetic(pe)
        return self.print_AddSub_fixed_point_real(pe, **kwargs)

    def print_AddSubMinMax_integer(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self.print_AddSubMinMax_fixed_point_real(pe, **kwargs)

    def print_Input_integer(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self.print_Input_fixed_point_real(pe, **kwargs)

    def print_Output_integer(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self.print_Output_fixed_point_real(pe, **kwargs)

    def print_Input_boolean(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        declarations, code = io.StringIO(), io.StringIO()
        common.signal_declaration(declarations, "res_arith_0", "std_logic")
        common.write(code, 1, "res_arith_0 <= p_0_in;")
        return [(1, 0)], (declarations.getvalue(), code.getvalue())

    def print_Output_boolean(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        declarations, code = io.StringIO(), io.StringIO()
        common.signal_declaration(declarations, "res_arith_0", "std_logic")
        common.write(code, 1, "res_arith_0 <= op_0;")
        common.write(code, 1, "p_0_out <= res_overflow_0;")
        return [(1, 0)], (declarations.getvalue(), code.getvalue())

    @staticmethod
    def _validate_integer_arithmetic(pe: "ProcessingElement") -> None:
        if any(process.operation.mul_j for process in pe.processes):
            raise ValueError("Integer arithmetic does not support mul_j")

    def print_Constant_integer(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        declarations, code = io.StringIO(), io.StringIO()
        entry = pe.control_table["value"]
        is_boolean = isinstance(next(iter(entry.values.values())), bool)
        bits = entry.bits + int(not entry.is_signed)
        if is_boolean:
            bits = max(bits, 2)
        common.signal_declaration(declarations, "res_arith_0", signed_type(bits))
        if is_boolean:
            common.write(code, 1, "res_arith_0 <= (0 => value, others => '0');")
        else:
            value = "value" if entry.is_signed else "signed('0' & value)"
            common.write(code, 1, f"res_arith_0 <= {value};")
        return [(bits, 0)], (declarations.getvalue(), code.getvalue())

    def print_Constant_boolean(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        declarations, code = io.StringIO(), io.StringIO()
        common.signal_declaration(declarations, "res_arith_0", self.type_str)
        if isinstance(next(iter(pe.control_table["value"].values.values())), bool):
            common.write(code, 1, "res_arith_0 <= value;")
        else:
            common.write(code, 1, "res_arith_0 <= value(0);")
        return [self._dt.wl], (declarations.getvalue(), code.getvalue())

    def print_Comparison_integer(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        """Compare integer inputs and produce a boolean result."""
        return self._print_comparison(pe, **kwargs)

    def print_Comparison_fixed_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        """Compare fixed-point inputs and produce a boolean result."""
        return self._print_comparison(pe, **kwargs)

    def print_Comparison_boolean(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        """Compare boolean inputs and produce a boolean result."""
        return self._print_comparison(pe, **kwargs)

    def print_Comparison_floating_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        """Compare IEEE-like sign/exponent/fraction words; NaNs are unspecified."""
        declarations, code = io.StringIO(), io.StringIO()
        common.signal_declaration(declarations, "res_arith_0", "std_logic")
        used = {process.operation.comparison_type for process in pe.processes}
        self._print_float_ordering(
            declarations,
            code,
            "op_0",
            "op_1",
            ordered=bool(used - {ComparisonType.EQUAL, ComparisonType.NOT_EQUAL}),
            **kwargs,
        )
        expressions = {
            ComparisonType.LESS_THAN: "comparison_less",
            ComparisonType.LESS_THAN_OR_EQUAL: "comparison_less or comparison_equal",
            ComparisonType.GREATER_THAN: "not (comparison_less or comparison_equal)",
            ComparisonType.GREATER_THAN_OR_EQUAL: "not comparison_less",
            ComparisonType.EQUAL: "comparison_equal",
            ComparisonType.NOT_EQUAL: "not comparison_equal",
        }
        self._print_comparison_selection(pe, expressions, code, **kwargs)
        return [(1, 0)], (declarations.getvalue(), code.getvalue())

    def _print_float_ordering(
        self,
        declarations: io.StringIO,
        code: io.StringIO,
        first: str,
        second: str,
        *,
        ordered: bool = True,
        **kwargs,
    ) -> None:
        """Compare sign/exponent/fraction keys, treating both signed zeros as equal."""
        common.signal_declaration(declarations, "comparison_equal", "std_logic")
        sign = self.bits - 1
        both_zero = (
            f"unsigned({first}({sign - 1} downto 0)) = 0 and "
            f"unsigned({second}({sign - 1} downto 0)) = 0"
        )
        common.write(
            code,
            1,
            f"comparison_equal <= '1' when {first} = {second} or ({both_zero}) else '0';",
        )
        if ordered:
            common.signal_declaration(declarations, "comparison_less", "std_logic")
            common.signal_declaration(
                declarations,
                "comparison_key_0, comparison_key_1",
                f"unsigned({sign} downto 0)",
            )
            # Negative words reverse their magnitude ordering. Non-negative
            # words sort above them by setting the key's most significant bit.
            for index, operand in enumerate((first, second)):
                common.write(
                    code,
                    1,
                    f"comparison_key_{index} <= unsigned(not {operand}) "
                    f"when {operand}({sign}) = '1' else "
                    f"unsigned('1' & {operand}({sign - 1} downto 0));",
                )
            common.write(
                code,
                1,
                "comparison_less <= '1' when comparison_equal = '0' and "
                "comparison_key_0 < comparison_key_1 else '0';",
            )

    print_LessThan_integer = print_Comparison_integer
    print_LessThanOrEqual_integer = print_Comparison_integer
    print_GreaterThan_integer = print_Comparison_integer
    print_GreaterThanOrEqual_integer = print_Comparison_integer
    print_Equal_integer = print_Comparison_integer
    print_NotEqual_integer = print_Comparison_integer
    print_LessThan_fixed_point_real = print_Comparison_fixed_point_real
    print_LessThanOrEqual_fixed_point_real = print_Comparison_fixed_point_real
    print_GreaterThan_fixed_point_real = print_Comparison_fixed_point_real
    print_GreaterThanOrEqual_fixed_point_real = print_Comparison_fixed_point_real
    print_Equal_fixed_point_real = print_Comparison_fixed_point_real
    print_NotEqual_fixed_point_real = print_Comparison_fixed_point_real
    print_Equal_boolean = print_Comparison_boolean
    print_NotEqual_boolean = print_Comparison_boolean

    def _print_comparison(self, pe: "ProcessingElement", **kwargs) -> tuple[WLS, CODE]:
        """Compare aligned numeric operands, keeping the predicate as one bit."""
        declarations, code = io.StringIO(), io.StringIO()
        common.signal_declaration(
            declarations,
            "res_arith_0",
            self._dt.for_signal_type(SignalType.BOOLEAN).type_str,
        )
        used = {process.operation.comparison_type for process in pe.processes}
        ordered = used - {ComparisonType.EQUAL, ComparisonType.NOT_EQUAL}
        if ordered:
            bits = self._dt.for_port(pe, 0).bits + 1
            common.signal_declaration(
                declarations, "comparison_difference", signed_type(bits)
            )
            common.write(
                code,
                1,
                f"comparison_difference <= resize(op_0, {bits}) - resize(op_1, {bits});",
            )
            negative = f"comparison_difference({bits - 1})"
            if used - {ComparisonType.LESS_THAN, ComparisonType.GREATER_THAN_OR_EQUAL}:
                common.signal_declaration(declarations, "comparison_zero", "std_logic")
                common.write(
                    code,
                    1,
                    "comparison_zero <= '1' when comparison_difference = 0 else '0';",
                )
            expressions = {
                ComparisonType.LESS_THAN: negative,
                ComparisonType.LESS_THAN_OR_EQUAL: f"{negative} or comparison_zero",
                ComparisonType.GREATER_THAN: f"not ({negative} or comparison_zero)",
                ComparisonType.GREATER_THAN_OR_EQUAL: f"not {negative}",
                ComparisonType.EQUAL: "comparison_zero",
                ComparisonType.NOT_EQUAL: "not comparison_zero",
            }
        else:
            common.signal_declaration(declarations, "comparison_equal", "std_logic")
            common.write(code, 1, "comparison_equal <= '1' when op_0 = op_1 else '0';")
            expressions = {
                ComparisonType.EQUAL: "comparison_equal",
                ComparisonType.NOT_EQUAL: "not comparison_equal",
            }
        self._print_comparison_selection(pe, expressions, code, **kwargs)
        return [(1, 0)], (declarations.getvalue(), code.getvalue())

    @staticmethod
    def _print_comparison_selection(
        pe: "ProcessingElement",
        expressions: dict[ComparisonType, str],
        code: io.StringIO,
        **kwargs,
    ) -> None:
        """Select a predicate for either a dedicated or shared comparator."""
        used = {process.operation.comparison_type for process in pe.processes}
        if len(used) == 1:
            common.write(code, 1, f"res_arith_0 <= {expressions[next(iter(used))]};")
        else:
            common.write(code, 1, "with comparison_type select")
            common.write(code, 2, "res_arith_0 <=")
            for index, predicate in enumerate(ComparisonType):
                if predicate in used:
                    selection = bin_str(index, pe.control_table["comparison_type"].bits)
                    common.write(
                        code, 3, f'{expressions[predicate]} when b"{selection}",'
                    )
            common.write(code, 3, "'-' when others;")

    def print_TwoInputBoolean_boolean(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        """Emit only the functions assigned to this PE, using its local codes."""
        declarations, code = io.StringIO(), io.StringIO()
        common.signal_declaration(declarations, "res_overflow_0", "std_logic")

        def expression(mode):
            expressions = {
                TwoInputBooleanMode.FALSE: "'0'",
                TwoInputBooleanMode.TRUE: "'1'",
                TwoInputBooleanMode.A: "op_0",
                TwoInputBooleanMode.B: "op_1",
                TwoInputBooleanMode.NOT: "not op_0",
                TwoInputBooleanMode.NOT_B: "not op_1",
                TwoInputBooleanMode.AND_NOT: "op_0 and not op_1",
                TwoInputBooleanMode.NOT_AND: "not op_0 and op_1",
                TwoInputBooleanMode.OR_NOT: "op_0 or not op_1",
                TwoInputBooleanMode.NOT_OR: "not op_0 or op_1",
            }
            return expressions.get(mode, f"op_0 {mode.value} op_1")

        control = pe.control_table.get("mode")
        if control is None:
            gate = expression(pe.processes[0].operation.mode)
            common.write(code, 1, f"res_overflow_0 <= {gate};")
        else:
            modes = {
                control.values[p.start_time]: p.operation.mode for p in pe.processes
            }
            common.write(code, 1, "with mode select")
            common.write(code, 2, "res_overflow_0 <=")
            for index, mode in sorted(modes.items()):
                bits = bin_str(index, control.bits)
                common.write(code, 3, f'{expression(mode)} when b"{bits}",')
            common.write(code, 3, "'-' when others;")
        return [], (declarations.getvalue(), code.getvalue())

    def print_Select_integer(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        """Select integer data using a boolean condition."""
        return self._print_select(pe, **kwargs)

    def print_Select_fixed_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        """Select fixed-point data using a boolean condition."""
        return self._print_select(pe, **kwargs)

    def print_Select_boolean(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        """Select boolean data using a boolean condition."""
        return self._print_select(pe, **kwargs)

    def print_Select_fixed_point_complex(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_select(pe, **kwargs)

    def print_Select_floating_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_select(pe, **kwargs)

    def print_Select_floating_point_complex(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_select(pe, **kwargs)

    def _print_select(self, pe: "ProcessingElement", **kwargs) -> tuple[WLS, CODE]:
        declarations, code = io.StringIO(), io.StringIO()
        common.signal_declaration(declarations, "res_overflow_0", self.type_str)
        condition = "op_0 = '1'"
        yes, no = "op_1", "op_2"
        if pe.operation_type is ConstantSelect:
            yes, no = self._encoded_constant("value0"), self._encoded_constant("value1")
        elif pe.operation_type is ConstantSemiSelect:
            condition = f"({condition}) = (constant_on_true = '1')"
            yes, no = self._encoded_constant("value"), "op_1"
        elif pe.operation_type is ConditionalSwap:
            common.signal_declaration(declarations, "res_overflow_1", self.type_str)
            common.write(code, 1, f"res_overflow_1 <= op_1 when {condition} else op_2;")
            yes, no = "op_2", "op_1"
        common.write(code, 1, f"res_overflow_0 <= {yes} when {condition} else {no};")
        # Selection copies an already formatted value, including complex records.
        return [], (declarations.getvalue(), code.getvalue())

    print_ConstantSelect = _print_select
    print_ConstantSelect_boolean = _print_select
    print_ConstantSelect_integer = _print_select
    print_ConstantSemiSelect = _print_select
    print_ConstantSemiSelect_boolean = _print_select
    print_ConstantSemiSelect_integer = _print_select
    print_ConditionalSwap = _print_select
    print_ConditionalSwap_boolean = _print_select
    print_ConditionalSwap_integer = _print_select

    # ------------------------------
    # Fixed-point operation printers
    # ------------------------------

    def _write_value_result(
        self,
        declarations: io.StringIO,
        code: io.StringIO,
        components: list[str],
        port: int | str = 0,
    ) -> None:
        common.signal_declaration(declarations, f"res_overflow_{port}", self.type_str)
        value = (
            f"(re => {components[0]}, im => {components[1]})"
            if self.is_complex
            else components[0]
        )
        common.write(code, 1, f"res_overflow_{port} <= {value};")

    def _print_guarded(self, pe: "ProcessingElement", **kwargs) -> tuple[WLS, CODE]:
        core = guarded.GuardedWords(self._dt)
        split = self._register_split or guarded.register_split(pe)
        results, remaining = core.generate(pe, split)
        if self._register_split is not None:
            self._register_split = remaining
        ports = pe.processes[0].operation.output_port_mapping
        for port, words in zip(ports, results, strict=True):
            self._write_value_result(
                core.declarations,
                core.code,
                [self._dt.scalar_from_bits(word) for word in words],
                port,
            )
        return [], (core.declarations.getvalue(), core.code.getvalue())

    print_ConditionalNegation = _print_guarded
    print_ReplaceZero = _print_guarded
    print_ReplaceZeroWithIndicator = _print_guarded
    print_JacobiPivot = _print_guarded

    def print_Negation_fixed_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_fixed_signs(negate_real=True, **kwargs)

    def print_Negation_fixed_point_complex(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_fixed_signs(negate_real=True, negate_imag=True, **kwargs)

    def print_ImaginaryMultiplication_fixed_point_complex(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_fixed_signs(negate_imag=True, swap_parts=True, **kwargs)

    def print_Negation_integer(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_fixed_signs(negate_real=True, **kwargs)

    def print_ComplexConjugate_fixed_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_fixed_signs(**kwargs)

    def print_ComplexConjugate_fixed_point_complex(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_fixed_signs(negate_imag=True, **kwargs)

    def print_CopySign_fixed_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_fixed_signs(copy_sign=True, **kwargs)

    def print_Absolute_fixed_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_fixed_signs(absolute=True, **kwargs)

    @staticmethod
    def _absneg_flip(pe: "ProcessingElement", sign: str) -> str:
        """Select when to negate, sharing one negator across the scheduled modes."""
        conditions = {
            AbsNegMode.NEG: "true",
            AbsNegMode.ABS: f"{sign} = '1'",
            AbsNegMode.NEGABS: f"{sign} = '0'",
        }
        entry = pe.control_table["mode"]
        used = entry.get_used_values()
        if len(used) == 1:
            (index,) = used
            return conditions[list(AbsNegMode)[index]]
        return " or ".join(
            f'(mode = b"{bin_str(index, entry.bits)}" and {conditions[mode]})'
            for index, mode in enumerate(AbsNegMode)
            if index in used
        )

    def print_AbsNeg_fixed_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_fixed_signs(absneg=pe, **kwargs)

    def print_AbsNeg_integer(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_fixed_signs(absneg=pe, **kwargs)

    def _print_fixed_signs(
        self,
        *,
        negate_real: bool = False,
        negate_imag: bool = False,
        swap_parts: bool = False,
        absolute: bool = False,
        copy_sign: bool = False,
        absneg: "ProcessingElement | None" = None,
        **kwargs,
    ) -> tuple[WLS, CODE]:
        """Widen before negating so the most-negative input can saturate correctly."""
        declarations, code = io.StringIO(), io.StringIO()
        parts = (
            (("_re", ".re", negate_real), ("_im", ".im", negate_imag))
            if self.is_complex
            else (("", "", negate_real),)
        )
        components = []
        minimum = -(1 << (self.bits - 1)) if self._dt.is_signed else 0
        maximum = (1 << (self.bits - int(self._dt.is_signed))) - 1
        for suffix, field, negate in parts:
            operand = f"sign_operand{suffix}"
            result = f"sign_result{suffix}"
            word = f"sign_word{suffix}"
            common.signal_declaration(
                declarations, f"{operand}, {result}", signed_type(self.bits + 1)
            )
            common.signal_declaration(declarations, word, self._slv_type_str)
            source_type = "signed" if self._dt.is_signed else "unsigned"
            source = f"signed(resize({source_type}({self._dt.scalar_to_bits(f'op_0{field}')}), {self.bits + 1}))"
            common.write(code, 1, f"{operand} <= {source};")
            value = f"-{operand}" if negate else operand
            if absolute:
                value = f"abs({operand})"
            if absneg is not None:
                flip = self._absneg_flip(absneg, f"{operand}({self.bits})")
                value = f"-{operand} when {flip} else {operand}"
            if copy_sign and self._dt.is_signed:
                common.signal_declaration(
                    declarations, "copy_sign_word", self._slv_type_str
                )
                common.write(
                    code, 1, f"copy_sign_word <= {self._dt.scalar_to_bits('op_1')};"
                )
                value = (
                    f"-{operand} when {operand}({self.bits}) /= "
                    f"copy_sign_word({self.bits - 1}) else {operand}"
                )
            common.write(code, 1, f"{result} <= {value};")
            value = f"std_logic_vector({result}({self.bits - 1} downto 0))"
            if self._dt.overflow_mode == OverflowMode.SATURATION:
                value = (
                    f'b"{bin_str(maximum, self.bits)}" when {result} > signed\'(b"{bin_str(maximum, self.bits + 1)}") else '
                    f'b"{bin_str(minimum, self.bits)}" when {result} < signed\'(b"{bin_str(minimum, self.bits + 1)}") else {value}'
                )
            common.write(code, 1, f"{word} <= {value};")
            components.append(self._dt.scalar_from_bits(word))
        if swap_parts:
            components.reverse()
        self._write_value_result(declarations, code, components)
        return [], (declarations.getvalue(), code.getvalue())

    def print_Min_fixed_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_ordered_values("min", **kwargs)

    def print_Max_fixed_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_ordered_values("max", **kwargs)

    def print_Comparator_fixed_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_ordered_values("sort", **kwargs)

    def print_Min_floating_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_ordered_values("min", **kwargs)

    def print_Max_floating_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_ordered_values("max", **kwargs)

    def print_Comparator_floating_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_ordered_values("sort", **kwargs)

    def _print_ordered_values(self, mode: str, **kwargs) -> tuple[WLS, CODE]:
        """Select unchanged input words; Comparator outputs minimum then maximum."""
        declarations, code = io.StringIO(), io.StringIO()
        if self._dt.num_repr == NumRepresentation.FLOATING_POINT:
            common.signal_declaration(
                declarations, "ordered_a, ordered_b", self._slv_type_str
            )
            common.write(code, 1, f"ordered_a <= {self._dt.scalar_to_bits('op_0')};")
            common.write(code, 1, f"ordered_b <= {self._dt.scalar_to_bits('op_1')};")
            self._print_float_ordering(
                declarations, code, "ordered_a", "ordered_b", **kwargs
            )
            ascending = "comparison_less = '1' or comparison_equal = '1'"
            descending = "comparison_less = '0'"
        else:
            ascending, descending = "op_0 <= op_1", "op_0 >= op_1"
        condition = descending if mode == "max" else ascending
        self._write_value_result(
            declarations, code, [f"op_0 when {condition} else op_1"]
        )
        if mode == "sort":
            self._write_value_result(
                declarations, code, [f"op_1 when {condition} else op_0"], port=1
            )
        return [], (declarations.getvalue(), code.getvalue())

    def print_Constant_fixed_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_encoded_constant(pe, **kwargs)

    def print_Constant_fixed_point_complex(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_encoded_constant(pe, **kwargs)

    def print_Constant_floating_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_encoded_constant(pe, **kwargs)

    def print_Constant_floating_point_complex(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_encoded_constant(pe, **kwargs)

    def _print_encoded_constant(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        """Decode prequantized control words without a second numeric cast."""
        declarations, code = io.StringIO(), io.StringIO()
        common.signal_declaration(declarations, "res_overflow_0", self.type_str)

        value = self._encoded_constant("value")
        common.write(code, 1, f"res_overflow_0 <= {value};")
        return [], (declarations.getvalue(), code.getvalue())

    def _encoded_constant(self, name: str) -> str:
        """Decode a control word in the PE's output format."""
        if self._dt.is_boolean:
            return f"{name}(0)"

        def decode(word: str) -> str:
            return self._dt.scalar_from_bits(f"std_logic_vector({word})")

        if self.is_complex:
            return f"(re => {decode(name + '_real')}, im => {decode(name + '_imag')})"
        return decode(name)

    def print_Input_fixed_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_fixed_point_io(output=False, **kwargs)

    def print_Input_fixed_point_complex(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_fixed_point_io(output=False, **kwargs)

    def print_Output_fixed_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_fixed_point_io(output=True, **kwargs)

    def print_Output_fixed_point_complex(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_fixed_point_io(output=True, **kwargs)

    def _print_fixed_point_io(self, *, output: bool, **kwargs) -> tuple[WLS, CODE]:
        """Align packed I/O words before quantizing or discarding guard bits."""
        dt = self._dt
        source_wl, target_wl = (dt.wl, dt.output_wl) if output else (dt.input_wl, dt.wl)
        if not output and (source_wl[0] > target_wl[0] or source_wl[1] > target_wl[1]):
            raise ValueError(
                f"Fixed-point input word length {source_wl} cannot exceed the integer "
                f"or fractional width of the computation format {target_wl}"
            )
        if output and (sum(target_wl) > sum(source_wl) or target_wl[1] > source_wl[1]):
            raise ValueError(
                f"Fixed-point output word length {target_wl} cannot exceed the total "
                f"or fractional width of the computation format {source_wl}"
            )

        declarations, code = io.StringIO(), io.StringIO()
        parts = ("_re", "_im") if self.is_complex else ("",)
        if output:
            operands = ("op_0.re", "op_0.im") if self.is_complex else ("op_0",)
            words = [dt.scalar_to_bits(operand) for operand in operands]
        else:
            words = [f"p_0_in{part}" for part in parts]
        if source_wl != target_wl:
            # Extend on both sides without losing information. The shared cast
            # then sees only narrowing and applies the configured policies once.
            aligned_wl = (
                max(source_wl[0], target_wl[0]),
                max(source_wl[1], target_wl[1]),
            )
            raw_type = "signed" if dt.is_signed else "unsigned"
            padding = "0" * (aligned_wl[1] - source_wl[1])
            for part, word in zip(parts, words, strict=True):
                name = f"res_arith_io{part}"
                common.signal_declaration(
                    declarations, name, f"{raw_type}({sum(aligned_wl) - 1} downto 0)"
                )
                if padding:
                    word = f"""std_logic_vector'({word} & "{padding}")"""
                value = f"{raw_type}({word})"
                if aligned_wl[0] > source_wl[0]:
                    value = f"resize({value}, {sum(aligned_wl)})"
                common.write(code, 1, f"{name} <= {value};")
            if output:
                decl, body = self._print_word_cast(
                    aligned_wl, target_wl, "io", raw_type, **kwargs
                )
                declarations.write(decl)
                code.write(body)
                words = [f"std_logic_vector(res_overflow_io{part})" for part in parts]
            else:
                words = [f"std_logic_vector(res_arith_io{part})" for part in parts]
        if output:
            for part, word in zip(parts, words, strict=True):
                common.write(code, 1, f"p_0_out{part} <= {word};")
        else:
            self._write_value_result(
                declarations, code, [dt.scalar_from_bits(word) for word in words]
            )
        return [], (declarations.getvalue(), code.getvalue())

    print_MemoryRead_integer = print_Input_integer
    print_MemoryRead_boolean = print_Input_boolean
    print_MemoryWrite_integer = print_Output_integer
    print_MemoryWrite_boolean = print_Output_boolean

    def print_MemoryRead(self, pe: "ProcessingElement", **kwargs) -> tuple[WLS, CODE]:
        suffix = f"{self.num_repr()}_{'complex' if self.is_complex else 'real'}"
        return getattr(self, f"print_Input_{suffix}")(pe, **kwargs)

    def print_MemoryWrite(self, pe: "ProcessingElement", **kwargs) -> tuple[WLS, CODE]:
        suffix = f"{self.num_repr()}_{'complex' if self.is_complex else 'real'}"
        return getattr(self, f"print_Output_{suffix}")(pe, **kwargs)

    def print_DontCare(self, pe: "ProcessingElement", **kwargs) -> tuple[WLS, CODE]:
        declarations, code = io.StringIO(), io.StringIO()
        common.signal_declaration(declarations, "res_overflow_0", self.type_str)
        common.write(code, 1, f"res_overflow_0 <= {self._dt.dontcare_str};")
        return [], (declarations.getvalue(), code.getvalue())

    print_DontCare_integer = print_DontCare
    print_DontCare_boolean = print_DontCare

    @property
    def _raw_fixed_type(self) -> str:
        return "signed" if self._dt.is_signed else "unsigned"

    def _raw_fixed_vector(self, bits: int) -> str:
        return f"{self._raw_fixed_type}({bits - 1} downto 0)"

    def _fixed_operand(self, source: str) -> str:
        """Expose a zero-based numeric_std word to the arithmetic core."""
        return f"{self._raw_fixed_type}(to_slv({source}))" if self.vhdl_2008 else source

    def _scaled_cast(
        self, pe: "ProcessingElement", wl: tuple[int, int], port_name: str, **kwargs
    ) -> CODE:
        if self.vhdl_2008:
            return self._print_word_cast(
                wl, self._dt.wl, port_name, self._raw_fixed_type, **kwargs
            )
        return self.print_cast(wl, port_name, pe, **kwargs)

    def _print_scaled_value(
        self,
        pe: "ProcessingElement",
        control_name: str,
        sources: tuple[str, ...],
        wl: tuple[int, int],
        port_name: str,
        **kwargs,
    ) -> tuple[tuple[str, ...], CODE]:
        if (
            pe.processes[0].operation.output(0).signal_type == SignalType.INTEGER
            and wl != self._dt.wl
        ):
            # Integer arithmetic wraps before any output shift, as it would in
            # a fixed-width integer register. Preserve the existing pipelines.
            declarations, code = io.StringIO(), io.StringIO()
            target = f"integer_{port_name}"
            common.signal_declaration(declarations, target, self.type_str)
            common.write(
                code, 1, f"{target} <= {sources[0]}({self.bits - 1} downto 0);"
            )
            scaled, (scale_declarations, scale_code) = self._print_scaled_value(
                pe, control_name, (target,), self._dt.wl, port_name, **kwargs
            )
            return scaled, (
                declarations.getvalue() + scale_declarations,
                code.getvalue() + scale_code,
            )
        entry = pe.control_table[control_name]
        shifts = sorted({int(value) for value in entry.values.values()})
        max_shift = max(shifts)
        if max_shift == 0 and wl == self._dt.wl:
            return sources, ("", "")

        declarations, code = io.StringIO(), io.StringIO()
        parts = ("_re", "_im") if self.is_complex else ("",)
        bits = sum(wl) + max_shift
        port_label = control_name.removesuffix("_scale")
        common.write(code, 1, f"-- Arithmetic: scaling {port_label}", start="\n")
        for source, part in zip(sources, parts, strict=True):
            target = f"res_arith_{port_name}{part}"
            common.signal_declaration(
                declarations, target, self._raw_fixed_vector(bits)
            )
            if entry.is_static:
                common.write(
                    code,
                    1,
                    f"{target} <= shift_left(resize({source}, {bits}), {max_shift - shifts[0]});",
                )
            else:
                common.write(code, 1, f"with {control_name} select")
                common.write(code, 2, f"{target} <=")
                for shift in shifts:
                    common.write(
                        code,
                        3,
                        f'shift_left(resize({source}, {bits}), {max_shift - shift}) when b"{bin_str(shift, entry.bits)}",',
                    )
                common.write(code, 3, "(others => '-') when others;")

        cast_declarations, cast_code = self._scaled_cast(
            pe, (wl[0], wl[1] + max_shift), port_name, **kwargs
        )
        declarations.write(cast_declarations)
        code.write(cast_code)
        scaled = tuple(f"res_overflow_{port_name}{part}" for part in parts)

        if max_shift and 0 in shifts:
            unshifted = sources
            if wl != self._dt.wl:
                unshifted_port = f"{port_name}_unshifted"
                for source, part in zip(sources, parts, strict=True):
                    common.signal_declaration(
                        declarations,
                        f"res_arith_{unshifted_port}{part}",
                        self._raw_fixed_vector(sum(wl)),
                    )
                    common.write(
                        code, 1, f"res_arith_{unshifted_port}{part} <= {source};"
                    )
                cast_declarations, cast_code = self._scaled_cast(
                    pe, wl, unshifted_port, **kwargs
                )
                declarations.write(cast_declarations)
                code.write(cast_code)
                unshifted = tuple(
                    f"res_overflow_{unshifted_port}{part}" for part in parts
                )
            selected = []
            common.write(code, 1, f"-- Select scaled {port_label}", start="\n")
            for source, shifted, part in zip(unshifted, scaled, parts, strict=True):
                target = f"scaled_{port_name}{part}"
                common.signal_declaration(
                    declarations,
                    target,
                    self._raw_fixed_vector(self.bits),
                )
                common.write(
                    code,
                    1,
                    f"{target} <= {source} when {control_name} = 0 else {shifted};",
                )
                selected.append(target)
            scaled = tuple(selected)

        return scaled, (declarations.getvalue(), code.getvalue())

    def print_Addition_fixed_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        declarations, code = io.StringIO(), io.StringIO()
        inputs = []
        for input_index in range(2):
            scaled, (scale_declarations, scale_code) = self._print_scaled_value(
                pe,
                f"in{input_index}_scale",
                (self._fixed_operand(f"op_{input_index}"),),
                self._dt.wl,
                f"scaled_in{input_index}",
                **kwargs,
            )
            declarations.write(scale_declarations)
            code.write(scale_code)
            inputs.append(scaled[0])

        common.write(code, 1, "-- Arithmetic: addition", start="\n")
        common.signal_declaration(
            declarations, "tmp_res", self._raw_fixed_vector(self.bits + 1)
        )
        common.write(
            code,
            1,
            f"tmp_res <= resize({inputs[0]}, {self.bits + 1}) + resize({inputs[1]}, {self.bits + 1});",
        )
        scaled, (scale_declarations, scale_code) = self._print_scaled_value(
            pe,
            "out0_scale",
            ("tmp_res",),
            (self.int_bits + 1, self.frac_bits),
            "scaled_out0",
            **kwargs,
        )
        declarations.write(scale_declarations)
        code.write(scale_code)
        return self._fixed_sum_result(declarations, code, scaled)

    def print_Addition_fixed_point_complex(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_addsub_fixed_point(pe, "'1'", **kwargs)

    def print_Subtraction_fixed_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_addsub_fixed_point(pe, "'0'", **kwargs)

    def print_Subtraction_fixed_point_complex(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_addsub_fixed_point(pe, "'0'", **kwargs)

    def print_AddSub_fixed_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_addsub_fixed_point(pe, **kwargs)

    def print_AddSub_fixed_point_complex(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_addsub_fixed_point(pe, **kwargs)

    def print_AddSubMinMax_fixed_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_addsub_fixed_point(pe, **kwargs)

    def print_AddSubMinMax(self, pe: "ProcessingElement", **kwargs) -> tuple[WLS, CODE]:
        if self.is_complex:
            raise ValueError("AddSubMinMax does not support complex numbers.")
        raise NotImplementedError("AddSubMinMax only supports fixed-point VHDL.")

    def _print_addsub_fixed_point(
        self, pe: "ProcessingElement", is_add: str = "is_add", **kwargs
    ) -> tuple[WLS, CODE]:
        declarations, code = io.StringIO(), io.StringIO()
        parts = ("_re", "_im") if self.is_complex else ("",)
        inputs = []
        for input_index in range(2):
            sources = (
                (f"op_{input_index}.re", f"op_{input_index}.im")
                if self.is_complex
                else (f"op_{input_index}",)
            )
            scaled, (scale_declarations, scale_code) = self._print_scaled_value(
                pe,
                f"in{input_index}_scale",
                tuple(self._fixed_operand(source) for source in sources),
                self._dt.wl,
                f"scaled_in{input_index}",
                **kwargs,
            )
            declarations.write(scale_declarations)
            code.write(scale_code)
            inputs.append(scaled)

        operation = {"'1'": "addition", "'0'": "subtraction"}.get(
            is_add, "addition/subtraction"
        )
        minmax = pe.operation_type is AddSubMinMax
        if minmax:
            operation = "addition/subtraction/minimum/maximum"
            common.signal_declaration(declarations, "is_add", "std_logic")
            add = list(AddSubMinMaxMode).index(AddSubMinMaxMode.ADD)
            common.write(code, 1, f"is_add <= '1' when mode = {add} else '0';")
        common.write(code, 1, f"-- Arithmetic: {operation}", start="\n")
        if self.is_complex:
            common.signal_declaration(
                declarations, "sel", "std_logic_vector(1 downto 0)"
            )
            common.write(code, 1, f"sel <= mul_j & {is_add};")

        n_in, n_out = self._register_split or (0, 0)
        register_sum = self._register_addsub_sum(pe, (n_in, n_out))
        if register_sum:
            self._register_split = (n_in, n_out - 1)

        results = []
        for part_index, part in enumerate(parts):
            if part_index:
                common.blank(code)
            operand = f"op_b{part}"
            total = f"tmp_res{part}"
            result = f"tmp_res_shifted{part}"
            common.signal_declaration(
                declarations, operand, self._raw_fixed_vector(self.bits + 1)
            )
            common.signal_declaration(
                declarations, total, self._raw_fixed_vector(self.bits + 2)
            )
            if self.is_complex:
                same = f"resize({inputs[1][part_index]}, {self.bits + 1})"
                other = f"resize({inputs[1][1 - part_index]}, {self.bits + 1})"
                choices = (
                    (f"not {same}", same, other, f"not {other}")
                    if part_index == 0
                    else (f"not {same}", same, f"not {other}", other)
                )
                common.write(code, 1, "with sel select")
                common.write(code, 2, f"{operand} <=")
                for selection, expression in enumerate(choices):
                    common.write(code, 3, f'{expression} when "{selection:02b}",')
                common.write(code, 3, "(others => '-') when others;")
                carry = (
                    f"not ({is_add} xor mul_j)" if part_index == 0 else f"not {is_add}"
                )
            else:
                common.write(
                    code,
                    1,
                    f"{operand} <= resize({inputs[1][0]}, {self.bits + 1}) when {is_add} = std_logic'('1') else not resize({inputs[1][0]}, {self.bits + 1});",
                )
                carry = f"not {is_add}"
            common.signal_declaration(declarations, f"cin{part}", "std_logic")
            common.write(code, 1, f"cin{part} <= {carry};")
            common.write(
                code,
                1,
                f"{total} <= (resize({inputs[0][part_index]}, {self.bits + 1}) & '1') + ({operand} & cin{part});",
            )
            value = f"{total}({self.bits + 1} downto 1)"
            if minmax:
                # The widened difference cannot overflow. Its sign selects the
                # original scaled operand without a separate magnitude comparator.
                modes = list(AddSubMinMaxMode)
                minimum = modes.index(AddSubMinMaxMode.MIN)
                maximum = modes.index(AddSubMinMaxMode.MAX)
                sign = f"{total}({self.bits + 1})"
                common.signal_declaration(
                    declarations, "selected", self._raw_fixed_vector(self.bits + 1)
                )
                common.write(code, 1, "selected <=")
                common.write(
                    code,
                    2,
                    f"resize({inputs[0][0]}, {self.bits + 1}) when "
                    f"(mode = {minimum} and {sign} = '1') or (mode = {maximum} and {sign} = '0') else",
                )
                common.write(
                    code,
                    2,
                    f"resize({inputs[1][0]}, {self.bits + 1}) when mode = {minimum} or mode = {maximum} else",
                )
                common.write(code, 2, f"{value};")
                value = "selected"
            common.signal_declaration(
                declarations,
                result,
                self._raw_fixed_vector(self.bits + 1),
                **({"default_value": "(others => '0')"} if register_sum else {}),
            )
            if register_sum:
                common.synchronous_process_prologue(code)
                common.write(code, 3, "if en = '1' then")
                common.write(code, 4, f"{result} <= {value};")
                common.write(code, 3, "end if;")
                common.synchronous_process_epilogue(code)
            else:
                common.write(code, 1, f"{result} <= {value};")
            results.append(result)

        scaled, (scale_declarations, scale_code) = self._print_scaled_value(
            pe,
            "out0_scale",
            tuple(results),
            (self.int_bits + 1, self.frac_bits),
            "scaled_out0",
            **kwargs,
        )
        declarations.write(scale_declarations)
        code.write(scale_code)
        return self._fixed_sum_result(declarations, code, scaled)

    def _fixed_sum_result(
        self, declarations: io.StringIO, code: io.StringIO, scaled: tuple[str, ...]
    ) -> tuple[WLS, CODE]:
        common.write(code, 1, "-- Arithmetic result", start="\n")
        if self.vhdl_2008:
            self._write_value_result(
                declarations,
                code,
                [
                    self._dt.scalar_from_bits(f"std_logic_vector({source})")
                    for source in scaled
                ],
            )
            return [], (declarations.getvalue(), code.getvalue())
        parts = ("_re", "_im") if self.is_complex else ("",)
        for source, part in zip(scaled, parts, strict=True):
            common.signal_declaration(
                declarations, f"res_arith_0{part}", self.scalar_type_str
            )
            common.write(code, 1, f"res_arith_0{part} <= {source};")
        return [self._dt.wl], (declarations.getvalue(), code.getvalue())

    def _print_givens_rotation(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        declarations, code = io.StringIO(), io.StringIO()
        pre = self._register_split[0] if self._register_split else 0
        wl, used = givens.rotation(declarations, code, pe, self._dt, pre)
        parts = ("_re", "_im") if self.is_complex else ("",)
        for port in range(2):
            # Cast the complete row once, retaining signed differences even
            # for unsigned ports and numeric_std indices for fixed_pkg.
            name = f"rotation_{port}"
            decl, body = self._print_word_cast(
                wl, self._dt.wl, name, "signed", **kwargs
            )
            declarations.write(decl)
            code.write(body)
            values = [
                self._dt.scalar_from_bits(
                    f"std_logic_vector(res_overflow_{name}{part})"
                )
                for part in parts
            ]
            self._write_value_result(declarations, code, values, port)
        return [], self._use_generated_core(
            GeneratedCore(declarations.getvalue(), code.getvalue(), used)
        )

    print_GivensRotation_fixed_point_real = _print_givens_rotation
    print_GivensRotation_fixed_point_complex = _print_givens_rotation
    print_ConstantGivensRotation_fixed_point_real = _print_givens_rotation
    print_ConstantGivensRotation_fixed_point_complex = _print_givens_rotation

    def print_Multiplication_fixed_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        declarations, code = io.StringIO(), io.StringIO()
        common.signal_declaration(
            declarations, "res_arith_0", self.get_scalar_type(2 * self.bits)
        )
        common.write(code, 1, "res_arith_0 <= op_0 * op_1;")
        # Keep the full product until the shared quantization and overflow stages.
        return [(2 * self.int_bits, 2 * self.frac_bits)], (
            declarations.getvalue(),
            code.getvalue(),
        )

    def _product_pipeline(
        self, pe: "ProcessingElement", options: dict, pre: int
    ) -> ProductPipeline:
        method = options.get(
            "multiplication_method",
            self._print_defaults.get("multiplication_method", "four"),
        )
        return plan_product(
            pe,
            method,
            pre,
            floating=self._dt.num_repr == NumRepresentation.FLOATING_POINT,
        )

    def _print_complex_product(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        floating = self._dt.num_repr == NumRepresentation.FLOATING_POINT
        if floating and self._fp_backend != "amd":
            return self.print_default(**kwargs)
        pre = self._register_split[0] if self._register_split else 0
        pipeline = self._product_pipeline(pe, kwargs, pre)
        declarations, code = io.StringIO(), io.StringIO()
        if floating:
            self._declare_amd_fp(declarations, "fp_mul")
            self._declare_amd_fp(declarations, "fp_addsub", operation=True)
        wl = complex_product(
            declarations,
            code,
            self._dt,
            pipeline,
            subtract=pe.operation_type is MADS,
            fp_addsub_latency=kwargs.get(
                "fp_addsub_latency", self._print_defaults.get("fp_addsub_latency", 0)
            )
            if floating
            else 0,
        )
        if floating:
            # IP results are already rounded to the final format.
            words = ["res_arith_0_re", "res_arith_0_im"]
        else:
            # Keep numeric_std indexing through the single final cast, even for
            # fixed_pkg ports. Unsigned products can have negative components.
            cast, body = self._print_word_cast(wl, self._dt.wl, 0, "signed", **kwargs)
            declarations.write(cast)
            code.write(body)
            words = [
                f"std_logic_vector(res_overflow_0_{part})" for part in ("re", "im")
            ]
        self._write_value_result(
            declarations,
            code,
            [self._dt.scalar_from_bits(word) for word in words],
        )
        return [], self._use_generated_core(
            GeneratedCore(
                declarations.getvalue(), code.getvalue(), pipeline.input_stages
            )
        )

    print_Multiplication_fixed_point_complex = _print_complex_product
    print_MAD_fixed_point_complex = _print_complex_product
    print_MADS_fixed_point_complex = _print_complex_product
    print_Multiplication_floating_point_complex = _print_complex_product

    def print_ConstantMultiplication_fixed_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        value = pe.control_table["value"]
        extend_value = self._dt.is_signed and not value.is_signed
        coeff_bits = value.bits + (1 if extend_value else 0)
        res_bits = self.bits + coeff_bits
        declarations, code = io.StringIO(), io.StringIO()

        result_is_signed = self._dt.is_signed or value.is_signed
        res_type = (
            signed_type(res_bits)
            if result_is_signed
            else f"{self.type_name}({res_bits - 1} downto 0)"
        )

        common.signal_declaration(
            declarations,
            "res_arith_0",
            res_type,
        )

        if extend_value:
            common.write(code, 1, "res_arith_0 <= op_0 * signed('0' & value);")
        else:
            common.write(code, 1, "res_arith_0 <= op_0 * value;")

        wls = [
            (
                self.int_bits + value.wl[0] + (1 if extend_value else 0),
                self.frac_bits + value.wl[1],
            )
        ]
        return wls, (declarations.getvalue(), code.getvalue())

    def print_ConstantMultiplication_fixed_point_complex(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        declarations, code = io.StringIO(), io.StringIO()

        is_real, is_imag, is_complex = self._coefficient_kinds(pe)

        control_table = pe.control_table
        if "value" in control_table:
            real_entry = control_table["value"]
            imag_entry = 0
        else:
            real_entry = pe.control_table["value_real"]
            imag_entry = pe.control_table["value_imag"]

        extend_real = self._dt.is_signed and not real_entry.is_signed
        extend_imag = (
            imag_entry != 0 and self._dt.is_signed and not imag_entry.is_signed
        )

        real_coeff_bits = real_entry.bits + (1 if extend_real else 0)
        imag_coeff_bits = (imag_entry.bits if imag_entry != 0 else 0) + (
            1 if extend_imag else 0
        )

        res_bits = self.bits + max(real_coeff_bits, imag_coeff_bits)

        result_is_signed = (
            self._dt.is_signed
            or real_entry.is_signed
            or (imag_entry != 0 and imag_entry.is_signed)
        )
        res_type = (
            signed_type(res_bits)
            if result_is_signed
            else f"{self.scalar_type_name}({res_bits - 1} downto 0)"
        )

        common.signal_declaration(declarations, "a, b", self.scalar_type_str)

        n_in, n_out = self._register_split or (0, 0)
        register_operands = (
            pe._latency > 2 and n_in > 0 and not is_complex and is_real and is_imag
        )
        if register_operands:
            self._register_split = (n_in - 1, n_out)
        common.write(code, 1, "a <= op_0.re;")
        common.write(code, 1, "b <= op_0.im;")

        def mul_statement(
            res: str, op: str, value: str, extend: bool, value_entry
        ) -> None:
            if extend:
                # Check if value is a single bit std_logic
                if isinstance(value_entry, int) or (
                    hasattr(value_entry, "bits") and value_entry.bits == 1
                ):
                    common.write(
                        code, 1, f"{res} <= {op} * signed(unsigned'('0', {value}));"
                    )
                else:
                    common.write(code, 1, f"{res} <= {op} * signed('0' & {value});")
            else:
                common.write(code, 1, f"{res} <= {op} * {value};")

        # Multiplication logic
        if is_complex:
            common.signal_declaration(declarations, "ac, bc, ad, bd", res_type)
            common.signal_declaration(
                declarations, "res_arith_0_re, res_arith_0_im", res_type
            )

            mul_statement("ac", "a", "value_real", extend_real, real_entry)
            mul_statement("bc", "b", "value_real", extend_real, real_entry)
            mul_statement("ad", "a", "value_imag", extend_imag, imag_entry)
            mul_statement("bd", "b", "value_imag", extend_imag, imag_entry)

            common.write(code, 1, "res_arith_0_re <= ac - bd;")
            common.write(code, 1, "res_arith_0_im <= ad + bc;")

        else:
            common.signal_declaration(
                declarations, "res_arith_0_re, res_arith_0_im", res_type
            )

            if is_real and not is_imag:
                mul_statement("res_arith_0_re", "a", "value", extend_real, real_entry)
                mul_statement("res_arith_0_im", "b", "value", extend_real, real_entry)

            elif is_imag and not is_real:
                # (a + jb) * (j*c) = -bc + j*ac
                common.signal_declaration(declarations, "tmp_re, tmp_im", res_type)
                mul_statement("tmp_re", "b", "value_imag", extend_imag, imag_entry)
                mul_statement("tmp_im", "a", "value_imag", extend_imag, imag_entry)
                common.write(code, 1, "res_arith_0_re <= -tmp_re;")
                common.write(code, 1, "res_arith_0_im <= tmp_im;")

            elif is_real and is_imag:
                value_real_str = (
                    "signed(value_real)" if not real_entry.is_signed else "value_real"
                )
                value_imag_str = (
                    "signed(value_imag)" if not imag_entry.is_signed else "value_imag"
                )

                max_coeff_bits = max(real_coeff_bits, imag_coeff_bits)
                mul_res_type = signed_type(self.bits + max_coeff_bits)

                # op_a signals should be sized to data width, op_b to coefficient width
                common.signal_declaration(
                    declarations,
                    "op_a_re, op_a_re_reg, op_a_im, op_a_im_reg",
                    self.scalar_type_str,
                )
                common.signal_declaration(
                    declarations,
                    "op_b_re, op_b_re_reg, op_b_im, op_b_im_reg",
                    signed_type(max_coeff_bits),
                )
                common.signal_declaration(declarations, "res_re, res_im", mul_res_type)
                common.signal_declaration(declarations, "is_real", "std_logic")
                common.write(code, 1, "is_real <= '1' when value_imag = 0 else '0';")

                common.write(
                    code,
                    1,
                    "op_a_re <= resize(a, op_a_re'length) when is_real = '1' else resize(-b, op_a_re'length);",
                )
                common.write(
                    code,
                    1,
                    f"op_b_re <= resize({value_real_str}, op_b_re'length) when is_real = '1' else resize({value_imag_str}, op_b_re'length);",
                )
                common.write(
                    code,
                    1,
                    "op_a_im <= resize(b, op_a_im'length) when is_real = '1' else resize(a, op_a_im'length);",
                )
                common.write(
                    code,
                    1,
                    f"op_b_im <= resize({value_real_str}, op_b_im'length) when is_real = '1' else resize({value_imag_str}, op_b_im'length);",
                )

                if register_operands:
                    common.write(code, 1, "res_re <= op_a_re_reg * op_b_re_reg;")
                    common.write(code, 1, "res_im <= op_a_im_reg * op_b_im_reg;")
                else:
                    common.write(code, 1, "res_re <= op_a_re * op_b_re;")
                    common.write(code, 1, "res_im <= op_a_im * op_b_im;")

                common.write(code, 1, "res_arith_0_re <= res_re;")
                common.write(code, 1, "res_arith_0_im <= res_im;")

                if register_operands:
                    common.synchronous_process_prologue(code)
                    common.write(code, 3, "if en = '1' then")
                    common.write(code, 4, "op_a_re_reg <= op_a_re;")
                    common.write(code, 4, "op_b_re_reg <= op_b_re;")
                    common.write(code, 4, "op_a_im_reg <= op_a_im;")
                    common.write(code, 4, "op_b_im_reg <= op_b_im;")
                    common.write(code, 3, "end if;")
                    common.synchronous_process_epilogue(code)

        max_coeff_wl = max(real_entry.wl[0], imag_entry.wl[0] if imag_entry != 0 else 0)
        max_frac_wl = max(real_entry.wl[1], imag_entry.wl[1] if imag_entry != 0 else 0)

        wls = [
            (
                self.int_bits + max_coeff_wl + (1 if extend_real or extend_imag else 0),
                self.frac_bits + max_frac_wl,
            )
        ]

        return wls, (declarations.getvalue(), code.getvalue())

    def _aligned_operands(
        self, pe: "ProcessingElement", declarations: io.StringIO, code: io.StringIO
    ) -> list[str]:
        """Align mapped inputs at the last arrival, sharing any remaining delay."""
        op = pe.processes[0].operation
        offsets = op.input_latency_offsets
        ports = op.input_port_mapping
        name = pe.operation_type.__name__
        if any(
            p.operation.input_latency_offsets != offsets
            or p.operation.input_port_mapping != ports
            for p in pe.processes
        ):
            raise ValueError(
                f"Shared {name} operations require matching input mappings and offsets"
            )
        last = max(offsets)
        span = last - min(offsets)
        if not span:
            return [f"op_{port}" for port in ports]
        if self._register_split is not None:
            pre, post = self._register_split
            if pre < span:
                raise ValueError(
                    f"{name} inputs must arrive before the output pipeline"
                )
            self._register_split = pre - span, post

        operands = []
        common.synchronous_process_prologue(code)
        common.write(code, 3, "if en = '1' then")
        for i, (port, offset) in enumerate(zip(ports, offsets, strict=True)):
            source = f"op_{port}"
            for stage in range(last - offset):
                register = f"aligned_{i}_reg_{stage}"
                common.signal_declaration(
                    declarations, register, self.type_str, self._dt.init_val
                )
                common.write(code, 4, f"{register} <= {source};")
                source = register
            operands.append(source)
        common.write(code, 3, "end if;")
        common.synchronous_process_epilogue(code)
        return operands

    def _print_real_fixed_multiply_add(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        declarations, code = io.StringIO(), io.StringIO()
        # Align both terms at the finer binary point before adding a guard bit.
        frac = max(self.frac_bits, 2 * self.frac_bits)
        product_shift = frac - 2 * self.frac_bits
        accumulator_shift = frac - self.frac_bits
        width = 1 + max(2 * self.bits + product_shift, self.bits + accumulator_shift)
        wide_type = self._raw_fixed_vector(width)
        common.signal_declaration(declarations, "product, accumulator", wide_type)
        port = "mad" if self.vhdl_2008 else "0"
        common.signal_declaration(declarations, f"res_arith_{port}", wide_type)

        mad = pe.operation_type is MAD
        operands = (
            self._aligned_operands(pe, declarations, code)
            if mad
            else ["op_1", "op_2", "op_0"]
        )
        left, right, addend = map(self._fixed_operand, operands)
        enable = "do_add" if mad else "do_addsub"
        product = f"resize({left} * {right}, {width})"
        if product_shift:
            product = f"shift_left({product}, {product_shift})"
        accumulator = f"resize({addend}, {width})"
        if accumulator_shift:
            accumulator = f"shift_left({accumulator}, {accumulator_shift})"
        common.write(code, 1, f"product <= {product};")
        common.write(
            code,
            1,
            f"accumulator <= {accumulator} when {enable} = '1' else (others => '0');",
        )

        common.write(code, 1, f"res_arith_{port} <=")
        result = "accumulator + product"
        if not mad:
            # Subtracting from zero implements the negative product-only mode too.
            if (
                not self._dt.is_signed
                and self._dt.overflow_mode == OverflowMode.SATURATION
            ):
                common.write(
                    code,
                    2,
                    "(others => '0') when is_add = '0' and accumulator < product else",
                )
            result += " when is_add = '1' else accumulator - product"
        common.write(code, 2, f"{result};")
        wl = (width - frac, frac)
        if self.vhdl_2008:
            decl, body = self._scaled_cast(pe, wl, port, **kwargs)
            declarations.write(decl)
            code.write(body)
            return self._fixed_sum_result(declarations, code, ("res_overflow_mad",))
        return [wl], (declarations.getvalue(), code.getvalue())

    print_MAD_fixed_point_real = _print_real_fixed_multiply_add
    print_MADS_fixed_point_real = _print_real_fixed_multiply_add

    def print_SymmetricTwoportAdaptor_fixed_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        declarations, code = io.StringIO(), io.StringIO()

        value_entry = pe.control_table["value"]
        value_int_bits = value_entry.wl[0]
        value_frac_bits = value_entry.wl[1]
        value_bits = value_int_bits + value_frac_bits

        u0_type = f"{self.type_name}({self.bits} downto 0)"
        mul_res_type = f"{self.type_name}({self.bits + value_bits - 1} downto 0)"

        n_in, n_out = self._register_split
        pipeline_after_sub, pipeline_after_mul, pipeline_after_add = (
            self._adaptor_stages(n_in)
        )
        n_consumed = (
            int(pipeline_after_mul) + int(pipeline_after_add) + int(pipeline_after_sub)
        )
        if n_consumed:
            self._register_split = (n_in - n_consumed, n_out)

        add_res_type = f"{self.type_name}({self.bits + value_bits} downto 0)"

        # Declare combinatorial intermediate signals
        common.signal_declaration(declarations, "u0", u0_type)
        common.signal_declaration(declarations, "mul_res", mul_res_type)
        if pipeline_after_add:
            common.signal_declaration(declarations, "res_arith_0_comb", add_res_type)
            common.signal_declaration(declarations, "res_arith_1_comb", add_res_type)
            common.signal_declaration(
                declarations,
                "res_arith_0",
                add_res_type,
                default_value=self._dt.init_val,
            )
            common.signal_declaration(
                declarations,
                "res_arith_1",
                add_res_type,
                default_value=self._dt.init_val,
            )
        else:
            common.signal_declaration(declarations, "res_arith_0", add_res_type)
            common.signal_declaration(declarations, "res_arith_1", add_res_type)

        # Declare pipeline-register signals
        if pipeline_after_sub:
            common.signal_declaration(
                declarations, "u0_p", u0_type, default_value=self._dt.init_val
            )
            common.signal_declaration(
                declarations,
                "op_0_p",
                self._dt.type_str,
                default_value=self._dt.init_val,
            )
            common.signal_declaration(
                declarations,
                "op_1_p",
                self._dt.type_str,
                default_value=self._dt.init_val,
            )
        if pipeline_after_mul:
            common.signal_declaration(
                declarations, "mul_res_p", mul_res_type, default_value=self._dt.init_val
            )
            if pipeline_after_sub:
                common.signal_declaration(
                    declarations,
                    "op_0_pp",
                    self._dt.type_str,
                    default_value=self._dt.init_val,
                )
                common.signal_declaration(
                    declarations,
                    "op_1_pp",
                    self._dt.type_str,
                    default_value=self._dt.init_val,
                )
            else:
                common.signal_declaration(
                    declarations,
                    "op_0_p",
                    self._dt.type_str,
                    default_value=self._dt.init_val,
                )
                common.signal_declaration(
                    declarations,
                    "op_1_p",
                    self._dt.type_str,
                    default_value=self._dt.init_val,
                )

        # Stage 1: u0 = op_1 - op_0 (combinatorial)
        common.write(
            code,
            1,
            f"u0 <= resize(op_1, {self._dt.bits + 1}) - resize(op_0, {self._dt.bits + 1});",
        )

        if pipeline_after_sub:
            common.synchronous_process_prologue(code)
            common.write(code, 3, "if en = '1' then")
            common.write(code, 4, "u0_p <= u0;")
            common.write(code, 4, "op_0_p <= op_0;")
            common.write(code, 4, "op_1_p <= op_1;")
            common.write(code, 3, "end if;")
            common.synchronous_process_epilogue(code)
            u0_mul_src = "u0_p"
        else:
            u0_mul_src = "u0"

        # Stage 2: multiply (combinatorial)
        common.write(
            code, 1, f"mul_res <= resize({u0_mul_src} * value, mul_res'length);"
        )

        if pipeline_after_mul:
            op_in0 = "op_0_p" if pipeline_after_sub else "op_0"
            op_in1 = "op_1_p" if pipeline_after_sub else "op_1"
            op_out0 = "op_0_pp" if pipeline_after_sub else "op_0_p"
            op_out1 = "op_1_pp" if pipeline_after_sub else "op_1_p"
            common.synchronous_process_prologue(code)
            common.write(code, 3, "if en = '1' then")
            common.write(code, 4, "mul_res_p <= mul_res;")
            common.write(code, 4, f"{op_out0} <= {op_in0};")
            common.write(code, 4, f"{op_out1} <= {op_in1};")
            common.write(code, 3, "end if;")
            common.synchronous_process_epilogue(code)
            mul_src = "mul_res_p"
            op0_src, op1_src = op_out0, op_out1
        else:
            mul_src = "mul_res"
            op0_src = "op_0_p" if pipeline_after_sub else "op_0"
            op1_src = "op_1_p" if pipeline_after_sub else "op_1"

        # Stage 3: add (combinatorial)
        zero = "0"
        add_out1 = "res_arith_1_comb" if pipeline_after_add else "res_arith_1"
        add_out0 = "res_arith_0_comb" if pipeline_after_add else "res_arith_0"
        common.write(
            code,
            1,
            f"{add_out1} <= (resize({op0_src}, {op0_src}'length + {value_int_bits + 1}) & \"{zero * value_frac_bits}\") + resize({mul_src}, res_arith_0'length);",
        )
        common.write(
            code,
            1,
            f"{add_out0} <= (resize({op1_src}, {op1_src}'length + {value_int_bits + 1}) & \"{zero * value_frac_bits}\") + resize({mul_src}, res_arith_1'length);",
        )

        if pipeline_after_add:
            common.synchronous_process_prologue(code)
            common.write(code, 3, "if en = '1' then")
            common.write(code, 4, "res_arith_0 <= res_arith_0_comb;")
            common.write(code, 4, "res_arith_1 <= res_arith_1_comb;")
            common.write(code, 3, "end if;")
            common.synchronous_process_epilogue(code)

        wls = [
            (self._dt.wl[0] + 2, self._dt.wl[1] + value_frac_bits),
            (self._dt.wl[0] + 2, self._dt.wl[1] + value_frac_bits),
        ]
        return wls, (declarations.getvalue(), code.getvalue())

    def print_Reciprocal_fixed_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        method = kwargs.get("reciprocal_method", "divider")
        if method != "divider":
            return self._reciprocal_core(
                pe, method, kwargs.get("reciprocal_lut_bits", 8)
            )
        declarations, code = io.StringIO(), io.StringIO()
        frac = self.frac_bits
        # The result in output LSBs is 2**(2*frac) / raw_operand.
        # Move negative powers of two to the denominator to keep division integral.
        numerator_bit = max(0, 2 * frac)
        denominator_shift = max(0, -2 * frac)
        width = max(
            self.bits + denominator_shift, numerator_bit + 1 + int(self._dt.is_signed)
        )
        raw_type = self._raw_fixed_type
        vector = f"{raw_type}({width - 1} downto 0)"
        common.constant_declaration(
            declarations,
            "unity",
            vector,
            f"({numerator_bit} => '1', others => '0')",
        )
        port = "reciprocal" if self.vhdl_2008 else 0
        common.signal_declaration(
            declarations, f"denominator, quotient, res_arith_{port}", vector
        )
        operand = f"resize({self._fixed_operand('op_0')}, {width})"
        if denominator_shift:
            operand = f"shift_left({operand}, {denominator_shift})"
        common.write(code, 1, f"denominator <= {operand};")
        numerator = "unity"
        if (
            self._dt.is_signed
            and self._dt.quantization_mode == QuantizationMode.TRUNCATION
        ):
            # For d < 0 and positive N, floor(N/d) = trunc((N-1)/d) - 1.
            # Both numerator choices are constants; no second divider for rem.
            numerator = "dividend"
            common.signal_declaration(declarations, numerator, vector)
            common.write(
                code, 1, "dividend <= unity - 1 when denominator < 0 else unity;"
            )
        common.write(
            code,
            1,
            f"quotient <= {numerator} / denominator when denominator /= 0 else (others => '0');",
        )
        result = self._quantize_quotient(declarations, code, width)
        common.write(code, 1, f"res_arith_{port} <= {result};")
        wl = (width - frac, frac)
        if not self.vhdl_2008:
            return [wl], (declarations.getvalue(), code.getvalue())
        # fixed_pkg ports use binary-point indices; keep the cast in raw bits.
        decl, body = self._print_word_cast(wl, self._dt.wl, port, raw_type, **kwargs)
        declarations.write(decl)
        code.write(body)
        self._write_value_result(
            declarations,
            code,
            [self._dt.scalar_from_bits("std_logic_vector(res_overflow_reciprocal)")],
        )
        return [], (declarations.getvalue(), code.getvalue())

    def print_ReciprocalSquareRoot_fixed_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._reciprocal_core(
            pe,
            kwargs.get("reciprocal_sqrt_method", "auto"),
            kwargs.get("reciprocal_lut_bits", 8),
        )

    def _reciprocal_core(
        self,
        pe: "ProcessingElement",
        method: Literal["auto", "lut", "digit_recurrence"] | OperationGenerator,
        lut_bits: int,
    ) -> tuple[WLS, CODE]:
        generator = (
            method if callable(method) else ReciprocalGenerator(method, lut_bits)
        )
        pre = self._register_split[0] if self._register_split else 0
        return [], self._use_generated_core(generator(pe, self._dt, pre))

    def _quantize_quotient(
        self, declarations: io.StringIO, code: io.StringIO, width: int
    ) -> str:
        """Round the raw reciprocal; numeric_std division itself rounds toward zero."""
        mode = self._dt.quantization_mode
        if mode in (
            QuantizationMode.MAGNITUDE_TRUNCATION,
            QuantizationMode.UNBIASED_MAGNITUDE_TRUNCATION,
        ):
            return "quotient"
        if mode == QuantizationMode.TRUNCATION:
            return (
                "quotient - 1 when denominator < 0 else quotient"
                if self._dt.is_signed
                else "quotient"
            )
        vector = self._raw_fixed_vector(width)
        common.signal_declaration(declarations, "residue", vector)
        common.write(
            code,
            1,
            "residue <= unity rem denominator when denominator /= 0 else (others => '0');",
        )
        if mode in (QuantizationMode.ROUNDING, QuantizationMode.UNBIASED_ROUNDING):
            # Compare r to |d| - r rather than doubling r in a limited width.
            magnitude = (
                "unsigned(abs(denominator))" if self._dt.is_signed else "denominator"
            )
            common.signal_declaration(
                declarations, "distance_up", f"unsigned({width - 1} downto 0)"
            )
            common.write(code, 1, f"distance_up <= {magnitude} - unsigned(residue);")
            tie = (
                "denominator > 0"
                if mode == QuantizationMode.ROUNDING
                else "quotient(0) = '1'"
            )
            round_away = f"(unsigned(residue) > distance_up or (unsigned(residue) = distance_up and {tie}))"
            result = f"quotient + 1 when denominator > 0 and {round_away} else quotient"
            if self._dt.is_signed:
                result = (
                    f"quotient - 1 when denominator < 0 and {round_away} else {result}"
                )
            return result

        floor = "quotient"
        if self._dt.is_signed:
            common.signal_declaration(declarations, "floor_quotient", vector)
            common.write(
                code,
                1,
                "floor_quotient <= quotient - 1 when denominator < 0 and residue /= 0 else quotient;",
            )
            floor = "floor_quotient"
        # Jamming sets the floor's low bit. Keep the zero-divisor result zero.
        condition = (
            "denominator /= 0" if mode == QuantizationMode.JAMMING else "residue /= 0"
        )
        return f"({floor} or to_{self._raw_fixed_type}(1, {width})) when {condition} else {floor}"

    # ------------------------------------------------------------------
    # Floating-point operations
    # ------------------------------------------------------------------
    def print_Input_floating_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_floating_point_io(output=False, **kwargs)

    def print_Input_floating_point_complex(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_floating_point_io(output=False, **kwargs)

    def print_Output_floating_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_floating_point_io(output=True, **kwargs)

    def print_Output_floating_point_complex(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_floating_point_io(output=True, **kwargs)

    def _print_floating_point_io(self, *, output: bool, **kwargs) -> tuple[WLS, CODE]:
        """Transfer packed floating-point words without fixed-point casting."""
        declarations, code = io.StringIO(), io.StringIO()
        common.signal_declaration(declarations, "res_overflow_0", self.type_str)
        io_wl = self._dt.output_wl if output else self._dt.input_wl
        resize_format = io_wl != self._dt.wl
        if resize_format and not self.vhdl_2008:
            raise NotImplementedError(
                "Floating-point I/O format conversion requires vhdl_2008=True"
            )
        parts = (("_re", ".re"), ("_im", ".im")) if self.is_complex else (("", ""),)
        if output:
            common.write(code, 1, "res_overflow_0 <= op_0;")
            for suffix, field in parts:
                value = f"res_overflow_0{field}"
                if resize_format:
                    value = f"resize({value}, {io_wl[0]}, {io_wl[1]})"
                if self.vhdl_2008:
                    value = f"to_slv({value})"
                common.write(code, 1, f"p_0_out{suffix} <= {value};")
        else:
            values = []
            for suffix, _ in parts:
                value = f"p_0_in{suffix}"
                if self.vhdl_2008:
                    value = f"to_float({value}, {io_wl[0]}, {io_wl[1]})"
                    if resize_format:
                        value = f"resize({value}, {self.exp_bits}, {self.man_bits})"
                values.append(value)
            value = (
                f"(re => {values[0]}, im => {values[1]})"
                if self.is_complex
                else values[0]
            )
            common.write(code, 1, f"res_overflow_0 <= {value};")
        return [], (declarations.getvalue(), code.getvalue())

    def print_Addition_floating_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        if self._fp_backend != "amd":
            return self.print_default(**kwargs)
        return self._amd_fp_backend("u_fp_add")

    def print_Addition_floating_point_complex(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self.print_Addition_floating_point_real(pe, **kwargs)

    def print_Subtraction_floating_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        if self._fp_backend != "amd":
            return self.print_default(**kwargs)
        return self._amd_fp_backend(
            "u_fp_sub", component_name="fp_addsub", operation_signal='"00000001"'
        )

    def print_Subtraction_floating_point_complex(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self.print_Subtraction_floating_point_real(pe, **kwargs)

    def print_AddSub_floating_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        if self._fp_backend != "amd":
            return self.print_default(**kwargs)
        return self._amd_fp_backend(
            "u_fp_addsub",
            component_name="fp_addsub",
            operation_signal='"0000000" & not is_add',
        )

    def print_AddSub_floating_point_complex(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self.print_AddSub_floating_point_real(pe, **kwargs)

    def print_Multiplication_floating_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        if self._fp_backend != "amd":
            return self.print_default(**kwargs)
        return self._amd_fp_backend("u_fp_mul", component_name="fp_mul")

    def print_Division_floating_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        if self._fp_backend != "amd":
            return self.print_default(**kwargs)
        return self._amd_fp_backend(
            "u_fp_div", component_name="fp_div", align_inputs=pe
        )

    def print_SquareRoot_floating_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        if self._fp_backend != "amd":
            return self.print_default(**kwargs)
        return self._amd_fp_backend(
            "u_fp_sqrt", component_name="fp_sqrt", two_inputs=False
        )

    def print_Reciprocal_floating_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        if self._fp_backend != "amd":
            return self.print_default(**kwargs)
        return self._amd_fp_backend(
            "u_fp_rec", component_name="fp_rec", two_inputs=False
        )

    def print_ReciprocalSquareRoot_floating_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        if self._fp_backend != "amd":
            return self.print_default(**kwargs)
        # Real-valued operation using AMD Floating-point IP
        return self._amd_fp_backend(
            "u_fp_recsqrt", component_name="fp_recsqrt", two_inputs=False
        )

    def print_ReciprocalSquareRoot_floating_point_complex(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        if self._fp_backend != "amd":
            return self.print_default(**kwargs)
        if not all(process.operation.real_valued for process in pe.processes):
            return self.print_default(**kwargs)
        # Real-valued operation using AMD Floating-point IP
        return self._amd_fp_backend(
            "u_fp_recsqrt",
            component_name="fp_recsqrt",
            two_inputs=False,
            real_only=True,
        )

    def print_Negation_floating_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_fp_signs(negate_real=True, **kwargs)

    def print_Absolute_floating_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_fp_signs(absolute=True, **kwargs)

    def print_AbsNeg_floating_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_fp_signs(negate_real=True, absneg=pe, **kwargs)

    def print_Negation_floating_point_complex(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_fp_signs(negate_real=True, negate_imag=True, **kwargs)

    def print_ComplexConjugate_floating_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_fp_signs(**kwargs)

    def print_ComplexConjugate_floating_point_complex(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_fp_signs(negate_imag=True, **kwargs)

    def print_ImaginaryMultiplication_floating_point_complex(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_fp_signs(negate_imag=True, swap_parts=True, **kwargs)

    def print_CopySign_floating_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        return self._print_fp_signs(copy_sign=True, **kwargs)

    def _print_fp_signs(
        self,
        *,
        negate_real: bool = False,
        negate_imag: bool = False,
        swap_parts: bool = False,
        absolute: bool = False,
        copy_sign: bool = False,
        absneg: "ProcessingElement | None" = None,
        **kwargs,
    ) -> tuple[WLS, CODE]:
        """Change IEEE sign bits without changing NaN payloads or magnitudes."""
        declarations, code = io.StringIO(), io.StringIO()
        parts = (("_re", ".re", negate_real), ("_im", ".im", negate_imag))
        if not self.is_complex:
            parts = (("", "", negate_real),)
        components = []
        if copy_sign:
            common.signal_declaration(declarations, "fp_sign_word", self._slv_type_str)
            common.write(code, 1, f"fp_sign_word <= {self._dt.scalar_to_bits('op_1')};")
        for suffix, field, negate in parts:
            operand = f"fp_word{suffix}"
            result = f"fp_result{suffix}"
            common.signal_declaration(
                declarations, f"{operand}, {result}", self._slv_type_str
            )
            common.write(
                code, 1, f"{operand} <= {self._dt.scalar_to_bits(f'op_0{field}')};"
            )
            value = (
                f"(not {operand}({self.bits - 1})) & {operand}({self.bits - 2} downto 0)"
                if negate
                else operand
            )
            if absolute or copy_sign:
                sign = "'0'" if absolute else f"fp_sign_word({self.bits - 1})"
                value = f"{sign} & {operand}({self.bits - 2} downto 0)"
            if absneg is not None:
                flip = self._absneg_flip(absneg, f"{operand}({self.bits - 1})")
                value = f"{value} when {flip} else {operand}"
            common.write(code, 1, f"{result} <= {value};")
            components.append(self._dt.scalar_from_bits(result))
        if swap_parts:
            components.reverse()
        self._write_value_result(declarations, code, components)
        return [], (declarations.getvalue(), code.getvalue())

    def print_MAD_floating_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        if self._fp_backend != "amd":
            return self.print_default(**kwargs)
        return self._amd_fp_fma(pe)

    def print_MADS_floating_point_real(
        self, pe: "ProcessingElement", **kwargs
    ) -> tuple[WLS, CODE]:
        if self._fp_backend != "amd":
            return self.print_default(**kwargs)
        if self._uses_fused_mads(pe):
            return self._amd_fp_fma(pe)
        return self._amd_fp_mads_chained_backend()

    def _declare_amd_fp(
        self,
        declarations: io.StringIO,
        component_name: str,
        *,
        two_inputs: bool = True,
        operation: bool = False,
    ) -> None:
        common.write(declarations, 1, f"component {component_name}")
        common.write(declarations, 2, "port (")
        common.write(declarations, 3, "aclk : in std_logic;")
        common.write(declarations, 3, f"s_axis_a_tdata : in {self._slv_type_str};")
        common.write(declarations, 3, "s_axis_a_tvalid : in std_logic;")
        if two_inputs:
            common.write(declarations, 3, f"s_axis_b_tdata : in {self._slv_type_str};")
            common.write(declarations, 3, "s_axis_b_tvalid : in std_logic;")
        if operation:
            common.write(
                declarations,
                3,
                "s_axis_operation_tdata : in std_logic_vector(7 downto 0);",
            )
            common.write(declarations, 3, "s_axis_operation_tvalid : in std_logic;")
        common.write(
            declarations, 3, f"m_axis_result_tdata : out {self._slv_type_str};"
        )
        common.write(declarations, 3, "m_axis_result_tvalid : out std_logic")
        common.write(declarations, 2, ");")
        common.write(declarations, 1, f"end component {component_name};")

    def _amd_fp_backend(
        self,
        label: str,
        *,
        component_name: str = "floating_point_0",
        two_inputs: bool = True,
        operation_signal: str | None = None,
        real_only: bool = False,
        align_inputs: "ProcessingElement | None" = None,
    ) -> "tuple[WLS, CODE]":
        declarations, code = io.StringIO(), io.StringIO()
        self._declare_amd_fp(
            declarations,
            component_name,
            two_inputs=two_inputs,
            operation=operation_signal is not None,
        )
        parts = (("_re", ".re"), ("_im", ".im")) if self.is_complex else (("", ""),)
        if real_only:
            parts = (("_re", ".re"),)
            common.signal_declaration(
                declarations, "res_arith_0_im", self._slv_type_str
            )
            common.write(code, 1, "res_arith_0_im <= (others => '0');")
        for suffix, _ in parts:
            common.signal_declaration(
                declarations, f"res_arith_0{suffix}", self._slv_type_str
            )
            common.signal_declaration(
                declarations, f"fp_result_tvalid{suffix}", "std_logic"
            )
        if operation_signal is not None:
            common.signal_declaration(
                declarations, "fp_operation", "std_logic_vector(7 downto 0)"
            )

        def slv(sig: str) -> str:
            return f"to_slv({sig})" if self._vhdl_2008 else sig

        # Component instantiation
        left, right = (
            self._aligned_operands(align_inputs, declarations, code)
            if align_inputs is not None
            else ("op_0", "op_1")
        )
        if operation_signal is not None:
            common.write(code, 1, f"fp_operation <= {operation_signal};")
        for suffix, field in parts:
            common.write(code, 1, f"{label}{suffix} : {component_name}")
            common.write(code, 2, "port map (")
            common.write(code, 3, "aclk => clk,")
            common.write(code, 3, f"s_axis_a_tdata => {slv(left + field)},")
            common.write(code, 3, "s_axis_a_tvalid => en,")
            if two_inputs:
                common.write(code, 3, f"s_axis_b_tdata => {slv(right + field)},")
                common.write(code, 3, "s_axis_b_tvalid => en,")
            if operation_signal is not None:
                common.write(code, 3, "s_axis_operation_tdata => fp_operation,")
                common.write(code, 3, "s_axis_operation_tvalid => en,")
            common.write(code, 3, f"m_axis_result_tdata => res_arith_0{suffix},")
            common.write(code, 3, f"m_axis_result_tvalid => fp_result_tvalid{suffix}")
            common.write(code, 2, ");")

        return self._amd_fp_result(declarations, code, real_only=real_only)

    def _amd_fp_result(
        self, declarations: io.StringIO, code: io.StringIO, *, real_only: bool = False
    ) -> tuple[WLS, CODE]:
        if not self.vhdl_2008 and not real_only:
            return [self._dt.wl], (declarations.getvalue(), code.getvalue())
        # IP outputs are already rounded IEEE words, not arithmetic intermediates.
        parts = ("_re", "_im") if self.is_complex else ("",)
        self._write_value_result(
            declarations,
            code,
            [self._dt.scalar_from_bits(f"res_arith_0{part}") for part in parts],
        )
        return [], (declarations.getvalue(), code.getvalue())

    def _amd_fp_fma(self, pe: "ProcessingElement") -> tuple[WLS, CODE]:
        declarations, code = io.StringIO(), io.StringIO()
        # MADS reserves one input stage for its sign selection logic.
        n_in, n_out = self._register_split or (0, 0)
        register_inputs = pe.operation_type is MADS and n_in > 0
        if register_inputs:
            self._register_split = n_in - 1, n_out

        def slv(sig: str) -> str:
            return f"to_slv({sig})" if self._vhdl_2008 else sig

        # Component declaration
        common.write(declarations, 1, "component fp_fma")
        common.write(declarations, 2, "port (")
        common.write(declarations, 3, "aclk : in std_logic;")
        common.write(declarations, 3, f"s_axis_a_tdata : in {self._slv_type_str};")
        common.write(declarations, 3, "s_axis_a_tvalid : in std_logic;")
        common.write(declarations, 3, f"s_axis_b_tdata : in {self._slv_type_str};")
        common.write(declarations, 3, "s_axis_b_tvalid : in std_logic;")
        common.write(declarations, 3, f"s_axis_c_tdata : in {self._slv_type_str};")
        common.write(declarations, 3, "s_axis_c_tvalid : in std_logic;")
        common.write(
            declarations, 3, "s_axis_operation_tdata : in std_logic_vector(7 downto 0);"
        )
        common.write(declarations, 3, "s_axis_operation_tvalid : in std_logic;")
        common.write(
            declarations, 3, f"m_axis_result_tdata : out {self._slv_type_str};"
        )
        common.write(declarations, 3, "m_axis_result_tvalid : out std_logic")
        common.write(declarations, 2, ");")
        common.write(declarations, 1, "end component fp_fma;")

        common.signal_declaration(declarations, "res_arith_0", self._slv_type_str)
        common.signal_declaration(declarations, "fp_result_tvalid", "std_logic")
        common.signal_declaration(declarations, "fp_fma_c_comb", self._slv_type_str)
        common.signal_declaration(declarations, "fp_fma_a_comb", self._slv_type_str)
        common.signal_declaration(declarations, "fp_fma_b_comb", self._slv_type_str)
        bits = self._dt.bits
        if pe.operation_type is MAD:
            x, y, z = self._aligned_operands(pe, declarations, code)
            a, b = slv(x), slv(y)
            # Adding -0 preserves either sign of a zero product under round-to-nearest.
            c = f"{slv(z)} when do_add = '1' else ({bits - 1} => '1', others => '0')"
        else:
            sign_operand = "op_1"
            if self.vhdl_2008:
                sign_operand = "fp_fma_a_word"
                common.signal_declaration(
                    declarations, sign_operand, self._slv_type_str
                )
                common.write(code, 1, f"{sign_operand} <= {slv('op_1')};")
            a = (
                f"({sign_operand}({bits - 1}) xor (not is_add)) & "
                f"{sign_operand}({bits - 2} downto 0)"
            )
            b = slv("op_2")
            c = f"(others => '0') when do_addsub = '0' else {slv('op_0')}"
        common.write(code, 1, f"fp_fma_c_comb <= {c};")
        common.write(code, 1, f"fp_fma_a_comb <= {a};")
        common.write(code, 1, f"fp_fma_b_comb <= {b};")
        common.write(code, 1, 'fp_fma_operation <= "00000000";')

        # Shift chain output declarations
        common.signal_declaration(declarations, "fp_fma_c_in", self._slv_type_str)
        common.signal_declaration(declarations, "fp_fma_a_in", self._slv_type_str)
        common.signal_declaration(declarations, "fp_fma_b_in", self._slv_type_str)
        common.signal_declaration(
            declarations, "fp_fma_operation", "std_logic_vector(7 downto 0)"
        )

        # Build registers / Shift chain
        if not register_inputs:
            common.write(code, 1, "fp_fma_c_in <= fp_fma_c_comb;")
            common.write(code, 1, "fp_fma_a_in <= fp_fma_a_comb;")
            common.write(code, 1, "fp_fma_b_in <= fp_fma_b_comb;")
        else:
            common.signal_declaration(declarations, "fp_fma_c_reg", self._slv_type_str)
            common.signal_declaration(declarations, "fp_fma_a_reg", self._slv_type_str)
            common.signal_declaration(declarations, "fp_fma_b_reg", self._slv_type_str)

            common.synchronous_process_prologue(code)
            common.write(code, 3, "if en = '1' then")
            common.write(code, 4, "fp_fma_c_reg <= fp_fma_c_comb;")
            common.write(code, 4, "fp_fma_a_reg <= fp_fma_a_comb;")
            common.write(code, 4, "fp_fma_b_reg <= fp_fma_b_comb;")
            common.write(code, 3, "end if;")
            common.synchronous_process_epilogue(code)

            common.write(code, 1, "fp_fma_c_in <= fp_fma_c_reg;")
            common.write(code, 1, "fp_fma_a_in <= fp_fma_a_reg;")
            common.write(code, 1, "fp_fma_b_in <= fp_fma_b_reg;")

        common.write(code, 1, "u_fp_fma : fp_fma")
        common.write(code, 2, "port map (")
        common.write(code, 3, "aclk => clk,")
        common.write(code, 3, "s_axis_a_tdata => fp_fma_a_in,")
        common.write(code, 3, "s_axis_a_tvalid => en,")
        common.write(code, 3, "s_axis_b_tdata => fp_fma_b_in,")
        common.write(code, 3, "s_axis_b_tvalid => en,")
        common.write(code, 3, "s_axis_c_tdata => fp_fma_c_in,")
        common.write(code, 3, "s_axis_c_tvalid => en,")
        common.write(code, 3, "s_axis_operation_tdata => fp_fma_operation,")
        common.write(code, 3, "s_axis_operation_tvalid => en,")
        common.write(code, 3, "m_axis_result_tdata => res_arith_0,")
        common.write(code, 3, "m_axis_result_tvalid => fp_result_tvalid")
        common.write(code, 2, ");")

        return self._amd_fp_result(declarations, code)

    def _amd_fp_mads_chained_backend(self) -> "tuple[WLS, CODE]":
        """
        Chained fp_mul + fp_addsub for MADS.

        Used when in0 (a) has a positive latency offset.
        """
        declarations, code = io.StringIO(), io.StringIO()

        def slv(sig: str) -> str:
            return f"to_slv({sig})" if self._vhdl_2008 else sig

        self._declare_amd_fp(declarations, "fp_mul")
        self._declare_amd_fp(declarations, "fp_addsub", operation=True)

        # Signal declarations
        common.signal_declaration(declarations, "mul_result", self._slv_type_str)
        common.signal_declaration(declarations, "mul_result_tvalid_unused", "std_logic")
        common.signal_declaration(declarations, "res_arith_0", self._slv_type_str)
        common.signal_declaration(declarations, "fp_result_tvalid", "std_logic")
        common.signal_declaration(declarations, "addsub_a", self._slv_type_str)
        common.signal_declaration(
            declarations, "addsub_op", "std_logic_vector(7 downto 0)"
        )

        # Pipeline signals
        common.signal_declaration(declarations, "mul_result_in", self._slv_type_str)

        # Multiplier
        common.write(code, 1, "u_fp_mul : fp_mul")
        common.write(code, 2, "port map (")
        common.write(code, 3, "aclk => clk,")
        common.write(code, 3, f"s_axis_a_tdata => {slv('op_1')},")
        common.write(code, 3, "s_axis_a_tvalid => en,")
        common.write(code, 3, f"s_axis_b_tdata => {slv('op_2')},")
        common.write(code, 3, "s_axis_b_tvalid => en,")
        common.write(code, 3, "m_axis_result_tdata => mul_result,")
        common.write(code, 3, "m_axis_result_tvalid => mul_result_tvalid_unused")
        common.write(code, 2, ");")

        # Addsub
        common.write(
            code,
            1,
            f"addsub_a <= (others => '0') when do_addsub = '0' else {slv('op_0')};",
        )
        common.write(code, 1, 'addsub_op <= "0000000" & (not is_add);')

        # Unconditional pipeline stage for mul_result
        common.signal_declaration(declarations, "mul_result_reg", self._slv_type_str)

        common.synchronous_process_prologue(code)
        common.write(code, 3, "if en = '1' then")
        common.write(code, 4, "mul_result_reg <= mul_result;")
        common.write(code, 3, "end if;")
        common.synchronous_process_epilogue(code)

        common.write(code, 1, "mul_result_in <= mul_result_reg;")

        # Addsub
        common.write(code, 1, "u_fp_addsub : fp_addsub")
        common.write(code, 2, "port map (")
        common.write(code, 3, "aclk => clk,")
        common.write(code, 3, "s_axis_a_tdata => addsub_a,")
        common.write(code, 3, "s_axis_a_tvalid => en,")
        common.write(code, 3, "s_axis_b_tdata => mul_result_in,")
        common.write(code, 3, "s_axis_b_tvalid => en,")
        common.write(code, 3, "s_axis_operation_tdata => addsub_op,")
        common.write(code, 3, "s_axis_operation_tvalid => en,")
        common.write(code, 3, "m_axis_result_tdata => res_arith_0,")
        common.write(code, 3, "m_axis_result_tvalid => fp_result_tvalid")
        common.write(code, 2, ");")

        return self._amd_fp_result(declarations, code)

    # ------------------------------------------------------------------
    # Casting (quantization and overflow handling)
    # ------------------------------------------------------------------

    def print_cast(
        self,
        wl: tuple[int, int],
        port_number: int | str,
        pe: "ProcessingElement",
        **kwargs,
    ) -> CODE:
        """Generate quantization and overflow code for a single output signal."""
        if pe is not None:
            inputs, outputs = pe.processes[0].operation.port_types
            if (
                next(iter(outputs or inputs), SignalType.ALGORITHM)
                != SignalType.ALGORITHM
            ):
                return self._print_integer_cast(wl, port_number, **kwargs)
        is_output = pe is not None and issubclass(pe.operation_type, Output)
        target_wl = self._dt.output_wl if is_output else self._dt.wl
        if self.scalar_type_name == "sfixed":
            # Keep fixed_pkg binary-point indices out of numeric_std rounding
            # and overflow checks. Restore the binary point after both stages.
            declarations, code = io.StringIO(), io.StringIO()
            parts = ("_re", "_im") if self.is_complex else ("",)
            word_port = f"word_{port_number}"
            components = []
            for part in parts:
                word = f"res_arith_{word_port}{part}"
                common.signal_declaration(declarations, word, signed_type(sum(wl)))
                common.write(
                    code, 1, f"{word} <= signed(res_arith_{port_number}{part});"
                )
                components.append(
                    self._dt.scalar_from_bits(
                        f"std_logic_vector(res_overflow_{word_port}{part})"
                    )
                )
            decl, body = self._print_word_cast(
                wl, target_wl, word_port, "signed", **kwargs
            )
            declarations.write(decl)
            code.write(body)
            self._write_value_result(declarations, code, components, port_number)
            return declarations.getvalue(), code.getvalue()
        declarations, code = self._print_word_cast(
            wl, target_wl, port_number, self.scalar_type_name, **kwargs
        )
        if self.is_complex:
            record, assignment = io.StringIO(), io.StringIO()
            name = f"res_overflow_{port_number}"
            common.signal_declaration(record, name, self.type_str)
            common.write(
                assignment, 1, f"{name} <= (re => {name}_re, im => {name}_im);"
            )
            declarations += record.getvalue()
            code += assignment.getvalue()
        return declarations, code

    def _print_word_cast(
        self,
        wl: tuple[int, int],
        target_wl: tuple[int, int],
        port_number: int | str,
        type_name: str,
        **kwargs,
    ) -> tuple[str, str]:
        parts = ("_re", "_im") if self.is_complex else ("",)
        wl_out, quant_code = self._print_quantization_signal(
            wl, target_wl, port_number, type_name, parts, **kwargs
        )
        target_bits = sum(target_wl) + int(
            self._dt.num_repr == NumRepresentation.FLOATING_POINT
        )
        overflow_code = self._print_overflow_signal(
            wl_out, target_bits, port_number, type_name, parts, **kwargs
        )
        return quant_code[0] + overflow_code[0], quant_code[1] + overflow_code[1]

    def _print_integer_cast(
        self, wl: tuple[int, int], port_number: int | str, **kwargs
    ) -> CODE:
        """Drop shifted bits and keep the low integer bits, modulo the width."""
        declarations, code = io.StringIO(), io.StringIO()
        target = f"res_overflow_{port_number}"
        source = f"res_arith_{port_number}"
        common.signal_declaration(declarations, target, self.type_str)
        if self._dt.is_boolean:
            common.write(code, 1, f"{target} <= {source};")
            return declarations.getvalue(), code.getvalue()
        if wl[0] >= self.bits:
            value = f"{source}({wl[1] + self.bits - 1} downto {wl[1]})"
        else:
            value = f"resize({source}({sum(wl) - 1} downto {wl[1]}), {self.bits})"
        common.write(code, 1, f"{target} <= {self.type_name}({value});")
        return declarations.getvalue(), code.getvalue()

    def _print_quantization_signal(
        self,
        wl: tuple[int, int],
        target_wl: tuple[int, int],
        port_number: int | str,
        type_name: str,
        parts: tuple[str, ...],
        **kwargs,
    ) -> tuple[tuple[int, int], CODE]:
        """Handle quantization for a single output signal."""
        declarations, code = io.StringIO(), io.StringIO()

        bits_in = (
            wl[0]
            + wl[1]
            + (1 if self._dt.num_repr == NumRepresentation.FLOATING_POINT else 0)
        )
        frac_diff = wl[1] - target_wl[1]
        if frac_diff < 0:
            raise ValueError(
                f"Quantization cannot increase fractional width from {wl[1]} to {target_wl[1]}"
            )
        new_high = bits_in - 1
        new_low = frac_diff
        # Declare output signals
        common.signal_declaration(
            declarations,
            ", ".join(f"res_quant_{port_number}{part}" for part in parts),
            f"{type_name}({new_high - new_low} downto 0)",
        )

        mode = self._dt.quantization_mode.name.lower().replace("_", " ")
        if frac_diff == 0:
            mode += ", no fractional bits removed"
        label = f"out{port_number}" if isinstance(port_number, int) else port_number
        common.write(
            code,
            1,
            f"-- Quantization of {label}: {mode}",
            start="\n",
        )

        # Mode-specific assignments
        if frac_diff > 0:
            if self._dt.quantization_mode == QuantizationMode.TRUNCATION or (
                not self._dt.is_signed
                and type_name != "signed"
                and self._dt.quantization_mode
                in (
                    QuantizationMode.MAGNITUDE_TRUNCATION,
                    QuantizationMode.UNBIASED_MAGNITUDE_TRUNCATION,
                )
            ):
                # Truncation: throw away excess LSBs
                for part in parts:
                    common.write(
                        code,
                        1,
                        f"res_quant_{port_number}{part} <= res_arith_{port_number}{part}({new_high} downto {new_low});",
                    )
            elif self._dt.quantization_mode == QuantizationMode.MAGNITUDE_TRUNCATION:
                # Magnitude truncation: round towards zero by adding the sign bit to the LSB.
                for part in parts:
                    common.write(
                        code,
                        1,
                        f"res_quant_{port_number}{part} <= res_arith_{port_number}{part}({new_high} downto {new_low})"
                        f" + (to_signed(0, {new_high - new_low}) & res_arith_{port_number}{part}({bits_in - 1}));",
                    )
            elif (
                self._dt.quantization_mode
                == QuantizationMode.UNBIASED_MAGNITUDE_TRUNCATION
            ):
                # Unbiased magnitude truncation: round towards zero by adding the sign bit to the right of the LSB,
                # but only when discarded bits are non-zero.
                for part in parts:
                    common.signal_declaration(
                        declarations,
                        f"mag_trunc_sticky_{port_number}{part}",
                        "std_logic",
                    )
                    common.signal_declaration(
                        declarations,
                        f"mag_trunc_tmp_{port_number}{part}",
                        f"{type_name}({bits_in - new_low} downto 0)",
                    )
                    common.write(
                        code,
                        1,
                        f"mag_trunc_sticky_{port_number}{part} <= '1' when res_arith_{port_number}{part}({new_low - 1} downto 0) /= 0 else '0';",
                    )
                    common.write(
                        code,
                        1,
                        f"mag_trunc_tmp_{port_number}{part} <="
                        f" (res_arith_{port_number}{part}({bits_in - 1} downto {new_low}) & mag_trunc_sticky_{port_number}{part})"
                        f" + (to_signed(0, {bits_in - new_low}) & res_arith_{port_number}{part}({bits_in - 1}));",
                    )
                    common.write(
                        code,
                        1,
                        f"res_quant_{port_number}{part} <= mag_trunc_tmp_{port_number}{part}({bits_in - new_low} downto 1);",
                    )
            else:
                raise NotImplementedError(
                    f"Quantization mode {self._dt.quantization_mode.name} not implemented for VHDL"
                )
        else:
            # No fractional bits to remove, just pass through
            for part in parts:
                common.write(
                    code,
                    1,
                    f"res_quant_{port_number}{part} <= res_arith_{port_number}{part}({new_high} downto {new_low});",
                )
        return (wl[0], target_wl[1]), (declarations.getvalue(), code.getvalue())

    def _print_overflow_signal(
        self,
        wl: tuple[int, int],
        target_bits: int,
        port_number: int | str,
        type_name: str,
        parts: tuple[str, ...],
        **kwargs,
    ) -> CODE:
        """Handle overflow for a single output signal."""
        declarations, code = io.StringIO(), io.StringIO()

        common.signal_declaration(
            declarations,
            ", ".join(f"res_overflow_{port_number}{part}" for part in parts),
            f"{type_name}({target_bits - 1} downto 0)",
        )

        mode = self._dt.overflow_mode.name.lower().replace("_", " ")
        label = f"out{port_number}" if isinstance(port_number, int) else port_number
        common.write(
            code,
            1,
            f"-- Overflow handling of {label}: {mode}",
            start="\n",
        )

        # Mode-specific assignments
        if self._dt.overflow_mode == OverflowMode.WRAPPING:
            # Wrapping: throw away excess MSBs
            for part in parts:
                common.write(
                    code,
                    1,
                    f"res_overflow_{port_number}{part} <= res_quant_{port_number}{part}({target_bits - 1} downto 0);",
                )
        elif self._dt.overflow_mode == OverflowMode.SATURATION:
            # Saturation: check guard bits for overflow
            quant_bits = wl[0] + wl[1]
            guard_bits = quant_bits - target_bits

            for part in parts:
                if guard_bits > 0:
                    # Check if guard bits match the sign bit of target value
                    # If all is fine, throw away guard bits
                    # Otherwise, set to max or min value based on sign
                    sign_bit_pos = target_bits - 1
                    guard_high = quant_bits - 1
                    guard_low = target_bits

                    if self._dt.is_signed:
                        # For signed: overflow if guard bits != sign bit (MSB of target).
                        # Intermediate std_logic flags ensure 'X' inputs propagate
                        # correctly: when flags are 'X', = '1' evaluates false so the
                        # output falls through to res_quant which is also 'X'.
                        pos_flag = f"pos_overflow_{port_number}{part}"
                        neg_flag = f"neg_overflow_{port_number}{part}"
                        common.signal_declaration(
                            declarations, f"{pos_flag}, {neg_flag}", "std_logic"
                        )
                        overflow_cond = (
                            f"res_quant_{port_number}{part}({guard_high} downto {guard_low}) /= "
                            f"({guard_bits - 1} downto 0 => res_quant_{port_number}{part}({sign_bit_pos}))"
                        )
                        common.write(
                            code,
                            1,
                            f"{pos_flag} <= '1' when {overflow_cond} and "
                            f"res_quant_{port_number}{part}({guard_high}) = '0' else '0';",
                        )
                        common.write(
                            code,
                            1,
                            f"{neg_flag} <= '1' when {overflow_cond} and "
                            f"res_quant_{port_number}{part}({guard_high}) = '1' else '0';",
                        )
                        common.write(
                            code,
                            1,
                            f"res_overflow_{port_number}{part} <= "
                            f"({target_bits - 1} => '0', others => '1') when {pos_flag} = '1' else "
                            f"({target_bits - 1} => '1', others => '0') when {neg_flag} = '1' else "
                            f"res_quant_{port_number}{part}({target_bits - 1} downto 0);",
                        )
                    else:
                        # For unsigned: overflow if any guard bit is 1
                        zeros = "0" * guard_bits
                        common.write(
                            code,
                            1,
                            f"res_overflow_{port_number}{part} <= "
                            f"(others => '1') when res_quant_{port_number}{part}({guard_high} downto {guard_low}) /= "
                            f'"{zeros}" else '
                            f"res_quant_{port_number}{part}({target_bits - 1} downto 0);",
                        )
                else:
                    # No guard bits, just pass through
                    common.write(
                        code,
                        1,
                        f"res_overflow_{port_number}{part} <= res_quant_{port_number}{part}({target_bits - 1} downto 0);",
                    )
        else:
            raise NotImplementedError(
                f"Overflow mode {self._dt.overflow_mode.name} not implemented for VHDL"
            )
        return declarations.getvalue(), code.getvalue()

    def get_scalar_type(self, bits: int) -> str:
        return f"{self.scalar_type_name}({bits - 1} downto 0)"

    @property
    def scalar_type_str(self) -> str:
        return self._dt.scalar_type_str

    @property
    def vhdl_2008(self) -> bool:
        return self._dt.vhdl_2008

    @property
    def output_bits(self) -> int:
        return self._dt.output_bits

    @property
    def type_name(self) -> str:
        return self._dt.type_str.split("(")[0]

    @property
    def scalar_type_name(self) -> str:
        return self._dt.scalar_type_str.split("(")[0]
