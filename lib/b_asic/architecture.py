"""
B-ASIC architecture classes.
"""

import math
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Hashable, Iterable, Iterator
from dataclasses import dataclass
from itertools import chain
from typing import (
    Literal,
    NoReturn,
    TextIO,
    cast,
)

import matplotlib.pyplot as plt
import numpy as np
from graphviz import Digraph

from b_asic._checkpoint import Checkpoint as _Checkpoint
from b_asic._memory_ports import _default_memory_ports
from b_asic._preferences import (
    DEFAULT_FONT_FAMILY,
    IO_CLUSTER_COLOR,
    IO_COLOR,
    MEMORY_CLUSTER_COLOR,
    MEMORY_COLOR,
    MUX_COLOR,
    PE_CLUSTER_COLOR,
    PE_COLOR,
    _with_default_plot_font,
)
from b_asic.code_printer.vhdl import common
from b_asic.code_printer.vhdl.util import schedule_time_type
from b_asic.comparison_operations import Comparison
from b_asic.data_type import DataType, _VhdlDataType
from b_asic.operation import Operation
from b_asic.port import InputPort, OutputPort
from b_asic.process import (
    MemoryInputPort,
    MemoryOutputPort,
    MemoryProcess,
    MemoryVariable,
    OperatorProcess,
    Process,
)
from b_asic.resources import (
    ProcessCollection,
    _ForwardBackwardTable,
    _sanitize_port_option,
)
from b_asic.signal_type import (
    SignalType,
    _resolve_signal_types,
    _signal_types_compatible,
)
from b_asic.special_operations import Input, Output
from b_asic.utility_operations import DontCare, Sink
from b_asic.utils import _fixed_point_bits


def _interconnect_dict() -> int:
    # Needed as pickle does not support lambdas
    return 0


@dataclass
class ControlTable[Value: Hashable]:
    """
    Control table for PEs.

    One control table per PE parameter is generated as part of the code generation.

    Parameters
    ----------
    name : str
       The parameter name.
    wl : (int, int)
       Word length specification.
    values : dict
        Mapping from scheduled start cycles to control values.
    is_signed : bool
        Whether the parameter is signed or unsigned.
    """

    name: str
    wl: tuple[int, int]
    values: dict[int, Value]
    is_signed: bool

    @property
    def bits(self) -> int:
        return sum(self.wl)

    @property
    def int_bits(self) -> int:
        return self.wl[0]

    @property
    def frac_bits(self) -> int:
        return self.wl[1]

    @property
    def is_static(self) -> bool:
        return self.number_of_different_values <= 1

    def get_static_value(self) -> Value:
        """Return the single control value, raising ValueError if it varies."""
        if not self.is_static:
            raise ValueError("ControlTable is not static")
        return next(iter(self.values.values()))

    def get_used_values(self) -> set[Value]:
        """Return a new set of the distinct values used in scheduled cycles."""
        return set(self.values.values())

    @property
    def number_of_different_values(self) -> int:
        return len(self.get_used_values())


class HardwareBlock(ABC):
    """
    Base class for architectures and resources.

    Parameters
    ----------
    entity_name : str, optional
        The name of the resulting entity.
    """

    __slots__ = ("_entity_name",)
    _entity_name: str | None

    def __init__(self, entity_name: str | None = None) -> None:
        self._entity_name: str | None = None
        if entity_name is not None:
            self.set_entity_name(entity_name)

    def set_entity_name(self, entity_name: str) -> None:
        """
        Set entity name of hardware block.

        Parameters
        ----------
        entity_name : str
            The entity name.
        """
        if not common.is_valid_vhdl_identifier(entity_name):
            raise ValueError(f"{entity_name} is not a valid VHDL identifier")
        self._entity_name = entity_name

    def _repr_mimebundle_(self, include=None, exclude=None):
        return self._digraph()._repr_mimebundle_(include=include, exclude=exclude)

    def _repr_jpeg_(self):
        try:
            return self._digraph()._repr_mimebundle_(include=["image/jpeg"])[
                "image/jpeg"
            ]
        except Exception:
            return None

    def _repr_png_(self):
        return self._digraph()._repr_mimebundle_(include=["image/png"])["image/png"]

    def _repr_svg_(self):
        return self._digraph()._repr_mimebundle_(include=["image/svg+xml"])[
            "image/svg+xml"
        ]

    _repr_html_ = _repr_svg_

    @property
    def entity_name(self) -> str:
        if self._entity_name is None:
            return "Undefined entity name"
        return self._entity_name

    def _digraph(self) -> Digraph:
        raise NotImplementedError()

    @property
    def schedule_time(self) -> int:
        """
        The schedule time for hardware block.
        """
        raise NotImplementedError()

    @abstractmethod
    def write_component_declaration(self, f: TextIO, indent: int = 1) -> None:
        """
        Write component declaration of hardware block.

        Parameters
        ----------
        f : TextIO
            File object (or other TextIO object) to write the declaration to.
        indent : int, default: 1
            Indentation level to use for this process.
        """
        raise NotImplementedError()

    @abstractmethod
    def write_component_instantiation(self, f: TextIO, indent: int = 1) -> None:
        """
        Write component instantiation of hardware block.

        Parameters
        ----------
        f : TextIO
            File object (or other TextIO object) to write the instantiation to.
        indent : int, default: 1
            Indentation level to use for this process.
        """
        raise NotImplementedError()


class Resource(HardwareBlock, ABC):
    """
    Base class for resource.

    Parameters
    ----------
    process_collection : :class:`~b_asic.resources.ProcessCollection`
        The process collection containing processes to be mapped to resource.
    entity_name : str, optional
        The name of the resulting entity.
    """

    def __init__(
        self, process_collection: ProcessCollection, entity_name: str | None = None
    ) -> None:
        if not len(process_collection):
            raise ValueError("Do not create Resource with empty ProcessCollection")
        super().__init__(entity_name=entity_name)
        self._collection = process_collection
        self._input_count = -1
        self._output_count = -1
        self._assignment: list[ProcessCollection] | None = None

    def __repr__(self) -> str:
        return self.entity_name

    def __iter__(self) -> Iterator[ProcessCollection]:
        return iter(self._collection)

    def _digraph(self, fontname: str = DEFAULT_FONT_FAMILY) -> Digraph:
        """
        Parameters
        ----------
        fontname : str, optional
            Font to use. Defaults to ``b_asic._preferences.DEFAULT_FONT_FAMILY``, None uses Graphviz's default.
        """
        dg = Digraph(node_attr={"shape": "box"})
        dg.node(
            self.entity_name,
            self._struct_def(),
            style="filled",
            fillcolor=self._color,
            fontname=fontname,
        )
        return dg

    @property
    def input_count(self) -> int:
        """
        Number of input ports.
        """
        return self._input_count

    @property
    def output_count(self) -> int:
        """
        Number of output ports.
        """
        return self._output_count

    def _struct_def(
        self, orientation: Literal["horizontal", "vertical"] = "horizontal"
    ) -> str:
        inputs = [f"in{i}" for i in range(self.input_count)]
        outputs = [f"out{i}" for i in range(self.output_count)]
        ret = '<<TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">'

        info = self._info()
        name_cell = f"<B>{self.entity_name}</B>"
        if info:
            name_cell += f"<BR/>{info}"

        if orientation == "horizontal":
            n_rows = max(len(inputs), len(outputs), 1)
            for row_idx in range(n_rows):
                ret += "<TR>"
                # Inputs
                if inputs:
                    if len(inputs) == 1:
                        if row_idx == 0:
                            rowspan = f' ROWSPAN="{n_rows}"' if n_rows > 1 else ""
                            ret += (
                                f'<TD{rowspan} PORT="{inputs[0]}">{inputs[0][2:]}</TD>'
                            )
                    else:
                        if row_idx < len(inputs):
                            ret += f'<TD PORT="{inputs[row_idx]}">{inputs[row_idx][2:]}</TD>'
                        else:
                            ret += '<TD BORDER="0"></TD>'

                # Name
                if row_idx == 0:
                    rowspan = f' ROWSPAN="{n_rows}"' if n_rows > 1 else ""
                    ret += f"<TD{rowspan}>{name_cell}</TD>"

                # Outputs
                if outputs:
                    if len(outputs) == 1:
                        if row_idx == 0:
                            rowspan = f' ROWSPAN="{n_rows}"' if n_rows > 1 else ""
                            ret += f'<TD{rowspan} PORT="{outputs[0]}">{outputs[0][3:]}</TD>'
                    else:
                        if row_idx < len(outputs):
                            ret += f'<TD PORT="{outputs[row_idx]}">{outputs[row_idx][3:]}</TD>'
                        else:
                            ret += '<TD BORDER="0"></TD>'
                ret += "</TR>"
        else:
            n_cols = max(len(inputs), len(outputs), 1)
            if inputs:
                ret += "<TR>"
                if len(inputs) == 1:
                    ret += f'<TD COLSPAN="{n_cols}" PORT="{inputs[0]}">{inputs[0][2:]}</TD>'
                else:
                    for i in range(n_cols):
                        if i < len(inputs):
                            ret += f'<TD PORT="{inputs[i]}">{inputs[i][2:]}</TD>'
                        else:
                            ret += '<TD BORDER="0"></TD>'
                ret += "</TR>"

            ret += f'<TR><TD COLSPAN="{n_cols}">{name_cell}</TD></TR>'

            if outputs:
                ret += "<TR>"
                if len(outputs) == 1:
                    ret += f'<TD COLSPAN="{n_cols}" PORT="{outputs[0]}">{outputs[0][3:]}</TD>'
                else:
                    for i in range(n_cols):
                        if i < len(outputs):
                            ret += f'<TD PORT="{outputs[i]}">{outputs[i][3:]}</TD>'
                        else:
                            ret += '<TD BORDER="0"></TD>'
                ret += "</TR>"
        return ret + "</TABLE>>"

    def _info(self) -> str:
        return ""

    @property
    def _color(self) -> str:
        raise NotImplementedError

    @property
    def schedule_time(self) -> int:
        # doc-string inherited
        return self._collection.schedule_time

    def plot_content(self, ax: plt.Axes, **kwargs) -> None:
        """
        Plot the content of the resource.

        This plots the assigned processes executed on this resource.

        Parameters
        ----------
        ax : Axes
            Matplotlib Axes to plot in.
        **kwargs
            Passed to :meth:`~b_asic.resources.ProcessCollection.plot`.
        """
        if not self.is_assigned:
            self._collection.plot(ax, **kwargs)
        else:
            for i, pc in enumerate(self._assignment):  # type: ignore
                pc.plot(ax=ax, row=i, **kwargs)

    @_with_default_plot_font
    def show_content(self, title=None, **kwargs) -> None:
        """
        Display the content of the resource.

        This displays the assigned processes executed on this resource.

        Parameters
        ----------
        title : str, optional
            Figure title.
        **kwargs
            Passed to :meth:`~b_asic.resources.ProcessCollection.plot`.
        """
        fig, ax = plt.subplots(layout="constrained")
        self.plot_content(ax, **kwargs)
        height = 0.4
        if title:
            height = 0.8
            fig.suptitle(title)
        fig.set_figheight(math.floor(max(ax.get_ylim())) * 0.3 + height)
        fig.show()  # type: ignore

    @property
    def is_assigned(self) -> bool:
        return self._assignment is not None

    def assign(self, strategy: Literal["left_edge"] = "left_edge") -> NoReturn:
        """
        Perform assignment of processes to resource.

        Parameters
        ----------
        strategy : str
            See the specific resource types for more information.

        See Also
        --------
        Memory.assign
        ProcessingElement.assign
        """
        raise NotImplementedError()

    @property
    @_with_default_plot_font
    def content(self) -> plt.Figure:
        """
        Return a graphical representation of the content.

        This is visible in enriched shells, but the object itself has no further
        meaning (it is a Matplotlib Figure).
        """
        fig, ax = plt.subplots(layout="constrained")
        self.plot_content(ax)
        fig.set_figheight(math.floor(max(ax.get_ylim())) * 0.3 + 0.4)
        return fig

    @property
    def collection(self) -> ProcessCollection:
        return self._collection

    @property
    def assignment(self) -> list[ProcessCollection] | None:
        return self._assignment

    @property
    def operation_type(self) -> type[MemoryProcess] | type[Operation]:
        raise NotImplementedError("ABC Resource does not implement operation_type")

    def add_process(self, proc: Process, assign=False) -> None:
        """
        Add a :class:`~b_asic.process.Process` to this :class:`Resource`.

        Parameters
        ----------
        proc : :class:`~b_asic.process.Process`
            The process to add.
        assign : bool, default=False
            Whether to perform assignment of the resource after adding.

        Raises
        ------
        :class:`TypeError`
            If the process being added is not of the same type as the other processes.
        """
        if isinstance(proc, OperatorProcess):
            # operation_type marks OperatorProcess associated operation.
            if not isinstance(proc.operation, self.operation_type):
                raise TypeError(f"{proc} not of type {self.operation_type}")
            if (
                self.processes
                and proc.operation.port_types != self.processes[0].operation.port_types
                and not isinstance(proc.operation, Comparison)
            ):
                raise TypeError("Incompatible signal types in processing element")
        else:
            # operation_type is MemoryVariable or PlainMemoryVariable
            if not isinstance(proc, self.operation_type):
                raise TypeError(f"{proc} not of type {self.operation_type}")
            if self.signal_type is not None and proc.signal_type != self.signal_type:
                raise TypeError("Incompatible signal types in memory")
        self.collection.add_process(proc)
        if assign:
            self.assign()
        else:
            self._assignment = None

    def remove_process(self, proc: Process, assign: bool = False) -> None:
        """
        Remove a :class:`~b_asic.process.Process` from this :class:`Resource`.

        Raises :class:`KeyError` if the process being added is not of the same type
        as the other processes.

        Parameters
        ----------
        proc : :class:`~b_asic.process.Process`
            The process to remove.
        assign : bool, default=False
            Whether to perform assignment of the resource after removal.

        Raises
        ------
        :class:`KeyError`
            If *proc* is not present in resource.
        """
        self.collection.remove_process(proc)
        if assign:
            self.assign()
        else:
            self._assignment = None


class ProcessingElement(Resource):
    """
    Create a processing element for a ProcessCollection with OperatorProcesses.

    Parameters
    ----------
    process_collection : :class:`~b_asic.resources.ProcessCollection`
        Process collection containing operations to map to processing element.
    entity_name : str, optional
        Name of processing element entity.
    assign : bool, default True
        Perform assignment when creating the ProcessingElement.
    """

    _color = f"#{''.join(f'{v:0>2X}' for v in PE_COLOR)}"
    __slots__ = ("_entity_name", "_process_collection")
    _process_collection: ProcessCollection
    _entity_name: str | None

    def __init__(
        self,
        process_collection: ProcessCollection,
        entity_name: str | None = None,
        assign: bool = True,
    ) -> None:
        super().__init__(process_collection=process_collection, entity_name=entity_name)

        if not isinstance(process_collection, ProcessCollection):
            raise TypeError(
                "Argument process_collection must be ProcessCollection, "
                f"not {type(process_collection)}"
            )

        if not all(
            isinstance(operator, OperatorProcess)
            for operator in process_collection.collection
        ):
            raise TypeError(
                "Can only have OperatorProcesses in ProcessCollection when creating"
                " ProcessingElement"
            )
        ops = [
            cast(OperatorProcess, operand).operation
            for operand in process_collection.collection
        ]
        op_type = type(ops[0])
        if not all(isinstance(op, op_type) for op in ops):
            raise TypeError("Different Operation types in ProcessCollection")
        self._operation_type = op_type
        self._type_name = op_type.type_name()
        self._input_count = ops[0].physical_input_count
        self._output_count = ops[0].physical_output_count
        self._latency = ops[0].latency
        if not all(op.latency == self._latency for op in ops):
            raise ValueError("Operations with different latencies in ProcessCollection")
        self.validate_port_mapping()
        if assign:
            self.assign()

    def validate_port_mapping(self) -> None:
        """Validate physical interface compatibility and scheduled port demands."""
        reference = self.processes[0].operation
        resolved = _resolve_signal_types(p.operation for p in self.processes)
        signature = tuple(
            tuple(resolved[p] for p in ports)
            for ports in (reference.inputs, reference.outputs)
        )
        accesses = set()
        for process in self.processes:
            op = process.operation
            if tuple(
                tuple(resolved[p] for p in ports) for ports in (op.inputs, op.outputs)
            ) != signature and not isinstance(op, Comparison):
                raise TypeError("Incompatible signal types in processing element")
            for ports, mapping in (
                (op.inputs, op.input_port_mapping),
                (op.outputs, op.output_port_mapping),
            ):
                physical_types = {}
                for port, physical in zip(ports, mapping, strict=True):
                    kind = resolved[port]
                    if physical in physical_types and physical_types[physical] != kind:
                        raise TypeError("Physical port has incompatible signal types")
                    physical_types[physical] = kind
            if op._port_mapping_key != reference._port_mapping_key:
                raise ValueError("Operations with incompatible port mappings or timing")
            if (
                op.physical_input_count != self.input_count
                or op.physical_output_count != self.output_count
            ):
                raise ValueError("Operation port mapping changed after PE construction")
            if reference._port_mapping_key[2]:
                demands = process._physical_port_accesses(self.schedule_time)
                if accesses & demands:
                    raise ValueError("Physical port collision between operations in PE")
                accesses.update(demands)

    @property
    def processes(self) -> list[OperatorProcess]:
        return [cast(OperatorProcess, p) for p in self._collection]

    @property
    def control_table(self) -> dict[str, ControlTable]:
        from b_asic.boolean_operations import TwoInputBoolean  # noqa: PLC0415
        from b_asic.core_operations import ConstantGivensRotation  # noqa: PLC0415
        from b_asic.special_operations import MemoryRead, MemoryWrite  # noqa: PLC0415

        if self.operation_type is TwoInputBoolean:
            # Encode only the functions actually scheduled on this PE.
            modes = sorted({p.operation.mode for p in self.processes})
            if len(modes) == 1:
                return {}
            codes = {mode: i for i, mode in enumerate(modes)}
            values = {p.start_time: codes[p.operation.mode] for p in self.processes}
            bits = (len(modes) - 1).bit_length()
            return {"mode": ControlTable("mode", (bits, 0), values, False)}
        if issubclass(self.operation_type, (MemoryRead, MemoryWrite)):
            # Addresses are external interface controls; memory names are metadata.
            return {}
        if issubclass(self.operation_type, ConstantGivensRotation):
            # Use a common binary point so both products in each row align.
            pairs = {p.start_time: p.operation.value for p in self.processes}
            widths = [
                _fixed_point_bits(v, True) for pair in pairs.values() for v in pair
            ]
            wl = (max(i for i, _ in widths), max(f for _, f in widths))
            return {
                name: ControlTable(
                    name, wl, {t: pair[k] for t, pair in pairs.items()}, True
                )
                for k, name in enumerate(("cosine", "sine"))
            }
        # Loop through all params and set these values
        control_table = {}
        from b_asic.comparison_operations import ComparisonType  # noqa: PLC0415
        from b_asic.special_arithmetic_operations import (  # noqa: PLC0415
            AbsNegMode,
            AddSubMinMaxMode,
        )

        unsigned_modes = (AbsNegMode, AddSubMinMaxMode)

        def control_value(operation, parameter):
            value = operation.params[parameter]
            return (
                list(type(value)).index(value)
                if isinstance(value, (ComparisonType, *unsigned_modes))
                else value
            )

        params = cast(OperatorProcess, self.collection.collection[0]).operation.params
        for param_name in params:
            if param_name == "signal_type":
                continue
            int_bits = 0
            frac_bits = 0
            is_complex = False
            is_signed = not isinstance(params[param_name], unsigned_modes)

            for pro in self.collection:
                val = control_value(pro.operation, param_name)
                if isinstance(val, (complex, np.complexfloating)):
                    is_complex = True
                # real part
                if isinstance(val, bool):
                    int_bits = 1
                else:
                    # real part
                    tmp_int_bits, tmp_frac_bits = _fixed_point_bits(val.real, is_signed)
                    int_bits = max(int_bits, tmp_int_bits)
                    frac_bits = max(frac_bits, tmp_frac_bits)
                    # imag part
                    tmp_int_bits, tmp_frac_bits = _fixed_point_bits(val.imag, is_signed)
                    int_bits = max(int_bits, tmp_int_bits)
                    frac_bits = max(frac_bits, tmp_frac_bits)
            wl = (int_bits, frac_bits)

            # Calculate values: dict[time, val]
            values = {}
            for pro in self.collection:
                values[pro.start_time] = control_value(pro.operation, param_name)

            if is_complex:
                real_values = {time: val.real for time, val in values.items()}
                entry = ControlTable(param_name + "_real", wl, real_values, is_signed)
                control_table[param_name + "_real"] = entry

                imag_values = {time: val.imag for time, val in values.items()}
                entry = ControlTable(param_name + "_imag", wl, imag_values, is_signed)
                control_table[param_name + "_imag"] = entry
            else:
                entry = ControlTable(param_name, wl, values, is_signed)
                control_table[param_name] = entry
        return control_table

    def assign(
        self,
        strategy: Literal[
            "left_edge",
            "greedy_graph_color",
            "ilp_graph_color",
        ] = "left_edge",
        **kwargs,
    ) -> None:
        """
        Perform assignment of the processes.

        Parameters
        ----------
        strategy : {'left_edge', 'greedy_graph_color', 'ilp_graph_color'}, default: 'left_edge'
            The assignment algorithm.

            * 'left_edge': Left-edge algorithm.
            * 'greedy_graph_color': Greedy graph-coloring based on exclusion graph.
            * 'ilp_graph_color': Optimal graph-coloring based on exclusion graph.

        **kwargs : dict
            Additional keyword arguments are passed to `~ProcessCollection.split_on_execution_time`.

        See Also
        --------
        ProcessCollection.split_on_execution_time

        """
        self.validate_port_mapping()
        self._assignment = list(
            self._collection.split_on_execution_time(strategy, **kwargs)
        )
        if len(self._assignment) > 1:
            self._assignment = None
            raise ValueError("Cannot map ProcessCollection to single ProcessingElement")

    def write_component_declaration(
        self,
        f: TextIO,
        dt: _VhdlDataType,
        indent: int = 1,
        control_ports=(),
        *,
        control_reset: bool = False,
    ) -> None:
        from b_asic.code_printer.vhdl import processing_element  # noqa: PLC0415

        ports = processing_element.ports(
            self, dt.for_resource(self), control_ports, control_reset=control_reset
        )

        common.component_declaration(f, self.entity_name, ports=ports, indent=indent)
        common.blank(f)

    def write_signal_declarations(
        self, f: TextIO, dt: _VhdlDataType, indent: int = 1
    ) -> None:
        dt = dt.for_resource(self)
        common.write(f, indent, f"-- {self.entity_name} signals")
        if self.operation_type != Input:
            for port_number in range(self.input_count):
                common.signal_declaration(
                    f,
                    name=f"{self.entity_name}_{port_number}_in",
                    signal_type=dt.for_port(self, port_number).type_str,
                    indent=indent,
                )
        if self.operation_type != Output:
            for port_number in range(self.output_count):
                common.signal_declaration(
                    f,
                    name=f"{self.entity_name}_{port_number}_out",
                    signal_type=dt.for_port(self, port_number, output=True).type_str,
                    indent=indent,
                )
        common.blank(f)

    def write_component_instantiation(
        self,
        f: TextIO,
        dt: _VhdlDataType,
        indent: int = 1,
        en_sig: str = "en",
        input_register: bool = False,
        output_register: bool = False,
        control_ports=(),
    ) -> None:
        from b_asic.code_printer.vhdl import memory_io  # noqa: PLC0415

        dt = dt.for_resource(self)
        port_mappings = [
            "clk => clk",
            f"en => {en_sig}",
            "schedule_cnt => schedule_cnt",
        ]
        port_mappings += [f"{port} => {signal}" for port, signal in control_ports]
        port_mappings += [
            f"p_{port_number}_in => {self.entity_name}_{port_number}_in"
            for port_number in range(self.input_count)
        ]
        if self.operation_type == Input:
            signal_suffix = "_internal" if input_register else ""
            port_mappings.extend(
                dt.get_input_port_mapping(self.entity_name, signal_suffix)
            )

        port_mappings += [
            f"p_{port_number}_out => {self.entity_name}_{port_number}_out"
            for port_number in range(self.output_count)
        ]
        if self.operation_type == Output:
            signal_suffix = "_internal" if output_register else ""
            port_mappings.extend(
                dt.get_output_port_mapping(self.entity_name, signal_suffix)
            )

        port_mappings.extend(memory_io.port_mappings(self, dt))

        common.component_instantiation(
            f,
            f"{self.entity_name}_inst",
            self.entity_name,
            port_mappings=port_mappings,
            indent=indent,
        )
        common.blank(f)

    @property
    def operation_type(self) -> type[Operation]:
        return self._operation_type


class Memory(Resource):
    """
    Create a memory from a ProcessCollection with memory variables.

    Parameters
    ----------
    process_collection : :class:`~b_asic.resources.ProcessCollection`
        The ProcessCollection to create a Memory for.
    memory_type : {'RAM', 'register'}, default: 'RAM'
        The type of memory.
    entity_name : str, optional
        Name of memory entity.
    read_ports : int, optional
        Number of read ports for memory.
    write_ports : int, optional
        Number of write ports for memory. Register-based memories support one
        write port and any number of read ports.
    total_ports : int, optional
        Total number of read and write ports for memory.
    assign : bool, default False
        Perform assignment when creating the Memory (using the default properties).
    """

    _color = f"#{''.join(f'{v:0>2X}' for v in MEMORY_COLOR)}"
    _slots__ = (
        "_process_collection",
        "_memory_type",
        "_entity_name",
        "_read_ports",
        "_write_ports",
        "_total_ports",
        "_assign",
        "_forward_backward_table",
    )
    _process_collection: ProcessCollection
    _memory_type: Literal["RAM", "register"]
    _entity_name: str | None
    _read_ports: int | None
    _write_ports: int | None
    _total_ports: int | None
    _assign: bool
    _forward_backward_table: _ForwardBackwardTable | None

    def __init__(
        self,
        process_collection: ProcessCollection,
        memory_type: Literal["RAM", "register"] = "RAM",
        entity_name: str | None = None,
        read_ports: int | None = None,
        write_ports: int | None = None,
        total_ports: int | None = None,
        assign: bool = False,
    ) -> None:
        super().__init__(process_collection=process_collection, entity_name=entity_name)
        if not all(
            isinstance(operator, MemoryProcess)
            for operator in process_collection.collection
        ):
            raise TypeError(
                "Can only have MemoryProcess in ProcessCollection when creating Memory"
            )
        if memory_type not in ("RAM", "register"):
            raise ValueError(
                f"memory_type must be 'RAM' or 'register', not {memory_type!r}"
            )
        if read_ports is not None or write_ports is not None or total_ports is not None:
            read_ports, write_ports, total_ports = _sanitize_port_option(
                read_ports, write_ports, total_ports
            )

        self._validate_ports_in_bounds(read_ports, write_ports, total_ports)

        self._memory_type = memory_type
        self._forward_backward_table = None
        if assign:
            self.assign()

        memory_processes = [
            cast(MemoryProcess, process) for process in process_collection
        ]
        mem_proc_type = type(memory_processes[0])
        if not all(isinstance(proc, mem_proc_type) for proc in memory_processes):
            raise TypeError("Different MemoryProcess types in ProcessCollection")
        self._operation_type = mem_proc_type
        self.validate_signal_types()

    @property
    def signal_type(self) -> SignalType | None:
        """Logical type stored by this memory."""
        process = next(iter(self._collection), None)
        return None if process is None else process.signal_type

    def validate_signal_types(self) -> None:
        """Reject variables or read destinations of different logical types."""
        # Include read destinations even when disconnected from their producers.
        producers = []
        destinations: list[InputPort | OutputPort | None] = []
        for process in self:
            producers.append(process._signal_type_port)
            if type(process) is MemoryProcess:
                continue
            for port in process.read_ports:
                if isinstance(port, InputPort):
                    destinations.append(port)
                elif isinstance(port, MemoryInputPort):
                    destinations.append(port.destination_variable._signal_type_port)

        resolved = _resolve_signal_types(
            port.operation
            for port in chain(producers, destinations)
            if port is not None
        )
        kinds = {
            resolved[p] if p is not None else SignalType.ALGORITHM for p in producers
        }
        if len(kinds) > 1:
            raise TypeError("Incompatible signal types in memory")
        if not kinds:
            return
        kind = kinds.pop()
        for destination in destinations:
            target = (
                resolved[destination]
                if destination is not None
                else SignalType.ALGORITHM
            )
            if not _signal_types_compatible(kind, target):
                raise TypeError("Memory read has incompatible signal types")

    def __iter__(self) -> Iterator[MemoryVariable]:
        # Add information about the iterator type
        return cast(Iterator[MemoryVariable], iter(self._collection))

    def _validate_ports_in_bounds(self, read_ports, write_ports, total_ports):
        read_ports_bound = self._collection.read_ports_bound()
        saved_ports = self._collection._memory_port_assignment
        read_ports_bound = max(
            read_ports_bound,
            max(
                (
                    port + 1
                    for (_, delay), port in saved_ports.items()
                    if delay is not None
                ),
                default=0,
            ),
        )
        if read_ports is None:
            self._output_count = read_ports_bound
        else:
            if read_ports < read_ports_bound:
                raise ValueError(f"At least {read_ports_bound} read ports required")
            self._output_count = read_ports

        write_ports_bound = self._collection.write_ports_bound()
        write_ports_bound = max(
            write_ports_bound,
            max(
                (port + 1 for (_, delay), port in saved_ports.items() if delay is None),
                default=0,
            ),
        )
        if write_ports is None:
            self._input_count = write_ports_bound
        else:
            if write_ports < write_ports_bound:
                raise ValueError(f"At least {write_ports_bound} write ports required")
            self._input_count = write_ports

        total_ports_bound = self._collection.total_ports_bound()
        if total_ports is not None and total_ports < total_ports_bound:
            raise ValueError(f"At least {total_ports_bound} total ports required")
        self._total_ports = total_ports

    def _info(self) -> str:
        if (
            self._memory_type == "register"
            and self._forward_backward_table is not None
            and self.is_assigned
        ):
            cell_count = len(self._forward_backward_table[0].regs)
        else:
            cell_count = len(self.assignment)
        plural_s = "s" if cell_count != 1 else ""
        return f": ({self._memory_type}, {cell_count} cell{plural_s})"

    @property
    def port_assignment(self) -> dict[tuple[MemoryProcess, int | None], int]:
        """
        Return the physical port for each memory access.

        Keys are ``(variable, delay)``; ``None`` denotes the write access.
        Solver-selected ports are retained. Otherwise consecutive ports are
        allocated independently for each read/write cycle, wrapping at the
        declared port count. This allows temporary port conflicts while moving
        processes between memories; :meth:`assign` rejects unresolved conflicts.
        """
        if self._collection._memory_port_assignment:
            return dict(self._collection._memory_port_assignment)
        return {
            (variable, delay): port
            % (self.input_count if delay is None else self.output_count)
            for (variable, delay), port in _default_memory_ports(
                self, self.schedule_time
            ).items()
        }

    @property
    def assignment(self) -> list[ProcessCollection]:
        """Return the cell assignment."""
        if self._assignment is not None:
            return self._assignment
        return [
            ProcessCollection([process], self.schedule_time, self._collection._cyclic)
            for process in self._collection
        ]

    def assign(
        self,
        strategy: Literal[
            "left_edge", "greedy_graph_color", "ilp_graph_color"
        ] = "left_edge",
        **kwargs,
    ) -> None:
        """
        Perform assignment of the memory variables.

        Parameters
        ----------
        strategy : str, default: 'left_edge'
            The assignment algorithm. Depending on memory type the following are
            available:

            * 'RAM'
                * 'left_edge': Left-edge algorithm.
                * 'greedy_graph_color': Greedy graph-coloring based on exclusion graph.
                * 'ilp_graph_color': Optimal graph-coloring based on exclusion graph.
            * 'register'
                * Forward-backward register allocation (automatic).

        **kwargs : dict
            Additional keyword arguments are passed to `~ProcessCollection.split_on_execution_time`.

        See Also
        --------
        ProcessCollection.split_on_execution_time
        """
        if len(self._collection):
            write_bound = self._collection.write_ports_bound()
            if write_bound > self._input_count:
                raise ValueError(
                    f"{self.entity_name}: {write_bound} concurrent write(s) required"
                    f" but only {self._input_count} write port(s) declared."
                )
            read_bound = self._collection.read_ports_bound()
            if read_bound > self._output_count:
                raise ValueError(
                    f"{self.entity_name}: {read_bound} concurrent read(s) required"
                    f" but only {self._output_count} read port(s) declared."
                )
        if self._memory_type == "RAM":
            self._assignment = self._collection.split_on_execution_time(
                strategy, **kwargs
            )
        else:  # "register"
            if self.input_count != 1:
                raise ValueError("Register-based memories support only one write port")
            self._forward_backward_table = _ForwardBackwardTable(self._collection)
            self._assignment = [self._collection]

    def write_component_declaration(
        self,
        f: TextIO,
        dt: DataType,
        indent: int = 1,
        control_ports=(),
        include_schedule_counter: bool = True,
        external_schedule_counter: bool = True,
        std_logic_vector: bool = False,
        control_reset: bool = False,
    ) -> None:
        from b_asic.code_printer.vhdl import memory_storage  # noqa: PLC0415

        ports = memory_storage.ports(
            self,
            dt.for_resource(self),
            self._memory_type != "RAM" or external_schedule_counter,
            std_logic_vector,
            control_ports,
            not include_schedule_counter,
            control_reset,
        )
        common.component_declaration(f, self.entity_name, ports=ports, indent=indent)
        common.blank(f)

    def write_signal_declarations(
        self, f: TextIO, dt: DataType, indent: int = 1
    ) -> None:
        dt = dt.for_resource(self)
        common.write(f, indent, f"-- {self.entity_name} signals")
        for port_number in range(self.input_count):
            common.signal_declaration(
                f,
                name=f"{self.entity_name}_{port_number}_in",
                signal_type=f"{dt.type_str}",
                indent=indent,
            )
        for port_number in range(self.output_count):
            common.signal_declaration(
                f,
                name=f"{self.entity_name}_{port_number}_out",
                signal_type=f"{dt.type_str}",
                indent=indent,
            )
        common.blank(f)

    def write_component_instantiation(
        self,
        f: TextIO,
        indent: int = 1,
        en_sig: str = "en",
        control_ports=(),
        include_schedule_counter: bool = True,
        schedule_counter: str = "schedule_cnt",
        external_schedule_counter: bool = True,
        data_suffix: str = "",
    ) -> None:
        port_mappings = [
            "clk => clk",
            f"en => {en_sig}",
        ]
        if (
            include_schedule_counter
            and self._memory_type == "RAM"
            and not external_schedule_counter
        ):
            port_mappings.append("rst => rst")
        elif include_schedule_counter:
            port_mappings.append(f"schedule_cnt => {schedule_counter}")
        port_mappings += [f"{port} => {signal}" for port, signal in control_ports]
        port_mappings += [
            f"p_{port_number}_in => {self.entity_name}_{port_number}_in{data_suffix}"
            for port_number in range(self.input_count)
        ]
        port_mappings += [
            f"p_{port_number}_out => {self.entity_name}_{port_number}_out{data_suffix}"
            for port_number in range(self.output_count)
        ]

        common.component_instantiation(
            f,
            f"{self.entity_name}_inst",
            self.entity_name,
            port_mappings=port_mappings,
            indent=indent,
        )
        common.blank(f)

    @property
    def operation_type(self) -> type[MemoryProcess]:
        return self._operation_type


class Architecture(HardwareBlock, _Checkpoint):
    """
    Class representing an architecture.

    Parameters
    ----------
    processing_elements : :class:`~b_asic.architecture.ProcessingElement` or iterable \
of :class:`~b_asic.architecture.ProcessingElement`
        The processing elements in the architecture.
    memories : :class:`~b_asic.architecture.Memory` or iterable of \
:class:`~b_asic.architecture.Memory`
        The memories in the architecture.
    entity_name : str, default: "arch"
        Name for the top-level entity.
    direct_interconnects : :class:`~b_asic.resources.ProcessCollection`, optional
        Process collection of zero-time memory variables used for direct interconnects.
    """

    _extension = ".barch"

    def __init__(
        self,
        processing_elements: ProcessingElement | Iterable[ProcessingElement],
        memories: Memory | Iterable[Memory],
        entity_name: str = "arch",
        direct_interconnects: ProcessCollection | None = None,
    ) -> None:
        super().__init__(entity_name)

        pe_names = [pe._entity_name for pe in processing_elements]
        if len(pe_names) != len(set(pe_names)):
            raise ValueError("Entity names of processing elements needs to be unique.")
        self._processing_elements = (
            [processing_elements]
            if isinstance(processing_elements, ProcessingElement)
            else list(processing_elements)
        )

        mem_names = [mem._entity_name for mem in memories]
        if len(mem_names) != len(set(mem_names)):
            raise ValueError("Entity names of memories needs to be unique.")
        self._memories = [memories] if isinstance(memories, Memory) else list(memories)

        self._direct_interconnects = direct_interconnects

        self._variable_input_port_to_resource: defaultdict[
            InputPort, set[tuple[Resource, int]]
        ] = defaultdict(set)
        self._variable_outport_to_resource: defaultdict[
            OutputPort, set[tuple[Resource, int]]
        ] = defaultdict(set)
        self._operation_input_port_to_resource: dict[InputPort, Resource] = {}
        self._operation_outport_to_resource: dict[OutputPort, Resource] = {}

        self._schedule_time = self._check_and_get_schedule_time()

        # Validate input and output ports
        self.validate_ports()

        self._build_dicts()

    def _check_and_get_schedule_time(self) -> int:
        schedule_times = {pe.schedule_time for pe in self._processing_elements}
        if self._direct_interconnects is not None:
            schedule_times.add(self._direct_interconnects.schedule_time)
        memory_times = {memory.schedule_time for memory in self._memories}
        if not schedule_times:
            schedule_times = memory_times
        if len(schedule_times) != 1:
            raise ValueError(f"Different schedule times: {schedule_times}")
        schedule_time = next(iter(schedule_times))
        if len(memory_times) > 1 or any(
            time < schedule_time or time % schedule_time for time in memory_times
        ):
            raise ValueError(
                f"Different schedule times: memory periods {memory_times} must be "
                f"one integer multiple of the PE period {schedule_time}"
            )
        return schedule_time

    @property
    def memory_schedule_time(self) -> int:
        """Return the memory control period, an integer multiple of the PE period."""
        return self._memories[0].schedule_time if self._memories else self.schedule_time

    def _build_dicts(self) -> None:
        self._variable_input_port_to_resource = defaultdict(set)
        self._variable_outport_to_resource = defaultdict(set)
        self._operation_input_port_to_resource = {}
        self._operation_outport_to_resource = {}
        for pe in self.processing_elements:
            for operator in pe.processes:
                if isinstance(operator.operation, DontCare):
                    continue
                for input_port in operator.operation.inputs:
                    if input_port.signals and isinstance(
                        input_port.connected_source.operation, DontCare
                    ):
                        continue
                    self._operation_input_port_to_resource[input_port] = pe
                for output_port in operator.operation.outputs:
                    self._operation_outport_to_resource[output_port] = pe

        # Retain optimized ports, or allocate defaults for unoptimized memories.
        memory_for_variable = {}
        write_indices = {}
        read_indices = {}
        self._memory_interconnects = {}
        for memory in self.memories:
            self._memory_interconnects[memory] = (
                [defaultdict(int) for _ in range(memory.input_count)],
                [defaultdict(int) for _ in range(memory.output_count)],
            )
            for mv in memory:
                memory_for_variable[mv] = memory
            for (mv, delay), port in memory.port_assignment.items():
                if delay is None:
                    write_indices[mv] = port
                else:
                    read_indices[mv, delay] = port

        for memory in self.memories:
            inputs, outputs = self._memory_interconnects[memory]
            for mv in memory:
                write_index = write_indices[mv]
                if isinstance(mv.write_port, MemoryOutputPort):
                    source_var = mv.write_port.source_variable
                    source = memory_for_variable[source_var]
                    delay = next(
                        delay
                        for delay in sorted(set(source_var.reads.values()))
                        if (source_var.start_time + delay) % self.schedule_time
                        == mv.start_time % self.schedule_time
                    )
                    source_index = read_indices[source_var, delay]
                    inputs[write_index][source, source_index] += 1
                    self._memory_interconnects[source][1][source_index][
                        memory, write_index
                    ] += 1
                else:
                    source = self._operation_outport_to_resource.get(mv.write_port)
                    if source is not None:
                        source_index = mv.write_port.operation.output_port_mapping[
                            mv.write_port.index
                        ]
                        inputs[write_index][source, source_index] += 1
                        self._variable_outport_to_resource[mv.write_port].add(
                            (memory, write_index)
                        )
                for read_port, delay in mv.reads.items():
                    if not isinstance(read_port, InputPort):
                        continue
                    read_index = read_indices[mv, delay]
                    destination = self._operation_input_port_to_resource.get(read_port)
                    if destination is not None:
                        destination_index = read_port.operation.input_port_mapping[
                            read_port.index
                        ]
                        outputs[read_index][destination, destination_index] += 1
                        self._variable_input_port_to_resource[read_port].add(
                            (memory, read_index)
                        )
        if self._direct_interconnects:
            for di in self._direct_interconnects:
                di = cast(MemoryVariable, di)
                if isinstance(di.write_port, MemoryOutputPort):
                    continue
                if isinstance(di.write_port.operation, DontCare):
                    continue
                for read_port in di.read_ports:
                    if not isinstance(read_port, InputPort):
                        continue
                    self._variable_input_port_to_resource[read_port].add(
                        (
                            self._operation_outport_to_resource[di.write_port],
                            di.write_port.operation.output_port_mapping[
                                di.write_port.index
                            ],
                        )
                    )
                    self._variable_outport_to_resource[di.write_port].add(
                        (
                            self._operation_input_port_to_resource[read_port],
                            read_port.operation.input_port_mapping[read_port.index],
                        )
                    )

    def validate_ports(self) -> None:
        for pe in self.processing_elements:
            pe.validate_port_mapping()
        # Validate inputs and outputs of memory variables in all the memories in this
        # architecture
        memory_read_ports = set()
        memory_write_ports = set()
        for memory in self.memories:
            memory.validate_signal_types()
            for mv in memory:
                # Always collect PE reads, but only record PE-sourced write_ports
                if not isinstance(mv.write_port, MemoryOutputPort) and not isinstance(
                    mv.write_port.operation, DontCare
                ):
                    memory_write_ports.add(mv.write_port)
                memory_read_ports.update(
                    rp for rp in mv.read_ports if isinstance(rp, InputPort)
                )
        if self._direct_interconnects:
            for mv in self._direct_interconnects:
                mv = cast(MemoryVariable, mv)
                if isinstance(mv.write_port, MemoryOutputPort):
                    memory_read_ports.update(
                        rp for rp in mv.read_ports if isinstance(rp, InputPort)
                    )
                    continue
                if isinstance(mv.write_port.operation, DontCare):
                    continue
                memory_write_ports.add(mv.write_port)
                memory_read_ports.update(
                    rp for rp in mv.read_ports if isinstance(rp, InputPort)
                )

        pe_input_ports: set[InputPort] = set()
        pe_output_ports: set[OutputPort] = set()
        for pe in self.processing_elements:
            for operator in pe.processes:
                if isinstance(operator.operation, DontCare):
                    continue
                for input_port in operator.operation.inputs:
                    if input_port.signals and isinstance(
                        input_port.connected_source.operation, DontCare
                    ):
                        continue
                    pe_input_ports.add(input_port)
                for output_port in operator.operation.outputs:
                    if any(
                        not isinstance(signal.destination_operation, Sink)
                        for signal in output_port.signals
                    ):
                        pe_output_ports.add(output_port)

        # Make sure all inputs and outputs in the architecture are in use
        read_port_diff = memory_read_ports.symmetric_difference(pe_input_ports)
        write_port_diff = memory_write_ports.symmetric_difference(pe_output_ports)

        if read_port_diff:
            raise ValueError(
                "Memory read port and PE output port difference:"
                f" {[port.name for port in read_port_diff]}"
            )
        if write_port_diff:
            raise ValueError(
                "Memory read port and PE output port difference:"
                f" {[port.name for port in write_port_diff]}"
            )

    def write_component_declaration(
        self,
        f: TextIO,
        dt: _VhdlDataType,
        indent: int = 1,
        *,
        enable_pin: bool = True,
        streams=None,
    ) -> None:
        from b_asic.code_printer.vhdl import top_level  # noqa: PLC0415

        ports = top_level.port_declarations(self, dt, enable_pin, streams)
        common.component_declaration(f, self.entity_name, ports=ports, indent=indent)

    def write_signal_declarations(
        self, f: TextIO, dt: _VhdlDataType, indent: int = 1
    ) -> None:
        for pe in self.processing_elements:
            pe.write_signal_declarations(f, dt, indent)
        for mem in self.memories:
            mem.write_signal_declarations(f, dt, indent)
        common.signal_declaration(
            f,
            "schedule_cnt",
            schedule_time_type(self.schedule_time),
            "(others => '0')",
        )
        if self.memory_schedule_time != self.schedule_time:
            common.signal_declaration(
                f,
                "memory_schedule_cnt",
                schedule_time_type(self.memory_schedule_time),
                "(others => '0')",
            )
        common.blank(f)

    def write_component_instantiation(
        self,
        f: TextIO,
        dt: _VhdlDataType,
        indent: int = 1,
        enable_pin: bool = True,
        *,
        streams=None,
    ) -> None:
        from b_asic.code_printer.vhdl import top_level  # noqa: PLC0415

        ports = top_level.port_declarations(self, dt, enable_pin, streams)
        names = [port.split(" : ", 1)[0] for port in ports]
        port_mappings = [f"{name} => tb_{name}" for name in names]
        common.component_instantiation(
            f,
            f"{self.entity_name}_inst",
            self.entity_name,
            port_mappings=port_mappings,
            indent=indent,
        )

    def get_interconnects_for_memory(
        self, mem: Memory | str
    ) -> tuple[
        list[dict[tuple[Resource, int], int]], list[dict[tuple[Resource, int], int]]
    ]:
        """
        Return per-port interconnect information for a Memory.

        Parameters
        ----------
        mem : :class:`~b_asic.architecture.Memory` or str
            The memory or entity name to obtain information about.

        Returns
        -------
        list
            One dictionary per write port, mapping ``(source resource, output
            port index)`` to the number of accesses.
        list
            One dictionary per read port, mapping ``(destination resource,
            input port index)`` to the number of accesses. Resources may be
            processing elements or other memories for chained variables.
        """
        mem = cast(Memory, self._resolve_resource(mem))

        inputs, outputs = self._memory_interconnects[mem]
        return [dict(port) for port in inputs], [dict(port) for port in outputs]

    def get_interconnects_for_pe(
        self, pe: str | ProcessingElement
    ) -> tuple[
        list[dict[tuple[Resource, int], int]], list[dict[tuple[Resource, int], int]]
    ]:
        """
        Return with interconnect information for a ProcessingElement.

        The information is tuple, where each element is a lists of dictionaries.

        Parameters
        ----------
        pe : :class:`~b_asic.architecture.ProcessingElement` or str
            The processing element or entity name to get information for.

        Returns
        -------
        list
            List of dictionaries indicating the sources for each input port and the
            frequency of accesses.
        list
            List of dictionaries indicating the destinations for each output port and the
            frequency of accesses.
        """
        pe = cast(ProcessingElement, self._resolve_resource(pe))

        d_in: list[defaultdict[tuple[Resource, int], int]] = [
            defaultdict(_interconnect_dict) for _ in range(pe.input_count)
        ]
        d_out: list[defaultdict[tuple[Resource, int], int]] = [
            defaultdict(_interconnect_dict) for _ in range(pe.output_count)
        ]
        for var in pe.collection:
            var = cast(OperatorProcess, var)
            for i, input_ in enumerate(var.operation.inputs):
                for v in self._variable_input_port_to_resource[input_]:
                    d_in[var.operation.input_port_mapping[i]][v] += 1
            for i, output in enumerate(var.operation.outputs):
                for v in self._variable_outport_to_resource[output]:
                    d_out[var.operation.output_port_mapping[i]][v] += 1
        return [dict(d) for d in d_in], [dict(d) for d in d_out]

    def get_multiplexer_input_count(self, multiplexed_only: bool = False) -> int:
        """
        Return the number of multiplexer inputs in the architecture.

        This corresponds to the total number of interconnect connections, where each
        source feeding a destination input contributes one multiplexer input.

        Parameters
        ----------
        multiplexed_only : bool, default: False
            If ``True``, only destinations with fan-in greater than one are included.
            If ``False``, all connections are counted.

        Returns
        -------
        int
            Total number of multiplexer inputs (connections).
        """
        _, destination_edges = self._build_interconnect_edges()

        if multiplexed_only:
            return sum(
                len(source_set)
                for source_set in destination_edges.values()
                if len(source_set) > 1
            )

        return sum(len(source_set) for source_set in destination_edges.values())

    def resource_from_name(self, name: str) -> Resource:
        """
        Get :class:`Resource` based on name.

        Parameters
        ----------
        name : str
            Name of the resource.

        Returns
        -------
        :class:`~b_asic.architecture.Resource`
            The memory or processing element with the given entity name.
        """
        re = {p.entity_name: p for p in chain(self.memories, self.processing_elements)}
        return re[name]

    def _resolve_resource(self, resource: str | Resource) -> Resource:
        return (
            self.resource_from_name(resource) if isinstance(resource, str) else resource
        )

    def add_resource(
        self,
        resource: Resource,
    ) -> None:
        """
        Add a new :class:`Resource` to the architecture.

        Parameters
        ----------
        resource : :class:`~b_asic.architecture.Resource`
            The resource to add.
        """
        if isinstance(resource, Memory):
            self.memories.append(resource)
        elif isinstance(resource, ProcessingElement):
            self.processing_elements.append(resource)
        else:
            raise ValueError(
                "Provided resource must be a Memory or a ProcessingElement"
            )

    def remove_resource(
        self,
        resource: str | Resource,
    ) -> None:
        """
        Remove an empty :class:`Resource` from the architecture.

        Parameters
        ----------
        resource : :class:`~b_asic.architecture.Resource` or str
            The resource or the resource name to remove.
        """
        if isinstance(resource, str):
            resource = self.resource_from_name(resource)

        if resource.collection:
            raise ValueError("Resource must be empty")

        if resource in self.memories:
            self.memories.remove(cast(Memory, resource))
        elif resource in self.processing_elements:
            self.processing_elements.remove(cast(ProcessingElement, resource))
        else:
            raise ValueError("Resource not in architecture")

    def assign_resources(self, strategy: Literal["left_edge"] = "left_edge") -> None:
        """
        Assign all resources in the architecture.

        Parameters
        ----------
        strategy : str, default: "left_edge"
            The heurstic to use.

        See Also
        --------
        Memory.assign
        ProcessingElement.assign
        """
        for resource in chain(self.memories, self.processing_elements):
            resource.assign(strategy=strategy)

    def move_process(
        self,
        proc: str | Process,
        source: str | Resource,
        destination: str | Resource,
        assign: bool = False,
    ) -> None:
        """
        Move a :class:`~b_asic.process.Process` from one :class:`Resource`  to another.

        Both the resource moved from and will become unassigned after a process has been
        moved, unless *assign* is True.

        Parameters
        ----------
        proc : :class:`~b_asic.process.Process` or str
            The process (or its name) to move.
        source : :class:`~b_asic.architecture.Resource` or str
            The resource (or its entity name) to move the process from.
        destination : :class:`~b_asic.architecture.Resource` or str
            The resource (or its entity name) to move the process to.
        assign : bool, default=False
            Whether to perform assignment of the resources after moving.

        Raises
        ------
        :class:`KeyError`
            If *proc* is not present in resource *source*.
        """
        # Extract resources from name
        source = self._resolve_resource(source)
        destination = self._resolve_resource(destination)

        # Extract process from name
        if isinstance(proc, str):
            proc = source.collection.from_name(proc)
        proc = cast(Process, proc)
        # Move the process
        if proc in source:
            destination.add_process(proc, assign=assign)
            source.remove_process(proc, assign=assign)
        else:
            raise KeyError(f"{proc} not in {source.entity_name}")
        self._build_dicts()

    def _get_digraph_colors(self, colored: bool) -> dict[str, str]:
        if not colored:
            return {
                "pe": "transparent",
                "pe_cluster": "transparent",
                "memory": "transparent",
                "memory_cluster": "transparent",
                "io": "transparent",
                "io_cluster": "transparent",
                "mux": "transparent",
            }

        return {
            "pe": f"#{''.join(f'{v:0>2X}' for v in PE_COLOR)}",
            "pe_cluster": f"#{''.join(f'{v:0>2X}' for v in PE_CLUSTER_COLOR)}",
            "memory": f"#{''.join(f'{v:0>2X}' for v in MEMORY_COLOR)}",
            "memory_cluster": f"#{''.join(f'{v:0>2X}' for v in MEMORY_CLUSTER_COLOR)}",
            "io": f"#{''.join(f'{v:0>2X}' for v in IO_COLOR)}",
            "io_cluster": f"#{''.join(f'{v:0>2X}' for v in IO_CLUSTER_COLOR)}",
            "mux": f"#{''.join(f'{v:0>2X}' for v in MUX_COLOR)}",
        }

    def _add_memory_nodes(
        self,
        dg: Digraph,
        colors: dict[str, str],
        fontname: str,
        cluster: bool,
        orientation: Literal["horizontal", "vertical"],
    ) -> None:
        if not self._memories:
            return

        if cluster:
            with dg.subgraph(name="cluster_memories") as c:
                for mem in self._memories:
                    c.node(
                        mem.entity_name,
                        mem._struct_def(orientation),
                        style="filled",
                        fillcolor=colors["memory"],
                        fontname=fontname,
                    )
                label = "Memory" if len(self._memories) <= 1 else "Memories"
                c.attr(label=label, bgcolor=colors["memory_cluster"], fontname=fontname)
        else:
            for mem in self._memories:
                dg.node(
                    mem.entity_name,
                    mem._struct_def(orientation),
                    style="filled",
                    fillcolor=colors["memory"],
                    fontname=fontname,
                )

    def _add_pe_nodes(
        self,
        dg: Digraph,
        colors: dict[str, str],
        fontname: str,
        cluster: bool,
        io_cluster: bool,
        orientation: Literal["horizontal", "vertical"],
    ) -> None:
        if cluster:
            # Add non-IO processing elements
            with dg.subgraph(name="cluster_pes") as c:
                for pe in self._processing_elements:
                    if pe._type_name not in ("in", "out"):
                        c.node(
                            pe.entity_name,
                            pe._struct_def(orientation),
                            style="filled",
                            fillcolor=colors["pe"],
                            fontname=fontname,
                        )
                label = (
                    "Processing element"
                    if len(self._processing_elements) <= 1
                    else "Processing Elements"
                )
                c.attr(label=label, bgcolor=colors["pe_cluster"], fontname=fontname)

            # Add I/O processing elements
            if io_cluster:
                in_pes = [
                    pe for pe in self._processing_elements if pe._type_name == "in"
                ]
                out_pes = [
                    pe for pe in self._processing_elements if pe._type_name == "out"
                ]
                if in_pes:
                    with dg.subgraph(name="cluster_io_in") as c:
                        for pe in in_pes:
                            c.node(
                                pe.entity_name,
                                pe._struct_def(orientation),
                                style="filled",
                                fillcolor=colors["io"],
                                fontname=fontname,
                            )
                        c.attr(
                            label="Inputs",
                            bgcolor=colors["io_cluster"],
                            fontname=fontname,
                        )
                if out_pes:
                    with dg.subgraph(name="cluster_io_out") as c:
                        for pe in out_pes:
                            c.node(
                                pe.entity_name,
                                pe._struct_def(orientation),
                                style="filled",
                                fillcolor=colors["io"],
                                fontname=fontname,
                            )
                        c.attr(
                            label="Outputs",
                            bgcolor=colors["io_cluster"],
                            fontname=fontname,
                        )
            else:
                for pe in self._processing_elements:
                    if pe._type_name in ("in", "out"):
                        dg.node(
                            pe.entity_name,
                            pe._struct_def(orientation),
                            style="filled",
                            fillcolor=colors["io"],
                            fontname=fontname,
                        )
        else:
            for pe in self._processing_elements:
                dg.node(
                    pe.entity_name,
                    pe._struct_def(orientation),
                    style="filled",
                    fillcolor=colors["pe"],
                    fontname=fontname,
                )

    def _build_interconnect_edges(
        self,
    ) -> tuple[defaultdict[str, set[tuple[str, str]]], defaultdict[str, set[str]]]:
        edges: defaultdict[str, set[tuple[str, str]]] = defaultdict(set)
        destination_edges: defaultdict[str, set[str]] = defaultdict(set)

        for pe in self._processing_elements:
            inputs, outputs = self.get_interconnects_for_pe(pe)
            for i, inp in enumerate(inputs):
                for (source, port), cnt in inp.items():
                    source_str = f"{source.entity_name}:out{port}"
                    destination_str = f"{pe.entity_name}:in{i}"
                    edges[source_str].add((destination_str, f"{cnt}"))
                    destination_edges[destination_str].add(source_str)

            for o, output in enumerate(outputs):
                for (destination, port), cnt in output.items():
                    source_str = f"{pe.entity_name}:out{o}"
                    destination_str = f"{destination.entity_name}:in{port}"
                    edges[source_str].add((destination_str, f"{cnt}"))
                    destination_edges[destination_str].add(source_str)

        # Add memory-to-memory edges using the assigned read and write ports.
        for dst_mem in self._memories:
            inputs, _ = self.get_interconnects_for_memory(dst_mem)
            for write_port, sources in enumerate(inputs):
                for (source, read_port), count in sources.items():
                    if isinstance(source, Memory):
                        source_str = f"{source.entity_name}:out{read_port}"
                        destination_str = f"{dst_mem.entity_name}:in{write_port}"
                        edges[source_str].add((destination_str, str(count)))
                        destination_edges[destination_str].add(source_str)

        return edges, destination_edges

    def _create_multiplexer_node(
        self,
        dg: Digraph,
        destination_str: str,
        source_list: list[str],
        mux_color: str,
        fontname: str,
        orientation: Literal["horizontal", "vertical"],
        mux_label: bool = True,
    ) -> None:
        n_inputs = len(source_list)
        name = f"{destination_str.replace(':', '_')}_mux"
        ret = '<<TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">'
        if orientation == "horizontal":
            for i in range(n_inputs):
                ret += f'<TR><TD PORT="{i}">{i}</TD>'
                if i == 0:
                    if mux_label:
                        ret += (
                            f'<TD ROWSPAN="{n_inputs}" PORT="{name}"><B>{name}</B></TD>'
                        )
                    ret += f'<TD ROWSPAN="{n_inputs}" PORT="out">0</TD>'
                ret += "</TR>"
        else:
            ret += "<TR>"
            for i in range(n_inputs):
                ret += f'<TD PORT="{i}">{i}</TD>'
            ret += "</TR>"
            if mux_label:
                ret += f'<TR><TD COLSPAN="{n_inputs}" PORT="{name}"><B>{name}</B></TD></TR>'
            ret += "<TR>"
            ret += f'<TD COLSPAN="{n_inputs}" PORT="out">0</TD>'
            ret += "</TR>"
        ret += "</TABLE>>"
        dg.node(
            name,
            ret,
            style="filled",
            fillcolor=mux_color,
            fontname=fontname,
        )
        out_port = "e" if orientation == "horizontal" else "s"
        in_port = "w" if orientation == "horizontal" else "n"
        dg.edge(f"{name}:out:{out_port}", f"{destination_str}:{in_port}", weight="100")

    def _add_multiplexers(
        self,
        dg: Digraph,
        destination_list: dict[str, list[str]],
        mux_color: str,
        fontname: str,
        orientation: Literal["horizontal", "vertical"],
        mux_label: bool = True,
    ) -> None:
        for destination_str, source_list in destination_list.items():
            if len(source_list) > 1:
                self._create_multiplexer_node(
                    dg,
                    destination_str,
                    source_list,
                    mux_color,
                    fontname,
                    orientation,
                    mux_label,
                )

    def _add_digraph_edges(
        self,
        dg: Digraph,
        edges: defaultdict[str, set[tuple[str, str]]],
        destination_list: dict[str, list[str]],
        branch_node: bool,
        multiplexers: bool,
        fontname: str,
        wire_labels: bool = False,
        orientation: Literal["horizontal", "vertical"] = "horizontal",
        show_edge_counts: bool = False,
    ) -> None:
        out_port = "e" if orientation == "horizontal" else "s"
        in_port = "w" if orientation == "horizontal" else "n"
        pe_names = {
            pe.entity_name
            for pe in self._processing_elements
            if pe._type_name not in ("in", "out")
        } | {mem.entity_name for mem in self._memories}
        destination_indices = {
            dest: {src: i for i, src in enumerate(sources)}
            for dest, sources in destination_list.items()
        }
        entity_output_count = {
            resource.entity_name: resource.output_count
            for resource in (*self._processing_elements, *self._memories)
        }
        wire_label_counter = 0

        for src_str, destination_counts in edges.items():
            original_src_str = src_str
            src_entity = src_str.split(":")[0]
            use_wire_label = wire_labels and src_entity in pe_names

            if use_wire_label:
                if entity_output_count[src_entity] == 1:
                    wire_name = src_entity
                else:
                    entity, port = original_src_str.split(":")
                    wire_name = f"{entity}_{port.removeprefix('out')}"

                # One outgoing stub at the PE output port
                out_stub = f"_wl_out_{wire_label_counter}"
                wire_label_counter += 1
                dg.node(out_stub, wire_name, shape="plain", fontname=fontname)
                dg.edge(
                    f"{original_src_str}:{out_port}",
                    out_stub,
                    arrowhead="none",
                    fontname=fontname,
                )

                # One incoming stub per destination
                for destination_str, cnt_str in destination_counts:
                    dest = destination_str
                    if multiplexers and len(destination_list[destination_str]) > 1:
                        idx = destination_indices[destination_str][original_src_str]
                        dest = f"{destination_str.replace(':', '_')}_mux:{idx}"
                    in_stub = f"_wl_in_{wire_label_counter}"
                    wire_label_counter += 1
                    dg.node(in_stub, wire_name, shape="plain", fontname=fontname)
                    dg.edge(
                        f"{in_stub}:{out_port}",
                        f"{dest}:{in_port}",
                        **({"label": cnt_str} if show_edge_counts else {}),
                        fontname=fontname,
                        weight="10",
                    )
            else:
                using_branch = False
                if len(destination_counts) > 1 and branch_node:
                    branch = f"{src_str}_branch".replace(":", "")
                    dg.node(branch, shape="point")
                    dg.edge(
                        f"{src_str}:{out_port}",
                        branch,
                        arrowhead="none",
                        fontname=fontname,
                        weight="10",
                    )
                    src_str = branch
                    using_branch = True

                for destination_str, cnt_str in destination_counts:
                    dest = destination_str
                    if multiplexers and len(destination_list[destination_str]) > 1:
                        idx = destination_indices[destination_str][original_src_str]
                        dest = f"{destination_str.replace(':', '_')}_mux:{idx}"
                    src_edge = src_str if using_branch else f"{src_str}:{out_port}"
                    dg.edge(
                        src_edge,
                        f"{dest}:{in_port}",
                        **({"label": cnt_str} if show_edge_counts else {}),
                        fontname=fontname,
                        weight="10",
                    )

    def show(
        self,
        fmt: str | None = None,
        branch_node: bool = True,
        cluster: bool = True,
        splines: Literal["spline", "line", "ortho", "polyline", "curved"] = "spline",
        io_cluster: bool = True,
        multiplexers: bool = True,
        colored: bool = True,
        engine: str = "dot",
        ranksep: float = 0.5,
        nodesep: float = 0.25,
        wire_labels: bool = True,
        orientation: Literal["horizontal", "vertical"] = "horizontal",
        mux_label: bool = True,
        fontname: str = DEFAULT_FONT_FAMILY,
        fontsize: int = 14,
        size: tuple[float, float] | None = None,
        show_edge_counts: bool = False,
    ) -> None:
        """
        Display a visual representation of the Architecture using the default system viewer.

        Parameters
        ----------
        fmt : str, optional
            File format of the generated graph. Output formats can be found at
            https://www.graphviz.org/doc/info/output.html
            Most common are "pdf", "eps", "png", and "svg". Default is None which
            leads to PDF.
        branch_node : bool, default: True
            Whether to create a branch node for outputs with fan-out of two or higher.
        cluster : bool, default: True
            Whether to draw memories and PEs in separate clusters.
        splines : {"spline", "line", "ortho", "polyline", "curved"}, default: "spline"
            Spline style, see https://graphviz.org/docs/attrs/splines/ for more info.
        io_cluster : bool, default: True
            Whether Inputs and Outputs are drawn inside an IO cluster. Only relevant
            if *cluster* is True.
        multiplexers : bool, default: True
            Whether input multiplexers are included.
        colored : bool, default: True
            Whether to color the nodes.
        engine : str, default: "dot"
            Graphviz engine to use. See https://graphviz.org/docs/layouts/ for more info.
        ranksep : float, default: 0.5
            Horizontal distance (in inches) between ranks, e.g. between the memory
            column and the PE column.
        nodesep : float, default: 0.25
            Vertical distance (in inches) between nodes on the same rank.
        wire_labels : bool, default: True
            When True, PE output connections are shown as small named stubs at the
            destination instead of routed arrows, reducing visual clutter from
            feedback paths.
        orientation : {"horizontal", "vertical"}, default: "horizontal"
            Rendering orientation of the graph.
        mux_label : bool, default: True
            Whether to include labels on the multiplexer nodes.
        fontname : str, optional
            Font to use for node labels. Defaults to
            ``b_asic._preferences.DEFAULT_FONT_FAMILY``.
        fontsize : int, default: 14
            Font size to use for node labels.
        size : (float, float), optional
            Maximum drawing size in inches as ``(width, height)``.
        show_edge_counts : bool, default: False
            Whether to display the number of times each connection is accessed
            as a label on the edge.
        """
        dg = self._digraph(
            branch_node=branch_node,
            cluster=cluster,
            splines=splines,
            io_cluster=io_cluster,
            multiplexers=multiplexers,
            colored=colored,
            engine=engine,
            ranksep=ranksep,
            nodesep=nodesep,
            wire_labels=wire_labels,
            orientation=orientation,
            mux_label=mux_label,
            fontname=fontname,
            fontsize=fontsize,
            size=size,
            show_edge_counts=show_edge_counts,
        )
        if fmt is not None:
            dg.format = fmt
        dg.view()

    def _digraph(
        self,
        branch_node: bool = True,
        cluster: bool = True,
        splines: Literal["spline", "line", "ortho", "polyline", "curved"] = "spline",
        io_cluster: bool = True,
        multiplexers: bool = True,
        colored: bool = True,
        fontname: str = DEFAULT_FONT_FAMILY,
        fontsize: int = 14,
        engine: str = "dot",
        ranksep: float = 0.5,
        nodesep: float = 0.25,
        wire_labels: bool = True,
        orientation: Literal["horizontal", "vertical"] = "horizontal",
        mux_label: bool = True,
        size: tuple[float, float] | None = None,
        show_edge_counts: bool = False,
    ) -> Digraph:
        """
        Return a Digraph of the architecture.

        Can be directly displayed in IPython.

        Parameters
        ----------
        branch_node : bool, default: True
            Whether to create a branch node for outputs with fan-out of two or higher.
        cluster : bool, default: True
            Whether to draw memories and PEs in separate clusters.
        splines : {"spline", "line", "ortho", "polyline", "curved"}, default: "spline"
            Spline style, see https://graphviz.org/docs/attrs/splines/ for more info.
        io_cluster : bool, default: True
            Whether Inputs and Outputs are drawn inside an IO cluster. Only relevant
            if *cluster* is True.
        multiplexers : bool, default: True
            Whether input multiplexers are included.
        colored : bool, default: True
            Whether to color the nodes.
        fontname : str, optional
            Font to use. Defaults to ``b_asic._preferences.DEFAULT_FONT_FAMILY``.
        fontsize : int, default: 14
            Font size to use.
        engine : str, default: "dot"
            Graphviz engine to use. See https://graphviz.org/docs/layouts/ for more info.
        ranksep : float, default: 0.5
            Horizontal distance (in inches) between ranks, e.g. between the memory
            column and the PE column.
        nodesep : float, default: 0.25
            Vertical distance (in inches) between nodes on the same rank.
        wire_labels : bool, default: True
            When True, PE output connections are shown as small named stubs at the
            destination instead of routed arrows, reducing visual clutter from
            feedback paths.
        orientation : {"horizontal", "vertical"}, default: "horizontal"
            Overall orientation of the graph.
        mux_label : bool, default: True
            Whether to include labels on the multiplexer nodes.
        size : (float, float), optional
            Maximum drawing size in inches as ``(width, height)``.
        show_edge_counts : bool, default: False
            Whether to display the number of times each connection is accessed
            as a label on the edge.

        Returns
        -------
        Digraph
            Digraph of the rendered architecture.
        """
        dg = Digraph(node_attr={"shape": "box"}, engine=engine)
        graph_attrs: dict[str, str] = {
            "splines": splines,
            "rankdir": "LR" if orientation == "horizontal" else "TB",
            "ranksep": str(ranksep),
            "nodesep": str(nodesep),
            "fontname": fontname,
            "fontsize": str(fontsize),
        }
        if size is not None:
            graph_attrs["size"] = f"{size[0]},{size[1]}"
        dg.attr(**graph_attrs)
        dg.attr("node", fontname=fontname, fontsize=str(fontsize))

        colors = self._get_digraph_colors(colored)

        # Add PE and memory nodes
        self._add_memory_nodes(dg, colors, fontname, cluster, orientation)
        self._add_pe_nodes(dg, colors, fontname, cluster, io_cluster, orientation)

        # Build and add interconnect edges
        edges, destination_edges = self._build_interconnect_edges()
        # Sort each mux's source list so ports are ordered by upstream position,
        # which avoids edge crossings in the left-to-right layout.
        pe_rank = {pe.entity_name: i for i, pe in enumerate(self._processing_elements)}
        mem_rank = {
            mem.entity_name: len(self._processing_elements) + i
            for i, mem in enumerate(self._memories)
        }
        combined_rank = {**pe_rank, **mem_rank}
        destination_list = {
            k: sorted(v, key=lambda s: combined_rank.get(s.split(":")[0], 0))
            for k, v in destination_edges.items()
        }

        # Add muxes if needed and draw edges from mux to destinations
        if multiplexers:
            self._add_multiplexers(
                dg, destination_list, colors["mux"], fontname, orientation, mux_label
            )

        self._add_digraph_edges(
            dg,
            edges,
            destination_list,
            branch_node,
            multiplexers,
            fontname,
            wire_labels,
            orientation,
            show_edge_counts,
        )

        return dg

    @property
    def memories(self) -> list[Memory]:
        return self._memories

    @property
    def processing_elements(self) -> list[ProcessingElement]:
        return self._processing_elements

    @property
    def direct_interconnects(self) -> ProcessCollection | None:
        return self._direct_interconnects

    @property
    def schedule_time(self) -> int:
        # doc-string inherited
        return self._schedule_time
