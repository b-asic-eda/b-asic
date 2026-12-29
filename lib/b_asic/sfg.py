"""
B-ASIC Signal Flow Graph Module.

Contains the signal flow graph operation.
"""

import inspect
import itertools
import math
import re
import warnings
from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Iterator, Mapping, MutableSet, Sequence
from copy import copy, deepcopy
from fractions import Fraction
from io import StringIO
from os import PathLike
from pathlib import Path
from queue import PriorityQueue
from typing import TYPE_CHECKING, Any, Literal, Union, cast

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import numpy.typing as npt
from graphviz import Digraph, escape
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator

from b_asic._checkpoint import Checkpoint as _Checkpoint
from b_asic._checkpoint import write_file
from b_asic._preferences import (
    DEFAULT_FONT_FAMILY,
    IO_CLUSTER_COLOR,
    MEMORY_CLUSTER_COLOR,
    PE_CLUSTER_COLOR,
    _with_default_plot_font,
)
from b_asic._subexpressions import _SumTerm
from b_asic.data_type import DataType
from b_asic.graph_component import GraphComponent
from b_asic.operation import (
    AbstractOperation,
    MutableDelayMap,
    MutableResultMap,
    Operation,
    ResultKey,
)
from b_asic.port import InputPort, OutputPort, Port, SignalSourceProvider
from b_asic.signal import Signal
from b_asic.signal_type import SignalType
from b_asic.special_operations import Compression, Delay, Expansion, Input, Output
from b_asic.state_space import StateSpace
from b_asic.types import GraphID, GraphIDNumber, LoopElement, Name, Num, TypeName

if TYPE_CHECKING:
    from b_asic.multirate import RateNormalization
    from b_asic.rewrites import RewriteMatch, RewriteRule
    from b_asic.simulation import Simulation
    from b_asic.symbolic import CoefficientPolicy, SymbolicSFG
    from b_asic.utility_operations import Probe

DelayQueue = list[tuple[str, ResultKey, OutputPort]]
OpSpecifier = GraphID | type[Operation] | Operation
OpInstanceSpecifier = GraphID | Operation


_OPERATION_SHAPE: defaultdict[TypeName, str] = defaultdict(lambda: "ellipse")
_OPERATION_SHAPE.update(
    {
        Input.type_name(): "cds",
        Output.type_name(): "cds",
        Delay.type_name(): "square",
    }
)


class GraphIDGenerator:
    """Generates Graph IDs for objects."""

    _next_id_number: defaultdict[TypeName, GraphIDNumber]

    def __init__(self, id_number_offset: GraphIDNumber = GraphIDNumber(0)) -> None:
        """Construct a GraphIDGenerator."""
        self._next_id_number = defaultdict(lambda: id_number_offset)

    def __getstate__(self) -> dict:
        return {
            "id_number_offset": self.id_number_offset,
            "next_id_numbers": dict(self._next_id_number),
        }

    def __setstate__(self, state: dict) -> None:
        offset = state["id_number_offset"]
        self._next_id_number = defaultdict(lambda: offset, state["next_id_numbers"])

    def next_id(self, type_name: TypeName, used_ids: MutableSet = set()) -> GraphID:  # noqa: B006
        """Get the next graph id for a certain graph id type."""
        new_id = type_name + str(self._next_id_number[type_name])
        while new_id in used_ids:
            self._next_id_number[type_name] += 1
            new_id = type_name + str(self._next_id_number[type_name])
        used_ids.add(GraphID(new_id))
        return GraphID(new_id)

    @property
    def id_number_offset(self) -> GraphIDNumber:
        """Get the graph id number offset of this generator."""
        return GraphIDNumber(self._next_id_number.default_factory())  # pylint: disable=not-callable


class SFG(AbstractOperation, _Checkpoint):
    """
    Construct an SFG given its inputs and outputs.

    Contains a set of connected operations, forming a new operation.
    Used as a base for simulation, scheduling, etc.

    Inputs/outputs may be specified using either Input/Output operations
    directly with the *inputs*/*outputs* parameters, or using signals with the
    *input_signals*/*output_signals parameters*. If signals are used, the
    corresponding Input/Output operations will be created automatically.

    The *id_number_offset* parameter specifies what number graph IDs will be
    offset by for each new graph component type. IDs start at 1 by default,
    so the default offset of 0 will result in IDs like "c1", "c2", etc.
    while an offset of 3 will result in "c4", "c5", etc.

    Parameters
    ----------
    inputs : :class:`~b_asic.special_operations.Input` or sequence of Input, optional

    outputs : :class:`~b_asic.special_operations.Output` or sequence of Output, optional

    input_signals : array of :class:`~b_asic.signal.Signal`, optional

    output_signals : array of :class:`~b_asic.signal.Signal`, optional

    id_number_offset : :data:`~b_asic.types.GraphIDNumber`, optional

    name : :data:`~b_asic.types.Name`, optional

    input_sources :
    probes : Probe or sequence of Probe, optional
        Additional observation roots, including probes disconnected from the
        input/output interface. Probes on connected branches are found automatically.
    """

    _components_by_id: dict[GraphID, GraphComponent]
    _components_by_name: defaultdict[Name, list[GraphComponent]]
    _components_dfs_order: list[GraphComponent]
    _operations_dfs_order: list[Operation]
    _operations_topological_order: list[Operation]
    _graph_id_generator: GraphIDGenerator
    _input_operations: list[Input]
    _output_operations: list[Output]
    _original_components_to_new: dict[GraphComponent, GraphComponent]
    _original_input_signals_to_indices: dict[Signal, int]
    _original_output_signals_to_indices: dict[Signal, int]
    _precedence_list: list[list[OutputPort]]
    _used_ids: set[GraphID]
    _folding_types: dict[Port, SignalType] | None = None

    _extension = ".bsfg"

    def export(self, path: str | PathLike[str]) -> None:
        """Write an editable Python script, including editor positions if known."""
        from b_asic.save_load_structure import sfg_to_python  # noqa: PLC0415

        positions = self._layout.get("positions")
        suffix = f"positions = {positions!r}" if positions else None
        write_file(Path(path), sfg_to_python(self, suffix=suffix))

    def __init__(
        self,
        inputs: Input | Sequence[Input] | None = None,
        outputs: Output | Sequence[Output] | None = None,
        input_signals: Sequence[Signal] | None = None,
        output_signals: Sequence[Signal] | None = None,
        id_number_offset: GraphIDNumber = GraphIDNumber(0),
        name: Name = Name(""),
        input_sources: Sequence[SignalSourceProvider | None] | None = None,
        probes: "Probe | Sequence[Probe] | None" = None,
        *,
        _take_ownership: bool = False,
    ) -> None:
        if isinstance(inputs, Input):
            inputs = [inputs]
        if isinstance(outputs, Output):
            outputs = [outputs]

        input_signal_count = 0 if input_signals is None else len(input_signals)
        input_operation_count = 0 if inputs is None else len(inputs)
        output_signal_count = 0 if output_signals is None else len(output_signals)
        output_operation_count = 0 if outputs is None else len(outputs)
        super().__init__(
            input_count=input_signal_count + input_operation_count,
            output_count=output_signal_count + output_operation_count,
            name=name,
            input_sources=input_sources,
        )

        self._layout: dict = {}
        self._components_by_id = {}
        self._used_ids = set()
        self._components_by_name = defaultdict(list)
        self._components_dfs_order = []
        self._operations_dfs_order = []
        self._operations_topological_order = []
        self._graph_id_generator = GraphIDGenerator(GraphIDNumber(id_number_offset))
        self._input_operations = []
        self._output_operations = []
        self._original_components_to_new = {}
        self._original_input_signals_to_indices = {}
        self._original_output_signals_to_indices = {}
        self._precedence_list = []

        if _take_ownership:
            # Generators can hand over a fresh, fully connected graph. Index
            # it in place instead of constructing a second copy of every node.
            if (
                input_signals is not None
                or output_signals is not None
                or probes is not None
            ):
                raise ValueError("Taking ownership requires operation interfaces only")
            self._input_operations = list(inputs) if inputs is not None else []
            self._output_operations = list(outputs) if outputs is not None else []
            self._refresh_components()
            self._finalize_construction()
            return

        # Setup input signals.
        if input_signals is not None:
            for input_index, signal in enumerate(input_signals):
                if signal in self._original_components_to_new:
                    raise ValueError(f"Duplicate input signal {signal!r} in SFG")
                new_input_op = cast(
                    Input, self._add_component_unconnected_copy(Input())
                )
                new_signal = cast(Signal, self._add_component_unconnected_copy(signal))
                new_signal.set_source(new_input_op.output(0))
                self._input_operations.append(new_input_op)
                self._original_input_signals_to_indices[signal] = input_index

        # Setup input operations, starting from indices after input signals.
        if inputs is not None:
            for input_index, input_op in enumerate(inputs, input_signal_count):
                if input_op in self._original_components_to_new:
                    raise ValueError(f"Duplicate input operation {input_op!r} in SFG")
                new_input_op = cast(
                    Input, self._add_component_unconnected_copy(input_op)
                )
                for signal in input_op.output(0).signals:
                    if signal in self._original_components_to_new:
                        raise ValueError(
                            "Duplicate input signals connected to input ports"
                            " supplied to SFG constructor."
                        )
                    new_signal = cast(
                        Signal, self._add_component_unconnected_copy(signal)
                    )
                    new_signal.set_source(new_input_op.output(0))
                    self._original_input_signals_to_indices[signal] = input_index

                self._input_operations.append(new_input_op)

        # Setup output signals.
        if output_signals is not None:
            for output_index, signal in enumerate(output_signals):
                new_output_op = cast(
                    Output, self._add_component_unconnected_copy(Output())
                )
                if signal in self._original_components_to_new:
                    # Signal was already added when setting up inputs.
                    new_signal = cast(Signal, self._original_components_to_new[signal])
                    new_signal.set_destination(new_output_op.input(0))
                else:
                    # New signal has to be created.
                    new_signal = cast(
                        Signal, self._add_component_unconnected_copy(signal)
                    )
                    new_signal.set_destination(new_output_op.input(0))

                self._output_operations.append(new_output_op)
                self._original_output_signals_to_indices[signal] = output_index

        # Setup output operations, starting from indices after output signals.
        if outputs is not None:
            for output_index, output_op in enumerate(outputs, output_signal_count):
                if output_op in self._original_components_to_new:
                    raise ValueError(f"Duplicate output operation {output_op!r} in SFG")

                new_output_op = cast(
                    Output, self._add_component_unconnected_copy(output_op)
                )
                for signal in output_op.input(0).signals:
                    if signal in self._original_components_to_new:
                        # Signal was already added when setting up inputs.
                        new_signal = cast(
                            Signal, self._original_components_to_new[signal]
                        )
                    else:
                        # New signal has to be created.
                        new_signal = cast(
                            Signal,
                            self._add_component_unconnected_copy(signal),
                        )

                    new_signal.set_destination(new_output_op.input(0))
                    self._original_output_signals_to_indices[signal] = output_index

                self._output_operations.append(new_output_op)

        output_operations_set = set(self._output_operations)

        # Search the graph inwards from each input signal.
        for (
            signal,
            input_index,
        ) in self._original_input_signals_to_indices.items():
            # Check if already added destination.
            new_signal = cast(Signal, self._original_components_to_new[signal])
            if new_signal.destination is None:
                if signal.destination is None:
                    raise ValueError(
                        f"Input signal #{input_index} is missing destination in SFG"
                    )
                if signal.destination.operation not in self._original_components_to_new:
                    self._add_operation_connected_tree_copy(
                        signal.destination.operation
                    )
            elif new_signal.destination.operation in output_operations_set:
                # Add directly connected input to output to ordered list.
                source = cast(OutputPort, new_signal.source)
                self._components_dfs_order.extend(
                    [
                        source.operation,
                        new_signal,
                        new_signal.destination.operation,
                    ]
                )
                for operation in (source.operation, new_signal.destination.operation):
                    if operation not in self._operations_dfs_order:
                        self._operations_dfs_order.append(operation)

        # Search the graph inwards from each output signal.
        for (
            signal,
            output_index,
        ) in self._original_output_signals_to_indices.items():
            # Check if already added source.
            new_signal = cast(Signal, self._original_components_to_new[signal])

            if new_signal.source is None:
                if signal.source is None:
                    raise ValueError(
                        f"Output signal #{output_index} is missing source in SFG"
                    )
                if signal.source.operation not in self._original_components_to_new:
                    self._add_operation_connected_tree_copy(signal.source.operation)

        if len(self._original_output_signals_to_indices) != (
            output_operation_count + output_signal_count
        ):
            raise ValueError(
                "At least one output operation is not connected!, Tips: Check for output ports that are connected to the same signal"
            )

        if probes is not None:
            from b_asic.utility_operations import Probe  # noqa: PLC0415

            if isinstance(probes, Probe):
                probes = [probes]
            for probe in probes:
                if not isinstance(probe, Probe):
                    raise TypeError("probes must contain Probe operations")
                if probe not in self._original_components_to_new:
                    self._add_operation_connected_tree_copy(probe)

        self._finalize_construction()

    def _finalize_construction(self) -> None:
        for operation in self.operations:
            operation._signal_type_parent = self
        self.validate_signal_types()

    def _signal_type_constraints(self):
        constraints = []
        for port, operation in zip(self.inputs, self.input_operations, strict=True):
            constraints.append(((port, operation.output(0)), set(SignalType)))
        for port, operation in zip(self.outputs, self.output_operations, strict=True):
            constraints.append(((port, operation.input(0)), set(SignalType)))
        # Also visit internal components disconnected from the external ports.
        for operation in self.operations:
            constraints.extend(
                ((port,), set(SignalType))
                for port in (*operation.inputs, *operation.outputs)
            )
        return constraints

    def validate_signal_types(self) -> dict[Port, SignalType]:
        """
        Resolve logical port types; raise TypeError on incompatible connections.

        Includes nested graph interfaces and feedback. Unconstrained data paths
        default to the algorithm type. Returns a mapping of ports to types.
        """
        from b_asic.signal_type import _resolve_signal_types  # noqa: PLC0415

        return _resolve_signal_types([self])

    @property
    def expression(self) -> str:
        """Get the full (recursively evaluated) expressions defining the SFG."""
        expressions = [output_op.expression for output_op in self._output_operations]
        expressions.extend(
            [delay_op.expression for delay_op in self.find_by_type(Delay)]
        )
        return "\n".join(expressions)

    def __str__(self) -> str:
        """Return a string representation of this SFG."""
        string_io = StringIO()
        string_io.write(super()._graph_str() + "\n")
        string_io.write("Internal Operations:\n")
        line = "-" * 100 + "\n"
        string_io.write(line)

        try:
            operations = self.get_operations_topological_order()
        except RuntimeError:
            # Schedule graphs can have their delays removed and retain cycles.
            operations = self.operations
        for operation in operations:
            string_io.write(f"{operation._graph_str()}\n")

        string_io.write(line)

        return string_io.getvalue()

    def __call__(
        self, *src: SignalSourceProvider | None, name: Name | None = None
    ) -> "SFG":
        """
        Return a copy with optional new input sources and name.
        """
        result = SFG(
            inputs=self._input_operations,
            outputs=self._output_operations,
            id_number_offset=self.id_number_offset,
            name=self.name if name is None else Name(name),
            input_sources=src or None,
        )
        self._copy_sink_roots_to(result)
        self._copy_dontcare_roots_to(result)
        result._layout = deepcopy(self._layout)
        return result

    def _copy_sink_roots_to(self, result: "SFG") -> None:
        """Retain sink and probe branches disconnected from the graph interface."""
        from b_asic.utility_operations import Probe, Sink  # noqa: PLC0415

        for operation in self.operations:
            terminal = isinstance(operation, (Sink, Probe)) and (
                operation.input(0).connected_source is not None
            )
            # A nested observation can retain an otherwise disconnected graph.
            # Detached interfaces during flattening must not restore that SFG.
            observed_graph = (
                isinstance(operation, SFG)
                and operation.has_probes
                and any(
                    port.signals for port in (*operation.inputs, *operation.outputs)
                )
                and all(port.connected_source is not None for port in operation.inputs)
            )
            if (
                terminal or observed_graph
            ) and operation not in result._original_components_to_new:
                result._add_operation_connected_tree_copy(operation)

    def _copy_dontcare_roots_to(self, result: "SFG") -> None:
        """Retain DontCare-fed branches disconnected from the interface."""
        from b_asic.utility_operations import DontCare  # noqa: PLC0415

        for operation in self.operations:
            if (
                isinstance(operation, DontCare)
                and operation.output(0).signals
                and operation not in result._original_components_to_new
            ):
                result._add_operation_connected_tree_copy(operation)

    @classmethod
    def type_name(cls) -> TypeName:
        # doc-string inherited.
        return TypeName("sfg")

    def evaluate(self, *args, data_type=None) -> Num | list[Num] | None:
        result = self.evaluate_outputs(args)
        n = len(result)
        res = None if n == 0 else result[0] if n == 1 else result
        return self._cast_to_data_type(res, data_type)

    def evaluate_output(
        self,
        index: int,
        input_values: Sequence[Num],
        results: MutableResultMap | None = None,
        delays: MutableDelayMap | None = None,
        prefix: str = "",
        data_type: DataType | None = None,
    ) -> Num:
        # doc-string inherited
        if index < 0 or index >= self.output_count:
            raise IndexError(
                "Output index out of range (expected"
                f" 0-{self.output_count - 1}, got {index})"
            )
        return self._evaluate_output_indices(
            (index,), input_values, results, delays, prefix
        )[0]

    def evaluate_outputs(
        self,
        input_values: Sequence[Num],
        results: MutableResultMap | None = None,
        delays: MutableDelayMap | None = None,
        prefix: str = "",
    ) -> Sequence[Num]:
        """Evaluate all outputs in one iteration, sharing intermediate results."""
        if not self.output_count:
            return []
        return self._evaluate_output_indices(
            range(self.output_count), input_values, results, delays, prefix
        )

    def _evaluate_output_indices(
        self,
        indices: Sequence[int],
        input_values: Sequence[Num],
        results: MutableResultMap | None,
        delays: MutableDelayMap | None,
        prefix: str,
    ) -> list[Num]:
        if len(input_values) != self.input_count:
            raise ValueError(
                "Wrong number of inputs supplied to SFG for evaluation"
                f" (expected {self.input_count}, got {len(input_values)})"
            )
        if results is None:
            results = {}
        if delays is None:
            delays = {}

        # Set the values of our input operations to the given input values.
        for op, arg in zip(
            self._input_operations,
            input_values,
            strict=True,
        ):
            op.value = arg

        deferred_delays = []
        values = [
            self._evaluate_source(
                self._output_operations[index].input(0).signals[0].source,
                results,
                delays,
                prefix,
                deferred_delays,
            )
            for index in indices
        ]
        # Observe before advancing delay states, using the same cached values
        # as ordinary outputs. Probes may be the only consumers of a branch.
        from b_asic.utility_operations import Probe  # noqa: PLC0415

        for probe in self.find_by_type(Probe):
            key_base = f"{prefix}.{probe.graph_id}" if prefix else probe.graph_id
            results[probe.key(0, key_base)] = self._evaluate_source(
                probe.input(0).connected_source,
                results,
                delays,
                prefix,
                deferred_delays,
            )
        while deferred_delays:
            new_deferred_delays = []
            for key_base, key, src in deferred_delays:
                self._do_evaluate_source(
                    key_base,
                    key,
                    src,
                    results,
                    delays,
                    prefix,
                    new_deferred_delays,
                )
            deferred_delays = new_deferred_delays
        for index, value in zip(indices, values, strict=True):
            results[self.key(index, prefix)] = value
        return values

    def connect_external_signals_to_components(self) -> bool:
        """
        Connect external signals directly to the internal operations.

        On success, this SFG is disconnected from its parent and is no longer
        valid. Return True on success and False otherwise.
        """
        if len(self.inputs) != len(self.input_operations):
            raise IndexError(
                f"Number of inputs ({len(self.inputs)}) does not match the"
                f" number of input_operations ({len(self.input_operations)})"
                " in SFG."
            )
        if len(self.outputs) != len(self.output_operations):
            raise IndexError(
                f"Number of outputs ({len(self.outputs)}) does not match the"
                f" number of output_operations ({len(self.output_operations)})"
                " in SFG."
            )
        if len(self.input_signals) == 0:
            return False
        if len(self.output_signals) == 0:
            return False

        # For each input_signal, connect it to the corresponding operation
        for input_port, input_operation in zip(
            self.inputs, self.input_operations, strict=True
        ):
            destination = input_operation.output(0).signals[0].destination
            if destination is None:
                raise ValueError("Missing destination in signal.")
            destination.clear()
            input_port.signals[0].set_destination(destination)
            for signal in input_operation.output(0).signals[1:]:
                other_destination = signal.destination
                if other_destination is None:
                    raise ValueError("Missing destination in signal.")
                other_destination.clear()
                other_destination.add_signal(Signal(destination.signals[0].source))
            input_operation.output(0).clear()
        # For each output_signal, connect it to the corresponding operation
        for output_port, output_operation in zip(
            self.outputs, self.output_operations, strict=True
        ):
            src = output_operation.input(0).signals[0].source
            if src is None:
                raise ValueError("Missing source in signal.")
            for sig in output_operation.input(0).signals[:]:
                src.remove_signal(sig)
                for signal in output_port.signals[:]:
                    signal.set_source(src)
        return True

    @property
    def input_operations(self) -> Sequence[Operation]:
        """
        Internal input operations in the same order as their respective input ports.
        """
        return self._input_operations

    @property
    def output_operations(self) -> Sequence[Operation]:
        """
        Internal output operations in the same order as their respective output ports.
        """
        return self._output_operations

    def split(self) -> Iterable[Operation]:
        """Return the operations that make up this SFG."""
        return self.operations

    def to_sfg(self) -> "SFG":
        """Return this SFG unchanged."""
        return self

    def complex_to_real(
        self,
        operations: type[Operation]
        | GraphID
        | Iterable[type[Operation] | GraphID]
        | None = None,
        **kwargs,
    ) -> "SFG":
        """
        Return an independent real-arithmetic version of this complex SFG.

        Each algorithm input and output is split in place, real part first.
        Boolean and integer signals remain single real wires, including at
        graph interfaces and when controlling both parts of a complex Select.
        Nested graphs and composite operations are expanded. Delay initial
        values are split, preserving feedback. Operations marked
        ``real_valued=True`` use only real inputs; imaginary inputs terminate
        at Sinks and imaginary outputs are zero constants.
        This includes real-valued Input/Output and MemoryRead/MemoryWrite
        interfaces. Splitting these interfaces retains both ports, terminating
        unused imaginary inputs and supplying zero imaginary outputs.

        Parameters
        ----------
        operations : Operation type, GraphID, or iterable of either, optional
            Convert all operations if None. Otherwise convert only matching
            types (including subclasses) or graph IDs. Iterators are accepted.
            Nested operations can be selected by type or hierarchical IDs such
            as ``sfg0.mul0``. Selecting a nested SFG converts its contents.
            Unselected operations retain their IDs. Real/complex boundary
            conversions are inserted as needed and inverse pairs are removed.
            This permits successive calls with different conversion settings.
        multiplication_method : {"four", "three", "threealt"}, default: "four"
            Use four real multiplications, or three with extra additions,
            for each general complex product, including MAD and MADS. Givens
            rotations use the same identities with three or four real rotations,
            two when the data or coefficients are known real, and one when
            all four operands are known real.
            For inputs ``a + j*b`` and ``c + j*d``, ``"threealt"`` computes
            ``k1=d*(a+b)``, ``k2=a*(c+d)``, and ``k3=b*(c-d)``, then returns
            ``k2-k1`` and ``k1+k3`` as the real and imaginary parts.
        split_io : bool, default: True
            Split each external algorithm input and output into real/imaginary ports.
            If False, retain complex Input/Output and MemoryRead/MemoryWrite
            operations, including their names and memory metadata, and insert
            ComplexToReal/RealToComplex operations at the graph boundary.
            Internal arithmetic still uses real signals.
            With an operation selector, only selected interfaces are split.
        **kwargs
            All options, including ``multiplication_method``, are forwarded to
            each operation's private ``_complex_to_real`` hook. Custom
            operations may define additional options.

        Notes
        -----
        This is an algebraic conversion. Timing and finite-wordlength
        rounding are not preserved. Real-valued square roots require
        nonnegative inputs. Unsupported primitives raise NotImplementedError.
        """
        from b_asic.complex_conversion import complex_to_real  # noqa: PLC0415

        return complex_to_real(self, operations=operations, **kwargs)

    @property
    def is_multirate(self) -> bool:
        """Whether this graph or a nested graph contains rate-changing operations."""
        return any(
            isinstance(op, Expansion | Compression)
            or (isinstance(op, SFG) and op.is_multirate)
            for op in self.operations
        )

    def to_single_rate(self) -> "RateNormalization":
        """
        Normalize rate changes into phase connections over one common period.

        Return a :class:`~b_asic.multirate.RateNormalization` containing an
        independent single-rate SFG and input, output, and intermediate-result
        phase mappings. Each input or output is represented by one scalar port
        per sample in the period, ordered by original port, then phase.

        Expansion becomes wiring and zero constants; compression selects phases
        and terminates unused results with Sinks. Operations are replicated at
        their local sample rates, including delay state updates. No arithmetic
        simplification or noble rewrites are applied. Constants may feed several
        rate domains. Inconsistent rates at reconvergent branches raise ValueError.
        """
        from b_asic.multirate import normalize_rates  # noqa: PLC0415

        return normalize_rates(self)

    def flatten(self, expand: bool = False) -> "SFG":
        """
        Return a new SFG with all sub-SFG operations recursively inlined.

        Any operation in this SFG that is itself an SFG will have its internal
        operations merged into the returned SFG. This is applied recursively
        until no nested SFGs remain.
        Sinks, probes, and their feeding branches are retained, including branches
        disconnected from the graph interface.

        Parameters
        ----------
        expand : bool, default: False
            If True, also expand all composite operations via ``to_sfg()``.
            Primitives are left unchanged.

        See Also
        --------
        expand : Decompose operations without inlining nested SFGs.
        """
        if not isinstance(expand, bool):
            raise TypeError(
                "expand must be a bool; use SFG.expand() to select operations"
            )
        return self._expand(None if expand else (), inline_subgraphs=True)

    def expand(
        self, operations: OpSpecifier | Iterable[OpSpecifier] | None = None
    ) -> "SFG":
        """
        Return a copy with selected composite operations decomposed via ``to_sfg()``.

        Nested SFGs are left intact: they are neither inlined nor traversed.
        Primitives are unchanged.

        Parameters
        ----------
        operations : OpSpecifier or iterable of OpSpecifier, optional
            An operation class, graph ID, instance belonging to this SFG, or a
            mixture of these. Classes also match subclasses and operations
            introduced by expansion. IDs and instances select only operations
            in the original graph. If omitted, expand all composite operations
            at this level.

        See Also
        --------
        flatten : Inline nested SFGs and optionally expand operations.

        Examples
        --------
        Expand Euclidean norms while keeping the Givens rotations intact:

        >>> from b_asic import Hypot, qr_matrix_inverse
        >>> graph = qr_matrix_inverse(3, pe="givens")
        >>> expanded = graph.expand(Hypot)
        """
        return self._expand(operations, inline_subgraphs=False)

    def _expand(
        self,
        operations: OpSpecifier | Iterable[OpSpecifier] | None,
        *,
        inline_subgraphs: bool,
    ) -> "SFG":
        """Expand selected operations and optionally splice in nested SFGs."""
        from b_asic.rewrites import _normalize_specifiers  # noqa: PLC0415
        from b_asic.utility_operations import Probe, Sink  # noqa: PLC0415

        specifiers = _normalize_specifiers(self, operations)
        if specifiers is None:
            specifiers = (Operation,)
        classes = tuple(spec for spec in specifiers if isinstance(spec, type))
        ids = {spec for spec in specifiers if isinstance(spec, str)}
        sfg_copy = self()

        while True:
            # Inline a whole level before rebuilding. Explicit IDs are resolved
            # only on the first level, before local graph IDs can collide.
            inlined = []
            for op in sfg_copy.operations:
                if isinstance(op, SFG):
                    if not inline_subgraphs:
                        continue
                    op_sfg = op
                elif not isinstance(op, (Input, Output, Sink, Probe)) and (
                    op.graph_id in ids or isinstance(op, classes)
                ):
                    op_sfg = op.to_sfg()
                    inner = [
                        o
                        for o in op_sfg.operations
                        if not isinstance(o, (Input, Output))
                    ]
                    if len(inner) == 1 and type(inner[0]) is type(op):
                        continue
                else:
                    continue
                op_sfg._inline_at(op)
                inlined.append(op_sfg)

            if not inlined:
                return sfg_copy
            ids.clear()
            flattened = sfg_copy()
            for subgraph in inlined:
                subgraph._copy_sink_roots_to(flattened)
                subgraph._copy_dontcare_roots_to(flattened)
            sfg_copy = flattened

    def _inline_at(self, operation: Operation) -> None:
        """Splice this owned graph into a copy, including unused ports and sinks."""
        for port, input_op in zip(operation.inputs, self.input_operations, strict=True):
            source = port.connected_source
            if source is None:
                raise ValueError("Missing source in signal.")
            for signal in list(input_op.output(0).signals):
                signal.set_source(source)
            for signal in list(port.signals):
                signal.remove_source()
                signal.remove_destination()
        for port, output_op in zip(
            operation.outputs, self.output_operations, strict=True
        ):
            source = output_op.input(0).connected_source
            if source is None:
                raise ValueError("Missing source in signal.")
            for signal in list(port.signals):
                signal.set_source(source)
            for signal in list(output_op.input(0).signals):
                signal.remove_source()
                signal.remove_destination()

    @property
    def has_probes(self) -> bool:
        """Whether this graph or any nested SFG contains a Probe."""
        from b_asic.utility_operations import Probe  # noqa: PLC0415

        pending = [self]
        while pending:
            for operation in pending.pop().operations:
                if isinstance(operation, Probe):
                    return True
                if isinstance(operation, SFG):
                    pending.append(operation)
        return False

    def without_probes(self) -> "SFG":
        """
        Return a copy without probes or computations used only by probes.

        Apply recursively to nested SFGs, retaining the graph interface,
        existing sinks, and IDs of retained components. Unused outputs of
        retained operations are terminated with sinks. Scheduling applies this
        automatically so observations do not consume implementation resources.
        """
        from b_asic.utility_operations import Probe, Sink  # noqa: PLC0415

        graph = self()
        if not graph.has_probes:
            return graph

        def strip(current: SFG) -> None:
            operations = current.operations
            for operation in operations:
                if isinstance(operation, SFG):
                    strip(operation)
                elif isinstance(operation, Probe):
                    for signal in list(operation.input(0).signals):
                        signal.remove_source()
                        signal.remove_destination()
            live = set()
            pending = [
                *current.input_operations,
                *current.output_operations,
                *(op for op in operations if isinstance(op, Sink)),
            ]
            while pending:
                operation = pending.pop()
                if operation in live:
                    continue
                live.add(operation)
                pending.extend(
                    source.operation
                    for port in operation.inputs
                    if (source := port.connected_source) is not None
                )
            for operation in operations:
                if operation not in live:
                    for port in operation.inputs:
                        for signal in list(port.signals):
                            signal.remove_source()
                            signal.remove_destination()
            for operation in live:
                for port in operation.outputs:
                    if not port.signals:
                        Sink(port)
            current._refresh_components()

        strip(graph)
        return graph

    def inputs_required_for_output(self, output_index: int) -> Iterable[int]:
        """
        Return the input indices needed to compute the specified output.

        Parameters
        ----------
        output_index : int
            The output index.

        Returns
        -------
        list[int]
            Indices of the SFG inputs required to compute the output at *output_index*.
        """
        if output_index < 0 or output_index >= self.output_count:
            raise IndexError(
                "Output index out of range (expected"
                f" 0-{self.output_count - 1}, got {output_index})"
            )

        input_indexes_required = []
        sfg_input_operations_to_indexes = {
            input_op: index for index, input_op in enumerate(self._input_operations)
        }
        output_op = self._output_operations[output_index]
        queue: deque[Operation] = deque([output_op])
        visited: set[Operation] = {output_op}
        while queue:
            op = queue.popleft()
            if isinstance(op, Input) and op in sfg_input_operations_to_indexes:
                input_indexes_required.append(sfg_input_operations_to_indexes[op])
                del sfg_input_operations_to_indexes[op]

            for input_port in op.inputs:
                for signal in input_port.signals:
                    if signal.source is not None:
                        new_op = signal.source.operation
                        if new_op not in visited:
                            queue.append(new_op)
                            visited.add(new_op)

        return input_indexes_required

    def copy(self, *args, **kwargs) -> GraphComponent:
        """Copy the graph and its operation parameters."""
        result = super().copy(
            *args,
            **kwargs,
            inputs=self._input_operations,
            outputs=self._output_operations,
            id_number_offset=self.id_number_offset,
            name=self.name,
        )
        self._copy_sink_roots_to(cast(SFG, result))
        self._copy_dontcare_roots_to(cast(SFG, result))
        cast(SFG, result)._layout = deepcopy(self._layout)
        return result

    def __deepcopy__(self, memo: dict[int, Any]) -> "SFG":
        """Copy graph objects in two passes without recursing along signal paths."""
        pending: list[GraphComponent | Port] = [self]
        originals = []
        while pending:
            original = pending.pop()
            if id(original) in memo:
                continue
            # Allocate every graph object before copying any of its state. Cycles,
            # fan-out and nested SFGs then resolve through the shared memo.
            memo[id(original)] = copy(original)
            originals.append(original)
            if isinstance(original, SFG):
                pending.extend(original._components_by_id.values())
                # Preserve construction provenance without recursively copying
                # the original graph through the keys of these dictionaries.
                pending.extend(original._original_components_to_new)
                pending.extend(original._original_components_to_new.values())
            if isinstance(original, Operation):
                pending.extend(original.inputs)
                pending.extend(original.outputs)
            elif isinstance(original, Port):
                pending.append(original.operation)
                pending.extend(original.signals)
            elif isinstance(original, Signal):
                pending.extend(
                    port
                    for port in (original.source, original.destination)
                    if port is not None
                )

        for original in originals:
            cloned = memo[id(original)]
            state = deepcopy(original.__getstate__(), memo)
            if hasattr(cloned, "__setstate__"):
                cloned.__setstate__(state)
                continue
            # Python's default object state includes both __dict__ and inherited
            # slots, which are used by operations and ports.
            attributes, slots = state if isinstance(state, tuple) else (state, {})
            if attributes is not None:
                cloned.__dict__.update(attributes)
            for name, value in slots.items():
                setattr(cloned, name, value)
        return memo[id(self)]

    @property
    def id_number_offset(self) -> GraphIDNumber:
        """
        The numeric offset used when assigning graph IDs.
        """
        if self._graph_id_generator is None:
            self._graph_id_generator = GraphIDGenerator(GraphIDNumber(0))
        return self._graph_id_generator.id_number_offset

    @property
    def components(self) -> list[GraphComponent]:
        """Get all components of this graph in depth-first order."""
        return self._components_dfs_order

    @property
    def operations(self) -> list[Operation]:
        """Get all operations of this graph in depth-first order."""
        return list(self._operations_dfs_order)

    def find_by_type_name(self, type_name: TypeName) -> list[GraphComponent]:
        """
        Find all components in this graph with the specified type name.

        Returns an empty list if no components were found.

        Parameters
        ----------
        type_name : :data:`~b_asic.types.TypeName`
            The TypeName of the desired components.
        """
        reg = f"{type_name}[0-9]+"
        p = re.compile(reg)
        return [val for key, val in self._components_by_id.items() if p.match(key)]

    def find_by_type(
        self, component_type: type[GraphComponent]
    ) -> list[GraphComponent]:
        """
        Find all components in this graph with the specified type.

        Returns an empty list if no components were found.

        Parameters
        ----------
        component_type : type of :class:`~b_asic.graph_component.GraphComponent`
            The TypeName of the desired components.
        """
        components = [
            comp
            for comp in self._components_dfs_order
            if isinstance(comp, component_type)
        ]
        components = list(set(components))  # ensure no redundant elements
        return sorted(components, key=lambda c: c.name or c.graph_id)

    def find_by_id(self, graph_id: GraphID) -> GraphComponent | None:
        """
        Find the graph component with the specified ID.

        Returns None if the component was not found.

        Parameters
        ----------
        graph_id : :data:`~b_asic.types.GraphID`
            Graph ID of the desired component.
        """
        return self._components_by_id.get(graph_id, None)

    def find_by_name(self, name: Name) -> Sequence[GraphComponent]:
        """
        Find all graph components with the specified name.

        Returns an empty sequence if no components were found.

        Parameters
        ----------
        name : :data:`~b_asic.types.Name`
            Name of the desired component(s).
        """
        return self._components_by_name.get(name, [])

    def find_result_keys_by_name(
        self, name: Name, output_index: int = 0, *, recursive: bool = False
    ) -> Sequence[ResultKey]:
        """
        Return simulation result keys for operations with the specified name.

        Parameters
        ----------
        name : :data:`~b_asic.types.Name`
            Name of the desired component(s).
        output_index : int, default: 0
            The desired output index, or zero for a Probe observation.
        recursive : bool, default: False
            Also search nested SFGs, returning hierarchical result keys.
        """
        keys = []
        graphs = [(self, "")]
        while graphs:
            graph, prefix = graphs.pop()
            keys.extend(
                comp.key(output_index, prefix + comp.graph_id)
                for comp in graph.find_by_name(name)
                if isinstance(comp, Operation)
            )
            if recursive:
                graphs.extend(
                    (op, prefix + op.graph_id + ".")
                    for op in graph.operations
                    if isinstance(op, SFG)
                )
        return keys

    def extract(self, targets: Iterable[GraphID]) -> "SFG":
        """Return a copy with the selected operations grouped into a nested SFG."""
        sfg_copy = self()

        for target in targets:
            target_op = sfg_copy.find_by_id(target)
            if target_op is None:
                raise ValueError(
                    f"No target operation with ID {target} found in the SFG"
                )

        # Perform the extraction
        inputs = []
        outputs = []
        for target_gid in targets:
            op = sfg_copy.find_by_id(target_gid)
            # Find all input ports to the subgraph
            for input_port in op.inputs:
                sig = input_port.signals[0]
                if sig.source_operation.graph_id not in targets:
                    input_op = Input()
                    sig.remove_destination()
                    input_port.connect(input_op)
                    inputs.append((sig.graph_id, input_op))

            # Find all output ports from the subgraph
            for output_port in op.outputs:
                for sig in output_port.signals[:]:
                    if sig.destination_operation.graph_id not in targets:
                        output_op = Output()
                        output_op.input(0).connect(output_port)
                        sig.remove_source()
                        outputs.append((sig.graph_id, output_op))

        sub_sfg = SFG(
            inputs=[inp[1] for inp in inputs],
            outputs=[out[1] for out in outputs],
        )

        # Map the external signals (from the original sfg_copy) to the corresponding
        # input/output operations created inside sub_sfg (which now have graph_ids).
        sub_inputs = list(sub_sfg.input_operations)
        sub_outputs = list(sub_sfg.output_operations)
        if len(inputs) != len(sub_inputs) or len(outputs) != len(sub_outputs):
            raise RuntimeError(
                "Mismatch between extracted boundary ports and sub-SFG ports"
            )

        for idx, ((in_sig_id, _), (out_sig_id, _)) in enumerate(
            zip(inputs, outputs, strict=False)
        ):
            in_sig = sfg_copy.find_by_id(in_sig_id)
            in_sig.remove_destination()
            in_sig.set_destination(sub_sfg.input(idx))

            out_sig = sfg_copy.find_by_id(out_sig_id)
            out_sig.remove_source()
            out_sig.set_source(sub_sfg.output(idx))

        return sfg_copy()

    def replace(self, target: GraphID, component: Operation) -> "SFG":
        """Return a copy with the target operation replaced by the given component."""
        sfg_copy = self()
        sfg_copy._replace_inplace(target, component)
        return sfg_copy()

    def _replace_inplace(self, target: GraphID, component: Operation) -> None:
        """Rewire one target on an owned graph; the caller must rebuild indices."""
        # Check that the target is valid
        if target is None:
            raise ValueError("Given target cannot be None")
        if not isinstance(target, str):
            raise TypeError("Given target is not a GraphID")
        target_op = self.find_by_id(target)
        if target_op is None:
            raise ValueError(
                f"No target operation with Graph ID {target} found in the SFG"
            )

        # Check that the component is valid
        if component is None:
            raise ValueError("Given component cannot be None")
        if not isinstance(component, Operation):
            raise TypeError("Given component is not an Operation")

        # Check that component and target are compatible
        if component.input_count != target_op.input_count:
            raise TypeError(
                "The input count may not differ between the provided component and target"
            )
        if component.output_count != target_op.output_count:
            raise TypeError(
                "The output count may not differ between the provided component and target"
            )

        if type(component) is not type(target_op):
            component.graph_id = self._graph_id_generator.next_id(
                component.type_name(), self._used_ids
            )

        # Perform the replacement
        for index_in, input_ in enumerate(target_op.inputs):
            for signal in input_.signals:
                signal.remove_destination()
                signal.set_destination(component.input(index_in))

        for index_out, output in enumerate(target_op.outputs):
            for signal in output.signals[:]:
                signal.remove_source()
                signal.set_source(component.output(index_out))

        if isinstance(target_op, Output):
            self._output_operations.remove(target_op)
            warnings.warn(
                f"Output port {target_op.graph_id} has been removed", stacklevel=3
            )
        if isinstance(component, Output):
            self._output_operations.append(component)

    def insert_operation(
        self,
        component: Operation,
        output_comp_id: GraphID,
        port: int | None = None,
    ) -> "SFG":
        """
        Insert an operation after a source (deprecated; use ``insert_operation_after``).

        The source operation output count must match the input count of the operation
        as well as the output.
        Then return a new deepcopy of the sfg with the inserted component.

        Parameters
        ----------
        component : :class:`~b_asic.operation.Operation`
            The new component, e.g. Multiplication.
        output_comp_id : :data:`~b_asic.types.GraphID`
            The source operation GraphID to connect from. Can use ``'id.port'``
            notation to specify a port, e.g. ``'sym2p4.1'``.
        port : int, optional
            The number of the OutputPort after which the new operation shall be
            inserted. Overridden by dot notation in *output_comp_id*.
        """
        warnings.warn(
            "insert_operation is deprecated, use insert_operation_after instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        # Preserve the original SFG by creating a copy.
        sfg_copy = self()
        comp = sfg_copy._add_component_unconnected_copy(component)
        if "." in output_comp_id:
            output_comp_id, port_id_str = output_comp_id.split(".")
            port_id = int(port_id_str)
        else:
            port_id = port
        output_comp = cast(Operation, sfg_copy.find_by_id(output_comp_id))
        if output_comp is None:
            return None

        if isinstance(output_comp, Output):
            raise TypeError("Source operation cannot be an output operation.")

        if port_id is not None:
            if component.input_count != 1 or component.output_count != 1:
                raise TypeError(
                    "Only operations with one input and one output can be"
                    " inserted at a specific port."
                )
            sfg_copy._insert_operation_after_outputport(
                output_comp.output(port_id), comp
            )
        else:
            if len(output_comp.output_signals) != comp.input_count:
                raise TypeError(
                    "Source operation output count"
                    f" ({len(output_comp.output_signals)}) does not match input"
                    f" count for component ({comp.input_count})."
                )
            if len(output_comp.output_signals) != comp.output_count:
                raise TypeError(
                    "Destination operation input count does not match output for component."
                )
            for index, signal_in in enumerate(output_comp.output_signals):
                destination = cast(InputPort, signal_in.destination)
                signal_in.set_destination(comp.input(index))
                destination.connect(comp.output(index))

        # Recreate the newly coupled SFG so that all attributes are correct.
        return sfg_copy()

    def insert_operation_after(
        self,
        output_comp_id: GraphID,
        new_operation: Operation,
        port: int | None = None,
    ) -> "SFG":
        """
        Insert an operation in the SFG after a given source operation.

        Then return a new deepcopy of the sfg with the inserted component.

        The graph_id can be an Operation or a Signal. If the operation has multiple
        outputs, (copies of) the new operation will be inserted on every port.
        To specify a port use ``'graph_id.port_number'``, e.g., ``'sym2p4.1'``,
        or the *port* parameter.

        Parameters
        ----------
        output_comp_id : :data:`~b_asic.types.GraphID`
            The source operation GraphID to connect from. Can use ``'id.port'``
            notation to specify a port, e.g. ``'sym2p4.1'``.
        new_operation : :class:`~b_asic.operation.Operation`
            The new operation, e.g. Multiplication.
        port : int, optional
            The number of the OutputPort after which the new operation shall be
            inserted. Overridden by dot notation in *output_comp_id*.
        """
        # Preserve the original SFG by creating a copy.
        sfg_copy = self()
        if "." in output_comp_id:
            output_comp_id, port_id_str = output_comp_id.split(".")
            port_id = int(port_id_str)
        else:
            port_id = port

        by_name = sfg_copy.find_by_name(output_comp_id)
        if len(by_name) == 1:
            output_comp = by_name[0]
        elif len(by_name) > 1:
            raise ValueError(
                f"Multiple components with name {output_comp_id!r},"
                " specify graph ID instead."
            )
        else:
            output_comp = sfg_copy.find_by_id(output_comp_id)
            if output_comp is None:
                raise ValueError(f"Unknown component: {output_comp_id!r}")
        if isinstance(output_comp, Operation):
            if output_comp.output_count == 0:
                raise TypeError(
                    f"Cannot insert after {output_comp.graph_id!r}:"
                    " operation has no output ports."
                )
            if port_id is not None:
                if new_operation.output_count != 1 or new_operation.input_count != 1:
                    raise TypeError(
                        "Only operations with one input and one output can be"
                        " inserted at a specific port."
                    )
                comp = sfg_copy._add_component_unconnected_copy(new_operation)
                sfg_copy._insert_operation_after_outputport(
                    output_comp.output(port_id), comp
                )
            elif new_operation.input_count == 1 and new_operation.output_count == 1:
                for output in output_comp.outputs:
                    comp = sfg_copy._add_component_unconnected_copy(
                        new_operation.copy()
                    )
                    sfg_copy._insert_operation_after_outputport(output, comp)
            else:
                if output_comp.output_count != new_operation.input_count:
                    raise TypeError(
                        f"Source operation output count ({output_comp.output_count})"
                        f" does not match input count for new operation"
                        f" ({new_operation.input_count})."
                    )
                if new_operation.output_count != output_comp.output_count:
                    raise TypeError(
                        f"New operation output count ({new_operation.output_count})"
                        f" does not match source output count ({output_comp.output_count})."
                    )
                comp = sfg_copy._add_component_unconnected_copy(new_operation)
                for i, output in enumerate(output_comp.outputs):
                    sfg_copy._insert_operation_after_outputport(output, comp, i)
        elif isinstance(output_comp, Signal):
            if new_operation.output_count != 1 or new_operation.input_count != 1:
                raise TypeError(
                    "Only operations with one input and one output can be inserted"
                    " after a signal."
                )
            comp = sfg_copy._add_component_unconnected_copy(new_operation)
            sfg_copy._insert_operation_before_signal(output_comp, comp)
        # Recreate the newly coupled SFG so that all attributes are correct.
        return sfg_copy()

    def insert_operation_before(
        self,
        input_comp_id: GraphID,
        new_operation: Operation,
        port: int | None = None,
    ) -> "SFG":
        """
        Insert an operation in the SFG before a given source operation.

        Then return a new deepcopy of the sfg with the inserted component.

        The graph_id can be an Operation or a Signal. If the operation has multiple
        inputs, (copies of) the new operation will be inserted on every port.
        To specify a port use ``'graph_id.port_number'``, e.g., ``'sym2p4.1'``,
        or the *port* parameter.

        Parameters
        ----------
        input_comp_id : :data:`~b_asic.types.GraphID`
            The source operation GraphID to connect to. Can use ``'id.port'``
            notation to specify a port, e.g. ``'sym2p4.0'``.
        new_operation : :class:`~b_asic.operation.Operation`
            The new operation, e.g. Multiplication.
        port : int, optional
            The number of the InputPort before which the new operation shall be
            inserted. Overridden by dot notation in *input_comp_id*.
        """
        # Preserve the original SFG by creating a copy.
        sfg_copy = self()
        if "." in input_comp_id:
            input_comp_id, port_id_str = input_comp_id.split(".")
            port = int(port_id_str)

        by_name = sfg_copy.find_by_name(input_comp_id)
        if len(by_name) == 1:
            input_comp = by_name[0]
        elif len(by_name) > 1:
            raise ValueError(
                f"Multiple components with name {input_comp_id!r},"
                " specify graph ID instead."
            )
        else:
            input_comp = sfg_copy.find_by_id(input_comp_id)
            if input_comp is None:
                raise ValueError(f"Unknown component: {input_comp_id!r}")
        if isinstance(input_comp, Operation):
            if input_comp.input_count == 0:
                raise TypeError(
                    f"Cannot insert before {input_comp.graph_id!r}:"
                    " operation has no input ports."
                )
            if port is not None:
                if new_operation.output_count != 1 or new_operation.input_count != 1:
                    raise TypeError(
                        "Only operations with one input and one output can be"
                        " inserted at a specific port."
                    )
                comp = sfg_copy._add_component_unconnected_copy(new_operation)
                sfg_copy._insert_operation_before_inputport(
                    input_comp.input(port), comp
                )
            elif new_operation.input_count == 1 and new_operation.output_count == 1:
                for input_port in input_comp.inputs:
                    comp = sfg_copy._add_component_unconnected_copy(
                        new_operation.copy()
                    )
                    sfg_copy._insert_operation_before_inputport(input_port, comp)
            else:
                if input_comp.input_count != new_operation.output_count:
                    raise TypeError(
                        f"Destination operation input count ({input_comp.input_count})"
                        f" does not match output count for new operation"
                        f" ({new_operation.output_count})."
                    )
                if new_operation.input_count != input_comp.input_count:
                    raise TypeError(
                        f"New operation input count ({new_operation.input_count})"
                        f" does not match destination input count ({input_comp.input_count})."
                    )
                comp = sfg_copy._add_component_unconnected_copy(new_operation)
                for i, input_port in enumerate(input_comp.inputs):
                    sfg_copy._insert_operation_before_inputport(input_port, comp, i)
        elif isinstance(input_comp, Signal):
            if new_operation.output_count != 1 or new_operation.input_count != 1:
                raise TypeError(
                    "Only operations with one input and one output can be inserted"
                    " before a signal."
                )
            comp = sfg_copy._add_component_unconnected_copy(new_operation)
            sfg_copy._insert_operation_after_signal(input_comp, comp)
        # Recreate the newly coupled SFG so that all attributes are correct.
        return sfg_copy()

    def _constant_propagation(self) -> "SFG | None":
        # A nested graph with delays can have an initial transient even when
        # all of its external inputs are constant.
        if self.has_probes:
            return None
        pending = list(self.operations)
        while pending:
            operation = pending.pop()
            if isinstance(operation, Delay):
                return None
            if isinstance(operation, SFG):
                pending.extend(operation.operations)
        return super()._constant_propagation()

    def _sink_propagation(self) -> "SFG | None":
        # An unused external output does not make internal observations unused.
        return None if self.has_probes else super()._sink_propagation()

    def constant_propagation(
        self,
        target: type[Operation] | GraphID | Iterable[GraphID] | None = None,
        *,
        assume_zero_initial_state: bool = True,
        decompose: bool = True,
    ) -> "SFG":
        """
        Return a copy with constant expressions evaluated and propagated.

        Operations with all constant inputs are evaluated into one constant
        per output. Additional algebraic rules repeatedly simplify additions
        and subtractions with a constant zero input and multiplications with a
        constant zero input or coefficient.
        ``x + 0``, ``0 + x``, and ``x - 0`` become ``x``; ``0 - x`` becomes
        a negation. A multiplication by zero becomes a constant zero.
        The rules also apply to AddSub and ConstantMultiplication operations.
        MAD and MADS pass through their accumulator when the product is zero,
        and become a multiplication (possibly negated) when the accumulator is
        zero or disabled.
        WDF adaptors with zero inputs reduce to arithmetic on the remaining
        inputs, sharing coefficient multiplications between outputs.
        Givens rotations with constant real coefficients become constant
        rotations. Zero inputs or coefficients eliminate the affected products.
        A Select with one or two constant data branches becomes a
        ConstantSemiSelect or ConstantSelect, respectively.
        Cascaded ConstantMultiplications merge by multiplying their coefficients;
        a resulting coefficient of one is replaced by direct wiring.

        Parameters
        ----------
        target : type[:class:`~b_asic.operation.Operation`], :data:`~b_asic.types.GraphID`, or iterable of :data:`~b_asic.types.GraphID`, optional
            Restrict simplification to an operator type (including subclasses),
            one operation graph ID, or an iterable of operation graph IDs.
            If omitted, simplify all supported operations. Iterators are consumed
            once. Unknown IDs raise ValueError; invalid target values raise
            TypeError. Dead branches are removed after simplification, including
            unselected operations that no longer feed an output or an explicit
            Sink.
        assume_zero_initial_state : bool, default: True
            Assume all delays start at zero, overriding their initial values in
            the returned copy. Prove which feedback signals remain zero and
            propagate them through all supported operations. A delay driven by
            a nonzero or time-varying signal is not treated as constant. Set to
            False to preserve configured initial states and disable this
            feedback analysis.
        decompose : bool, default: True
            Allow partially simplified operations to become smaller arithmetic
            networks. If False, only replace operations by constants or direct
            wiring; retain operations that still require arithmetic, including
            partially constant WDF adaptors. ConstantMultiplication chains still
            merge, and identity multipliers are removed, in either mode.

        See Also
        --------
        negation_propagation : Cancel or move negations through operations.

        Notes
        -----
        Input and output ordering and names are preserved, including inputs
        that become unused. Arithmetic branches that no longer feed an output
        or an explicit Sink are removed. Sinks and the branches feeding them
        are retained; use :meth:`sink_propagation` to remove terminated branches.
        A constant-fed delay is folded when its initial value
        matches its input; delays with initial transients remain. The rules
        apply to operations directly inside this SFG. Each operation supplies
        its own private ``_constant_propagation`` method, returning a replacement
        SFG with matching port counts or None when no simplification applies.

        Scaling of a surviving input is implemented with left/right shifts,
        preserving input and output scaling order. Imaginary factors are
        implemented with ImaginaryMultiplication.
        This is an algebraic transformation intended before scheduling;
        removed operators' timing and quantization are not preserved.
        """
        return self._propagate(
            "_constant_propagation",
            target,
            assume_zero_initial_state=assume_zero_initial_state,
            decompose=decompose,
        )

    def select_propagation(self) -> "SFG":
        """
        Return a copy with redundant Selects and matching branch operations merged.

        Simplify ``Select(c, Select(c, a, b), d)`` to ``Select(c, a, d)`` and
        ``Select(c, a, Select(c, b, d))`` to ``Select(c, a, d)``. Other consumers
        of the inner Select are unaffected. Selects with the same condition
        and ordered data source ports share one result across the graph,
        including Selects introduced by propagation.

        Replace ``Select(c, f(a, b), f(d, e))`` with
        ``f(Select(c, a, d), Select(c, b, e))`` until no further propagation
        applies. Branch operations must have the same exact type, parameters,
        port counts, and selected output index after alignment. Try legal input
        swaps on the false branch. Look through matching predecessors to
        maximize operation merges, then minimize distinct new Selects. Keep
        the original order on ties. For example, ``Select(c, a*x, x*b)``
        becomes ``Select(c, a, b) * x``.
        Selecting the same source twice becomes direct wiring. Min and Max
        retain input order to preserve signed zero and NaN behavior.

        When both data inputs are Selects testing the same predicate, try
        exchanging the outer and inner predicates. Compare both orders after
        propagation and simplification, preferring fewer internal non-Select
        operations, then fewer Selects. Keep the current order on ties.

        Delays, rate changes, and nested SFGs are boundaries. Branch operations
        with other consumers are retained without propagation. The surviving
        true branch operation keeps its ID, name, and timing. Input and output
        ordering is preserved, including inputs that become unused.

        This is an algebraic transformation intended before scheduling.
        """
        from b_asic._select import _select_propagation  # noqa: PLC0415

        return _select_propagation(self)

    def negation_propagation(
        self,
        graph_ids: GraphID | Iterable[GraphID] | None = None,
        *,
        direction: Literal["forward", "backward"] = "forward",
        input_indices: int
        | Iterable[int]
        | Mapping[GraphID, int | Iterable[int]]
        | None = None,
    ) -> "SFG":
        """
        Return a copy with negations canceled or moved through selected operations.

        Without graph IDs, cancel consecutive Negations and paired signs on
        Multiplication and Division inputs. An input negation changes Addition
        to Subtraction; a negation on Subtraction's subtracting input changes
        it to Addition. AddSub changes its mode in the same way. These rules
        are repeated until no further cancellation or absorption applies.

        Parameters
        ----------
        graph_ids : :data:`~b_asic.types.GraphID` or iterable of :data:`~b_asic.types.GraphID`, optional
            Non-Negation operations through which to move adjacent signs, once
            each in the supplied order. Without IDs (or with an empty iterable),
            apply the automatic rules above. Iterators are consumed once.
            Unsupported operations remain unchanged.
        direction : {"forward", "backward"}, default: "forward"
            Move input signs to the output, or an output sign to the inputs.
            Addition/subtraction can instead absorb a sign by changing kind.
            Consecutive Negations are canceled in either direction.
        input_indices : int, iterable of int, or mapping of graph ID to either, optional
            Input ports to consider in forward mode or receive a sign in
            backward mode. A mapping selects ports separately for each operation.
            Requires graph IDs. Backward Multiplication and Division use one
            input (port zero by default); Addition, Subtraction, and AddSub
            require both inputs. ConstantMultiplication uses its sole input.
            Division moves an odd sign only with a known nonzero constant
            divisor, preserving its positive-infinity result at zero.

        Returns
        -------
        SFG
            A graph with the same interface and delay initial states. Retained
            operations preserve names and timing. IDs are preserved only when
            the operation type is unchanged; type changes receive fresh IDs.
            Arithmetic parameters are adjusted when required by a rewrite.
            Backward propagation copies producers whose other consumers need
            the original result.

        Raises
        ------
        TypeError
            If IDs or input indices have invalid types, or an ID is a signal.
        ValueError
            If an ID is unknown or identifies a Negation, the direction is
            invalid, or the chosen input ports cannot represent the rewrite.

        See Also
        --------
        constant_propagation : Fold constants and simplify constant arithmetic.

        Notes
        -----
        Each operation supplies its own private _negation_propagation hook.
        Nested graphs and unsupported operations are boundaries. Explicit port
        placement is preserved; only consecutive negations are automatically
        canceled during targeted propagation. Shared branches and Sinks remain.
        This is an algebraic transformation intended before scheduling;
        removed negations' timing and quantization are not preserved.
        """
        from b_asic.core_operations import Negation  # noqa: PLC0415
        from b_asic.utility_operations import Probe, Sink  # noqa: PLC0415

        if direction not in ("forward", "backward"):
            raise ValueError("direction must be 'forward' or 'backward'")
        if graph_ids is None:
            ids = []
        elif isinstance(graph_ids, str):
            ids = [graph_ids]
        else:
            try:
                ids = list(graph_ids)
            except TypeError as exc:
                raise TypeError(
                    "graph_ids must be a graph ID or iterable of graph IDs"
                ) from exc
        selected = {}
        for graph_id in ids:
            if not isinstance(graph_id, str):
                raise TypeError("graph IDs must be strings")
            operation = self.find_by_id(graph_id)
            if operation is None:
                raise ValueError(
                    f"No operation with graph ID {graph_id!r} found in the SFG"
                )
            if not isinstance(operation, Operation):
                raise TypeError(f"Graph ID {graph_id!r} does not identify an operation")
            if isinstance(operation, Negation):
                raise ValueError(
                    "Select operations through which to propagate a Negation, not Negations"
                )
            selected[graph_id] = operation

        def normalize_indices(value, operation):
            if value is None:
                return None
            if isinstance(value, int):
                indices = [value]
            else:
                try:
                    indices = list(value)
                except TypeError as exc:
                    raise TypeError(
                        "input_indices must contain integer port indices"
                    ) from exc
            if any(
                not isinstance(index, int) or isinstance(index, bool)
                for index in indices
            ):
                raise TypeError("input_indices must contain integer port indices")
            if not indices or any(
                index < 0 or index >= operation.input_count for index in indices
            ):
                raise ValueError(
                    f"Invalid input indices for operation {operation.graph_id!r}"
                )
            return set(indices)

        if input_indices is not None and not selected:
            raise ValueError("input_indices requires selected graph IDs")
        if isinstance(input_indices, Mapping):
            if any(graph_id not in selected for graph_id in input_indices):
                raise ValueError("input_indices contains an unselected graph ID")
            ports = {
                graph_id: normalize_indices(input_indices.get(graph_id), operation)
                for graph_id, operation in selected.items()
            }
        else:
            # Materialize a shared iterator once before applying it to each operation.
            if input_indices is not None and not isinstance(input_indices, int):
                try:
                    input_indices = list(input_indices)
                except TypeError as exc:
                    raise TypeError(
                        "input_indices must contain integer port indices"
                    ) from exc
            ports = {
                graph_id: normalize_indices(input_indices, operation)
                for graph_id, operation in selected.items()
            }

        graph = cast(SFG, self.copy())
        roots = [
            *graph.input_operations,
            *graph.output_operations,
            *(op for op in graph.operations if isinstance(op, (Sink, Probe))),
            *(op for op in graph.operations if isinstance(op, SFG) and op.has_probes),
        ]
        known = set(graph.components) | set(roots)
        seen_operations = set(graph.operations)
        changed_any = False

        def collect_operations():
            pending = list(reversed(roots))
            components = []
            visited = set()
            while pending:
                component = pending.pop()
                if component in visited:
                    continue
                visited.add(component)
                components.append(component)
                pending.extend(component.neighbors)
            assigned_ids = {
                component.graph_id for component in components if component in known
            }
            for component in components:
                if component not in known:
                    if not component.graph_id or component.graph_id in assigned_ids:
                        component.graph_id = graph._graph_id_generator.next_id(
                            component.type_name(), graph._used_ids
                        )
                    graph._used_ids.add(component.graph_id)
                    assigned_ids.add(component.graph_id)
                    known.add(component)
            operations = [
                component
                for component in components
                if isinstance(component, Operation)
            ]
            seen_operations.update(operations)
            return operations

        def apply_hook(operation, *, propagate=False, indices=None):
            nonlocal changed_any
            if not any(port.signals for port in operation.outputs) or any(
                port.connected_source is None for port in operation.inputs
            ):
                return False
            changed = operation._negation_propagation(
                direction=direction if propagate else "forward",
                input_indices=indices,
                propagate=propagate,
            )
            if not isinstance(changed, bool):
                raise TypeError("_negation_propagation must return a bool")
            changed_any |= changed
            return changed

        def cancel_automatically(all_rules):
            while True:
                changed = False
                for operation in collect_operations():
                    if all_rules or type(operation) is Negation:
                        changed |= apply_hook(operation)
                if not changed:
                    break

        cancel_automatically(all_rules=not selected)
        for graph_id in selected:
            operation = next(
                (op for op in collect_operations() if op.graph_id == graph_id), None
            )
            if operation is not None:
                apply_hook(operation, propagate=True, indices=ports[graph_id])
                cancel_automatically(all_rules=False)
        if not changed_any:
            return graph

        collect_operations()
        graph._disconnect_dead_operations(seen_operations)
        return cast(SFG, graph.copy())

    def _disconnect_dead_operations(self, operations: set[Operation]) -> None:
        """Disconnect operations that no longer feed an output, sink or probe."""
        from b_asic.utility_operations import Probe, Sink  # noqa: PLC0415

        live = set()
        pending = [
            *self.output_operations,
            *(op for op in operations if isinstance(op, (Sink, Probe))),
            *(op for op in operations if isinstance(op, SFG) and op.has_probes),
        ]
        while pending:
            operation = pending.pop()
            if operation in live:
                continue
            live.add(operation)
            pending.extend(
                source.operation
                for port in operation.inputs
                if (source := port.connected_source) is not None
            )
        for operation in operations - live:
            for port in operation.inputs:
                for signal in list(port.signals):
                    signal.remove_source()
                    signal.remove_destination()

    def sink_propagation(
        self,
        target: type[Operation] | GraphID | Iterable[GraphID] | None = None,
        *,
        assume_zero_initial_state: bool = True,
        decompose: bool = True,
    ) -> "SFG":
        """
        Return a copy with unused results propagated backwards from Sink nodes.

        An output is unused if it is unconnected or connected only to Sinks.
        Operations whose results are all unused are replaced by Sinks on their
        inputs. Operation-specific ``_sink_propagation`` hooks can simplify
        partially used multi-output operations. Computations shared with a
        required output are retained, including their delay state.
        WDF adaptors and Givens rotations are expanded into only the arithmetic
        needed for the retained results.

        Parameters
        ----------
        target : type[:class:`~b_asic.operation.Operation`], :data:`~b_asic.types.GraphID`, or iterable of :data:`~b_asic.types.GraphID`, optional
            Restrict operation replacements as in :meth:`constant_propagation`.
            Dead branches that no longer feed a graph output are removed after
            replacements, including unobservable feedback loops.
        assume_zero_initial_state : bool, default: True
            Use zero initial delay states and proven zero feedback signals as
            in :meth:`constant_propagation`. Set to False to preserve configured
            initial states and disable this feedback analysis.
        decompose : bool, default: True
            Allow partially used operations to become smaller arithmetic
            networks. If False, retain operations whose remaining outputs
            still require arithmetic, including butterflies and WDF adaptors.
            Replacements by constants or direct wiring and removal of fully
            unused operations are allowed in either mode.

        Notes
        -----
        Input/output ordering and names are preserved. Unused interface inputs
        and unconnected outputs of retained operators are terminated by Sinks.
        To discard a graph output, first replace its Output node with a Sink.
        This is an algebraic transformation intended before scheduling.
        """
        return self._propagate(
            "_sink_propagation",
            target,
            assume_zero_initial_state=assume_zero_initial_state,
            decompose=decompose,
        )

    def _propagate(
        self,
        method: Literal["_constant_propagation", "_sink_propagation"],
        target: type[Operation] | GraphID | Iterable[GraphID] | None,
        *,
        assume_zero_initial_state: bool = True,
        decompose: bool = True,
    ) -> "SFG":
        """Apply operation hooks and inline their replacements until stable."""
        from b_asic.core_operations import Constant, ConstantMultiplication  # noqa: PLC0415
        from b_asic.utility_operations import DontCare, Probe, Sink  # noqa: PLC0415

        sink_mode = method == "_sink_propagation"
        # Discarded sink outputs use DontCare placeholders; they are not
        # arithmetic decomposition and must not prevent dead-code removal.
        primitive_operations = (
            (Input, Output, Constant, Sink, DontCare)
            if sink_mode
            else (Input, Output, Constant, Sink)
        )
        target_type = None
        target_ids = None
        if isinstance(target, type):
            if not issubclass(target, Operation):
                raise TypeError(
                    "target must be an Operation type, graph ID, or iterable of graph IDs"
                )
            target_type = target
        elif target is not None:
            if isinstance(target, str):
                ids = [target]
            else:
                try:
                    ids = list(target)
                except TypeError as exc:
                    raise TypeError(
                        "target must be an Operation type, graph ID, or iterable of graph IDs"
                    ) from exc
            target_ids = set()
            for graph_id in ids:
                if not isinstance(graph_id, str):
                    raise TypeError("target graph IDs must be strings")
                component = self.find_by_id(graph_id)
                if component is None:
                    raise ValueError(
                        f"No operation with graph ID {graph_id!r} found in the SFG"
                    )
                if not isinstance(component, Operation):
                    raise TypeError(
                        f"Graph ID {graph_id!r} does not identify an operation"
                    )
                target_ids.add(graph_id)

        sfg_copy = self()
        operations = sfg_copy._operations_dfs_order
        # Share type resolution across folds on this private copy, never
        # across propagation calls or public type queries.
        sfg_copy._folding_types = {}
        zero_outputs: set[OutputPort] = set()

        def replacement_with_zeros(
            operation: Operation,
            hook: Literal["_constant_propagation", "_sink_propagation"],
            zeros: set[OutputPort],
        ) -> "SFG | None":
            """Expose proven zeros to existing hooks without changing their API."""
            if not zeros:
                return getattr(operation, hook)()
            changed_sources: list[tuple[Signal, OutputPort]] = []
            try:
                for port in operation.inputs:
                    source = port.connected_source
                    if source is not None and source in zeros:
                        for signal in list(port.signals):
                            changed_sources.append((signal, source))
                            signal.set_source(Constant(0).output(0))
                return getattr(operation, hook)()
            finally:
                for signal, source in changed_sources:
                    signal.set_source(source)

        if assume_zero_initial_state:
            state_ops = list(operations)
            while state_ops:
                operation = state_ops.pop()
                if isinstance(operation, Delay):
                    operation.initial_value = 0
                elif isinstance(operation, SFG):
                    state_ops.extend(operation.operations)

            candidates = {op.output(0) for op in operations if isinstance(op, Delay)}
            constant_zeros = (
                {
                    op.output(0)
                    for op in operations
                    if isinstance(op, Constant) and op.value == 0
                }
                if candidates
                else set()
            )
            # Assume candidate delay outputs are zero, propagate forwards, then
            # reject any delay whose input cannot be proved zero. Repeating
            # this computes a self-consistent invariant for the zero state.
            while candidates:
                zeros = candidates | constant_zeros
                # Visit every hook once (even a nonzero constant can produce
                # zero), then revisit only consumers of newly proven zeros.
                work = deque(operations)
                queued = set(operations)
                while work:
                    operation = work.popleft()
                    queued.remove(operation)
                    if (
                        isinstance(operation, Delay)
                        or all(port in zeros for port in operation.outputs)
                        or any(
                            port.connected_source is None for port in operation.inputs
                        )
                    ):
                        continue
                    replacement = replacement_with_zeros(
                        operation, "_constant_propagation", zeros
                    )
                    if replacement is None:
                        continue
                    for index, output in enumerate(replacement.output_operations):
                        source = output.input(0).connected_source
                        port = operation.output(index)
                        if (
                            source is not None
                            and isinstance(source.operation, Constant)
                            and source.operation.value == 0
                            and port not in zeros
                        ):
                            zeros.add(port)
                            for signal in port.signals:
                                consumer = signal.destination.operation
                                if consumer not in queued:
                                    work.append(consumer)
                                    queued.add(consumer)
                retained = {
                    port
                    for port in candidates
                    if port.operation.input(0).connected_source in zeros
                }
                if retained == candidates:
                    zero_outputs = zeros
                    break
                candidates = retained
        pending = deque(operations)
        changed = False

        def disconnect_inputs(operation):
            for port in operation.inputs:
                for signal in list(port.signals):
                    signal.remove_source()
                    signal.remove_destination()

        while pending:
            operation = pending.popleft()
            if target_type is not None and not isinstance(operation, target_type):
                continue
            if target_ids is not None and operation.graph_id not in target_ids:
                continue
            if not sink_mode and not any(port.signals for port in operation.outputs):
                continue
            if method == "_constant_propagation" and isinstance(
                operation, ConstantMultiplication
            ):
                # Bypass predecessors only for this consumer. Shared producers
                # remain for other consumers and explicit sinks.
                merged = {operation}
                source = operation.input(0).connected_source
                while (
                    source is not None
                    and isinstance(source.operation, ConstantMultiplication)
                    and source.operation not in merged
                ):
                    parent = source.operation
                    upstream = parent.input(0).connected_source
                    if upstream is None:
                        break
                    merged.add(parent)
                    operation.value *= parent.value
                    operation.input(0).signals[0].set_source(upstream)
                    source = upstream
                    changed = True
            sources = [port.connected_source for port in operation.inputs]
            if any(source is None for source in sources):
                continue
            replacement = replacement_with_zeros(operation, method, zero_outputs)
            if replacement is None:
                continue
            if not isinstance(replacement, SFG):
                raise TypeError(f"{method} must return an SFG or None")
            if (replacement.input_count, replacement.output_count) != (
                operation.input_count,
                operation.output_count,
            ):
                raise ValueError("Propagation replacement must preserve port counts")

            if not decompose and any(
                not isinstance(op, primitive_operations)
                for op in replacement.operations
            ):
                continue

            # Inline the replacement's inputs and reconnect all original output
            # consumers without changing their signal names or properties.
            for source, input_op in zip(
                sources, replacement.input_operations, strict=True
            ):
                for signal in list(input_op.output(0).signals):
                    signal.set_source(source)
            for output, output_op in zip(
                operation.outputs, replacement.output_operations, strict=True
            ):
                source = output_op.input(0).connected_source
                for signal in list(output.signals):
                    if sink_mode and isinstance(signal.destination.operation, Sink):
                        signal.remove_source()
                        signal.remove_destination()
                    else:
                        pending.append(signal.destination.operation)
                        signal.set_source(source)
                disconnect_inputs(output_op)
            disconnect_inputs(operation)
            if sink_mode:
                pending.extend(source.operation for source in sources)

            interface = {*replacement.input_operations, *replacement.output_operations}
            inner = [op for op in replacement.operations if op not in interface]
            for op in inner:
                op._signal_type_parent = sfg_copy
                # Fresh IDs prevent generated operators from accidentally
                # matching graph IDs in a restricted target selection.
                op.graph_id = sfg_copy._graph_id_generator.next_id(
                    op.type_name(), sfg_copy._used_ids
                )
            operations.extend(inner)
            pending.extend(inner)
            changed = True

        sfg_copy._folding_types = None
        if changed or (sink_mode and target is None):
            # Inputs are explicit SFG interface nodes, so rebuilding alone can
            # retain dead branches reachable from them. Find ancestors of the
            # retained roots, including feedback through delays. In constant
            # propagation explicit sinks are roots alongside graph outputs.
            live = set()
            pending = deque(sfg_copy.output_operations)
            pending.extend(op for op in operations if isinstance(op, Probe))
            pending.extend(
                op for op in operations if isinstance(op, SFG) and op.has_probes
            )
            if not sink_mode:
                pending.extend(op for op in operations if isinstance(op, Sink))
            while pending:
                operation = pending.popleft()
                if operation in live:
                    continue
                live.add(operation)
                pending.extend(
                    port.connected_source.operation
                    for port in operation.inputs
                    if port.connected_source is not None
                )
            for operation in operations:
                if operation not in live:
                    disconnect_inputs(operation)
            if sink_mode:
                # Keep explicit terminations for unused input channels and for
                # discarded outputs of retained multi-output operations.
                for operation in live | set(sfg_copy.input_operations):
                    for output in operation.outputs:
                        if not output.signals:
                            Sink().input(0).connect(output)
            # The graph is already a private copy. Reindex its live wiring
            # rather than copying all surviving operations and signals again.
            sfg_copy._refresh_components()
            sfg_copy._finalize_construction()
        return sfg_copy

    def noble_transform(self, n: int) -> "SFG":
        """
        Return a copy with every Delay replaced by a chain of *n* Delays.

        This substitutes ``z**(-n)`` for each unit delay, applying recursively
        to nested SFGs and connected upstream stages while retaining their
        hierarchy. Each shared upstream operation is transformed once per
        call. Other operations and the graph interface are preserved.
        External input and output signals are transferred to the returned
        replacement, allowing transformed
        instances to be cascaded without retaining the untransformed instances.

        Parameters
        ----------
        n : int
            Positive number of delays replacing each original delay. Each
            delay in a replacement chain has the original delay's initial
            value. A factor of one preserves the internal graph.

        Returns
        -------
        SFG
            The transformed graph. The original internal graph is unchanged,
            but its external connections are moved to the returned graph.
        """
        if not isinstance(n, int) or isinstance(n, bool):
            raise TypeError("n must be an integer.")
        if n <= 0:
            raise ValueError("n must be positive.")

        def transfer_wiring(original: Operation, replacement: Operation) -> None:
            for old_port, new_port in zip(
                original.inputs, replacement.inputs, strict=True
            ):
                for signal in list(old_port.signals):
                    signal.set_destination(new_port)
            for old_output, new_output in zip(
                original.outputs, replacement.outputs, strict=True
            ):
                for signal in list(old_output.signals):
                    signal.set_source(new_output)

        def expand_delay(operation: Delay) -> None:
            tail = operation
            for _ in range(n - 1):
                delay = Delay(initial_value=operation.initial_value)
                self._insert_operation_after_outputport(tail.output(0), delay)
                tail = delay

        def expand_delays(graph: "SFG") -> "SFG":
            for operation in graph.operations:
                if isinstance(operation, Delay):
                    expand_delay(operation)
                elif isinstance(operation, SFG):
                    replacement = expand_delays(operation())
                    replacement.graph_id = operation.graph_id
                    transfer_wiring(operation, replacement)
            return graph()

        # Snapshot the upstream cone before rewiring or adding delays. This
        # avoids revisiting replacements or expanding shared stages twice.
        upstream: list[Operation] = []
        visited: set[Operation] = {self}
        pending: list[Operation] = [self]
        while pending:
            operation = pending.pop()
            for port in operation.inputs:
                source = port.connected_source
                if source is not None and source.operation not in visited:
                    visited.add(source.operation)
                    upstream.append(source.operation)
                    pending.append(source.operation)
        for operation in upstream:
            if isinstance(operation, SFG):
                replacement = expand_delays(operation())
                replacement.graph_id = operation.graph_id
                transfer_wiring(operation, replacement)
            elif isinstance(operation, Delay):
                expand_delay(operation)

        transformed = expand_delays(self())
        # Transfer wiring only after all internal copies have been rebuilt.
        # Copying connections would retain the old instance as an extra branch.
        transfer_wiring(self, transformed)
        return transformed

    def _find_sums(
        self, merge_identical: bool = False
    ) -> dict[OutputPort, tuple[_SumTerm, ...]]:
        """Find complete sums using :func:`b_asic._subexpressions._find_sums`."""
        from b_asic._subexpressions import _find_sums  # noqa: PLC0415

        return _find_sums(self, merge_identical=merge_identical)

    def rebalance_summation_trees(self) -> "SFG":
        """Return a copy with ordinary addition and subtraction trees balanced."""
        from b_asic.core_operations import (  # noqa: PLC0415
            Addition,
            AddSub,
            Subtraction,
        )

        graph = cast(SFG, self.copy())

        def ordinary(operation: Operation) -> bool:
            return (
                type(operation) in (Addition, Subtraction, AddSub)
                and not operation.mul_j
                and operation.in0_scale == 0
                and operation.in1_scale == 0
                and operation.out0_scale == 0
            )

        def subtracts(operation: Operation) -> bool:
            return isinstance(operation, Subtraction) or (
                isinstance(operation, AddSub) and not operation.is_add
            )

        def with_sign(operation: Operation, subtract: bool) -> Operation:
            if isinstance(operation, AddSub):
                operation.is_add = not subtract
                return operation
            if subtracts(operation) == subtract:
                return operation
            replacement = (Subtraction if subtract else Addition)(
                name=operation.name, execution_time=operation.execution_time
            )
            replacement.graph_id = graph._graph_id_generator.next_id(
                replacement.type_name(), graph._used_ids
            )
            for name, value in operation.params.items():
                replacement.set_param(name, deepcopy(value))
            for old_port, new_port in zip(
                [*operation.inputs, *operation.outputs],
                [*replacement.inputs, *replacement.outputs],
                strict=True,
            ):
                if old_port.latency_offset is not None:
                    new_port.latency_offset = old_port.latency_offset
            for signal in list(operation.output(0).signals):
                signal.set_source(replacement.output(0))
            return replacement

        for operation in graph.operations:
            if isinstance(operation, SFG):
                replacement = operation.rebalance_summation_trees()
                replacement.graph_id = operation.graph_id
                for old_port, new_port in zip(
                    operation.inputs, replacement.inputs, strict=True
                ):
                    for signal in list(old_port.signals):
                        signal.set_destination(new_port)
                for old_port, new_port in zip(
                    operation.outputs, replacement.outputs, strict=True
                ):
                    for signal in list(old_port.signals):
                        signal.set_source(new_port)

        roots = []
        for operation in graph.operations:
            if not ordinary(operation):
                continue
            signals = operation.output(0).signals
            if (
                len(signals) != 1
                or signals[0].destination is None
                or not ordinary(signals[0].destination.operation)
            ):
                roots.append(operation)

        for root in roots:
            additions = []
            leaves = []
            internal_signals = []
            pending: list[tuple[Operation | Signal, bool]] = [(root, False)]
            while pending:
                item, negative = pending.pop()
                if isinstance(item, Signal):
                    leaves.append((item, negative))
                    continue
                operation = item
                additions.append(operation)
                for port in reversed(operation.inputs):
                    if not port.signals or port.connected_source is None:
                        break
                    signal = port.signals[0]
                    source = port.connected_source.operation
                    input_negative = negative ^ (
                        port.index == 1 and subtracts(operation)
                    )
                    if ordinary(source) and len(source.output(0).signals) == 1:
                        internal_signals.append(signal)
                        pending.append((source, input_negative))
                    else:
                        pending.append((signal, input_negative))
                else:
                    continue
                break
            else:
                if len(additions) < 2:
                    continue
                for signal in [signal for signal, _ in leaves] + internal_signals:
                    signal.remove_destination()
                available_additions = iter([*additions[:0:-1], root])
                available_signals = iter(internal_signals)
                while len(leaves) > 1:
                    next_level = []
                    for index in range(0, len(leaves) - 1, 2):
                        operation = next(available_additions)
                        is_root = operation is root
                        left, left_negative = leaves[index]
                        right, right_negative = leaves[index + 1]
                        operation = with_sign(
                            operation, left_negative != right_negative
                        )
                        left.set_destination(operation.input(0))
                        right.set_destination(operation.input(1))
                        if not is_root:
                            signal = next(available_signals)
                            signal.set_source(operation.output(0))
                            next_level.append((signal, left_negative))
                    if len(leaves) % 2:
                        next_level.append(leaves[-1])
                    leaves = next_level

        return cast(SFG, graph.copy())

    def split_constant_fanout(self) -> "SFG":
        """
        Return a copy with a separate Constant operation for each connection.

        This reduces fanout to one connection per operation.

        See Also
        --------
        split_fanout : Duplicate operations with one input and one output.
        """
        from b_asic.core_operations import Constant  # noqa: PLC0415

        graph = cast(SFG, self.copy())
        for operation in graph.operations:
            if isinstance(operation, Constant):
                for signal in list(operation.output(0).signals)[1:]:
                    duplicate = cast(Constant, operation.copy())
                    duplicate.graph_id = graph._graph_id_generator.next_id(
                        duplicate.type_name(), graph._used_ids
                    )
                    signal.set_source(duplicate.output(0))
            elif isinstance(operation, SFG):
                replacement = operation.split_constant_fanout()
                replacement.graph_id = operation.graph_id
                for old_port, new_port in zip(
                    operation.inputs, replacement.inputs, strict=True
                ):
                    for signal in list(old_port.signals):
                        signal.set_destination(new_port)
                for old_port, new_port in zip(
                    operation.outputs, replacement.outputs, strict=True
                ):
                    for signal in list(old_port.signals):
                        signal.set_source(new_port)
        return cast(SFG, graph.copy())

    def split_fanout(
        self,
        operations: OpSpecifier | Iterable[OpSpecifier] | None = None,
        *,
        repeat: bool = False,
    ) -> "SFG":
        """
        Return a copy with one operation per branch after a fanout.

        An operation with one input and one output feeding multiple signals
        is duplicated so that each outgoing signal has its own operation.
        The operations share the original input source, moving the fanout
        from the operation's output to its input source. The original graph
        is not modified.

        Parameters
        ----------
        operations : :class:`~b_asic.operation.Operation`, type[:class:`~b_asic.operation.Operation`], :data:`~b_asic.types.GraphID`, or iterable of these, optional
            Operations to split, supplied as instances belonging to this SFG
            or their graph IDs. Operation classes select all matching instances
            with one input and one output, including subclasses. If omitted,
            select all operations with one input and one output directly inside
            this SFG. Operations without output fanout are unchanged. Iterators
            are consumed once.
        repeat : bool, default: False
            Continue splitting until the selected operations and their copies
            have no output fanout. Fanouts created at upstream selected
            operations are also split. By default, make a single pass.

        Returns
        -------
        SFG
            A graph with copies of the selected operations after their fanouts.
            One operation retains its graph ID; additional operations and input
            signals receive new IDs. Names, parameters, and timing metadata
            are preserved, as are the outgoing signals.

        Raises
        ------
        TypeError
            If a selection is not an operation, an Operation subclass, or a
            graph ID; a graph ID identifies a signal; or an explicitly selected
            operation does not have exactly one input and one output.
        ValueError
            If a graph ID is unknown or an operation does not belong to this SFG.
            Also raised if repeated splitting would keep circulating through a
            feedback cycle of selected operations and could not converge.

        See Also
        --------
        split_constant_fanout : Duplicate constants at their fanouts.
        find_redundant_operations : Find the equivalent copies created by splitting.
        merge_redundant_operations : Merge equivalent copies to share an operation.

        Notes
        -----
        By default, each selected operation is processed once and newly created
        copies are not revisited. A nested SFG with one input and one output can
        be duplicated as an operation; its internal fanouts are not split.
        """
        selected: list[Operation] = []
        if operations is None:
            selected = [
                operation
                for operation in self.operations
                if operation.input_count == 1 and operation.output_count == 1
            ]
        else:
            if isinstance(operations, (Operation, str, type)):
                operations = [operations]
            try:
                specifiers = list(operations)
            except TypeError as exc:
                raise TypeError(
                    "operations must be operation instances, operation types, graph IDs, "
                    "or an iterable of these"
                ) from exc
            for specifier in specifiers:
                if isinstance(specifier, type):
                    if not issubclass(specifier, Operation):
                        raise TypeError(
                            "All operation types must be subclasses of Operation"
                        )
                    selected.extend(
                        operation
                        for operation in self.operations
                        if isinstance(operation, specifier)
                        and operation.input_count == 1
                        and operation.output_count == 1
                    )
                    continue
                if isinstance(specifier, str):
                    operation = self.find_by_id(specifier)
                    if operation is None:
                        raise ValueError(
                            f"No operation with graph ID {specifier!r} found in the SFG"
                        )
                    if not isinstance(operation, Operation):
                        raise TypeError(
                            f"Graph ID {specifier!r} does not identify an operation"
                        )
                elif isinstance(specifier, Operation):
                    operation = specifier
                    if self.find_by_id(operation.graph_id) is not operation:
                        raise ValueError("All operations must belong to this SFG")
                else:
                    raise TypeError(
                        "All elements must be operation instances, operation types, or graph IDs"
                    )
                if operation.input_count != 1 or operation.output_count != 1:
                    raise TypeError(
                        "Only operations with one input and one output can be split"
                    )
                selected.append(operation)

        if repeat:
            selected_set = set(selected)
            checked: set[Operation] = set()
            for operation in selected:
                if operation.output(0).signal_count <= 1:
                    continue
                path: set[Operation] = set()
                current = operation
                while current in selected_set and current not in checked:
                    if current in path:
                        raise ValueError(
                            "Repeated fanout splitting cannot converge through a "
                            "feedback cycle of selected operations"
                        )
                    path.add(current)
                    source = current.input(0).connected_source
                    if source is None:
                        break
                    current = source.operation
                checked.update(path)

        graph = cast(SFG, self.copy())
        selected = [
            cast(Operation, graph.find_by_id(original.graph_id))
            for original in dict.fromkeys(selected)
        ]
        selected_set = set(selected)
        pending = deque(selected)
        queued = set(selected)
        while pending:
            operation = pending.popleft()
            queued.remove(operation)
            source = operation.input(0).connected_source
            if source is None:
                continue
            input_signal = operation.input(0).signals[0]
            signals_to_split = list(operation.output(0).signals)[1:]
            for signal in signals_to_split:
                duplicate = cast(Operation, operation.copy())
                duplicate.graph_id = graph._graph_id_generator.next_id(
                    duplicate.type_name(), graph._used_ids
                )
                new_input = cast(Signal, input_signal.copy())
                new_input.graph_id = graph._graph_id_generator.next_id(
                    new_input.type_name(), graph._used_ids
                )
                new_input.set_source(source)
                new_input.set_destination(duplicate.input(0))
                signal.set_source(duplicate.output(0))
                if repeat:
                    selected_set.add(duplicate)
            if (
                repeat
                and signals_to_split
                and source.operation in selected_set
                and source.operation not in queued
            ):
                pending.append(source.operation)
                queued.add(source.operation)

        # Rebuild component indexes and traversal orders from the new wiring.
        return cast(SFG, graph.copy())

    def find_redundant_operations(self, delayed: bool = False) -> list[list[Operation]]:
        """
        Find groups of operations computing the same outputs.

        Operations must have equal parameters and equivalent input sources,
        including source output indices. Valid input swaps are considered, as
        are Addition and Subtraction expressed as AddSub operations. Equivalence
        propagates through duplicate chains, including chains of delays with
        equal initial values. Names, graph IDs, and timing metadata are ignored.

        Parameters
        ----------
        delayed : bool, default: False
            Also detect computations equivalent up to a uniform time shift.
            Delay chains are counted and common input delays may be moved
            across operations. Relative delays between inputs are preserved.
            This considers structural retiming only, ignoring initial values
            of delays crossed in the comparison. It does not retime the graph
            or make such groups directly suitable for merging.

        Returns
        -------
        list of lists of :class:`~b_asic.operation.Operation`
            Disjoint groups containing at least two operations from this graph,
            in depth-first order. The graph is not modified.

        See Also
        --------
        merge_redundant_operations : Merge a group of redundant operations.
        split_fanout : Duplicate operations across a fanout.

        Notes
        -----
        This is structural detection, not general symbolic simplification.
        Inputs, operations without outputs, and nested SFGs are excluded.
        Swaps that reorder outputs are excluded. Feedback is handled
        conservatively: equivalence must follow from already equivalent sources.
        Custom operations must encode their computational behavior in parameters.
        With *delayed*, custom operations must also be time invariant. Multirate
        operations are treated as boundaries and are not compared in this mode.
        """
        from b_asic._select import _input_variants  # noqa: PLC0415
        from b_asic.core_operations import (  # noqa: PLC0415
            Addition,
            AddSub,
            Subtraction,
        )

        def description(operation: Operation) -> tuple[type[Operation], dict]:
            kind = type(operation)
            parameters = dict(operation.params)
            if kind in (Addition, Subtraction, AddSub):
                if kind is not AddSub:
                    parameters["is_add"] = kind is Addition
                kind = AddSub
            return kind, parameters

        candidates = [
            operation
            for operation in self.operations
            if not isinstance(operation, (Input, Output, SFG))
            and operation.output_count
            and all(port.connected_source is not None for port in operation.inputs)
            and not (delayed and isinstance(operation, (Compression, Expansion)))
        ]
        variants = {
            operation: [
                (*description(variant), order)
                for variant, order in _input_variants(operation)
            ]
            for operation in candidates
        }

        representatives = {operation: operation for operation in self.operations}
        offsets = dict.fromkeys(self.operations, 0)

        def representative(operation: Operation) -> tuple[Operation, int]:
            offset = 0
            while representatives[operation] is not operation:
                offset += offsets[operation]
                operation = representatives[operation]
            return operation, offset

        def source_description(source: OutputPort) -> tuple[Operation, int, int]:
            original = source
            delay = 0
            visited = set()
            while delayed and type(source.operation) is Delay:
                operation = source.operation
                upstream = operation.input(0).connected_source
                if operation in visited or upstream is None:
                    # A delay-only feedback cycle has no non-delay source.
                    source = original
                    delay = 0
                    break
                visited.add(operation)
                delay += 1
                source = upstream
            root, offset = representative(source.operation)
            return root, source.index, delay + offset

        while True:
            changed = False
            buckets = defaultdict(list)
            for operation in candidates:
                sources = [
                    source_description(source)
                    for port in operation.inputs
                    if (source := port.connected_source) is not None
                ]
                common_delay = min((source[2] for source in sources), default=0)
                for kind, parameters, permutation in variants[operation]:
                    key = (
                        kind,
                        operation.output_count,
                        tuple(
                            (
                                sources[index][0],
                                sources[index][1],
                                sources[index][2] - common_delay,
                            )
                            for index in permutation
                        ),
                    )
                    for other_parameters, other, other_delay in buckets[key]:
                        try:
                            equal = bool(parameters == other_parameters)
                        except (TypeError, ValueError):
                            # Some custom parameters do not define scalar equality.
                            equal = False
                        if equal:
                            root, offset = representative(operation)
                            other_root, other_offset = representative(other)
                            if root is not other_root:
                                representatives[root] = other_root
                                offsets[root] = (
                                    common_delay - other_delay + other_offset - offset
                                )
                                changed = True
                    buckets[key].append((parameters, operation, common_delay))
            if not changed:
                break

        groups = defaultdict(list)
        for operation in candidates:
            groups[representative(operation)[0]].append(operation)
        return [group for group in groups.values() if len(group) > 1]

    def merge_redundant_operations(
        self, operations: Iterable[Operation] | None = None
    ) -> "SFG":
        """
        Return a copy with redundant groups merged into their first operations.

        Each output signal of a removed operation is connected to the output
        with the same index on the retained operation. Its name, graph ID,
        parameters, and timing metadata are preserved. The original graph is
        not modified. Multiple SFG output channels may share the retained
        operation's output port while remaining distinct interface outputs.

        Parameters
        ----------
        operations : iterable of :class:`~b_asic.operation.Operation` or None, optional
            At least two distinct operations belonging to this graph. They must
            belong to a single group returned by :meth:`find_redundant_operations`;
            a subset of a group is also accepted. Iterator order determines
            which operation is retained. If None or omitted, merge every group
            reported by :meth:`find_redundant_operations`, retaining the first
            operation in each group.

        Returns
        -------
        SFG
            A graph with all but the first operation in each selected group
            removed. If no redundant groups are found, return an unchanged copy.

        Raises
        ------
        TypeError
            If an element is not an operation.
        ValueError
            If fewer than two distinct operations are supplied, an operation
            does not belong to this graph, or the operations are not redundant.

        See Also
        --------
        find_redundant_operations : Find groups of redundant operations.
        split_fanout : Duplicate operations across a fanout.
        """
        if operations is None:
            groups = self.find_redundant_operations()
        else:
            selected = list(operations)
            if any(not isinstance(operation, Operation) for operation in selected):
                raise TypeError("All elements must be operations")
            if len(selected) < 2 or len(set(selected)) != len(selected):
                raise ValueError("At least two distinct operations must be supplied")
            if any(
                self.find_by_id(operation.graph_id) is not operation
                for operation in selected
            ):
                raise ValueError("All operations must belong to this SFG")
            selected_set = set(selected)
            if not any(
                selected_set.issubset(group)
                for group in self.find_redundant_operations()
            ):
                raise ValueError("The supplied operations are not redundant")
            groups = [selected]

        return self._merge_operation_groups(groups)

    def _merge_operation_groups(self, groups: Iterable[Sequence[Operation]]) -> "SFG":
        """Rewire known-equivalent groups on a copy, preserving signal IDs."""
        graph = cast(SFG, self.copy())
        for selected in groups:
            retained = cast(Operation, graph.find_by_id(selected[0].graph_id))
            for original in selected[1:]:
                redundant = cast(Operation, graph.find_by_id(original.graph_id))
                for index, output in enumerate(redundant.outputs):
                    for signal in list(output.signals):
                        signal.set_source(retained.output(index))
                for port in redundant.inputs:
                    for signal in list(port.signals):
                        signal.remove_source()
                        signal.remove_destination()

        # Rebuild component indexes and traversal orders from the new wiring.
        return cast(SFG, graph.copy())

    def simplify_delay_element_placement(self) -> "SFG":
        """
        Simplify an SFG by removing redundant delay elements.

        For example, two signals originating from the same starting point, each
        connected to a delay element will combine into a single delay element.

        Returns a copy of the simplified SFG.
        """
        sfg_copy = self()
        no_of_delays = len(sfg_copy.find_by_type(Delay))
        while True:
            for delay_element in sfg_copy.find_by_type(Delay):
                if len(delay_element.inputs[0].signals) > 0:
                    neighboring_delays = [
                        signal.destination.operation
                        for signal in delay_element.inputs[0].signals[0].source.signals
                        if isinstance(signal.destination.operation, Delay)
                    ]

                    if delay_element in neighboring_delays:
                        neighboring_delays.remove(delay_element)

                    for delay in neighboring_delays:
                        for output in delay.outputs[0].signals:
                            output.set_source(delay_element.outputs[0])
                        in_sig = delay.input(0).signals[0]
                        delay.input(0).remove_signal(in_sig)
                        in_sig.source.remove_signal(in_sig)
            sfg_copy = sfg_copy()
            if no_of_delays <= len(sfg_copy.find_by_type(Delay)):
                break
            no_of_delays = len(sfg_copy.find_by_type(Delay))

        return sfg_copy

    def _insert_operation_after_outputport(
        self, output_port: OutputPort, new_operation: Operation, port_index: int = 0
    ) -> None:
        for signal in output_port.signals[:]:
            signal.set_source(new_operation.output(port_index))
        new_operation.input(port_index).connect(output_port)

    def _insert_operation_before_inputport(
        self, input_port: InputPort, new_operation: Operation, port_index: int = 0
    ) -> None:
        input_port.signals[0].set_destination(new_operation.input(port_index))
        new_operation.output(port_index).add_signal(Signal(destination=input_port))

    def _insert_operation_before_signal(
        self, signal: Signal, new_operation: Operation
    ) -> None:
        output_port = signal.source
        output_port.remove_signal(signal)
        Signal(output_port, new_operation)
        signal.set_source(new_operation)

    def _insert_operation_after_signal(
        self, signal: Signal, new_operation: Operation
    ) -> None:
        input_port = signal.destination
        input_port.remove_signal(signal)
        Signal(new_operation, input_port)
        signal.set_destination(new_operation)

    def normalize_wdf_adaptors(self) -> "SFG":
        """
        Return a copy with minimal stored series and parallel WDF coefficients.

        Each adaptor makes its largest eligible coefficient dependent by
        moving the corresponding input and output together. This preserves
        the graph's external port order, including for nested SFGs. Symmetric
        adaptors and fixed reflection-free ports are unchanged.
        """
        from b_asic.wdf_operations import _SeriesParallelAdaptor  # noqa: PLC0415

        result = self()
        pending = result.operations
        while pending:
            operation = pending.pop()
            if isinstance(operation, _SeriesParallelAdaptor):
                operation.normalize()
            elif isinstance(operation, SFG):
                pending.extend(operation.operations)
        return result

    def swap_io_of_operation(self, operation_id: GraphID) -> None:
        """
        Swap the specified operation's inputs and, where applicable, outputs in place.

        Parameters
        ----------
        operation_id : :data:`~b_asic.types.GraphID`
            The GraphID of the operation to swap.
        """
        operation = cast(Operation, self.find_by_id(operation_id))
        if operation is not None:
            operation.swap_io()

    def remove_operation(self, operation_id: GraphID) -> Union["SFG", None]:
        """
        Return a copy without the specified operation, or None if it was not found.

        Raise ValueError if the operation has different numbers of input and
        output ports.

        Parameters
        ----------
        operation_id : :data:`~b_asic.types.GraphID`
            The GraphID of the operation to remove.
        """
        sfg_copy = self()
        operation = cast(Operation, sfg_copy.find_by_id(operation_id))
        if operation is None:
            return None

        if operation.input_count != operation.output_count:
            raise ValueError(
                "Different number of input and output ports of operation with"
                " the specified id"
            )

        for i, outport in enumerate(operation.outputs):
            if outport.signal_count > 0:
                if (
                    operation.input(i).signal_count > 0
                    and operation.input(i).signals[0].source is not None
                ):
                    in_sig = operation.input(i).signals[0]
                    source_port = cast(OutputPort, in_sig.source)
                    source_port.remove_signal(in_sig)
                    operation.input(i).remove_signal(in_sig)
                    for out_sig in outport.signals.copy():
                        out_sig.set_source(source_port)
                else:
                    for out_sig in outport.signals.copy():
                        out_sig.remove_source()
            else:
                if operation.input(i).signal_count > 0:
                    in_sig = operation.input(i).signals[0]
                    operation.input(i).remove_signal(in_sig)

        return sfg_copy()

    def get_precedence_list(self) -> Sequence[Sequence[OutputPort]]:
        """
        Group output ports by precedence step.

        Each entry lists the ports evaluated in that step. The result is cached
        for subsequent calls.
        """
        if self._precedence_list:
            return self._precedence_list

        # Find all operations with only outputs and no inputs.
        no_input_ops = list(filter(lambda op: op.input_count == 0, self.operations))
        delay_ops = self.find_by_type(Delay)

        # Find all first iter output ports for precedence
        first_iter_ports = [
            output for op in (no_input_ops + delay_ops) for output in op.outputs
        ]

        self._precedence_list = self._traverse_for_precedence_list(first_iter_ports)

        return self._precedence_list

    @_with_default_plot_font
    def precedence_histogram(self, ax: Axes | None = None, **kwargs) -> Axes:
        """
        Plot the number of operations in each precedence step as bars.

        Steps are numbered from zero, as in :attr:`precedence_graph`. Counts
        follow :meth:`get_precedence_list`, excluding Delay, Input, DontCare,
        Constant, Output, and Sink operations (including their subclasses).
        Step positions are preserved even when a step's count is zero.
        An operation with multiple output ports is counted once per step. Precedence steps
        describe dependencies, without accounting for operation latencies or
        resource limits.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to draw on. If omitted, create a new figure and axes.
        **kwargs
            Keyword arguments passed to :meth:`matplotlib.axes.Axes.bar`,
            such as ``color``, ``width``, and ``label``.

        Returns
        -------
        matplotlib.axes.Axes
            Axes containing the bar diagram. Access its figure through
            ``ax.figure`` to display or save the plot.
        """
        from b_asic.core_operations import Constant  # noqa: PLC0415
        from b_asic.utility_operations import DontCare, Sink  # noqa: PLC0415

        excluded = (Delay, Input, DontCare, Constant, Output, Sink)
        counts = [
            len(
                {
                    port.operation
                    for port in ports
                    if not isinstance(port.operation, excluded)
                }
            )
            for ports in self.get_precedence_list()
        ]
        if ax is None:
            _, ax = plt.subplots(layout="constrained")
        ax.bar(range(len(counts)), counts, **kwargs)
        ax.set_xlabel("Precedence step")
        ax.set_ylabel("Number of operations")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylim(bottom=0)
        return ax

    def show_precedence_graph(self) -> None:
        """
        Open the precedence graph in the system viewer.
        """
        self.precedence_graph.view()

    @property
    def precedence_graph(self) -> Digraph:
        """
        The SFG in precedence form in Graphviz format.

        This can be rendered in enriched shells.
        """
        p_list = self.get_precedence_list()
        pg = Digraph()
        pg.attr(rankdir="LR", fontname=DEFAULT_FONT_FAMILY)
        pg.attr("node", fontname=DEFAULT_FONT_FAMILY)
        pg.attr("edge", fontname=DEFAULT_FONT_FAMILY)

        # Creates nodes for each output port in the precedence list
        for i, ports in enumerate(p_list):
            with pg.subgraph(name=f"cluster_{i}") as sub:
                sub.attr(label=f"N{i}")
                for port in ports:
                    port_string = port.name
                    if port.operation.output_count > 1:
                        sub.node(
                            port_string,
                            shape="rectangle",
                            height="0.1",
                            width="0.1",
                        )
                    else:
                        sub.node(
                            port_string,
                            shape="rectangle",
                            label=port.operation.graph_id,
                            height="0.1",
                            width="0.1",
                        )
        # Creates edges for each output port and creates nodes for each operation
        # and edges for them as well
        for ports in p_list:
            for port in ports:
                source_label = port.operation.graph_id
                node_node = port.name
                for signal in port.signals:
                    destination = cast(InputPort, signal.destination)
                    destination_label = destination.operation.graph_id
                    destination_node = (
                        destination_label + "In"
                        if isinstance(destination.operation, Delay)
                        else destination_label
                    )
                    pg.edge(node_node, destination_node)
                    pg.node(
                        destination_node,
                        label=destination_label,
                        shape=_OPERATION_SHAPE[destination.operation.type_name()],
                    )
                source_node = (
                    source_label + "Out"
                    if port.operation.type_name() == Delay.type_name()
                    else source_label
                )
                pg.edge(source_node, node_node)
                pg.node(
                    source_node,
                    label=source_label,
                    shape=_OPERATION_SHAPE[port.operation.type_name()],
                )

        return pg

    def print_precedence_graph(self) -> None:
        """
        Print a representation of the SFG precedence list to the standard out.

        If the precedence list already has been calculated then it uses the
        cached version, otherwise it calculates the precedence list and then
        prints it.
        """
        precedence_list = self.get_precedence_list()

        line = "-" * 120
        out_str = StringIO()
        out_str.write(line)

        printed_ops = set()

        for iter_num, iterable in enumerate(precedence_list, start=1):
            for outport_num, outport in enumerate(iterable, start=1):
                if outport not in printed_ops:
                    # Only print once per operation, even if it has multiple outports
                    out_str.write("\n")
                    out_str.write(str(iter_num))
                    out_str.write(".")
                    out_str.write(str(outport_num))
                    out_str.write(" \t")
                    out_str.write(outport.operation._graph_str())
                    printed_ops.add(outport)

            out_str.write("\n")
            out_str.write(line)

        print(out_str.getvalue())

    def get_operations_topological_order(self) -> Iterable[Operation]:
        """
        Return operations in evaluation order, treating delays as state sources.

        Inputs to delays belong to the next iteration and do not constrain this
        order. All other operations follow their input sources. Delay states must
        be updated after evaluating the entire graph. Flatten nested SFGs first
        when feedback passes through delays inside them.

        A cycle without a delay raises RuntimeError. The order is cached.
        """
        if self._operations_topological_order or not self.operations:
            return self._operations_topological_order

        remaining_inputs = {
            op: 0 if isinstance(op, Delay) else op.input_count for op in self.operations
        }
        roots = deque(op for op, count in remaining_inputs.items() if count == 0)
        top_order = []
        p_queue = PriorityQueue()
        p_queue_entry_num = itertools.count()

        while roots or not p_queue.empty():
            op = roots.popleft() if p_queue.empty() else p_queue.get()[2]
            top_order.append(op)
            # Count signal destinations, including repeated uses of one source.
            for port in op.outputs:
                for signal in port.signals:
                    destination = signal.destination
                    if destination is None:
                        raise ValueError("Missing destination in signal.")
                    neighbor = destination.operation
                    if isinstance(neighbor, Delay):
                        continue
                    remaining_inputs[neighbor] -= 1
                    if remaining_inputs[neighbor] == 0:
                        p_queue.put(
                            (-neighbor.output_count, -next(p_queue_entry_num), neighbor)
                        )

        if len(top_order) != len(self.operations):
            raise RuntimeError(
                "Direct feedback loop detected when ordering operations."
            )

        self._operations_topological_order = top_order
        return self._operations_topological_order

    def set_latency_of_type_name(self, type_name: TypeName, latency: int) -> None:
        """
        Set the latency of all components with the given type name.

        Parameters
        ----------
        type_name : :data:`~b_asic.types.TypeName`
            The type name of the operation. For example, obtained as
            ``Addition.type_name()``.
        latency : int
            The latency of the operation.
        """
        for op in self.find_by_type_name(type_name):
            cast(Operation, op).set_latency(latency)

    def set_latency_of_type(
        self, operation_type: type[Operation], latency: int
    ) -> None:
        """
        Set the latency of all operations with the given type.

        Parameters
        ----------
        operation_type : type of :class:`~b_asic.operation.Operation`
            The operation type. For example, ``Addition``.
        latency : int
            The latency of the operation.
        """
        for op in self.find_by_type(operation_type):
            cast(Operation, op).set_latency(latency)

    def set_execution_time_of_type_name(
        self, type_name: TypeName, execution_time: int
    ) -> None:
        """
        Set the execution time of all operations with the given type name.

        Parameters
        ----------
        type_name : :data:`~b_asic.types.TypeName`
            The type name of the operation. For example, obtained as
            ``Addition.type_name()``.
        execution_time : int
            The execution time of the operation.
        """
        for op in self.find_by_type_name(type_name):
            cast(Operation, op).execution_time = execution_time

    def set_execution_time_of_type(
        self, operation_type: type[Operation], execution_time: int
    ) -> None:
        """
        Set the execution time of all operations with the given type.

        Parameters
        ----------
        operation_type : type of :class:`~b_asic.operation.Operation`
            The operation type. For example, ``Addition``.
        execution_time : int
            The execution time of the operation.
        """
        for op in self.find_by_type(operation_type):
            cast(Operation, op).execution_time = execution_time

    def set_latency_offsets_of_type_name(
        self, type_name: TypeName, latency_offsets: dict[str, int]
    ) -> None:
        """
        Set the latency offsets of all operations with the given type name.

        Parameters
        ----------
        type_name : :data:`~b_asic.types.TypeName`
            The type name of the operation. For example, obtained as
            ``Addition.type_name()``.
        latency_offsets : {"in1": int, ...}
            The latency offsets of the inputs and outputs.
        """
        for op in self.find_by_type_name(type_name):
            cast(Operation, op).set_latency_offsets(latency_offsets)

    def set_latency_offsets_of_type(
        self, operation_type: type[Operation], latency_offsets: dict[str, int]
    ) -> None:
        """
        Set the latency offsets of all operations with the given type.

        Parameters
        ----------
        operation_type : type of :class:`~b_asic.operation.Operation`
            The operation type. For example, ``Addition``.
        latency_offsets : {"in1": int, ...}
            The latency offsets of the inputs and outputs.
        """
        for op in self.find_by_type(operation_type):
            cast(Operation, op).set_latency_offsets(latency_offsets)

    def set_port_mapping_of_type_name(
        self, type_name: TypeName, port_mapping: dict[str, int] | None
    ) -> None:
        """
        Set physical port mappings for operations with the given type name.

        See :meth:`Operation.set_port_mapping` for mapping and reset semantics.
        """
        for op in self.find_by_type_name(type_name):
            cast(Operation, op).set_port_mapping(port_mapping)

    def set_port_mapping_of_type(
        self, operation_type: type[Operation], port_mapping: dict[str, int] | None
    ) -> None:
        """
        Set physical port mappings for operations with the given type.

        For example, ``sfg.set_port_mapping_of_type(Addition,
        {"in0": 0, "in1": 0})`` shares the two logical inputs of each addition.
        See :meth:`Operation.set_port_mapping` for mapping and reset semantics.
        """
        for op in self.find_by_type(operation_type):
            cast(Operation, op).set_port_mapping(port_mapping)

    def _traverse_for_precedence_list(
        self, first_iter_ports: list[OutputPort]
    ) -> list[list[OutputPort]]:
        # Find dependencies of output ports and input ports.
        remaining_inports_per_operation = {op: op.input_count for op in self.operations}

        # Traverse output ports for precedence
        curr_iter_ports = first_iter_ports
        precedence_list = []

        while curr_iter_ports:
            # Add the found ports to the current iter
            precedence_list.append(curr_iter_ports)

            next_iter_ports = []

            for outport in curr_iter_ports:
                for signal in outport.signals:
                    new_input_port = signal.destination
                    # Do not traverse over delays.
                    if new_input_port is not None and not isinstance(
                        new_input_port.operation, Delay
                    ):
                        new_op = new_input_port.operation
                        remaining_inports_per_operation[new_op] -= 1
                        if remaining_inports_per_operation[new_op] == 0:
                            next_iter_ports.extend(new_op.outputs)

            curr_iter_ports = next_iter_ports

        return precedence_list

    def _refresh_components(self) -> None:
        """Reindex connected components in place after rewiring owned operations."""
        from b_asic.utility_operations import DontCare, Probe, Sink  # noqa: PLC0415

        operations = self.operations
        roots: list[Operation] = [
            op
            for op in operations
            if (
                isinstance(op, (Sink, Probe))
                and op.input(0).connected_source is not None
            )
            or (
                isinstance(op, SFG)
                and op.has_probes
                and any(port.signals for port in (*op.inputs, *op.outputs))
                and all(port.connected_source is not None for port in op.inputs)
            )
        ]
        roots.extend(
            op for op in operations if isinstance(op, DontCare) and op.output(0).signals
        )
        self._components_by_id = {}
        self._components_by_name = defaultdict(list)
        self._components_dfs_order = []
        self._operations_dfs_order = []
        self._operations_topological_order = []
        self._precedence_list = []
        self._original_components_to_new = {}
        self._original_input_signals_to_indices = {}
        self._original_output_signals_to_indices = {}

        # Mirror construction order without copying or reconnecting components.
        # Keep reserved IDs and the generator so removed IDs are never reused.
        for index, input_operation in enumerate(self._input_operations):
            self._add_component_unconnected_copy(input_operation, _copy=False)
            for signal in input_operation.output(0).signals:
                self._add_component_unconnected_copy(signal, _copy=False)
                self._original_input_signals_to_indices[signal] = index
        for index, output_operation in enumerate(self._output_operations):
            self._add_component_unconnected_copy(output_operation, _copy=False)
            for signal in output_operation.input(0).signals:
                if signal not in self._original_components_to_new:
                    self._add_component_unconnected_copy(signal, _copy=False)
                self._original_output_signals_to_indices[signal] = index

        outputs = set(self._output_operations)
        for signal in self._original_input_signals_to_indices:
            destination = signal.destination
            if destination is None:
                raise ValueError("Signal without destination in SFG")
            if destination.operation not in self._original_components_to_new:
                self._add_operation_connected_tree_copy(
                    destination.operation, _copy=False
                )
            elif destination.operation in outputs:
                input_source = cast(OutputPort, signal.source)
                self._components_dfs_order.extend(
                    [input_source.operation, signal, destination.operation]
                )
                for operation in (input_source.operation, destination.operation):
                    if operation not in self._operations_dfs_order:
                        self._operations_dfs_order.append(operation)
        for signal in self._original_output_signals_to_indices:
            source = signal.source
            if source is None:
                raise ValueError("Signal without source in SFG")
            if source.operation not in self._original_components_to_new:
                self._add_operation_connected_tree_copy(source.operation, _copy=False)
        for operation in roots:
            if operation not in self._original_components_to_new:
                self._add_operation_connected_tree_copy(operation, _copy=False)

    def _add_component_unconnected_copy(
        self, original_component: GraphComponent, *, _copy: bool = True
    ) -> GraphComponent:
        if original_component in self._original_components_to_new:
            graph_id = original_component.name or (
                original_component.graph_id or original_component.type_name()
            )
            raise ValueError(f"Tried to add duplicate SFG component: {graph_id}")
        new_component = original_component.copy() if _copy else original_component
        self._original_components_to_new[original_component] = new_component
        existing_ids = self._used_ids if _copy else self._components_by_id
        if not new_component.graph_id or new_component.graph_id in existing_ids:
            new_id = self._graph_id_generator.next_id(
                new_component.type_name(), self._used_ids
            )
            new_component.graph_id = new_id
        self._used_ids.add(new_component.graph_id)
        self._components_by_id[new_component.graph_id] = new_component
        self._components_by_name[new_component.name].append(new_component)
        return new_component

    def _add_operation_connected_tree_copy(
        self, start_op: Operation, *, _copy: bool = True
    ) -> None:
        op_stack = deque([start_op])
        while op_stack:
            original_op = op_stack.pop()
            # Add or get the new copy of the operation.
            if original_op not in self._original_components_to_new:
                new_op = cast(
                    Operation,
                    self._add_component_unconnected_copy(original_op, _copy=_copy),
                )
                self._components_dfs_order.append(new_op)
                self._operations_dfs_order.append(new_op)
            else:
                new_op = cast(Operation, self._original_components_to_new[original_op])

            # Connect input ports to new signals.
            for original_input_port in original_op.inputs:
                if original_input_port.signal_count < 1:
                    graph_id = original_op.name or (
                        original_op.graph_id or original_op.type_name()
                    )
                    raise ValueError(
                        f"Unconnected input port in SFG. Operation: {graph_id}"
                    )

                for original_signal in original_input_port.signals:
                    # Check if the signal is one of the SFG's input signals.
                    if original_signal in self._original_input_signals_to_indices:
                        # New signal already created during first step of constructor.
                        new_signal = cast(
                            Signal,
                            self._original_components_to_new[original_signal],
                        )

                        new_signal.set_destination(
                            new_op.input(original_input_port.index)
                        )

                        source = cast(OutputPort, new_signal.source)
                        self._components_dfs_order.extend(
                            [new_signal, source.operation]
                        )
                        if source.operation not in self._operations_dfs_order:
                            self._operations_dfs_order.append(source.operation)

                    # Check if the signal has not been added before.
                    elif original_signal not in self._original_components_to_new:
                        if original_signal.source is None:
                            dest = (
                                original_signal.destination.operation.name
                                if original_signal.destination is not None
                                else "None"
                            )
                            raise ValueError(
                                "Dangling signal without source in SFG"
                                f" (destination: {dest})"
                            )

                        new_signal = cast(
                            Signal,
                            self._add_component_unconnected_copy(
                                original_signal, _copy=_copy
                            ),
                        )

                        new_signal.set_destination(
                            new_op.input(original_input_port.index)
                        )

                        self._components_dfs_order.append(new_signal)

                        original_connected_op = original_signal.source.operation
                        # Check if connected Operation has been added before.
                        if original_connected_op in self._original_components_to_new:
                            component = cast(
                                Operation,
                                self._original_components_to_new[original_connected_op],
                            )
                            # Set source to the already added operations port.
                            new_signal.set_source(
                                component.output(original_signal.source.index)
                            )
                        else:
                            # Create new operation, set signal source to it.
                            new_connected_op = cast(
                                Operation,
                                self._add_component_unconnected_copy(
                                    original_connected_op, _copy=_copy
                                ),
                            )
                            new_signal.set_source(
                                new_connected_op.output(original_signal.source.index)
                            )

                            self._components_dfs_order.append(new_connected_op)
                            self._operations_dfs_order.append(new_connected_op)

                            # Add connected operation to queue of operations to visit.
                            op_stack.append(original_connected_op)

            # Connect output ports.
            for original_output_port in original_op.outputs:
                for original_signal in original_output_port.signals:
                    # Check if the signal is one of the SFG's output signals.
                    if original_signal in self._original_output_signals_to_indices:
                        # New signal already created during first step of constructor.
                        new_signal = cast(
                            Signal,
                            self._original_components_to_new[original_signal],
                        )

                        new_signal.set_source(new_op.output(original_output_port.index))

                        destination = cast(InputPort, new_signal.destination)
                        self._components_dfs_order.extend(
                            [new_signal, destination.operation]
                        )
                        self._operations_dfs_order.append(destination.operation)

                    # Check if signal has not been added before.
                    elif original_signal not in self._original_components_to_new:
                        if original_signal.source is None:
                            raise ValueError(
                                "Dangling signal ({original_signal}) without"
                                " source in SFG"
                            )

                        new_signal = cast(
                            Signal,
                            self._add_component_unconnected_copy(
                                original_signal, _copy=_copy
                            ),
                        )
                        new_signal.set_source(new_op.output(original_output_port.index))

                        self._components_dfs_order.append(new_signal)
                        original_destination = cast(
                            InputPort, original_signal.destination
                        )
                        if original_destination is None:
                            raise ValueError(
                                f"Signal ({original_signal}) without destination in SFG"
                            )

                        original_connected_op = original_destination.operation
                        if original_connected_op is None:
                            raise ValueError(
                                "Signal with empty destination port"
                                f" ({original_destination}) in SFG"
                            )
                        # Check if connected operation has been added.
                        if original_connected_op in self._original_components_to_new:
                            # Set destination to the already connected operations port.
                            new_signal.set_destination(
                                cast(
                                    Operation,
                                    self._original_components_to_new[
                                        original_connected_op
                                    ],
                                ).input(original_destination.index)
                            )
                        else:
                            # Create new operation, set destination to it.
                            new_connected_op = cast(
                                Operation,
                                (
                                    self._add_component_unconnected_copy(
                                        original_connected_op, _copy=_copy
                                    )
                                ),
                            )
                            new_signal.set_destination(
                                new_connected_op.input(original_destination.index)
                            )

                            self._components_dfs_order.append(new_connected_op)
                            self._operations_dfs_order.append(new_connected_op)

                            # Add connected operation to the queue of operations
                            # to visit.
                            op_stack.append(original_connected_op)

    def _evaluate_source(
        self,
        src: OutputPort,
        results: MutableResultMap,
        delays: MutableDelayMap,
        prefix: str,
        deferred_delays: DelayQueue,
    ) -> Num:
        key_base = (
            (prefix + "." + src.operation.graph_id)
            if prefix
            else src.operation.graph_id
        )
        key = src.operation.key(src.index, key_base)
        if key in results:
            value = results[key]
            if value is None:
                raise RuntimeError(
                    "Direct feedback loop detected when evaluating operation."
                )
            return value

        value = src.operation.current_output(src.index, delays, key_base)
        results[key] = value
        if value is None:
            value = self._do_evaluate_source(
                key_base,
                key,
                src,
                results,
                delays,
                prefix,
                deferred_delays,
            )
        else:
            # Evaluate later. Use current value for now.
            deferred_delays.append((key_base, key, src))
        return value

    def _do_evaluate_source(
        self,
        key_base: str,
        key: ResultKey,
        src: OutputPort,
        results: MutableResultMap,
        delays: MutableDelayMap,
        prefix: str,
        deferred_delays: DelayQueue,
    ) -> Num:
        input_values = [
            self._evaluate_source(
                input_port.signals[0].source,
                results,
                delays,
                prefix,
                deferred_delays,
            )
            for input_port in src.operation.inputs
        ]
        if isinstance(src.operation, Delay) and input_values:
            delays[key] = input_values[0]
            return results[key]
        value = src.operation.evaluate_output(
            src.index,
            input_values,
            results,
            delays,
            key_base,
        )
        results[key] = value
        return value

    def _resolve_graph_id_or_name(self, identifier: "GraphID") -> "GraphID":
        if identifier in self._components_by_id:
            return identifier
        matches = self._components_by_name.get(identifier, [])
        if len(matches) == 1:
            return matches[0].graph_id
        if len(matches) > 1:
            raise ValueError(
                f"{identifier!r} matches multiple components; use a GraphID instead"
            )
        raise ValueError(
            f"{identifier!r} is neither a valid GraphID nor a unique operation name"
        )

    def display(
        self,
        info: Literal["none", "id", "l1-norm", "l2-norm"] = "none",
        engine: str | None = None,
        branch_node: bool = True,
        port_numbering: bool = True,
        splines: Literal["spline", "line", "ortho", "polyline", "curved"] = "spline",
        input_order: list["GraphID"] | None = None,
        output_order: list["GraphID"] | None = None,
        show_op_params: bool = False,
        direction: Literal["LR", "TB"] = "LR",
        ranksep: float | None = None,
        nodesep: float | None = None,
        size: tuple[float, float] | None = None,
        force_size: bool = False,
        fontname: str | None = DEFAULT_FONT_FAMILY,
        fontsize: float | None = None,
        *,
        _interactive: bool = False,
        colored: bool = False,
        show_ids: bool = True,
        title: str | None = None,
    ) -> Digraph:
        """
        Return a Digraph of the SFG.

        Can be directly displayed in IPython.

        Parameters
        ----------
        info : {"none", "id", "l1-norm", "l2-norm"}, default: "none"
            Information to show for each signal in the graph.
                - "none": Do not show any signal information.
                - "id": Show the graph_id of each signal.
                - "l1-norm": Show the L1 norm of the impulse response (worst-case magnitude for inputs in [-1, 1]).
                - "l2-norm": Show the L2 norm of the impulse response (signal energy for unit-energy inputs).
        engine : str, optional
            Graphviz layout engine to be used, see https://graphviz.org/documentation/.
            Most common are "dot" and "neato". Default is None leading to dot.
        branch_node : bool, default: True
            Add a branch node in case the fan-out of a signal is two or more.
        port_numbering : bool, default: True
            Show the port number in case the number of ports (input or output) is two or
            more.
        splines : {"spline", "line", "ortho", "polyline", "curved"}, default: "spline"
            Spline style, see https://graphviz.org/docs/attrs/splines/ for more info.
        input_order : list of :data:`~b_asic.types.GraphID` or operation name, optional
            Top-to-bottom ordering of input nodes.
            Defaults to the SFG's natural input order.
        output_order : list of :data:`~b_asic.types.GraphID` or operation name, optional
            Top-to-bottom ordering of output nodes.
            Defaults to the SFG's natural output order.
        show_op_params : bool, default: False
            Annotate each operation node with its non-default-valued parameters.
        direction : {"LR", "TB"}, default: "LR"
            Direction of the graph layout.
                - "LR": Left-to-right (inputs on the left, outputs on the right).
                - "TB": Top-to-bottom (inputs at the top, outputs at the bottom).
        ranksep : float, optional
            Separation between ranks in inches. Default is graphviz's default (0.5).
        nodesep : float, optional
            Minimum separation between nodes in the same rank, in inches.
            Default is graphviz's default (0.25).
        size : tuple of (float, float), optional
            Maximum bounding box of the drawing as ``(width, height)`` in
            inches, e.g. ``(10, 5)``.
        force_size : bool, default: False
            When True, the ``size`` bounding box is treated as an exact target
            and graphviz scales the entire drawing (including fonts) to fill
            it.
        fontname : str, optional
            Font name for all node and edge labels. Defaults to
            ``b_asic._preferences.DEFAULT_FONT_FAMILY``, None uses Graphviz's default.
        fontsize : float, optional
            Font size (in points) for all node and edge labels.
            Note: if ``force_size=True``, graphviz will scale fonts
            along with the rest of the drawing to meet the exact size target.
        colored : bool, default: False
            Fill input/output, delay, and other operation nodes with distinct colors.
        show_ids : bool, default: True
            Show graph IDs alongside operation names. Unnamed operations always show
            their graph ID.
        title : str, optional
            Graph title, shown using Graphviz's graph label. None uses the SFG name
            if set. An empty string hides the title.
        """
        dg = Digraph()
        _graph_attrs: dict[str, str] = {"rankdir": direction, "splines": splines}
        _title = self.name if title is None else title
        if _title:
            _graph_attrs.update(label=escape(_title), labelloc="t")
        if ranksep is not None:
            _graph_attrs["ranksep"] = str(ranksep)
        if nodesep is not None:
            _graph_attrs["nodesep"] = str(nodesep)
        if size is not None:
            _graph_attrs["size"] = (
                f"{size[0]},{size[1]}!" if force_size else f"{size[0]},{size[1]}"
            )
        if size is not None:
            _graph_attrs["ratio"] = "fill"
        if fontname is not None:
            _graph_attrs["fontname"] = fontname
        if fontsize is not None:
            _graph_attrs["fontsize"] = str(fontsize)
        dg.attr(**_graph_attrs)
        if fontname is not None or fontsize is not None:
            _node_attrs: dict[str, str] = {}
            if fontname is not None:
                _node_attrs["fontname"] = fontname
            if fontsize is not None:
                _node_attrs["fontsize"] = str(fontsize)
            dg.attr("node", **_node_attrs)
            dg.attr("edge", **_node_attrs)
        _out_port = "s" if direction == "TB" else "e"
        _in_port = "n" if direction == "TB" else "w"
        branch_nodes = set()
        if engine is not None:
            dg.engine = engine
        _l1_norms = self.get_l1_norms(all_nodes=True) if info == "l1-norm" else None
        _l2_norms = self.get_l2_norms(all_nodes=True) if info == "l2-norm" else None
        for op in self._components_by_id.values():
            if isinstance(op, Signal):
                source = cast(OutputPort, op.source)
                destination = cast(InputPort, op.destination)
                source_name = (
                    source.name
                    if branch_node and source.signal_count > 1
                    else source.operation.graph_id
                )
                label = None
                match info:
                    case "none":
                        pass
                    case "id":
                        label = op.graph_id
                    case "l1-norm":
                        if isinstance(source.operation, Input):
                            val = 1.0
                        else:
                            port_key = source.operation.key(
                                source.index, source.operation.graph_id
                            )
                            val = _l1_norms.get(port_key)
                        label = f"{val:.4g}" if val is not None else None
                    case "l2-norm":
                        if isinstance(source.operation, Input):
                            val = 1.0
                        else:
                            port_key = source.operation.key(
                                source.index, source.operation.graph_id
                            )
                            val = _l2_norms.get(port_key)
                        label = f"{val:.4g}" if val is not None else None
                    case _:
                        raise ValueError(f"Invalid info: {info}")

                taillabel = (
                    str(source.index)
                    if source.operation.output_count > 1
                    and (not branch_node or source.signal_count == 1)
                    and port_numbering
                    else None
                )
                headlabel = (
                    str(destination.index)
                    if destination.operation.input_count > 1 and port_numbering
                    else None
                )
                dg.edge(
                    source_name + f":{_out_port}"
                    if isinstance(source.operation, Input) and source.signal_count == 1
                    else source_name,
                    destination.operation.graph_id + f":{_in_port}"
                    if isinstance(destination.operation, Output)
                    else destination.operation.graph_id,
                    label=label,
                    taillabel=taillabel,
                    headlabel=headlabel,
                    **({"id": f"sfg-signal-{op.graph_id}"} if _interactive else {}),
                )
                if (
                    branch_node
                    and source.signal_count > 1
                    and source_name not in branch_nodes
                ):
                    branch_nodes.add(source_name)
                    dg.node(
                        source_name,
                        shape="point",
                        **({"id": f"sfg-branch-{source_name}"} if _interactive else {}),
                    )
                    taillabel = (
                        str(source.index)
                        if source.operation.output_count > 1 and port_numbering
                        else None
                    )
                    dg.edge(
                        source.operation.graph_id + f":{_out_port}"
                        if isinstance(source.operation, Input)
                        else source.operation.graph_id,
                        source_name,
                        arrowhead="none",
                        taillabel=taillabel,
                        **({"id": f"sfg-trunk-{source_name}"} if _interactive else {}),
                    )
            else:
                _param_str = ""
                if show_op_params:
                    _init_defaults = {
                        name: p.default
                        for name, p in inspect.signature(
                            op.__class__.__init__
                        ).parameters.items()
                        if p.default is not inspect.Parameter.empty
                    }
                    _nontrivial = {
                        k: v
                        for k, v in op.params.items()
                        if v != _init_defaults.get(k, inspect.Parameter.empty)
                    }
                    if _nontrivial:
                        _param_str = "\n" + ", ".join(
                            f"{k}={v}" for k, v in _nontrivial.items()
                        )
                _base_label = (
                    f"{op.name}\n({op.graph_id})"
                    if op.name and show_ids
                    else op.name or op.graph_id
                )
                _node_style = {}
                if colored:
                    _color = (
                        IO_CLUSTER_COLOR
                        if isinstance(op, (Input, Output))
                        else MEMORY_CLUSTER_COLOR
                        if isinstance(op, Delay)
                        else PE_CLUSTER_COLOR
                    )
                    _node_style = {
                        "style": "filled",
                        "fillcolor": f"#{''.join(f'{value:02X}' for value in _color)}",
                    }
                if direction == "TB" and isinstance(op, (Input, Output)):
                    _shape = "invhouse"
                    dg.node(
                        op.graph_id,
                        shape=_shape,
                        label=_base_label + _param_str
                        if _param_str or op.name
                        else None,
                        margin="0.05,0.02",
                        **({"id": f"sfg-op-{op.graph_id}"} if _interactive else {}),
                        **_node_style,
                    )
                else:
                    _shape = _OPERATION_SHAPE[op.type_name()]
                    dg.node(
                        op.graph_id,
                        shape=_shape,
                        label=_base_label + _param_str
                        if _param_str or op.name
                        else None,
                        **({"id": f"sfg-op-{op.graph_id}"} if _interactive else {}),
                        **_node_style,
                    )
        _input_order = (
            [self._resolve_graph_id_or_name(x) for x in input_order]
            if input_order is not None
            else [op.graph_id for op in self._input_operations]
        )
        _output_order = (
            [self._resolve_graph_id_or_name(x) for x in output_order]
            if output_order is not None
            else [op.graph_id for op in self._output_operations]
        )
        for gid in _input_order:
            if not isinstance(self.find_by_id(gid), Input):
                raise ValueError(
                    f"{gid!r} is not an Input operation; only Input operations are"
                    " allowed in input_order."
                )
        for gid in _output_order:
            if not isinstance(self.find_by_id(gid), Output):
                raise ValueError(
                    f"{gid!r} is not an Output operation; only Output operations are"
                    " allowed in output_order."
                )
        if len(_input_order) > 1:
            with dg.subgraph() as s:
                s.attr(rank="source")
                for node_id in _input_order:
                    s.node(node_id)
                for a, b in itertools.pairwise(_input_order):
                    s.edge(a, b, style="invis")
        if len(_output_order) > 1:
            with dg.subgraph() as s:
                s.attr(rank="sink")
                for node_id in _output_order:
                    s.node(node_id)
                for a, b in itertools.pairwise(_output_order):
                    s.edge(a, b, style="invis")
        return dg

    def _repr_mimebundle_(self, include=None, exclude=None):
        return self.display()._repr_mimebundle_(include=include, exclude=exclude)

    def _repr_jpeg_(self):
        import subprocess  # noqa: PLC0415

        # Force Graphviz to output valid formats and check if jpeg or jpg is available
        supported = subprocess.run(
            ["dot", "-T?"], capture_output=True, check=False
        ).stderr
        if b"jpeg" not in supported and b"jpg" not in supported:
            return None
        return self.display()._repr_mimebundle_(include=["image/jpeg"])["image/jpeg"]

    def _repr_png_(self):
        return self.display()._repr_mimebundle_(include=["image/png"])["image/png"]

    def _repr_svg_(self):
        return self.display()._repr_mimebundle_(include=["image/svg+xml"])[
            "image/svg+xml"
        ]

    # SVG is valid HTML. This is useful for e.g. sphinx-gallery
    _repr_html_ = _repr_svg_

    def show(
        self,
        fmt: str | None = None,
        info: Literal["none", "id", "l1-norm", "l2-norm"] = "none",
        engine: str | None = None,
        branch_node: bool = True,
        port_numbering: bool = True,
        splines: Literal["spline", "line", "ortho", "polyline", "curved"] = "spline",
        input_order: list["GraphID"] | None = None,
        output_order: list["GraphID"] | None = None,
        show_op_params: bool = False,
        direction: Literal["LR", "TB"] = "LR",
        ranksep: float | None = None,
        nodesep: float | None = None,
        size: tuple[float, float] | None = None,
        force_size: bool = False,
        fontname: str | None = DEFAULT_FONT_FAMILY,
        fontsize: float | None = None,
        colored: bool = False,
        show_ids: bool = True,
        title: str | None = None,
        legend: bool = True,
    ) -> None:
        """
        Open an interactive SVG of the SFG in the default web browser.

        The SVG is stored in a temporary directory. Clicking a signal highlights
        all branches from the same output port and their connected operations.
        Clicking an operation highlights it in orange, its connected signals in
        magenta, and operations on those signals in blue. Clicking an operation
        type in the SVG legend highlights only operations of that type. The
        legend can be shown or hidden with its heading. Click the background or
        press Escape to clear the selection.

        Parameters
        ----------
        fmt : str, optional
            File format of the generated graph. Output formats can be found at
            https://www.graphviz.org/doc/info/output.html
            Defaults to an interactive SVG. Explicit "svg" also enables
            interaction. Other formats use the default system viewer.
        engine : str, optional
            Graphviz layout engine to be used, see https://graphviz.org/documentation/.
            Most common are "dot" and "neato". Default is None leading to dot.
        branch_node : bool, default: True
            Add a branch node in case the fan-out of a signal is two or more.
        port_numbering : bool, default: True
            Show the port number in case the number of ports (input or output) is two or
            more.
        splines : {"spline", "line", "ortho", "polyline", "curved"}, default: "spline"
            Spline style, see https://graphviz.org/docs/attrs/splines/ for more info.
        info : {"none", "id", "l1-norm", "l2-norm"}, default: "none"
            Information to show for each signal in the graph.
                - "none": Do not show any signal information.
                - "id": Show the graph_id of each signal.
                - "l1-norm": Show the L1 norm of the impulse response (worst-case magnitude for inputs bounded by 1).
                - "l2-norm": Show the L2 norm of the impulse response (signal energy for unit-energy inputs).
        input_order : list of :data:`~b_asic.types.GraphID` or operation name, optional
            Top-to-bottom ordering of input nodes.  Each entry may be a
            GraphID, an operation name, or a mix of both.
            See :meth:`display` for details.
        output_order : list of :data:`~b_asic.types.GraphID` or operation name, optional
            Top-to-bottom ordering of output nodes.  Each entry may be a
            GraphID, an operation name, or a mix of both.
            See :meth:`display` for details.
        show_op_params : bool, default: False
            Annotate each operation node with its non-default-valued parameters.
        direction : {"LR", "TB"}, default: "LR"
            Direction of the graph layout.
                - "LR": Left-to-right (inputs on the left, outputs on the right).
                - "TB": Top-to-bottom (inputs at the top, outputs at the bottom).
        ranksep : float, optional
            Separation between ranks in inches. Default is graphviz's default (0.5).
        nodesep : float, optional
            Minimum separation between nodes in the same rank, in inches.
            Default is graphviz's default (0.25).
        size : tuple of (float, float), optional
            Maximum bounding box in inches of the drawing as ``(width, height)``.
        force_size : bool, default: False
            When True, the ``size`` bounding box is treated as an exact target
            and graphviz scales the entire drawing (including fonts) to fill it.
        fontname : str, optional
            Font name for all node and edge labels. Defaults to
            ``b_asic._preferences.DEFAULT_FONT_FAMILY``, None uses Graphviz's default.
        fontsize : float, optional
            Font size (in points) for all node and edge labels.
        colored : bool, default: False
            Fill input/output, delay, and other operation nodes with distinct colors.
        show_ids : bool, default: True
            Show graph IDs alongside operation names. Unnamed operations always show
            their graph ID.
        title : str, optional
            Graph title. None uses the SFG name if set; an empty string hides it.
        legend : bool, default: True
            Include the operation-type legend and its show/hide control in interactive
            SVG output. Other output formats do not include a legend.
        """
        dg = self.display(
            info=info,
            engine=engine,
            branch_node=branch_node,
            port_numbering=port_numbering,
            splines=splines,
            input_order=input_order,
            output_order=output_order,
            show_op_params=show_op_params,
            direction=direction,
            ranksep=ranksep,
            nodesep=nodesep,
            size=size,
            force_size=force_size,
            fontname=fontname,
            fontsize=fontsize,
            _interactive=fmt in (None, "svg"),
            colored=colored,
            show_ids=show_ids,
            title=title,
        )
        if fmt in (None, "svg"):
            import tempfile  # noqa: PLC0415
            import webbrowser  # noqa: PLC0415
            from pathlib import Path  # noqa: PLC0415

            from b_asic._sfg_svg import interactive_svg  # noqa: PLC0415

            svg = interactive_svg(
                self, dg.pipe(format="svg"), branch_node, legend=legend
            )
            with tempfile.NamedTemporaryFile(
                prefix="b-asic-sfg-", suffix=".svg", delete=False
            ) as file:
                file.write(svg)
                path = Path(file.name)
            webbrowser.open(path.as_uri())
            return
        if fmt is not None:
            dg.format = fmt
        dg.view()

    def critical_path_time(self) -> int:
        """Return the time of the critical path."""
        # Import here needed to avoid circular imports
        from b_asic.schedule import Schedule  # noqa: PLC0415
        from b_asic.scheduler import ASAPScheduler  # noqa: PLC0415

        return Schedule(self, ASAPScheduler()).schedule_time

    def resource_lower_bound(self, type_name: TypeName, schedule_time: int) -> int:
        """
        Return a lower bound on the resources of this type needed for the schedule time.

        Parameters
        ----------
        type_name : :data:`~b_asic.types.TypeName`
            Type name of the given resource.
        schedule_time : int
            Scheduling time to evaluate for.
        """
        ops = self.find_by_type_name(type_name)
        if not ops:
            return 0
        if schedule_time <= 0:
            raise ValueError(
                f"Schedule time must be positive, current schedule time is: {schedule_time}."
            )
        exec_times = [cast(Operation, op).execution_time for op in ops]
        if any(time is None for time in exec_times):
            raise ValueError(
                f"Execution times not set for all operations of type {type_name}."
            )

        total_exec_time = sum(exec_times)
        return math.ceil(total_exec_time / schedule_time)

    def iteration_period_bound(self) -> Fraction:
        """
        Return the iteration period bound of the SFG.

        If -1, the SFG does not have any loops and therefore no iteration period bound.
        Each loop uses the output offset minus the input offset of the ports
        traversed at each operation, divided by its number of delays.

        Returns
        -------
        fractions.Fraction
            Iteration period bound, or -1 if the SFG has no recursive loops.
        """
        bound = Fraction(-1)
        loop_operations: dict[LoopElement, tuple[int, bool]] = {}
        for loop in self._iter_loops():
            time_of_loop = 0
            delays = 0
            for element in loop:
                if element not in loop_operations:
                    op = cast(Operation, self._components_by_id[element.graph_id])
                    input_offset = op.input(element.input_index).latency_offset
                    output_offset = op.output(element.output_index).latency_offset
                    if input_offset is None or output_offset is None:
                        raise ValueError(
                            "All native offsets have to set to a non-negative value to"
                            " calculate the latency."
                        )
                    loop_operations[element] = (
                        output_offset - input_offset,
                        isinstance(op, Delay),
                    )
                latency, is_delay = loop_operations[element]
                time_of_loop += latency
                delays += is_delay
            bound = max(bound, Fraction(time_of_loop, max(delays, 1)))
        return bound

    @property
    def is_recursive(self) -> bool:
        """
        Whether this SFG or a nested SFG contains a directed cycle.

        Feedback through delays also counts as recursion. All operations are
        checked, including those not reachable from the inputs. Nested SFGs
        are checked internally and treated as single operations externally.

        The check takes O(V + E) time and O(V) space for V operations and E
        signals, stopping as soon as a cycle is found.
        """
        visited: set[Operation] = set()
        active: set[Operation] = set()
        for op in self._operations_dfs_order:
            if isinstance(op, SFG) and op.is_recursive:
                return True
            if op in visited:
                continue
            visited.add(op)
            active.add(op)
            stack = [(op, iter(op.inputs))]
            while stack:
                current, inputs = stack[-1]
                port = next(inputs, None)
                if port is None:
                    active.remove(current)
                    stack.pop()
                else:
                    source = port.connected_source
                    if source is None:
                        continue
                    predecessor = source.operation
                    if predecessor in active:
                        return True
                    if predecessor not in visited:
                        visited.add(predecessor)
                        active.add(predecessor)
                        stack.append((predecessor, iter(predecessor.inputs)))
        return False

    @property
    def loops(self) -> list[list[LoopElement]]:
        """
        Return the recursive loops found in the SFG.

        Returns
        -------
        list[list[:class:`~b_asic.types.LoopElement`]]
            Recursive loops as sequences of ``(graph_id, input_index,
            output_index)`` triples. Each sequence repeats its first entry at
            the end to close the loop. Parallel connections produce separate
            loops. Loops are rotated to their smallest entry and sorted.
        """
        cycles = []
        for cycle in self._iter_loops():
            cycle.append(cycle[0])
            cycles.append(cycle)
        cycles.sort()
        return cycles

    def _iter_loops(self) -> Iterator[list[LoopElement]]:
        """Yield loops starting at their smallest graph ID, without a closing node."""
        if not self.input_count:
            return
        graph: dict[GraphID, dict[GraphID, list[tuple[int, int]]]] = {}
        queue: deque[Operation] = deque(self._input_operations)
        visited: set[Operation] = set(self._input_operations)
        while queue:
            op = queue.popleft()
            source_id = op.graph_id
            is_internal = not isinstance(op, (Input, Output))
            for output_port in op.outputs:
                output_index = output_port.index
                for signal in output_port.signals:
                    destination_port = signal.destination
                    if destination_port is None:
                        raise ValueError("Destination for {signal!r} does not exist")
                    new_op = destination_port.operation
                    if is_internal and not isinstance(new_op, Output):
                        graph.setdefault(source_id, {}).setdefault(
                            new_op.graph_id, []
                        ).append((output_index, destination_port.index))
                    if new_op not in visited:
                        queue.append(new_op)
                        visited.add(new_op)

        # Prune acyclic prefixes before constructing a NetworkX graph.
        indegree = dict.fromkeys(graph, 0)
        for destinations in graph.values():
            for destination_id in destinations:
                indegree[destination_id] = indegree.get(destination_id, 0) + 1
        roots = deque(node for node, degree in indegree.items() if degree == 0)
        while roots:
            for destination_id in graph.pop(roots.popleft(), {}):
                indegree[destination_id] -= 1
                if indegree[destination_id] == 0:
                    roots.append(destination_id)
        if not graph:
            return

        cycle_graph: nx.DiGraph = nx.DiGraph()
        cycle_graph.add_edges_from(
            (source_id, destination_id)
            for source_id, destinations in graph.items()
            for destination_id in destinations
        )
        for cycle in nx.simple_cycles(cycle_graph):
            if len(cycle) == 1:
                op_id = cycle[0]
                for output_index, input_index in graph[op_id][op_id]:
                    yield [LoopElement(op_id, input_index, output_index)]
                continue

            # Graph IDs are unique within a cycle, independently of port choices.
            min_index = cycle.index(min(cycle))
            cycle = cycle[min_index:] + cycle[:min_index]
            connections = [
                graph[source][destination]
                for source, destination in zip(
                    cycle, [*cycle[1:], cycle[0]], strict=True
                )
            ]
            if all(len(connection) == 1 for connection in connections):
                single_ports = [connection[0] for connection in connections]
                yield [
                    LoopElement(
                        op_id, single_ports[index - 1][1], single_ports[index][0]
                    )
                    for index, op_id in enumerate(cycle)
                ]
                continue

            # Reuse immutable elements across parallel connection combinations.
            elements = [
                {
                    (input_index, output_index): LoopElement(
                        op_id, input_index, output_index
                    )
                    for _, input_index in connections[index - 1]
                    for output_index, _ in connections[index]
                }
                for index, op_id in enumerate(cycle)
            ]
            for ports in itertools.product(*connections):
                yield [
                    elements[index][ports[index - 1][1], ports[index][0]]
                    for index in range(len(cycle))
                ]

    def to_lean(self) -> str:
        r"""
        Return Lean 4 code for evaluating the graph over the real numbers.

        The code requires ``import Mathlib``. Inputs are curried arguments
        ``x0``, ``x1``, ... in interface order. A single output is a scalar;
        multiple outputs form a tuple in interface order, and no outputs give
        ``()``. Shared intermediate results use ``let`` bindings.

        For a stateful graph, emit a ``structure State`` with one ``Real``
        field per delay, an ``initialState : State`` definition, and a
        ``step (state : State) (x0 : Real) ...`` definition returning
        ``Prod Outputs State``. Fields ``s0``, ``s1``, ... follow graph ID order
        in the flattened graph. Delay updates are simultaneous: all expressions
        read the current state and the returned record contains the next state.
        A stateless graph produces just an expression as described above.
        Nested SFGs are flattened without modifying this graph. Place generated
        declarations in separate Lean namespaces when exporting multiple graphs.

        Supported operations are constants, addition, subtraction,
        multiplication, division, constant multiplication, negation, absolute
        value, square root, reciprocal, reciprocal square root, Hypot,
        ReciprocalHypot, copy-sign,
        min/max, comparators, radix-2 butterflies,
        real AddSub operations (including their power-of-two scaling), Comparison
        predicates, selectors (including ConditionalSwap), ReplaceZero,
        ReplaceZeroWithIndicator, SafeReciprocal and SafeReciprocalWithIndicator.
        Selector conditions must come from comparisons or Boolean gates.
        Exposed predicate values use 0/1
        real indicators. Conditional stateful graphs and those using reciprocal
        square roots emit a noncomputable step.
        Composite operations without a Lean hook are expanded via ``to_sfg()``;
        all output ports and any delays inside the expansion are retained.

        This models exact real arithmetic, ignoring quantization and scheduling.
        Finite floats are represented by their exact integer ratios. Division
        and square root use Mathlib's total real operations (in particular,
        division by zero is zero and square root of a negative real is zero).
        Complex values and operations without a supported real interpretation
        raise ``NotImplementedError``; non-finite constants and combinational
        cycles raise ``ValueError``.

        Examples
        --------
        >>> x = Input()
        >>> SFG(x, Output(x + 1)).to_lean()
        'fun (x0 : Real) =>\n  let v0 : Real := (1 : Real)\n  let v1 : Real := (x0 + v0)\n  v1'
        """
        from b_asic.boolean_operations import _BooleanOperation  # noqa: PLC0415
        from b_asic.comparison_operations import (  # noqa: PLC0415
            Comparison,
            ReplaceZero,
            _Selector,
        )
        from b_asic.core_operations import (  # noqa: PLC0415
            CopySign,
            Hypot,
            ReciprocalHypot,
            ReciprocalSquareRoot,
            _lean_literal,
        )
        from b_asic.special_arithmetic_operations import (  # noqa: PLC0415
            ReplaceZeroWithIndicator,
        )
        from b_asic.utility_operations import DontCare  # noqa: PLC0415

        graph = self.flatten()
        while True:
            for op in graph.operations:
                if (
                    isinstance(op, (Input, Output, Delay, DontCare))
                    or type(op)._lean is not Operation._lean
                ):
                    continue
                expanded = op.to_sfg()
                inner = [
                    component
                    for component in expanded.operations
                    if not isinstance(component, (Input, Output))
                ]
                # A primitive's default to_sfg() simply wraps a copy of itself.
                if len(inner) == 1 and type(inner[0]) is type(op):
                    continue
                graph = graph.replace(op.graph_id, expanded).flatten()
                break
            else:
                break
        delays = sorted(graph.find_by_type(Delay), key=lambda op: op.graph_id)
        predicates = {
            op.output(0)
            for op in graph.operations
            if isinstance(op, (Comparison, _BooleanOperation))
        }
        noncomputable_step = bool(predicates) or any(
            isinstance(
                op,
                (
                    CopySign,
                    Hypot,
                    ReciprocalHypot,
                    ReplaceZero,
                    ReplaceZeroWithIndicator,
                    ReciprocalSquareRoot,
                ),
            )
            for op in graph.operations
        )
        values = {
            op.output(0): f"x{index}" for index, op in enumerate(graph.input_operations)
        }
        arguments = list(values.values())
        values.update(
            {op.output(0): f"state.s{index}" for index, op in enumerate(delays)}
        )
        bindings: list[str] = []
        visiting: set[OutputPort] = set()

        def source(port: InputPort, predicate: bool = False) -> str:
            if port.connected_source is None:
                raise ValueError("Missing source in signal.")
            value = expression(port.connected_source)
            if predicate:
                if port.connected_source not in predicates:
                    if isinstance(port.operation, _BooleanOperation):
                        return f"({value} ≠ (0 : Real))"
                    raise NotImplementedError(
                        "Lean Select conditions must come from a Comparison or Boolean operation."
                    )
                return value
            if port.connected_source in predicates:
                return f"(if {value} then (1 : Real) else (0 : Real))"
            return value

        def expression(port: OutputPort) -> str:
            if port in values:
                return values[port]
            if port in visiting:
                raise ValueError("Lean export does not support combinational cycles.")
            visiting.add(port)
            op = port.operation
            if isinstance(op, _BooleanOperation):
                required = op.inputs_required_for_output(port.index)
                inputs = [
                    source(p, predicate=True) if p.index in required else "False"
                    for p in op.inputs
                ]
            else:
                inputs = [
                    source(
                        input_port, predicate=isinstance(op, _Selector) and index == 0
                    )
                    for index, input_port in enumerate(op.inputs)
                ]
            result = op._lean(inputs, port.index)
            name = f"v{len(bindings)}"
            result_type = "Prop" if port in predicates else "Real"
            bindings.append(f"  let {name} : {result_type} := {result}")
            values[port] = name
            visiting.remove(port)
            return name

        def pack(items: list[str]) -> str:
            return items[0] if len(items) == 1 else f"({', '.join(items)})"

        outputs = pack([source(op.input(0)) for op in graph.output_operations])
        if delays:
            updates = [source(op.input(0)) for op in delays]
            next_state = (
                "{ "
                + ", ".join(
                    f"s{index} := {value}" for index, value in enumerate(updates)
                )
                + " }"
            )
            fields = "\n".join(f"  s{index} : Real" for index in range(len(delays)))
            initial_state = (
                "{ "
                + ", ".join(
                    f"s{index} := {_lean_literal(op.initial_value)}"
                    for index, op in enumerate(delays)
                )
                + " }"
            )
            output_type = " \u00d7 ".join(["Real"] * graph.output_count) or "Unit"
            if graph.output_count > 1:
                output_type = f"({output_type})"
            parameters = "".join(f" ({arg} : Real)" for arg in arguments)
            header = (
                f"{'noncomputable ' if noncomputable_step else ''}def step "
                f"(state : State){parameters} : {output_type} \u00d7 State :="
            )
            return "\n".join(
                [
                    "structure State where",
                    fields,
                    "",
                    "def initialState : State :=",
                    f"  {initial_state}",
                    "",
                    header,
                    *bindings,
                    f"  ({outputs}, {next_state})",
                ]
            )
        if arguments:
            header = "fun " + " ".join(f"({arg} : Real)" for arg in arguments) + " =>"
            return "\n".join([header, *bindings, f"  {outputs}"])
        if bindings:
            return "\n".join(line[2:] for line in [*bindings, f"  {outputs}"])
        return outputs

    def to_sympy(self, coefficients: "CoefficientPolicy" = "value") -> "SymbolicSFG":
        """
        Return symbolic output expressions and simultaneous delay updates.

        Parameters
        ----------
        coefficients : {"value", "name", "graph_id"} or mapping, default: "value"
            Resolve Constant, ConstantMultiplication, and WDF adaptor
            values numerically, by name (falling back to graph ID), or by
            qualified graph ID. Two-port and reflection-free three-port
            adaptors use one coefficient. General three- and four-port
            adaptors use two and three coefficients, respectively, with
            zero-based suffixes (``_0``, ``_1``, ...) on their names and IDs.
            Dependent coefficients are derived from these same symbols.
            A mapping from qualified graph IDs to SymPy expressions selects
            individual coefficients; unspecified coefficients remain numerical.
            Duplicate names are disambiguated. Share symbols explicitly using
            a mapping. Nested coefficient IDs have the form ``sfg0.cmul0``.

        Returns
        -------
        :class:`~b_asic.symbolic.SymbolicSFG`
            Immutable SymPy column matrices for inputs and outputs, plus
            coefficient metadata. Graphs with delays return the subclass
            :class:`~b_asic.symbolic.StatefulSymbolicSFG`, which additionally
            exposes current/next states, delay initial values, and state IDs.
            Stateless results omit these state-only attributes. State space
            and transfer matrices are available through ``to_ss()`` and
            ``to_tf()`` when the equations are affine.
            Results support elementwise SymPy transformations such as
            ``subs()``, ``replace()``, and ``simplify()``.

        Notes
        -----
        Requires the optional ``symbolic`` extra. Models ideal arithmetic,
        ignoring finite-wordlength quantization and scheduling latency. Nested
        graphs and composite operations are traversed without modifying this
        graph. Generated constants in composite expansions retain their values.
        Nonlinear expressions are supported; combinational cycles are rejected.
        Multirate graphs require explicit ``to_single_rate()`` normalization.
        Input symbols inherit ``real_valued=True`` as a SymPy real assumption.
        Real-valued operation modes assume real operands and do not insert
        real-part projections.

        Examples
        --------
        >>> x = Input()
        >>> graph = SFG(x, Output(x + 1))
        >>> graph.to_sympy().outputs[0]
        u0 + 1
        """
        from b_asic.symbolic import _from_sfg  # noqa: PLC0415

        return _from_sfg(self, coefficients)

    def to_ss(self) -> StateSpace:
        """
        Return the state-space representation of the SFG.

        Returns
        -------
        :class:`~b_asic.state_space.StateSpace`
            State-space representation of the SFG.
        """
        return StateSpace.from_sfg(self)

    def to_tf(self):
        """
        Return the transfer function representation of the SFG.

        Returns
        -------
        :class:`~b_asic.transfer_function.TransferFunction`
            Transfer function representation of the SFG.
        """
        from b_asic.transfer_function import TransferFunction  # noqa: PLC0415

        return TransferFunction.from_sfg(self)

    def to_zpk(self):
        """
        Return the zeros, poles, and gain of the SFG.

        Returns
        -------
        dict
            See :meth:`~b_asic.transfer_function.TransferFunction.zpk` for the
            return format.
        """
        return self.to_ss().to_zpk()

    def _find_all_paths(
        self, graph: dict, start: str, end: str, path: list | None = None
    ) -> list:
        """
        Find all paths in graph from node start to node end.

        Parameters
        ----------
        graph : dictionary
            The dictionary that are to be searched for loops.
        start : key in dictionary graph
            The "node" in the dictionary that are set as the start point.
        end : key in dictionary graph
            The "node" in the dictionary that are set as the end point.
        path : list
            This parameter should not be provided directly and is only used internally.

        Returns
        -------
        list[list[str]]
            Paths from *start* to *end*, each represented as a sequence of node keys.
            Returns an empty list if no path exists.
        """
        if path is None:
            path = []

        path = [*path, start]
        if start == end:
            return [path]
        if start not in graph:
            return []
        paths = []
        for node in graph[start]:
            if node not in path:
                paths.extend(self._find_all_paths(graph, node, end, path))
        return paths

    def operation_counter(self) -> Counter:
        """Return a Counter with the number of instances for each type."""
        return Counter(op.type_name() for op in self.operations)

    def edit(self) -> dict[str, "SFG"]:
        """Open the SFG in the graphical editor."""
        from b_asic.sfg_gui.main_window import start_editor  # noqa: PLC0415

        return start_editor(self)

    def unfold(self, factor: int) -> "SFG":
        """
        Unfold the SFG *factor* times. Return a new SFG without modifying the original.

        Inputs and outputs are ordered with early inputs first. That is for an SFG
        with n inputs, the first n inputs are the inputs at time t, the next n
        inputs are the inputs at time t+1, the next n at t+2 and so on.

        Parameters
        ----------
        factor : int
            Number of times to unfold.
        """
        if factor == 0:
            raise ValueError("Unfolding 0 times removes the SFG")
        if factor < 0:
            raise ValueError("The unfolding factor must be positive")
        if self.is_multirate:
            raise ValueError(
                "Unfolding requires a single-rate graph. Use sfg.to_single_rate().sfg."
            )

        copies = [self() for _ in range(factor)]
        for delay in self.find_by_type(Delay):
            # Each delay reads the preceding iteration's source. Only copy 0
            # needs storage, since its source belongs to the preceding period.
            delays = [cast(Delay, graph.find_by_id(delay.graph_id)) for graph in copies]
            inputs = [op.input(0).signals[0] for op in delays]
            sources = [cast(OutputPort, signal.source) for signal in inputs]
            for i, signal in enumerate(inputs):
                signal.set_source(sources[i - 1])
            for op in delays[1:]:
                incoming = op.input(0).signals[0]
                for outgoing in list(op.output(0).signals):
                    outgoing.set_source(cast(OutputPort, incoming.source))
                incoming.remove_source()
                incoming.remove_destination()

        for i, graph in enumerate(copies):
            for op in graph.operations:
                if not isinstance(op, Delay):
                    op.graph_id = GraphID(f"{op.graph_id}_{i}")
                    if op.name:
                        op.name = Name(f"{op.name}_{i}")

        return SFG(
            [op for graph in copies for op in graph._input_operations],
            [op for graph in copies for op in graph._output_operations],
        )

    def find_rewrites(
        self,
        rules: "RewriteRule | str | Iterable[RewriteRule | str] | None" = None,
        target: OpSpecifier | Iterable[OpSpecifier] | None = None,
        *,
        within: OpSpecifier | Iterable[OpSpecifier] | None = None,
        multiplication_method: str | None = None,
    ) -> list["RewriteMatch"]:
        """
        Find matching combinational regions without modifying this SFG.

        Parameters
        ----------
        rules : RewriteRule, str, iterable of either, or None, optional
            Rule objects, registered rule names, or collection names. None
            selects all registered rules. Rules are considered in supplied order.
        target : OpSpecifier or iterable of OpSpecifier, optional
            Candidate anchor operations, supplied as graph IDs, operation
            instances belonging to this graph, or operation classes. None
            considers all anchors; an empty iterable selects none.
        within : OpSpecifier or iterable of OpSpecifier, optional
            Require every internal matched operation to belong to this region.
            Boundary sources and consumers may remain outside the region.
        multiplication_method : {"four", "three", "threealt"} or None, optional
            Choose the complex-product rewrite variant while retaining other
            selected rules. None uses an explicitly selected variant, or
            defaults to "three" for collections and the full rule set.
            "threealt" uses the imaginary-part-based shared product, and "four"
            disables this reduction. Explicit variants conflicting with this
            option, or with one another, raise ValueError.

        Returns
        -------
        list of RewriteMatch
            Matches in rule order, then anchor depth-first order. Matches expose
            named operations and boundary ports and may overlap. Internal output
            fanout outside the match must be a declared pattern output. Boundary
            placeholders bind source ports, not actual Input nodes; distinct
            placeholders may bind the same source.

        Notes
        -----
        Matching is exact for types, computational parameters, and input/output
        port indices, except that multiplier inputs and commutative addition
        inputs match in either order. Other input permutations require explicit
        rule variants. Delays, rate-changing operations, and nested SFGs are
        boundaries in this version.
        Rules with unavailable operation types or insufficient operation counts
        in the selected region are skipped before matcher construction. Candidate
        anchor types must also be present in the selected targets. These checks
        are repeated on each :meth:`transform` pass.
        Default and built-in predicates use early candidate and partial boundary
        checks; unguarded rules also start from their anchor. Custom callback
        evaluation behavior and returned match ordering are preserved.
        """
        from b_asic.rewrites import find_rewrites  # noqa: PLC0415

        return find_rewrites(
            self,
            rules,
            target,
            within=within,
            multiplication_method=multiplication_method,
        )

    def apply_rewrites(self, matches: "RewriteMatch | Iterable[RewriteMatch]") -> "SFG":
        """
        Return a copy with selected subgraph matches replaced in supplied order.

        Matches must have been found on this graph. Stale matches raise
        ValueError. Overlapping matches and later matches invalidated by an
        earlier replacement are skipped. Replacement boundaries are matched by
        name, and external output signals retain their IDs and metadata. Incoming
        boundary signals are reused where possible. New components receive fresh
        IDs; a rule's explicit preserve map retains selected operation names,
        execution times, and port timing. Operation IDs survive only when their
        types are unchanged; changed types receive fresh IDs. Input timing
        follows corresponding boundary/preserved sources when identifiable,
        otherwise port indices.

        Rules assert algebraic equivalence; the engine validates structure and
        boundaries, not mathematical identities or quantization equivalence.
        Apply these rewrites before scheduling and quantization.
        """
        from b_asic.rewrites import apply_rewrites  # noqa: PLC0415

        return apply_rewrites(self, matches)

    def transform(
        self,
        rules: "RewriteRule | str | Iterable[RewriteRule | str] | None" = None,
        target: OpSpecifier | Iterable[OpSpecifier] | None = None,
        *,
        within: OpSpecifier | Iterable[OpSpecifier] | None = None,
        repeat: bool = False,
        max_iterations: int = 100,
        multiplication_method: str | None = None,
    ) -> "SFG":
        """
        Find and apply named subgraph rewrites, returning a graph copy.

        Rule and operation selectors follow :meth:`find_rewrites`. Iterators are
        consumed once. Each pass applies a deterministic nonoverlapping set of
        matches. By default make one pass; with repeat=True, continue until no
        matches remain. Operation-class selectors include newly created matching
        types on later passes; explicit graph IDs remain fixed. A positive
        max_iterations bounds repetition, raising RuntimeError if matches remain
        after the last allowed pass. The host SFG is copied once; replacements
        and subsequent passes reuse that copy. The original graph remains unchanged.
        ``multiplication_method`` selects the complex-product variant as in
        :meth:`find_rewrites`, without changing other rule selections.
        """
        from b_asic.rewrites import transform  # noqa: PLC0415

        return transform(
            self,
            rules,
            target,
            within=within,
            repeat=repeat,
            max_iterations=max_iterations,
            multiplication_method=multiplication_method,
        )

    def rewrite(
        self,
        substitute: type[Operation],
        target: OpSpecifier | Iterable[OpSpecifier],
    ) -> "SFG":
        """
        Return a new SFG with the specified operations rewritten.

        Build all replacements from the original graph, then apply them
        together to a single copy of this SFG.

        For a rewrite from ``Source`` to ``Substitute``, the source operation's
        ``_rewrite_Substitute()`` method takes precedence. If it is absent,
        ``Substitute._from_Source(op)`` can provide the replacement instead.
        See :ref:`operation-rewrite-hooks` for an example of both methods.

        Parameters
        ----------
        substitute : Type[:class:`~b_asic.operation.Operation`]
            The type of operation to replace the target(s) with.
        target : :data:`~b_asic.sfg.OpSpecifier` | Iterable[:data:`~b_asic.sfg.OpSpecifier`]
            A graph ID, an operation in this SFG, an operation class, or an
            iterable mixing these. Classes select all matching operations in
            the original graph. Each operation is rewritten at most once.
            Unsupported operations emit a warning and are skipped. A source
            method may return None to skip an individual operation silently.
        """
        if not isinstance(substitute, type) or not issubclass(substitute, Operation):
            raise TypeError("Substitute must be an Operation type")

        if isinstance(target, (str, Operation, type)):
            target = [target]

        selected: list[GraphComponent] = []
        for specifier in target:
            if isinstance(specifier, type) and issubclass(specifier, Operation):
                selected.extend(self.find_by_type(specifier))
            elif isinstance(specifier, str):
                component = self.find_by_id(specifier)
                if component is None:
                    raise ValueError(
                        f"Graph ID {specifier} not found in SFG and cannot be replaced"
                    )
                if not isinstance(component, Operation):
                    raise TypeError(
                        f"Graph ID {specifier} does not identify an operation"
                    )
                selected.append(component)
            elif isinstance(specifier, Operation):
                if self.find_by_id(specifier.graph_id) is not specifier:
                    raise ValueError("Selected operations must belong to this SFG")
                selected.append(specifier)
            else:
                raise TypeError(
                    "Target must be a graph ID, operation, or operation type"
                )

        replacements: dict[GraphID, Operation] = {}
        for op in dict.fromkeys(selected):
            rewrite = getattr(op, f"_rewrite_{substitute.__name__}", None)
            if rewrite is not None:
                replacement = rewrite()
                if replacement is not None:
                    replacements[op.graph_id] = replacement
            else:
                convert = getattr(substitute, f"_from_{type(op).__name__}", None)
                if convert is None:
                    warnings.warn(
                        f"No rewrite method found for target operation type {type(op).__name__} to substitute operation type {substitute.__name__}",
                        stacklevel=2,
                    )
                    continue
                replacements[op.graph_id] = convert(op)

        # Targets are distinct and refer to the original graph. Their index
        # entries remain valid until each is rewired, even for adjacent targets.
        new_sfg = self()
        for graph_id, replacement in replacements.items():
            new_sfg._replace_inplace(graph_id, replacement)
            if isinstance(replacement, SFG):
                # Local IDs must not displace existing host components.
                for component in replacement.components:
                    component.graph_id = GraphID("")
                replacement.connect_external_signals_to_components()
        if replacements:
            new_sfg._refresh_components()
        return new_sfg

    def _rewrite_AddSub(self) -> "SFG":
        from b_asic.core_operations import (  # noqa: PLC0415
            Addition,
            AddSub,
            Shift,
            Subtraction,
        )

        if len(self.inputs) != 2:
            raise ValueError("SFG to AddSub rewrite requires exactly 2 inputs")

        ops = [op for op in self.operations if not isinstance(op, (Input, Output))]
        if len(ops) != 2:
            raise ValueError("SFG to AddSub rewrite requires exactly 2 operations")

        shifts = [op for op in ops if isinstance(op, Shift)]
        arithmetic_ops = [
            op for op in ops if isinstance(op, (Addition, Subtraction, AddSub))
        ]
        if len(shifts) != 1 or len(arithmetic_ops) != 1:
            raise ValueError(
                "SFG to AddSub rewrite requires one Shift and one of (Addition, Subtraction, AddSub)"
            )
        shift, arithmetic = shifts[0], arithmetic_ops[0]
        if shift.value < 0:
            raise ValueError("Left shifts must remain separate operations")
        if len(shift.output(0).signals) != 1:
            raise ValueError("Output of Shift must only connect to one operation")
        destination = shift.output(0).signals[0].destination
        if destination.operation is not arithmetic:
            raise ValueError("Shift must feed the arithmetic operation")
        if any(
            output.input(0).connected_source.operation is not arithmetic
            for output in self._output_operations
        ):
            raise ValueError("All outputs must connect to the arithmetic operation")

        scales = [arithmetic.in0_scale, arithmetic.in1_scale]
        scales[destination.index] += shift.value
        inputs = {
            operation: Input(name=operation.name)
            for operation in self._input_operations
        }
        sources = [port.connected_source for port in arithmetic.inputs]
        sources[destination.index] = shift.input(0).connected_source
        if any(source.operation not in inputs for source in sources):
            raise ValueError("Arithmetic inputs must connect to the SFG inputs")
        fused = AddSub(
            is_add=arithmetic.is_add
            if isinstance(arithmetic, AddSub)
            else isinstance(arithmetic, Addition),
            in0=inputs[sources[0].operation],
            in1=inputs[sources[1].operation],
            name=arithmetic.name,
            latency_offsets=arithmetic.latency_offsets,
            execution_time=arithmetic.execution_time,
            mul_j=arithmetic.mul_j,
            in0_scale=scales[0],
            in1_scale=scales[1],
            out0_scale=arithmetic.out0_scale,
        )
        return SFG(
            list(inputs.values()),
            [Output(fused, name=output.name) for output in self._output_operations],
            name=self.name,
        )

    def _join_candidates(
        self,
        target: OpSpecifier | Iterable[OpSpecifier] | None,
        direction: Literal["forward", "backward"],
        other: OpSpecifier | Iterable[OpSpecifier] | None,
        allow_duplication: bool,
    ) -> Iterator[tuple[Signal, "SFG"]]:
        """Yield supported edges in consumer and input-port order."""
        from b_asic.rewrites import (  # noqa: PLC0415
            _normalize_specifiers,
            _selection_ids,
            _validate_template,
        )

        if direction not in ("forward", "backward"):
            raise ValueError("Direction must be 'forward' or 'backward'")
        producers = _selection_ids(self, _normalize_specifiers(self, target))
        consumers = _selection_ids(self, _normalize_specifiers(self, other))
        if direction == "backward":
            producers, consumers = consumers, producers

        boundaries = (Input, Output, Delay, Compression, Expansion, SFG)
        for consumer in self.operations:
            if consumer.graph_id not in consumers or isinstance(consumer, boundaries):
                continue
            for port in consumer.inputs:
                source = port.connected_source
                if source is None:
                    continue
                producer = source.operation
                if producer.graph_id not in producers or isinstance(
                    producer, boundaries
                ):
                    continue
                if not allow_duplication and len(producer.output_signals) > 1:
                    continue
                replacement = producer._join(
                    consumer, output_index=source.index, input_index=port.index
                )
                if replacement is None:
                    continue
                if not isinstance(replacement, SFG):
                    raise TypeError("_join must return an SFG or None")
                if (
                    replacement.input_count
                    != producer.input_count + consumer.input_count - 1
                    or replacement.output_count != consumer.output_count
                ):
                    raise ValueError("_join returned an SFG with incorrect port counts")
                _validate_template(replacement, pattern=False)
                yield port.signals[0], replacement

    def find_joins(
        self,
        target: OpSpecifier | Iterable[OpSpecifier] | None = None,
        direction: Literal["forward", "backward"] = "forward",
        *,
        other: OpSpecifier | Iterable[OpSpecifier] | None = None,
        allow_duplication: bool = True,
    ) -> list[Signal]:
        """
        Return all joinable signals in this graph, including overlapping choices.

        See :meth:`join` for the selection options. Omitting both selectors
        checks all directly connected pairs without changing the graph.
        """
        return [
            edge
            for edge, _ in self._join_candidates(
                target, direction, other, allow_duplication
            )
        ]

    def join(
        self,
        target: OpSpecifier | Iterable[OpSpecifier],
        direction: Literal["forward", "backward"] = "forward",
        *,
        other: OpSpecifier | Iterable[OpSpecifier] | None = None,
        allow_duplication: bool = True,
    ) -> "SFG":
        """
        Return a copy with selected producer-consumer pairs joined in one pass.

        Parameters
        ----------
        target : OpSpecifier or iterable of OpSpecifier
            Operation ID, instance, class, or collection of these.
        direction : {"forward", "backward"}
            Select producers (forward) or consumers (backward).
        other : OpSpecifier or iterable of OpSpecifier, optional
            Restrict the opposite end of the edge.
        allow_duplication : bool, default True
            If False, skip producers whose results have multiple uses.

        Notes
        -----
        A producer may join several consumers while retaining unjoined uses.
        For overlapping choices the first consumer in graph order and then
        the lowest input index take precedence. New operations are not
        reconsidered. A single ID or instance with no matching join raises
        ValueError. Joins can remove intermediate rounding points; configure
        timing for new operations before scheduling.
        """
        from b_asic.rewrites import _splice_replacement  # noqa: PLC0415

        graph = self()
        consumed: set[GraphID] = set()
        used_producers: set[GraphID] = set()
        for edge, replacement in self._join_candidates(
            target, direction, other, allow_duplication
        ):
            assert edge.source is not None
            assert edge.destination is not None
            producer_id = edge.source.operation.graph_id
            consumer_id = edge.destination.operation.graph_id
            if (
                producer_id in consumed
                or consumer_id in consumed
                or consumer_id in used_producers
            ):
                continue
            producer = cast(Operation, graph.find_by_id(producer_id))
            consumer = cast(Operation, graph.find_by_id(consumer_id))
            index = edge.destination.index
            ports = [
                *consumer.inputs[:index],
                *producer.inputs,
                *consumer.inputs[index + 1 :],
            ]
            removed = {consumer}
            if len(producer.output_signals) == 1:
                removed.add(producer)
            nodes = [
                op
                for op in replacement.operations
                if not isinstance(op, (Input, Output))
            ]
            for node in nodes:
                node.graph_id = graph._graph_id_generator.next_id(
                    node.type_name(), graph._used_ids
                )
            _splice_replacement(
                graph,
                {
                    op: list(port.signals)
                    for op, port in zip(
                        replacement.input_operations, ports, strict=True
                    )
                },
                dict(zip(replacement.output_operations, consumer.outputs, strict=True)),
                removed,
                nodes,
            )
            consumed.add(consumer_id)
            used_producers.add(producer_id)

        if consumed:
            graph._refresh_components()
        elif isinstance(target, (str, Operation)):
            raise ValueError("No matching join for the selected operation")
        return graph

    @property
    def is_linear(self) -> bool:
        """Whether all operations in the SFG are linear."""
        return all(op.is_linear for op in self.split())

    @property
    def is_constant(self) -> bool:
        """Whether all outputs of the SFG are constant."""
        return all(output.is_constant for output in self._output_operations)

    def get_used_type_names(self) -> list[TypeName]:
        """List the distinct operation type names in the SFG."""
        ret = list({op.type_name() for op in self.operations})
        ret.sort()
        return ret

    def get_used_operation_types(self) -> list[type[Operation]]:
        """List the distinct operation classes in the SFG."""
        ret = list({type(op) for op in self.operations})
        ret.sort(key=lambda op: op.type_name())
        return ret

    def get_used_graph_ids(self) -> set[GraphID]:
        """Return the set of graph IDs assigned to operations in the SFG."""
        ret = set({op.graph_id for op in self.operations})
        sorted(ret)
        return ret

    def _output_ports_decayed(
        self, op: Operation, sim: "Simulation", threshold: float
    ) -> bool:
        if isinstance(op, Output):
            key = op.graph_id
            return abs(sim.latest_result(key)) <= threshold
        for idx in range(op.output_count):
            key = op.key(idx, op.graph_id)
            if abs(sim.latest_result(key)) > threshold:
                return False
        return True

    def get_impulse_responses(
        self, threshold: float = 1e-12, max_iters: int = -1, all_nodes: bool = False
    ) -> dict[str, list[npt.NDArray]]:
        """
        Return impulse responses from each input to the outputs or to all nodes.

        The simulation runs until all output and delay values decay below the threshold.
        One impulse response is computed for each SFG input.

        Parameters
        ----------
        threshold : float, default: 1e-12
            The threshold below which output values are considered to have decayed to zero.

        all_nodes : bool, default: False
            If True, impulse responses are collected for all operations.
            If False, only output operations of the SFG are collected.

        max_iters : int, default: -1
            Maximum number of simulation time steps to prevent infinite loops.
            If -1, there is no limit.

        Returns
        -------
        dict[str, list[npt.NDArray]]
            Dictionary mapping each operation's output port key (e.g., "add1.0", "mul2.0")
            to a list of impulse responses (as numpy arrays), one for each SFG input.
        """
        # Determine target nodes based on all_nodes flag
        if all_nodes:
            target_nodes = [op for op in self.operations if not isinstance(op, Input)]
        else:
            target_nodes = list(self._output_operations)

        responses_dict = self._get_impulse_responses_between_nodes(
            list(self.input_operations), target_nodes, threshold, max_iters
        )

        # Construct the impulse responses dictionary
        impulse_responses = {}
        for target_op in target_nodes:
            if isinstance(target_op, Output):
                target_keys = [target_op.graph_id]
            else:
                # Collect all output ports for multi-output operations
                target_keys = [
                    target_op.key(idx, target_op.graph_id)
                    for idx in range(target_op.output_count)
                ]
            for target_key in target_keys:
                impulse_responses[target_key] = []
                for input_op in self.input_operations:
                    source_key = input_op.graph_id
                    response_key = (source_key, target_key)
                    if response_key in responses_dict:
                        impulse_responses[target_key].append(
                            responses_dict[response_key]
                        )
                    else:
                        impulse_responses[target_key].append(np.array([]))

        return impulse_responses

    def get_l1_norms(
        self,
        threshold: float = 1e-12,
        max_iters: int = -1,
        all_nodes: bool = False,
    ) -> dict[str, float]:
        """Return the L1 norm of the impulse responses at each output or node."""
        impulse_responses = self.get_impulse_responses(
            threshold=threshold, max_iters=max_iters, all_nodes=all_nodes
        )
        return {
            key: float(sum(np.sum(np.abs(h)) for h in responses))
            for key, responses in impulse_responses.items()
        }

    def get_l2_norms(
        self,
        threshold: float = 1e-12,
        max_iters: int = -1,
        all_nodes: bool = False,
    ) -> dict[str, float]:
        """Return the L2 norm of the impulse responses at each output or node."""
        impulse_responses = self.get_impulse_responses(
            threshold=threshold, max_iters=max_iters, all_nodes=all_nodes
        )
        return {
            key: float(np.sqrt(sum(np.sum(h**2) for h in responses)))
            for key, responses in impulse_responses.items()
        }

    def _get_impulse_responses_between_nodes(
        self,
        source_nodes: list[Operation],
        target_nodes: list[Operation],
        threshold: float = 1e-12,
        max_iters: int = -1,
    ) -> dict[tuple[str, str], npt.NDArray]:
        from b_asic.signal_generator import Impulse  # noqa: PLC0415
        from b_asic.simulation import Simulation  # noqa: PLC0415

        if not self.is_linear:
            raise ValueError("SFG must be linear to compute impulse responses")

        # For each source node, apply impulse and record responses at target nodes
        impulse_responses = {}
        ops_to_check = self._output_operations + self.find_by_type(Delay)
        for source_op in source_nodes:
            # Create impulse inputs -- impulse on this source, zero on others
            impulse_inputs = [
                Impulse() if inp_op == source_op else None
                for inp_op in self.input_operations
            ]
            sim = Simulation(self, impulse_inputs)
            # If the source is a delay, initialize its state to 1
            if isinstance(source_op, Delay):
                sim._delays[source_op.graph_id] = 1

            # Simulate until outputs and delay elements are below threshold or max_iters reached
            iteration = 0
            while max_iters < 0 or iteration < max_iters:
                sim.run_for(1)
                iteration += 1

                # Check for convergence after one full iteration
                if iteration > 1:
                    all_decayed = all(
                        self._output_ports_decayed(op, sim, threshold)
                        for op in ops_to_check
                    )
                    if all_decayed:
                        break

            # Collect responses at target nodes
            for target_op in target_nodes:
                source_key = source_op.graph_id

                if isinstance(target_op, Output):
                    target_keys = [target_op.graph_id]
                else:
                    # Collect all output ports for multi-output operations
                    target_keys = [
                        target_op.key(idx, target_op.graph_id)
                        for idx in range(target_op.output_count)
                    ]

                for target_key in target_keys:
                    response_key = (source_key, target_key)
                    response = sim.results[target_key]
                    # Find the last non-zero element to avoid multiple array copies
                    cutoff = len(response)
                    while cutoff > 0 and abs(response[cutoff - 1]) <= threshold:
                        cutoff -= 1
                    impulse_responses[response_key] = response[:cutoff]
        return impulse_responses

    def __getitem__(self, key):
        """Return the operation with the given graph ID, or None if not found."""
        for op in self.operations:
            if op.graph_id == key:
                return op
        return None

    def get_impulse_responses_from_nodes(
        self,
        nodes: list[GraphID] | None = None,
        threshold: float = 1e-12,
        max_iters: int = -1,
    ) -> dict[str, dict[str, npt.NDArray]]:
        """
        Return the impulse responses for the specified nodes to the SFG outputs.

        Can e.g. be used to compute roundoff noise gains.

        The simulation runs until all output and delay values decay below the threshold.
        Alternatively, a maximum number of iterations can be set to prevent infinite loops.

        Parameters
        ----------
        nodes : list[:data:`~b_asic.types.GraphID`], optional
            List of operation GraphIDs where impulses should be injected.

        threshold : float, default: 1e-12
            The threshold below which output values are considered to have decayed to zero.

        max_iters : int, default: -1
            Maximum number of simulation time steps to prevent infinite loops.
            If -1, there is no limit.

        Returns
        -------
        dict[str, dict[str, npt.NDArray]]
            Dictionary mapping each SFG output GraphID (e.g., "out0", "out1")
            to a dictionary that maps operation GraphIDs to their corresponding
            impulse responses.
        """
        from b_asic.core_operations import Addition  # noqa: PLC0415
        from b_asic.utility_operations import DontCare, Sink  # noqa: PLC0415

        if not self.is_linear:
            raise ValueError("SFG must be linear to compute roundoff noise responses")

        sfg_copy = self()
        if nodes is None:
            nodes = [
                op
                for op in sfg_copy.operations
                if not isinstance(op, (Input, Output, DontCare, Sink, Delay))
            ]
        else:
            nodes = [
                sfg_copy.find_by_id(node_id)
                for node_id in nodes
                if sfg_copy.find_by_id(node_id) is not None
            ]

        # For each operation that performs quantization, create noise sources
        # and adders to inject noise into its outputs
        noise_inputs = []
        for op in nodes:
            for output_idx in range(op.output_count):
                noise_input = Input(name=f"noise_{op.graph_id}_out{output_idx}")
                noise_inputs.append(noise_input)
                noise_adder = Addition(
                    in0=op.output(output_idx),
                    in1=noise_input,
                    name=f"noise_add_{op.graph_id}_out{output_idx}",
                )
                output_port = op.output(output_idx)
                for signal in output_port.signals[:-1]:
                    signal.set_source(noise_adder.output(0))

        # Create new SFG with all inputs (original + noise) and original outputs
        all_inputs = list(sfg_copy.input_operations) + noise_inputs
        noise_sfg = SFG(inputs=all_inputs, outputs=list(sfg_copy.output_operations))

        # Get noise source operations in the new SFG
        num_original_inputs = sfg_copy.input_count
        noise_sfg_inputs = list(noise_sfg.input_operations)

        # Compute impulse responses from noise sources to outputs
        responses_dict = noise_sfg._get_impulse_responses_between_nodes(
            noise_sfg_inputs[num_original_inputs:],  # Only noise source inputs
            list(noise_sfg._output_operations),
            threshold,
            max_iters,
        )

        # Construct the noise gain dictionary with operation IDs
        noise_gains = {op.graph_id: {} for op in noise_sfg._output_operations}

        # Map noise sources back to their original operations
        for noise_source_op in noise_sfg_inputs[num_original_inputs:]:
            noise_name = noise_source_op.name
            op_graph_id = noise_name.replace("noise_", "").rsplit("_out", 1)[0]

            for output_op in noise_sfg._output_operations:
                output_key = output_op.graph_id
                response_key = (noise_source_op.graph_id, output_op.graph_id)
                noise_gains[output_key][op_graph_id] = responses_dict[response_key]

        return noise_gains
