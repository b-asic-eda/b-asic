"""
B-ASIC Resources Module.

Contains functionality for grouping processes into collections.
"""

import io
import itertools
import math
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from functools import reduce
from itertools import combinations
from pathlib import Path
from random import Random
from typing import TYPE_CHECKING, Literal, Union

import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator
from pulp import (
    LpBinary,
    LpProblem,
    LpSolver,
    lpSum,
    value,
)

from b_asic._cp_utils import _solve_cp_problem
from b_asic._ilp_utils import _solve_ilp_problem
from b_asic._preferences import (
    DEFAULT_FONT_FAMILY,
    LATENCY_COLOR,
    WARNING_COLOR,
    _with_default_plot_font,
)
from b_asic.code_printer.vhdl.common import is_valid_vhdl_identifier
from b_asic.process import (
    MemoryInputPort,
    MemoryOutputPort,
    MemoryProcess,
    MemoryVariable,
    OperatorProcess,
    PlainMemoryVariable,
    Process,
)
from b_asic.signal_type import _resolve_signal_types
from b_asic.types import TypeName

if TYPE_CHECKING:
    from cpmpy.solvers.solver_interface import SolverInterface

    from b_asic.architecture import ProcessingElement

# Default latency coloring RGB tuple
_LATENCY_COLOR = tuple(c / 255 for c in LATENCY_COLOR)
_WARNING_COLOR = tuple(c / 255 for c in WARNING_COLOR)


#
# Human-intuitive sorting:
# https://stackoverflow.com/questions/2669059/how-to-sort-alpha-numeric-set-in-python
#
def _sorted_nicely[ItemT](to_be_sorted: Iterable[ItemT]) -> list[ItemT]:
    """Sort the given iterable in the way that humans expect."""

    def convert(text):
        return int(text) if text.isdigit() else text

    def alphanum_key(key):
        return [convert(c) for c in re.split("([0-9]+)", str(key))]

    return sorted(to_be_sorted, key=alphanum_key)


def _sanitize_port_option(
    read_ports: int | None = None,
    write_ports: int | None = None,
    total_ports: int | None = None,
) -> tuple[int, int, int]:
    """
    General port sanitization function used to test if a port specification makes sense.

    Raises ValueError if the port specification is in-proper.

    Parameters
    ----------
    read_ports : int, optional
        The number of read ports.
    write_ports : int, optional
        The number of write ports.
    total_ports : int, optional
        The total number of ports.

    Returns
    -------
    read_ports : int
        Number of read ports, using *total_ports* if *read_ports* was None.
    write_ports : int
        Number of write ports, using *total_ports* if *write_ports* was None.
    total_ports : int
        Total number of ports, using the sum of *read_ports* and *write_ports*
        if *total_ports* was None.
    """
    if total_ports is None:
        if read_ports is None or write_ports is None:
            raise ValueError(
                "If total_ports is unset, both read_ports and write_ports"
                " must be provided."
            )
        total_ports = read_ports + write_ports
    else:
        read_ports = total_ports if read_ports is None else read_ports
        write_ports = total_ports if write_ports is None else write_ports
    if total_ports < read_ports:
        raise ValueError(
            f"Total ports ({total_ports}) less then read ports ({read_ports})"
        )
    if total_ports < write_ports:
        raise ValueError(
            f"Total ports ({total_ports}) less then write ports ({write_ports})"
        )
    return read_ports, write_ports, total_ports


def _get_source_port(var: MemoryVariable, pes: list["ProcessingElement"]) -> str:
    source = var.root_write_port
    for pe in pes:
        for process in pe:
            if source.operation is process.operation:
                index = source.operation.output_port_mapping[source.index]
                return f"{pe.entity_name}.out.{index}"
    raise ValueError("Source could not be found for the given variable.")


def _get_destination_port(var: MemoryVariable, pes: list["ProcessingElement"]) -> str:
    split_var = iter(var.name.split("."))
    var_name = next(split_var)
    port_index = int(next(split_var).split("_")[0])
    for pe in pes:
        for process in pe:
            for input_port in process.operation.inputs:
                input_op = input_port.connected_source.operation
                if (
                    input_op.graph_id == var_name
                    and input_port.connected_source.index == port_index
                ):
                    index = input_port.operation.input_port_mapping[input_port.index]
                    return f"{pe.entity_name}.in.{index}"
    raise ValueError("Destination could not be found for the given variable.")


def _exclusion_graph_layout(exclusion_graph: nx.Graph) -> dict:
    """Keep disconnected nodes nearby with a layout-only central attraction."""
    if not exclusion_graph:
        return {}
    layout_graph = exclusion_graph.copy()
    anchor = object()
    attraction = max(1.0, exclusion_graph.number_of_edges() / len(exclusion_graph))
    layout_graph.add_weighted_edges_from(
        (anchor, node, attraction) for node in exclusion_graph
    )
    positions = nx.spring_layout(layout_graph, seed=1, iterations=1000)
    positions.pop(anchor)
    return nx.rescale_layout_dict(positions)


def draw_exclusion_graph_coloring(
    exclusion_graph: nx.Graph,
    color_dict: dict[Process, int],
    ax: Axes | None = None,
    color_list: list[str] | list[tuple[float, float, float]] | None = None,
    **kwargs,
) -> None:
    """
    Draw the colored exclusion graphs.

    Example usage:

    .. code-block:: python

        import networkx as nx
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        collection = ProcessCollection(...)
        exclusion_graph = collection.exclusion_graph_from_ports(
            read_ports=1,
            write_ports=1,
            total_ports=2,
        )
        coloring = nx.greedy_color(exclusion_graph)
        draw_exclusion_graph_coloring(exclusion_graph, coloring, ax=ax)
        fig.show()

    Parameters
    ----------
    exclusion_graph : :class:`networkx.Graph`
        The :class:`networkx.Graph` exclusion graph object that is to be drawn.
    color_dict : dict
        A dict where keys are :class:`~b_asic.process.Process` objects and values are
        integers representing colors. These dictionaries are automatically generated by
        :func:`networkx.algorithms.coloring.greedy_color`.
    ax : :class:`matplotlib.axes.Axes`, optional
        A Matplotlib :class:`~matplotlib.axes.Axes` object to draw the exclusion graph.
    color_list : iterable of color, optional
        A list of colors in Matplotlib format.
    **kwargs : Any
        Named arguments passed on to :func:`networkx.draw_networkx`.
        If ``pos`` is omitted, a spring layout with central attraction is used.
    """
    COLOR_LIST = [
        "#aa0000",
        "#00aa00",
        "#0000ff",
        "#ff00aa",
        "#ffaa00",
        "#ffffff",
        "#00ffaa",
        "#aaff00",
        "#aa00ff",
        "#00aaff",
        "#ff0000",
        "#00ff00",
        "#0000aa",
        "#aaaa00",
        "#aa00aa",
        "#00aaaa",
        "#666666",
    ]
    node_color_dict: dict[Process, str | tuple[float, float, float]]
    if color_list is None:
        node_color_dict = {k: COLOR_LIST[v] for k, v in color_dict.items()}
    else:
        node_color_dict = {k: color_list[v] for k, v in color_dict.items()}
    node_color_list = [node_color_dict[node] for node in exclusion_graph]
    pos = kwargs.pop("pos", None)
    if pos is None:
        pos = _exclusion_graph_layout(exclusion_graph)
    kwargs.setdefault("font_family", DEFAULT_FONT_FAMILY)
    nx.draw_networkx(
        exclusion_graph,
        node_color=node_color_list,
        ax=ax,
        pos=pos,
        **kwargs,
    )


class _ForwardBackwardEntry:
    def __init__(
        self,
        inputs: list[Process] | None = None,
        outputs: list[Process] | None = None,
        regs: list[Process | None] | None = None,
        back_edge_to: dict[int, int] | None = None,
        back_edge_from: dict[int, int] | None = None,
        outputs_from: int | None = None,
    ) -> None:
        """
        Single entry in a _ForwardBackwardTable.

        Aggregate type of input, output and list of registers.

        Parameters
        ----------
        inputs : list of :class:`~b_asic.process.Process`, optional
            input
        outputs : list of :class:`~b_asic.process.Process`, optional
            output
        regs : list of :class:`~b_asic.process.Process`, optional
            regs
        back_edge_to : dict, optional
            Dictionary containing back edges of this entry to registers in the next
            entry.
        back_edge_from : dict, optional
            Dictionary containing the back edge of the previous entry to registers in
            this entry.
        outputs_from : int, optional
            outputs from
        """
        self.inputs: list[Process] = [] if inputs is None else inputs
        self.outputs: list[Process] = [] if outputs is None else outputs
        self.regs: list[Process | None] = [] if regs is None else regs
        self.back_edge_to: dict[int, int] = {} if back_edge_to is None else back_edge_to
        self.back_edge_from: dict[int, int] = (
            {} if back_edge_from is None else back_edge_from
        )
        self.outputs_from = outputs_from


class _ForwardBackwardTable:
    def __init__(self, collection: "ProcessCollection") -> None:
        """
        Forward-Backward allocation table for ProcessCollections.

        This structure implements the forward-backward register allocation algorithm,
        which is used to generate hardware from MemoryVariables in a ProcessCollection.

        Parameters
        ----------
        collection : :class:`~b_asic.resources.ProcessCollection`
            ProcessCollection to apply forward-backward allocation on.
        """
        # Generate an alive variable list
        self._collection = set(collection.collection)
        self._live_variables: list[int] = [0] * collection.schedule_time
        for mv in self._collection:
            stop_time = mv.start_time + mv.execution_time
            for alive_time in range(mv.start_time, stop_time):
                self._live_variables[alive_time % collection.schedule_time] += 1

        # First, create an empty forward-backward table with the right dimensions
        self.table: list[_ForwardBackwardEntry] = []
        for _ in range(collection.schedule_time):
            entry = _ForwardBackwardEntry()
            # https://github.com/microsoft/pyright/issues/1073
            for _ in range(max(self._live_variables)):
                entry.regs.append(None)
            self.table.append(entry)

        # Insert all processes (one per time-slot) to the table input
        # TODO: "Input each variable at the time step corresponding to the beginning of
        #        its lifetime. If multiple variables are input in a given cycle, these
        #        are allocated to multiple registers such that the variable with the
        #        longest lifetime is allocated to the initial register and the other
        #        variables are allocated to consecutive registers in decreasing order
        #        of lifetime." -- K. Parhi
        for mv in collection:
            self.table[mv.start_time].inputs.append(mv)
            if mv.execution_time:
                self.table[(mv.start_time + 1) % collection.schedule_time].regs[0] = mv
            else:
                self.table[mv.start_time].outputs.append(mv)
                self.table[mv.start_time].outputs_from = -1

        # Forward-backward allocation
        forward = True
        while not self._forward_backward_is_complete():
            if forward:
                self._do_forward_allocation()
            else:
                self._do_single_backward_allocation()
            forward = not forward

    def _forward_backward_is_complete(self) -> bool:
        rows = len(self.table)
        output_times: dict[Process, set[int]] = {}
        for t, e in enumerate(self.table):
            for proc in e.outputs:
                output_times.setdefault(proc, set()).add(t)
        for proc in self._collection:
            expected = {rt % rows for rt in proc.read_times}
            if output_times.get(proc, set()) != expected:
                return False
        return True

    def _do_forward_allocation(self) -> None:
        """
        Forward all Processes as far as possible in the register chain.

        Processes are forwarded until they reach their final read time (at which they
        are added to the output list for the last time and stop being forwarded).
        At any intermediate read time the process is also added to the output list but
        continues to be forwarded so that later reads can still be served.
        """
        rows = len(self.table)
        cols = len(self.table[0].regs)
        # Note that two passes of the forward allocation need to be done, since
        # variables may loop around the schedule cycle boundary.
        for _ in range(2):
            for time, entry in enumerate(self.table):
                for reg_idx, reg in enumerate(entry.regs):
                    if reg is not None:
                        reg_end_time = (reg.start_time + reg.execution_time) % rows
                        all_read_times = {rt % rows for rt in reg.read_times}

                        # Output at every read time (intermediate or final).
                        if (
                            time in all_read_times
                            and reg not in self.table[time].outputs
                        ):
                            self.table[time].outputs.append(reg)
                            self.table[time].outputs_from = reg_idx

                        # Forward unless this is the final read time.
                        if reg_end_time != time and reg_idx != cols - 1:
                            next_row = (time + 1) % rows
                            next_col = reg_idx + 1
                            if self.table[next_row].regs[next_col] not in (None, reg):
                                cell = self.table[next_row].regs[next_col]
                                raise ValueError(
                                    f"Can't forward allocate {reg} in row={time},"
                                    f" col={reg_idx} to next_row={next_row},"
                                    f" next_col={next_col} (cell contains: {cell})"
                                )
                            self.table[(time + 1) % rows].regs[reg_idx + 1] = reg

    def _do_single_backward_allocation(self) -> None:
        """
        Perform backward allocation of Processes in the allocation table.
        """
        rows = len(self.table)
        cols = len(self.table[0].regs)
        # Build a set of processes for which ALL read times are already covered.
        output_times: dict[Process, set[int]] = {}
        for t, e in enumerate(self.table):
            for proc in e.outputs:
                output_times.setdefault(proc, set()).add(t)
        fully_output = {
            proc
            for proc in output_times
            if output_times[proc] == {rt % rows for rt in proc.read_times}
        }
        #
        # Pass #1: Find any (one) non-dead variable from the last register and try to
        # backward allocate it to a previous register where it is not blocking an open
        # path. This heuristic helps minimize forward allocation moves later.
        #
        for time, entry in enumerate(self.table):
            reg = entry.regs[-1]
            if reg is not None and reg not in fully_output:
                next_entry = self.table[(time + 1) % rows]
                if reg in next_entry.regs:
                    continue
                for nreg_idx, nreg in enumerate(next_entry.regs):
                    if nreg is None and (
                        nreg_idx == 0 or entry.regs[nreg_idx - 1] is not None
                    ):
                        next_entry.regs[nreg_idx] = reg
                        entry.back_edge_to[cols - 1] = nreg_idx
                        next_entry.back_edge_from[nreg_idx] = cols - 1
                        return
        #
        # Pass #2: Backward allocate the first non-dead variable from the last
        # registers to an empty register.
        #
        for time, entry in enumerate(self.table):
            reg = entry.regs[-1]
            if reg is not None and reg not in fully_output:
                next_entry = self.table[(time + 1) % rows]
                if reg in next_entry.regs:
                    continue
                for nreg_idx, nreg in enumerate(next_entry.regs):
                    if nreg is None:
                        next_entry.regs[nreg_idx] = reg
                        entry.back_edge_to[cols - 1] = nreg_idx
                        next_entry.back_edge_from[nreg_idx] = cols - 1
                        return

        # All passes failed, raise exception...
        raise ValueError(
            "Can't backward allocate any variable. This should not happen."
        )

    def __getitem__(self, key) -> _ForwardBackwardEntry:
        return self.table[key]

    def __iter__(self) -> Iterator[_ForwardBackwardEntry]:
        yield from self.table

    def __len__(self) -> int:
        return len(self.table)

    def __str__(self) -> str:
        # ANSI escape codes for coloring in the forward-backward table string
        GREEN_BACKGROUND_ANSI = "\u001b[42m"
        BROWN_BACKGROUND_ANSI = "\u001b[43m"
        RESET_BACKGROUND_ANSI = "\033[0m"

        # Text width of input and output column
        def lst_w(proc_lst):
            return reduce(lambda n, p: n + len(str(p)) + 1, proc_lst, 0)

        input_col_w = max(5, max(lst_w(pl.inputs) for pl in self.table) + 1)
        output_col_w = max(5, max(lst_w(pl.outputs) for pl in self.table) + 1)

        # Text width of register columns
        reg_col_w = 0
        for entry in self.table:
            for reg in entry.regs:
                reg_col_w = max(len(str(reg)), reg_col_w)
        reg_col_w = max(4, reg_col_w + 2)

        # Header row of the string
        res = f" T |{'In':^{input_col_w}}|"
        for i in range(max(self._live_variables)):
            reg = f"R{i}"
            res += f"{reg:^{reg_col_w}}|"
        res += f"{'Out':^{output_col_w}}|"
        res += "\n"
        res += (
            6 + input_col_w + (reg_col_w + 1) * max(self._live_variables) + output_col_w
        ) * "-" + "\n"

        for time, entry in enumerate(self.table):
            # Time
            res += f"{time:^3}| "

            # Input column
            inputs_str = ""
            for input_ in entry.inputs:
                inputs_str += input_.name + ","
            if inputs_str:
                inputs_str = inputs_str[:-1]
            res += f"{inputs_str:^{input_col_w - 1}}|"

            # Register columns
            for reg_idx, reg in enumerate(entry.regs):
                if reg is None:
                    res += " " * reg_col_w + "|"
                else:
                    if reg_idx in entry.back_edge_to:
                        res += f"{GREEN_BACKGROUND_ANSI}"
                        res += f"{reg.name:^{reg_col_w}}"
                        res += f"{RESET_BACKGROUND_ANSI}|"
                    elif reg_idx in entry.back_edge_from:
                        res += f"{BROWN_BACKGROUND_ANSI}"
                        res += f"{reg.name:^{reg_col_w}}"
                        res += f"{RESET_BACKGROUND_ANSI}|"
                    else:
                        res += f"{reg.name:^{reg_col_w}}" + "|"

            # Output column
            outputs_str = ""
            for output in entry.outputs:
                outputs_str += output.name + ","
            if outputs_str:
                outputs_str = outputs_str[:-1]
            if entry.outputs_from is not None:
                outputs_str += f"({entry.outputs_from})"
            res += f"{outputs_str:^{output_col_w}}|"

            res += "\n"
        return res


class ProcessCollection:
    r"""
    Collection of :class:`~b_asic.process.Process` objects.

    Parameters
    ----------
    collection : Iterable of :class:`~b_asic.process.Process` objects
        The :class:`~b_asic.process.Process` objects forming this
        :class:`~b_asic.resources.ProcessCollection`.
    schedule_time : int
        The scheduling time associated with this
        :class:`~b_asic.resources.ProcessCollection`.
    cyclic : bool, default: False
        Whether the processes operate cyclically, i.e., if time

        .. math:: t = t \bmod T_{\textrm{schedule}}.
    """

    __slots__ = ("_collection", "_cyclic", "_memory_port_assignment", "_schedule_time")
    _collection: list[Process]
    _schedule_time: int
    _cyclic: bool

    def __init__(
        self,
        collection: Iterable[Process],
        schedule_time: int,
        cyclic: bool = False,
    ) -> None:
        self._collection = list(collection)
        self._schedule_time = schedule_time
        self._cyclic = cyclic
        self._memory_port_assignment: dict[tuple[MemoryProcess, int | None], int] = {}

    @property
    def collection(self) -> list[Process]:
        return self._collection

    @property
    def schedule_time(self) -> int:
        return self._schedule_time

    def __len__(self) -> int:
        return len(self.collection)

    def add_process(self, process: Process) -> None:
        """
        Add a :class:`~b_asic.process.Process`.

        Parameters
        ----------
        process : :class:`~b_asic.process.Process`
            The :class:`~b_asic.process.Process` object to add.
        """
        if process in self.collection:
            raise ValueError("Process already in ProcessCollection")
        self.collection.append(process)
        self._memory_port_assignment.clear()

    def remove_process(self, process: Process) -> None:
        """
        Remove a :class:`~b_asic.process.Process`.

        Raises :class:`KeyError` if the specified :class:`~b_asic.process.Process` is
        not in this collection.

        Parameters
        ----------
        process : :class:`~b_asic.process.Process`
            The :class:`~b_asic.process.Process` object to remove from this collection.
        """
        if process not in self.collection:
            raise KeyError(
                f"Can't remove process: '{process}', as it is not in collection."
            )
        self.collection.remove(process)
        self._memory_port_assignment.clear()

    def find_by_time(self, time: int) -> "ProcessCollection":
        return ProcessCollection(
            [process for process in self.collection if process.start_time == time],
            self._schedule_time,
            self._cyclic,
        )

    def __contains__(self, process: Process) -> bool:
        """
        Test if a process is part of this ProcessCollection.

        Parameters
        ----------
        process : :class:`~b_asic.process.Process`
            The process to test.
        """
        return process in self.collection

    def plot(
        self,
        ax: Axes | None = None,
        *,
        show_name: bool = True,
        bar_color: str | tuple[float, ...] = _LATENCY_COLOR,
        marker_color: str | tuple[float, ...] = "black",
        marker_read: str = "X",
        marker_write: str = "o",
        show_markers: bool = True,
        row: int | None = None,
        allow_excessive_lifetimes: bool = False,
    ) -> Axes:
        """
        Plot lifetime diagram.

        Plot all :class:`~b_asic.process.Process` objects of this
        :class:`~b_asic.resources.ProcessCollection` in a lifetime diagram.

        If the *ax* parameter is not specified, a new Matplotlib figure is created.

        Raises :class:`KeyError` if any :class:`~b_asic.process.Process` lifetime
        exceeds this :class:`~b_asic.resources.ProcessCollection` schedule time,
        unless *allow_excessive_lifetimes* is True. In that case,
        :class:`~b_asic.process.Process` objects whose lifetime exceed the schedule
        time are drawn using the B-ASIC warning color.

        Parameters
        ----------
        ax : :class:`matplotlib.axes.Axes`, optional
            Matplotlib :class:`~matplotlib.axes.Axes` object to draw this lifetime chart
            onto. If not provided (i.e., set to None), this method will return a new
            Axes object.
        show_name : bool, default: True
            Show name of all processes in the lifetime chart.
        bar_color : color, optional
            Bar color in lifetime chart.
        marker_color : color, default 'black'
            Color for read and write marker.
        marker_read : str, default 'o'
            Marker at read time in the lifetime chart.
        marker_write : str, default 'x'
            Marker at write time in the lifetime chart.
        show_markers : bool, default True
            Show markers at read and write times.
        row : int, optional
            Render all processes in this collection on a specified row in the Matplotlib
            axes object. Defaults to None, which renders all processes on separate rows.
            This option is useful when drawing cell assignments.
        allow_excessive_lifetimes : bool, default False
            If set to true, the plot method allows plotting collections of variables
            with a longer lifetime than the schedule time.

        Returns
        -------
        ax : :class:`matplotlib.axes.Axes`
            Associated Matplotlib Axes (or array of Axes) object.
        """
        # Set up the Axes object
        if ax is None:
            with plt.rc_context({"font.family": DEFAULT_FONT_FAMILY}):
                _, axes = plt.subplots(layout="constrained")
                return self.plot(
                    ax=axes,
                    show_name=show_name,
                    bar_color=bar_color,
                    marker_color=marker_color,
                    marker_read=marker_read,
                    marker_write=marker_write,
                    show_markers=show_markers,
                    row=row,
                    allow_excessive_lifetimes=allow_excessive_lifetimes,
                )
        else:
            _ax = ax

        # Lifetime chart left and right padding
        PAD_L, PAD_R = 0.05, 0.05

        # Generate the life-time chart
        for i, process in enumerate(_sorted_nicely(self._collection)):
            bar_row = i if row is None else row
            bar_start = process.start_time
            bar_end = bar_start + process.execution_time
            bar_start = (
                bar_start
                if process.execution_time == 0
                else bar_start % self._schedule_time
            )
            bar_end = (
                self.schedule_time
                if bar_end and bar_end % self._schedule_time == 0
                else bar_end % self._schedule_time
            )
            if show_markers:
                _ax.scatter(  # type: ignore
                    x=bar_start,
                    y=bar_row + 1,
                    marker=marker_write,
                    color=marker_color,
                    zorder=10,
                )
                for end_time in process.read_times:
                    end_time = (
                        self.schedule_time
                        if end_time and end_time % self.schedule_time == 0
                        else end_time % self._schedule_time
                    )
                    _ax.scatter(  # type: ignore
                        x=end_time,
                        y=bar_row + 1,
                        marker=marker_read,
                        color=marker_color,
                        zorder=10,
                    )
            if process.execution_time > self.schedule_time:
                # Execution time longer than schedule time, draw with warning color
                _ax.broken_barh(  # type: ignore
                    [(0, self.schedule_time)],
                    (bar_row + 0.55, 0.9),
                    color=_WARNING_COLOR,
                )
            elif process.execution_time == 0:
                # Execution time zero, draw a slim bar
                _ax.broken_barh(  # type: ignore
                    [(PAD_L + bar_start, bar_end - bar_start - PAD_L - PAD_R)],
                    (bar_row + 0.55, 0.9),
                    color=bar_color,
                )
            elif bar_end > bar_start:
                _ax.broken_barh(  # type: ignore
                    [(PAD_L + bar_start, bar_end - bar_start - PAD_L - PAD_R)],
                    (bar_row + 0.55, 0.9),
                    color=bar_color,
                )
            else:  # bar_end <= bar_start
                _ax.broken_barh(  # type: ignore
                    [
                        (
                            PAD_L + bar_start,
                            self._schedule_time - bar_start - PAD_L,
                        )
                    ],
                    (bar_row + 0.55, 0.9),
                    color=bar_color,
                )
                _ax.broken_barh(  # type: ignore
                    [(0, bar_end - PAD_R)], (bar_row + 0.55, 0.9), color=bar_color
                )
            if show_name:
                _ax.annotate(  # type: ignore
                    str(process),
                    (bar_start + PAD_L + 0.025, bar_row + 1.00),
                    va="center",
                )
        _ax.grid(True)  # type: ignore

        _ax.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))  # type: ignore
        _ax.yaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))  # type: ignore
        _ax.set_xlim(0, self._schedule_time)  # type: ignore
        if row is None:
            _ax.set_ylim(0.25, len(self._collection) + 0.75)  # type: ignore
        else:
            pass
        return _ax

    @_with_default_plot_font
    def show(
        self,
        *,
        show_name: bool = True,
        bar_color: str | tuple[float, ...] = _LATENCY_COLOR,
        marker_color: str | tuple[float, ...] = "black",
        marker_read: str = "X",
        marker_write: str = "o",
        show_markers: bool = True,
        allow_excessive_lifetimes: bool = False,
        title: str | None = None,
    ) -> None:
        """
        Display lifetime diagram using the current Matplotlib backend.

        Equivalent to creating a Matplotlib figure, passing it and arguments to
        :meth:`plot` and invoking :py:meth:`matplotlib.figure.Figure.show`.

        Parameters
        ----------
        show_name : bool, default: True
            Show name of all processes in the lifetime chart.
        bar_color : color, optional
            Bar color in lifetime chart.
        marker_color : color, default 'black'
            Color for read and write marker.
        marker_read : str, default 'o'
            Marker at read time in the lifetime chart.
        marker_write : str, default 'x'
            Marker at write time in the lifetime chart.
        show_markers : bool, default True
            Show markers at read and write times.
        allow_excessive_lifetimes : bool, default False
            If True, the plot method allows plotting collections of variables with
            a greater lifetime than the schedule time.
        title : str, optional
            Figure title.
        """
        fig, ax = plt.subplots(layout="constrained")
        self.plot(
            ax=ax,
            show_name=show_name,
            bar_color=bar_color,
            marker_color=marker_color,
            marker_read=marker_read,
            marker_write=marker_write,
            show_markers=show_markers,
            allow_excessive_lifetimes=allow_excessive_lifetimes,
        )
        height = 0.4
        if title:
            height = 0.8
            fig.suptitle(title)
        fig.set_figheight(math.floor(max(ax.get_ylim())) * 0.3 + height)
        fig.show()  # type: ignore

    def exclusion_graph_from_ports(
        self,
        read_ports: int | None = None,
        write_ports: int | None = None,
        total_ports: int | None = None,
    ) -> nx.Graph:
        """
        Create an exclusion graph based on concurrent read and write accesses.

        Parameters
        ----------
        read_ports : int
            The number of read ports used when splitting process collection based on
            memory variable access.
        write_ports : int
            The number of write ports used when splitting process collection based on
            memory variable access.
        total_ports : int
            The total number of ports used when splitting process collection based on
            memory variable access.

        Returns
        -------
        :class:`networkx.Graph`
            An undirected exclusion graph.
        """
        read_ports, write_ports, total_ports = _sanitize_port_option(
            read_ports, write_ports, total_ports
        )

        # Guard for proper read/write port settings
        if read_ports != 1 or write_ports != 1:
            raise ValueError(
                "Splitting with read and write ports not equal to one with the"
                " graph coloring heuristic does not make sense."
            )
        if total_ports not in (1, 2):
            raise ValueError(
                "Total ports should be either 1 (non-concurrent reads/writes)"
                " or 2 (concurrent read/writes) for graph coloring heuristic."
            )

        # Create new exclusion graph. Nodes are Processes
        exclusion_graph = self._signal_type_exclusion_graph()
        exclusion_graph.add_nodes_from(self._collection)
        for node1 in exclusion_graph:
            node1_stop_times = {
                read_time % self.schedule_time for read_time in node1.read_times
            }
            node1_start_time = node1.start_time % self.schedule_time
            if total_ports == 1 and node1.start_time in node1_stop_times:
                raise ValueError("Cannot read and write in same cycle.")
            for node2 in exclusion_graph:
                if node1 == node2:
                    continue
                node2_stop_times = tuple(
                    read_time % self.schedule_time for read_time in node2.read_times
                )
                node2_start_time = node2.start_time % self.schedule_time
                if write_ports == 1 and node1_start_time == node2_start_time:
                    exclusion_graph.add_edge(node1, node2)
                if read_ports == 1 and node1_stop_times.intersection(node2_stop_times):
                    exclusion_graph.add_edge(node1, node2)
                if total_ports == 1 and (
                    node1_start_time in node2_stop_times
                    or node2_start_time in node1_stop_times
                ):
                    exclusion_graph.add_edge(node1, node2)
        return exclusion_graph

    def exclusion_graph_from_execution_time(self) -> nx.Graph:
        """
        Create an exclusion graph from processes overlapping in execution time.

        Returns
        -------
        :class:`networkx.Graph`
            Graph whose nodes are processes and whose edges connect processes with
            overlapping execution times.
        """
        exclusion_graph = nx.Graph()
        exclusion_graph.add_nodes_from(self._collection)
        exclusion_graph.add_edges_from(self._physical_port_exclusion_graph().edges())
        for process1 in self._collection:
            for process2 in self._collection:
                if process1 == process2:
                    continue
                t1 = set(
                    range(
                        process1.start_time,
                        min(
                            process1.start_time + process1.execution_time,
                            self._schedule_time,
                        ),
                    )
                ).union(
                    set(
                        range(
                            process1.start_time
                            + process1.execution_time
                            - self._schedule_time,
                        )
                    )
                )
                t2 = set(
                    range(
                        process2.start_time,
                        min(
                            process2.start_time + process2.execution_time,
                            self._schedule_time,
                        ),
                    )
                ).union(
                    set(
                        range(
                            process2.start_time
                            + process2.execution_time
                            - self._schedule_time,
                        )
                    )
                )
                if t1.intersection(t2):
                    exclusion_graph.add_edge(process1, process2)
        return exclusion_graph

    def _physical_port_exclusion_graph(self) -> nx.Graph:
        """Conflicts from mapped PE interfaces, timing, and physical port use."""
        graph = self._signal_type_exclusion_graph()
        operators = [p for p in self if isinstance(p, OperatorProcess)]
        if not any(p.operation._port_mapping_key[2] for p in operators):
            return graph
        accesses = {p: p._physical_port_accesses(self.schedule_time) for p in operators}
        for i, first in enumerate(operators):
            for second in operators[i + 1 :]:
                if (
                    first.operation._port_mapping_key
                    != second.operation._port_mapping_key
                    or accesses[first] & accesses[second]
                ):
                    graph.add_edge(first, second)
        return graph

    def _signal_type_exclusion_graph(self) -> nx.Graph:
        """Resources cannot share incompatible logical data paths."""
        from b_asic.comparison_operations import Comparison  # noqa: PLC0415

        graph = nx.Graph()
        keys = {}
        operations = [
            process.operation
            for process in self
            if isinstance(process, OperatorProcess)
        ]
        resolved = _resolve_signal_types(operations)
        for process in self:
            if isinstance(process, OperatorProcess):
                operation = process.operation
                keys[process] = (
                    (Comparison,)
                    if isinstance(operation, Comparison)
                    else tuple(resolved[p] for p in operation.inputs),
                    tuple(resolved[p] for p in operation.outputs),
                )
            elif isinstance(process, MemoryProcess):
                keys[process] = process.signal_type
        for first, second in combinations(keys, 2):
            if keys[first] != keys[second]:
                graph.add_edge(first, second)
        return graph

    def split_on_type_name(self) -> dict[TypeName, "ProcessCollection"]:
        groups = {}
        for process in self:
            if not isinstance(process, OperatorProcess):
                raise ValueError("ProcessCollection must only contain OperatorProcess.")
            type_name = process.operation.type_name()
            if type_name not in groups:
                groups[type_name] = ProcessCollection([], self.schedule_time)
            groups[type_name].add_process(process)
        return groups

    def split_on_execution_time(
        self,
        strategy: Literal[
            "left_edge",
            "left_edge_min_mux",
            "greedy_graph_color",
            "ilp_graph_color",
            "cp_graph_color",
        ] = "left_edge",
        strat_params: dict | None = None,
    ) -> list["ProcessCollection"]:
        """
        Split based on overlapping execution time.

        Parameters
        ----------
        strategy : {'ilp_graph_color', 'cp_graph_color', 'greedy_graph_color', 'left_edge', 'left_edge_min_mux'}, default: 'left_edge'
            The strategy used when splitting based on execution times.
            ``'cp_graph_color'`` uses CPMpy to minimize the number of resources
            and requires the optional ``cp`` dependencies (``pip install b-asic[cp]``).

        strat_params : dict, optional
            Strategy-specific parameters. Valid keys depend on *strategy*:

            For ``'greedy_graph_color'``:

            coloring_strategy : str, default: ``'saturation_largest_first'``
                Node ordering strategy passed to
                :func:`networkx.algorithms.coloring.greedy_color`.
                Valid values are ``'largest_first'``, ``'random_sequential'``,
                ``'smallest_last'``, ``'independent_set'``,
                ``'connected_sequential_bfs'``, ``'connected_sequential_dfs'``,
                ``'connected_sequential'``, ``'saturation_largest_first'``,
                ``'DSATUR'``.

            For ``'ilp_graph_color'``:

            max_colors : int, optional
                The maximum number of colors (resources) to split into.

            solver : :class:`~pulp.LpSolver`, optional
                ILP solver to use. To see available solvers:

                .. code-block:: python

                    import pulp

                    print(pulp.listSolvers(onlyAvailable=True))

            For ``'cp_graph_color'``:

            max_colors : int, optional
                The maximum number of colors (resources) to split into.
                Defaults to an upper bound from greedy graph coloring.

            solver : str or :class:`~cpmpy.solvers.solver_interface.SolverInterface`, optional
                CPMpy solver name (default: ``'ortools'``) or a fresh solver
                instance. Constraints and the objective are added to supplied
                instances in place, preserving native solver settings.

            solver_options : dict, optional
                Options passed to the solver's ``solve()`` method, for example
                ``{'time_limit': 60, 'num_search_workers': 4}`` for OR-Tools.

            For ``'left_edge_min_mux'``:

            direct_variables : :class:`~b_asic.resources.ProcessCollection`
                Variables that are passed directly between operations without going
                through memory. Used to inform mux-minimizing placement decisions.

        Returns
        -------
        list[:class:`~b_asic.resources.ProcessCollection`]
            Collections grouping processes that can share a resource without
            overlapping execution times.
        """
        strat_params = strat_params or {}
        coloring_strategy = strat_params.get(
            "coloring_strategy", "saturation_largest_first"
        )
        max_colors = strat_params.get("max_colors", None)
        solver = strat_params.get("solver", None)
        direct_variables = strat_params.get("direct_variables", None)
        if strategy == "ilp_graph_color":
            return self._ilp_graph_color_assignment(max_colors, solver)
        elif strategy == "cp_graph_color":
            for process in self:
                if process.execution_time > self.schedule_time:
                    raise ValueError(
                        f"{process} has execution time greater than the schedule time."
                        " Call ProcessCollection.split_into_chains() first"
                    )
            return self._cp_graph_color_assignment(
                self.exclusion_graph_from_execution_time(),
                max_colors,
                solver,
                strat_params.get("solver_options"),
            )
        elif strategy == "greedy_graph_color":
            return self._greedy_graph_color_assignment(coloring_strategy)
        elif strategy == "left_edge":
            return self._left_edge_assignment()
        elif strategy == "left_edge_min_mux":
            if direct_variables is None:
                raise ValueError(
                    "direct_variables must be provided if strategy = 'left_edge_min_mux'"
                )
            return self._left_edge_min_mux_assignment(direct_variables)
        else:
            raise ValueError(f"Invalid strategy '{strategy}'")

    def split_on_ports(
        self,
        strategy: Literal[
            "ilp_graph_color",
            "ilp_min_input_mux",
            "ilp_min_output_mux",
            "ilp_min_mux",
            "cp_graph_color",
            "cp_min_input_mux",
            "cp_min_output_mux",
            "cp_min_mux",
            "greedy_graph_color",
            "equitable_graph_color",
            "greedy_port_packing",
            "left_edge",
            "left_edge_min_pe_to_mem",
            "left_edge_min_mem_to_pe",
            "left_edge_min_mux",
        ] = "left_edge",
        read_ports: int = 1,
        write_ports: int = 1,
        total_ports: int | None = None,
        strat_params: dict | None = None,
    ) -> list["ProcessCollection"]:
        """
        Split based on concurrent read and write accesses.

        Different strategy methods can be used.

        Parameters
        ----------
        strategy : str, default: ``'left_edge'``
            The strategy used when splitting this :class:`ProcessCollection`.
            Valid options are:

            * ``'ilp_graph_color'`` - ILP-based optimal graph coloring.
            * ``'ilp_min_input_mux'`` - ILP-based optimal graph coloring reducing the number of PE -> memory multiplexers.
            * ``'ilp_min_output_mux'`` - ILP-based optimal graph coloring reducing the number of memory -> PE multiplexers.
            * ``'ilp_min_mux'`` - ILP-based optimal graph coloring reducing the number of total multiplexers.
            * ``'cp_graph_color'`` - CP-based optimal graph coloring minimizing the number of memories.
            * ``'cp_min_input_mux'`` - CP-based graph coloring minimizing PE -> memory connections.
            * ``'cp_min_output_mux'`` - CP-based graph coloring minimizing memory -> PE connections.
            * ``'cp_min_mux'`` - CP-based graph coloring minimizing connections in both directions.
            * ``'greedy_graph_color'`` - Greedy graph coloring based heuristic.
            * ``'equitable_graph_color'`` - Equitable graph coloring, attempting to divide the variables evenly.
            * ``'greedy_port_packing'`` - Capacity-aware first-fit packing over several variable orders, returning the smallest feasible assignment found.
            * ``'left_edge'`` - Greedy heuristic for assigning variables.
            * ``'left_edge_min_pe_to_mem'`` - Greedy heuristic for assigning variables, attempting to reduce the amount of PE -> memory connections.
            * ``'left_edge_min_mem_to_pe'`` - Greedy heuristic for assigning variables, attempting to reduce the amount of memory -> PE connections.
            * ``'left_edge_min_mux'`` - Reserved for total multiplexer minimization; currently raises :class:`NotImplementedError`.

            CP strategies require the optional ``cp`` dependencies
            (``pip install b-asic[cp]``).

            Port constraints by strategy:

            * ``'greedy_graph_color'`` and ``'equitable_graph_color'`` require exactly one read
              port, one write port, and one or two total ports per memory.
            * All ``ilp_*`` and ``cp_*`` strategies, ``'greedy_port_packing'``, ``'left_edge'``,
              ``'left_edge_min_pe_to_mem'``, and ``'left_edge_min_mem_to_pe'``
              support multiple read and write ports. Read, write, and combined
              accesses must each fit their respective limits in every cycle.
              Each variable must fit a memory individually; otherwise a
              :class:`ValueError` is raised. These strategies do not replicate
              or split variables to satisfy port limits.
              ILP and CP retain graph models with clique symmetry breaking for
              one read and one write port. Other configurations use per-cycle
              capacity constraints instead of pairwise conflicts.
            * ``'left_edge_min_mux'`` is not implemented for any port counts.

        read_ports : int, default: 1
            The number of read ports per memory resource.

        write_ports : int, default: 1
            The number of write ports per memory resource.

        total_ports : int, optional
            The total number of ports per memory resource.
            Defaults to ``read_ports + write_ports``. When supplied, omitted
            read or write limits default to this value. All limits must be
            positive, and neither read nor write limits may exceed this value.

        strat_params : dict, optional
            Strategy-specific parameters. Valid keys depend on *strategy*:

            For ``'greedy_port_packing'``:

            restarts : int, default: 8
                Number of shuffled variable orders to try in addition to
                start-time, decreasing-read-count, and busy-cycle orders.
                Must be nonnegative. The result is no worse than first-fit
                assignment in start-time order.

            seed : int, default: 0
                Random seed for shuffled orders. Results are reproducible for
                a fixed collection iteration order and seed.

            For ``'ilp_graph_color'``, ``'ilp_min_input_mux'``,
            ``'ilp_min_output_mux'``, ``'ilp_min_mux'``:

            max_resources : int, optional
                The maximum number of resources to split into. Must be positive.
                Defaults to a feasible upper bound from greedy graph coloring
                for one read/one write port, or ``'greedy_port_packing'`` for
                other port configurations.

            solver : :class:`~pulp.LpSolver`, optional
                ILP solver to use. To see available solvers:

                .. code-block:: python

                    import pulp

                    print(pulp.listSolvers(onlyAvailable=True))

            For ``'cp_graph_color'``, ``'cp_min_input_mux'``,
            ``'cp_min_output_mux'``, ``'cp_min_mux'``:

            max_resources : int, optional
                The maximum number of resources to split into. Must be positive.
                Defaults to an upper bound from greedy graph coloring for
                one read/one write port, or ``'greedy_port_packing'`` for other
                port configurations. The mux
                strategies minimize connections within this resource bound.

            solver : str or :class:`~cpmpy.solvers.solver_interface.SolverInterface`, optional
                CPMpy solver name (default: ``'ortools'``) or a fresh solver
                instance. Constraints and the objective are added to supplied
                instances in place, preserving native solver settings.

            solver_options : dict, optional
                Options passed to the solver's ``solve()`` method, for example
                ``{'time_limit': 60, 'num_search_workers': 4}`` for OR-Tools.

            For ``'ilp_min_input_mux'``, ``'ilp_min_output_mux'``,
            ``'ilp_min_mux'``, ``'cp_min_input_mux'``, ``'cp_min_output_mux'``,
            ``'cp_min_mux'``, ``'left_edge_min_pe_to_mem'``,
            ``'left_edge_min_mem_to_pe'``:

            processing_elements : list of :class:`~b_asic.architecture.ProcessingElement`
                The currently used processing elements.
                Used to determine PE-memory connections when minimizing multiplexers.
                CP mux strategies require :class:`~b_asic.process.MemoryVariable`
                objects connected to these processing elements and count all
                destination ports of each variable.

            For ``'left_edge_min_mux'``:

            direct_variables : :class:`~b_asic.resources.ProcessCollection`
                Variables that are passed directly between operations without going
                through memory. Used to inform mux-minimizing placement decisions.

        Returns
        -------
        list[:class:`~b_asic.resources.ProcessCollection`]
            Collections grouping processes whose concurrent accesses satisfy the
            specified read, write, and total port limits.
        """
        strat_params = strat_params or {}
        processing_elements = strat_params.get("processing_elements", None)
        max_resources = strat_params.get("max_resources", None)
        if max_resources is not None and (
            not isinstance(max_resources, int) or max_resources <= 0
        ):
            raise ValueError("max_resources must be a positive integer.")
        solver = strat_params.get("solver", None)
        direct_variables = strat_params.get("direct_variables", None)
        read_ports, write_ports, total_ports = _sanitize_port_option(
            read_ports, write_ports, total_ports
        )

        if strategy.startswith(("ilp_", "cp_")):
            self._validated_port_accesses(read_ports, write_ports, total_ports)
        if strategy in (
            "ilp_graph_color",
            "ilp_min_input_mux",
            "ilp_min_output_mux",
            "ilp_min_mux",
        ) and (read_ports != 1 or write_ports != 1 or total_ports not in (1, 2)):
            if strategy != "ilp_graph_color" and processing_elements is None:
                raise ValueError(
                    f"processing_elements must be provided if strategy = '{strategy}'"
                )
            return self._split_ports_ilp_capacity(
                read_ports,
                write_ports,
                total_ports,
                strategy,
                processing_elements,
                max_resources,
                solver,
            )

        if strategy in (
            "cp_graph_color",
            "cp_min_input_mux",
            "cp_min_output_mux",
            "cp_min_mux",
        ):
            if strategy != "cp_graph_color" and processing_elements is None:
                raise ValueError(
                    f"processing_elements must be provided if strategy = '{strategy}'"
                )
            return self._split_ports_cp_graph_color(
                read_ports,
                write_ports,
                total_ports,
                strategy,
                processing_elements,
                max_resources,
                solver,
                strat_params.get("solver_options"),
            )
        elif strategy == "ilp_graph_color":
            return self._split_ports_ilp_graph_color(
                read_ports, write_ports, total_ports, max_resources, solver
            )
        elif strategy == "ilp_min_input_mux":
            if processing_elements is None:
                raise ValueError(
                    "processing_elements must be provided if strategy = 'ilp_min_input_mux'"
                )
            return self._split_ports_ilp_min_input_mux_graph_color(
                read_ports,
                write_ports,
                total_ports,
                processing_elements,
                max_resources,
                solver,
            )
        elif strategy == "ilp_min_output_mux":
            if processing_elements is None:
                raise ValueError(
                    "processing_elements must be provided if strategy = 'ilp_min_output_mux'"
                )
            return self._split_ports_ilp_min_output_mux_graph_color(
                read_ports,
                write_ports,
                total_ports,
                processing_elements,
                max_resources,
                solver,
            )
        elif strategy == "ilp_min_mux":
            if processing_elements is None:
                raise ValueError(
                    "processing_elements must be provided if strategy = 'ilp_min_mux'"
                )
            return self._split_ports_ilp_min_mux_graph_color(
                read_ports,
                write_ports,
                total_ports,
                processing_elements,
                max_resources,
                solver,
            )
        elif strategy == "greedy_graph_color":
            return self._split_ports_greedy_graph_color(
                read_ports, write_ports, total_ports
            )
        elif strategy == "equitable_graph_color":
            return self._split_ports_equitable_graph_color(
                read_ports, write_ports, total_ports
            )
        elif strategy == "greedy_port_packing":
            return self._split_ports_greedy_port_packing(
                read_ports,
                write_ports,
                total_ports,
                restarts=strat_params.get("restarts", 8),
                seed=strat_params.get("seed", 0),
            )
        elif strategy == "left_edge":
            return self.split_ports_sequentially(
                read_ports,
                write_ports,
                total_ports,
                sequence=sorted(self),
            )
        elif strategy == "left_edge_min_pe_to_mem":
            if processing_elements is None:
                raise ValueError(
                    "processing_elements must be provided if strategy = 'left_edge_min_pe_to_mem'"
                )
            return self._split_ports_sequentially_minimize_pe_to_memory_connections(
                read_ports,
                write_ports,
                total_ports,
                sequence=sorted(self),
                processing_elements=processing_elements,
            )
        elif strategy == "left_edge_min_mem_to_pe":
            if processing_elements is None:
                raise ValueError(
                    "processing_elements must be provided if strategy = 'left_edge_min_mem_to_pe'"
                )
            return self._split_ports_sequentially_minimize_memory_to_pe_connections(
                read_ports,
                write_ports,
                total_ports,
                sequence=sorted(self),
                processing_elements=processing_elements,
            )
        elif strategy == "left_edge_min_mux":
            if direct_variables is None:
                raise ValueError(
                    "direct_variables must be provided if strategy = 'left_edge_min_mux'"
                )
            return self._split_ports_sequentially_minimize_mux(
                read_ports,
                write_ports,
                total_ports,
                sequence=sorted(self),
                direct_variables=direct_variables,
            )
        else:
            raise ValueError("Invalid strategy provided.")

    def _process_port_accesses(
        self, process: Process
    ) -> tuple[Counter[int], Counter[int]]:
        """Count reads and writes, including accesses that wrap around the period."""
        return (
            Counter(time % self.schedule_time for time in process.read_times),
            Counter({process.start_time % self.schedule_time: 1}),
        )

    @staticmethod
    def _port_accesses_fit(
        reads: Mapping[int, int],
        writes: Mapping[int, int],
        memory_reads: Mapping[int, int],
        memory_writes: Mapping[int, int],
        read_ports: int,
        write_ports: int,
        total_ports: int,
    ) -> bool:
        """Check the full candidate demand against each memory port capacity."""
        for time in reads.keys() | writes.keys():
            read_count = memory_reads.get(time, 0) + reads.get(time, 0)
            write_count = memory_writes.get(time, 0) + writes.get(time, 0)
            if (
                read_count > read_ports
                or write_count > write_ports
                or read_count + write_count > total_ports
            ):
                return False
        return True

    def _validated_port_accesses(
        self, read_ports: int, write_ports: int, total_ports: int
    ) -> dict[Process, tuple[Counter[int], Counter[int]]]:
        """Reject variables that cannot fit even an otherwise empty memory."""
        if min(read_ports, write_ports, total_ports) < 1:
            raise ValueError("Read, write, and total port limits must be positive")
        accesses = {}
        for process in self:
            reads, writes = self._process_port_accesses(process)
            if not self._port_accesses_fit(
                reads, writes, {}, {}, read_ports, write_ports, total_ports
            ):
                raise ValueError(
                    f"Process {process.name!r} exceeds the port limits of a single memory"
                )
            accesses[process] = reads, writes
        return accesses

    def _split_ports_greedy_port_packing(
        self,
        read_ports: int,
        write_ports: int,
        total_ports: int,
        *,
        restarts: int = 8,
        seed: int = 0,
    ) -> list["ProcessCollection"]:
        """Find a feasible memory-count upper bound by repeated first-fit packing."""
        if not isinstance(restarts, int) or restarts < 0:
            raise ValueError("restarts must be a nonnegative integer")
        accesses = self._validated_port_accesses(read_ports, write_ports, total_ports)
        processes = sorted(self)
        if not processes:
            return []
        total_reads = Counter(self.read_port_accesses())
        total_writes = Counter(self.write_port_accesses())

        def pressure(process):
            reads, writes = accesses[process]
            return sum(
                count * total_reads[time] / read_ports for time, count in reads.items()
            ) + sum(
                count * total_writes[time] / write_ports
                for time, count in writes.items()
            )

        orders = [
            processes,
            sorted(
                processes,
                key=lambda process: sum(accesses[process][0].values()),
                reverse=True,
            ),
            sorted(processes, key=pressure, reverse=True),
        ]
        rng = Random(seed)
        for _ in range(restarts):
            order = processes.copy()
            rng.shuffle(order)
            orders.append(order)

        best = [[process] for process in processes]
        for order in orders:
            bins: list[list[Process]] = []
            usage: list[tuple[Counter[int], Counter[int]]] = []
            for process in order:
                reads, writes = accesses[process]
                for index in range(len(usage)):
                    if any(
                        isinstance(process, MemoryProcess)
                        and isinstance(other, MemoryProcess)
                        and process.signal_type != other.signal_type
                        for other in bins[index]
                    ):
                        continue
                    memory_reads, memory_writes = usage[index]
                    if self._port_accesses_fit(
                        reads,
                        writes,
                        memory_reads,
                        memory_writes,
                        read_ports,
                        write_ports,
                        total_ports,
                    ):
                        break
                else:
                    index = len(bins)
                    bins.append([])
                    usage.append((Counter(), Counter()))
                bins[index].append(process)
                usage[index][0].update(reads)
                usage[index][1].update(writes)
            if len(bins) < len(best):
                best = bins
        return [
            ProcessCollection(
                group, schedule_time=self.schedule_time, cyclic=self._cyclic
            )
            for group in best
        ]

    def split_ports_sequentially(
        self,
        read_ports: int,
        write_ports: int,
        total_ports: int,
        sequence: list[Process],
    ) -> list["ProcessCollection"]:
        """
        Split this collection by sequentially assigning processes in the order of `sequence`.

        This method takes the processes from `sequence`, in order, and assigns them to
        to multiple new `ProcessCollection` based on port collisions in a first-come
        first-served manner. The first :class:`Process` in `sequence` is assigned first, and
        the last :class:`Process` in `sequence` is assigned last.

        Parameters
        ----------
        read_ports : int
            The number of read ports used when splitting process collection based on
            memory variable access.
        write_ports : int
            The number of write ports used when splitting process collection based on
            memory variable access.
        total_ports : int
            The total number of ports used when splitting process collection based on
            memory variable access.
        sequence : list of :class:`~b_asic.process.Process`
            A list of the processes used to determine the order in which processes are
            assigned.

        Returns
        -------
        list of :class:`~b_asic.resources.ProcessCollection`
            A list of new :class:`ProcessCollection` objects with the process splitting.
        """
        if set(self.collection) != set(sequence):
            raise KeyError("processes in `sequence` must be equal to processes in self")

        self._validated_port_accesses(read_ports, write_ports, total_ports)
        collections: list[ProcessCollection] = []
        for process in sequence:
            process_added = False
            for collection in collections:
                if not self._ports_collide(
                    process, collection, write_ports, read_ports, total_ports
                ):
                    collection.add_process(process)
                    process_added = True
                    break
            if not process_added:
                collections.append(
                    ProcessCollection(
                        [process],
                        schedule_time=self.schedule_time,
                        cyclic=self._cyclic,
                    )
                )
        return collections

    def _split_ports_sequentially_minimize_pe_to_memory_connections(
        self,
        read_ports: int,
        write_ports: int,
        total_ports: int,
        sequence: list[Process],
        processing_elements: list["ProcessingElement"],
    ) -> list["ProcessCollection"]:
        if set(self.collection) != set(sequence):
            raise KeyError("processes in `sequence` must be equal to processes in self")

        num_of_memories = len(
            self.split_ports_sequentially(
                read_ports, write_ports, total_ports, sequence
            )
        )
        collections: list[ProcessCollection] = [
            ProcessCollection(
                [],
                schedule_time=self.schedule_time,
                cyclic=self._cyclic,
            )
            for _ in range(num_of_memories)
        ]

        for process in sequence:
            process_fits_in_collection = self._get_process_fits_in_collection(
                process, collections, read_ports, write_ports, total_ports
            )
            best_collection = None
            best_delta = sys.maxsize

            for i, collection in enumerate(collections):
                if process_fits_in_collection[i]:
                    count_1 = ProcessCollection._count_number_of_pes_read_from(
                        processing_elements, collection
                    )
                    tmp_collection = [*collection.collection, process]
                    count_2 = ProcessCollection._count_number_of_pes_read_from(
                        processing_elements, tmp_collection
                    )
                    delta = count_2 - count_1
                    if delta < best_delta:
                        best_collection = collection
                        best_delta = delta

                elif not any(process_fits_in_collection):
                    collections.append(
                        ProcessCollection(
                            [],
                            schedule_time=self.schedule_time,
                            cyclic=self._cyclic,
                        )
                    )
                    process_fits_in_collection = self._get_process_fits_in_collection(
                        process, collections, read_ports, write_ports, total_ports
                    )
            if best_collection is not None:
                best_collection.add_process(process)

        return [collection for collection in collections if collection.collection]

    def _split_ports_sequentially_minimize_memory_to_pe_connections(
        self,
        read_ports: int,
        write_ports: int,
        total_ports: int,
        sequence: list[Process],
        processing_elements: list["ProcessingElement"],
    ) -> list["ProcessCollection"]:
        if set(self.collection) != set(sequence):
            raise KeyError("processes in `sequence` must be equal to processes in self")

        num_of_memories = len(
            self.split_ports_sequentially(
                read_ports, write_ports, total_ports, sequence
            )
        )
        collections: list[ProcessCollection] = [
            ProcessCollection(
                [],
                schedule_time=self.schedule_time,
                cyclic=self._cyclic,
            )
            for _ in range(num_of_memories)
        ]

        for process in sequence:
            process_fits_in_collection = self._get_process_fits_in_collection(
                process, collections, read_ports, write_ports, total_ports
            )
            best_collection = None
            best_delta = sys.maxsize

            for i, collection in enumerate(collections):
                if process_fits_in_collection[i]:
                    count_1 = ProcessCollection._count_number_of_pes_written_to(
                        processing_elements, collection
                    )
                    tmp_collection = [*collection.collection, process]
                    count_2 = ProcessCollection._count_number_of_pes_written_to(
                        processing_elements, tmp_collection
                    )
                    delta = count_2 - count_1
                    if delta < best_delta:
                        best_collection = collection
                        best_delta = delta

                elif not any(process_fits_in_collection):
                    collections.append(
                        ProcessCollection(
                            [],
                            schedule_time=self.schedule_time,
                            cyclic=self._cyclic,
                        )
                    )
                    process_fits_in_collection = self._get_process_fits_in_collection(
                        process, collections, read_ports, write_ports, total_ports
                    )
            if best_collection is not None:
                best_collection.add_process(process)

        return [collection for collection in collections if collection.collection]

    def _split_ports_sequentially_minimize_mux(
        self,
        read_ports: int,
        write_ports: int,
        total_ports: int,
        sequence: list[Process],
        direct_variables: "ProcessCollection",
    ) -> list["ProcessCollection"]:
        if set(self.collection) != set(sequence):
            raise KeyError("processes in `sequence` must be equal to processes in self")

        raise NotImplementedError

    def _get_process_fits_in_collection(
        self, process, collections, read_ports, write_ports, total_ports
    ) -> list[bool]:
        return [
            not self._ports_collide(
                process, collection, write_ports, read_ports, total_ports
            )
            for collection in collections
        ]

    def _ports_collide(
        self,
        proc: Process,
        collection: "ProcessCollection",
        write_ports: int,
        read_ports: int,
        total_ports: int,
    ) -> bool:
        if isinstance(proc, MemoryProcess) and any(
            isinstance(other, MemoryProcess) and proc.signal_type != other.signal_type
            for other in collection
        ):
            return True
        reads, writes = self._process_port_accesses(proc)
        return not self._port_accesses_fit(
            reads,
            writes,
            collection.read_port_accesses(),
            collection.write_port_accesses(),
            read_ports,
            write_ports,
            total_ports,
        )

    @staticmethod
    def _count_number_of_pes_read_from(
        processing_elements: list["ProcessingElement"],
        collection: Union["ProcessCollection", list["Process"]],
    ) -> int:
        collection_process_names = {proc.name.split(".")[0] for proc in collection}
        count = 0
        for pe in processing_elements:
            if any(
                proc.name.split(".")[0] in collection_process_names
                for proc in pe.collection
            ):
                count += 1
        return count

    @staticmethod
    def _count_number_of_pes_written_to(
        processing_elements: list["ProcessingElement"],
        collection: Union["ProcessCollection", list["Process"]],
    ) -> int:
        collection_process_names = {proc.name for proc in collection}
        count = 0
        for pe in processing_elements:
            tmp_count = 0
            for process in pe.processes:
                for input_port in process.operation.inputs:
                    port = input_port.connected_source
                    input_op = input_port.connected_source.operation
                    if f"{input_op.graph_id}.{port.index}" in collection_process_names:
                        tmp_count += 1
                        break
                if tmp_count != 0:
                    break
            count += tmp_count
        return count

    def _split_ports_greedy_graph_color(
        self,
        read_ports: int,
        write_ports: int,
        total_ports: int,
        coloring_strategy: str = "saturation_largest_first",
    ) -> list["ProcessCollection"]:
        """
        Split this collection by greedy graph coloring.

        Parameters
        ----------
        read_ports : int
            The number of read ports used when splitting process collection based on
            memory variable access.
        write_ports : int
            The number of write ports used when splitting process collection based on
            memory variable access.
        total_ports : int
            The total number of ports used when splitting process collection based on
            memory variable access.
        coloring_strategy : str, default: 'saturation_largest_first'
            Node ordering strategy passed to
            :func:`networkx.algorithms.coloring.greedy_color`
            One of
            * 'largest_first'
            * 'random_sequential'
            * 'smallest_last'
            * 'independent_set'
            * 'connected_sequential_bfs'
            * 'connected_sequential_dfs' or 'connected_sequential'
            * 'saturation_largest_first' or 'DSATUR'

        Returns
        -------
        list of :class:`~b_asic.resources.ProcessCollection`
            A list of new :class:`ProcessCollection` objects with the process splitting.
        """
        # create new exclusion graph. Nodes are Processes
        exclusion_graph = self.exclusion_graph_from_ports(
            read_ports, write_ports, total_ports
        )

        # perform assignment from coloring and return result
        coloring = nx.coloring.greedy_color(exclusion_graph, strategy=coloring_strategy)
        return self._split_from_graph_coloring(coloring)

    def _split_ports_equitable_graph_color(
        self,
        read_ports: int,
        write_ports: int,
        total_ports: int,
    ) -> list["ProcessCollection"]:
        # create new exclusion graph. Nodes are Processes
        exclusion_graph = self.exclusion_graph_from_ports(
            read_ports, write_ports, total_ports
        )

        # perform assignment from coloring and return result
        max_degree = max(dict(exclusion_graph.degree()).values())
        coloring = nx.coloring.equitable_color(
            exclusion_graph, num_colors=max_degree + 1
        )
        return self._split_from_graph_coloring(coloring)

    def _split_ports_cp_graph_color(
        self,
        read_ports: int,
        write_ports: int,
        total_ports: int,
        strategy: str,
        processing_elements: list["ProcessingElement"] | None = None,
        max_colors: int | None = None,
        solver: "str | SolverInterface | None" = None,
        solver_options: dict | None = None,
    ) -> list["ProcessCollection"]:
        """Color port conflicts, optionally minimizing physical PE-memory links."""
        accesses = None
        if read_ports == write_ports == 1 and total_ports in (1, 2):
            graph = self.exclusion_graph_from_ports(
                read_ports, write_ports, total_ports
            )
        else:
            accesses, max_colors = self._prepare_port_assignment(
                read_ports, write_ports, total_ports, max_colors
            )
            graph = nx.Graph()
            graph.add_nodes_from(accesses)
        connection_groups = self._port_connection_groups(strategy, processing_elements)
        return self._cp_graph_color_assignment(
            graph,
            max_colors,
            solver,
            solver_options,
            connection_groups,
            port_accesses=accesses,
            port_limits=(read_ports, write_ports, total_ports),
        )

    def _port_connection_groups(
        self, strategy: str, processing_elements: list["ProcessingElement"] | None
    ) -> list[list[Process]] | None:
        """Group variables by the physical PE ports selected by a mux objective."""
        connection_groups = None
        if not strategy.endswith("graph_color"):
            if processing_elements is None:
                raise ValueError(
                    f"processing_elements must be provided if strategy = '{strategy}'"
                )
            pe_for_operation = {
                process.operation.graph_id: index
                for index, pe in enumerate(processing_elements)
                for process in pe
            }
            endpoints = defaultdict(list)
            for var in self:
                if not isinstance(var, MemoryVariable):
                    raise TypeError("Mux splitting requires MemoryVariable objects.")
                if strategy.endswith(("min_input_mux", "min_mux")):
                    if isinstance(var.write_port, MemoryOutputPort):
                        raise ValueError(
                            "Mux splitting requires direct connections to processing elements."
                        )
                    source_id = var.write_port.operation.graph_id
                    if source_id not in pe_for_operation:
                        raise ValueError(
                            "Source could not be found for the given variable."
                        )
                    endpoints[
                        "out",
                        pe_for_operation[source_id],
                        var.write_port.operation.output_port_mapping[
                            var.write_port.index
                        ],
                    ].append(var)
                if strategy.endswith(("min_output_mux", "min_mux")):
                    for port in var.read_ports:
                        if isinstance(port, MemoryInputPort):
                            raise ValueError(
                                "Mux splitting requires direct connections to processing elements."
                            )
                        destination_id = port.operation.graph_id
                        if destination_id not in pe_for_operation:
                            raise ValueError(
                                "Destination could not be found for the given variable."
                            )
                        endpoints[
                            "in",
                            pe_for_operation[destination_id],
                            port.operation.input_port_mapping[port.index],
                        ].append(var)
            connection_groups = list(endpoints.values())
        return connection_groups

    def _prepare_port_assignment(
        self,
        read_ports: int,
        write_ports: int,
        total_ports: int,
        max_colors: int | None,
    ) -> tuple[dict[Process, tuple[Counter[int], Counter[int]]], int]:
        """Validate variable demands and obtain a feasible default resource bound."""
        if max_colors is not None and (
            not isinstance(max_colors, int) or max_colors <= 0
        ):
            raise ValueError("max_colors must be a positive integer.")
        accesses = self._validated_port_accesses(read_ports, write_ports, total_ports)
        if max_colors is None:
            max_colors = len(
                self._split_ports_greedy_port_packing(
                    read_ports, write_ports, total_ports
                )
            )
        return accesses, max(1, min(max_colors, len(accesses)))

    @staticmethod
    def _port_capacity_rows(
        accesses: dict[Process, tuple[Counter[int], Counter[int]]],
        limits: tuple[int, int, int],
    ) -> list[tuple[dict[Process, int], int]]:
        """Build sparse per-cycle read, write, and shared-port capacity rows."""
        rows = defaultdict(dict)
        for process, (reads, writes) in accesses.items():
            for kind, counts in enumerate((reads, writes, reads + writes)):
                for time, count in counts.items():
                    rows[kind, time][process] = count
        result = [(counts, limits[kind]) for (kind, _time), counts in rows.items()]
        types = {
            process: process.signal_type
            for process in accesses
            if isinstance(process, MemoryProcess)
        }
        result.extend(
            ({first: 1, second: 1}, 1)
            for first, second in combinations(types, 2)
            if types[first] != types[second]
        )
        return result

    def _split_ports_ilp_capacity(
        self,
        read_ports: int,
        write_ports: int,
        total_ports: int,
        strategy: str,
        processing_elements: list["ProcessingElement"] | None = None,
        max_colors: int | None = None,
        solver: LpSolver | None = None,
    ) -> list["ProcessCollection"]:
        """Assign multiport memories using per-cycle integer capacity constraints."""
        accesses, max_colors = self._prepare_port_assignment(
            read_ports, write_ports, total_ports, max_colors
        )
        connection_groups = self._port_connection_groups(strategy, processing_elements)
        if not accesses:
            return []
        nodes = list(accesses)
        colors = range(max_colors)
        problem = LpProblem()
        x = problem.add_variable_dicts("x", (nodes, colors), cat=LpBinary)
        used = problem.add_variable_dicts("used", colors, cat=LpBinary)
        for node in nodes:
            problem += lpSum(x[node][color] for color in colors) == 1
            for color in colors:
                problem += x[node][color] <= used[color]
        for color in colors:
            problem += used[color] <= lpSum(x[node][color] for node in nodes)
        for color in colors[:-1]:
            problem += used[color + 1] <= used[color]
        # Any feasible assignment can relabel the first variable's memory as zero.
        problem += x[nodes[0]][0] == 1
        for counts, limit in self._port_capacity_rows(
            accesses, (read_ports, write_ports, total_ports)
        ):
            for color in colors:
                problem += (
                    lpSum(count * x[node][color] for node, count in counts.items())
                    <= limit * used[color]
                )
        if connection_groups is None:
            problem += lpSum(used.values())
        else:
            connected = problem.add_variable_dicts(
                "connected", (range(len(connection_groups)), colors), cat=LpBinary
            )
            for index, group in enumerate(connection_groups):
                for color in colors:
                    for node in group:
                        problem += x[node][color] <= connected[index][color]
            problem += lpSum(
                connected[index][color]
                for index in range(len(connection_groups))
                for color in colors
            )
        stats = _solve_ilp_problem(problem, solver)
        if not stats.has_solution:
            raise ValueError("Solution could not be found via ILP, use another method.")
        coloring = {
            node: color
            for node in nodes
            for color in colors
            if round(value(x[node][color])) == 1
        }
        used_colors = {
            color: index for index, color in enumerate(sorted(set(coloring.values())))
        }
        return self._split_from_graph_coloring(
            {node: used_colors[color] for node, color in coloring.items()}
        )

    def _cp_graph_color_assignment(
        self,
        graph: nx.Graph,
        max_colors: int | None = None,
        solver: "str | SolverInterface | None" = None,
        solver_options: dict | None = None,
        connection_groups: list[list[Process]] | None = None,
        *,
        port_accesses: dict[Process, tuple[Counter[int], Counter[int]]] | None = None,
        port_limits: tuple[int, int, int] | None = None,
    ) -> list["ProcessCollection"]:
        """Minimize distinct resource assignments globally or per physical port."""
        try:
            import cpmpy as cp  # noqa: PLC0415
            from cpmpy.solvers.solver_interface import SolverInterface  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "CP splitting requires CPMpy; install b-asic[cp]"
            ) from exc
        if solver is not None and not isinstance(solver, (str, SolverInterface)):
            raise TypeError("CP splitting requires a CPMpy solver name or instance")
        if max_colors is not None and (
            not isinstance(max_colors, int) or max_colors <= 0
        ):
            raise ValueError("max_colors must be a positive integer.")
        if not graph:
            return []
        if max_colors is None:
            greedy = nx.coloring.greedy_color(
                graph, strategy="saturation_largest_first"
            )
            max_colors = len(set(greedy.values()))
        max_colors = min(max_colors, len(graph))
        model = cp.Model()
        assignments = {
            node: cp.intvar(0, max_colors - 1, name=f"assignment_{idx}")
            for idx, node in enumerate(graph)
        }
        # Isolated processes must also occur in the model and receive a value.
        model += [assignment >= 0 for assignment in assignments.values()]
        model += [assignments[u] != assignments[v] for u, v in graph.edges()]
        if port_accesses is not None:
            assert port_limits is not None
            for counts, limit in self._port_capacity_rows(port_accesses, port_limits):
                for color in range(max_colors):
                    model += (
                        cp.sum(
                            [
                                count * (assignments[node] == color)
                                for node, count in counts.items()
                            ]
                        )
                        <= limit
                    )
        # Fix a clique's labels to remove equivalent color permutations.
        anchor = next(nx.find_cliques(graph))
        for color, node in enumerate(anchor):
            model += assignments[node] == color
        if connection_groups is None:
            objective = cp.NValue(list(assignments.values()))
        else:
            # Each distinct assigned memory adds one connection to a PE port.
            # Shared ports and multiple consumers therefore count exactly once.
            objective = cp.sum(
                [
                    cp.NValue([assignments[node] for node in group])
                    for group in connection_groups
                ]
            )
        model.minimize(objective)
        _solve_cp_problem(model, solver, **(solver_options or {}))
        colors = {
            node: int(assignment.value()) for node, assignment in assignments.items()
        }
        used = {color: idx for idx, color in enumerate(sorted(set(colors.values())))}
        return self._split_from_graph_coloring(
            {node: used[color] for node, color in colors.items()}
        )

    def _split_ports_ilp_graph_color(
        self,
        read_ports: int,
        write_ports: int,
        total_ports: int,
        max_colors: int | None = None,
        solver: LpSolver | None = None,
    ) -> list["ProcessCollection"]:
        # create new exclusion graph. Nodes are Processes
        exclusion_graph = self.exclusion_graph_from_ports(
            read_ports, write_ports, total_ports
        )
        nodes = list(exclusion_graph.nodes())
        edges = list(exclusion_graph.edges())

        if max_colors is None:
            # get an initial estimate using NetworkX greedy graph coloring
            coloring = nx.coloring.greedy_color(
                exclusion_graph, strategy="saturation_largest_first"
            )
            max_colors = len(set(coloring.values()))
        colors = range(max_colors)

        problem = LpProblem()
        # binary variables:
        #   x[node, color] - whether node is colored in a certain color
        x = problem.add_variable_dicts("x", (nodes, colors), cat=LpBinary)
        #   c[color] - whether color is used
        c = problem.add_variable_dicts("c", colors, cat=LpBinary)

        # find the minimal amount of colors (memories)
        problem += lpSum(c[i] for i in colors)

        # constraints:
        #   (1) - nodes have exactly one color
        for node in nodes:
            problem += lpSum(x[node][i] for i in colors) == 1
        #   (2) - adjacent nodes cannot have the same color
        for u, v in edges:
            for color in colors:
                problem += x[u][color] + x[v][color] <= 1
        #   (3) - only permit assignments if color is used
        for node in nodes:
            for color in colors:
                problem += x[node][color] <= c[color]
        #   (4) - reduce solution space by assigning colors to the largest clique
        max_clique = next(nx.find_cliques(exclusion_graph))
        for color, node in enumerate(max_clique):
            x[node][color].setInitialValue(1)
            x[node][color].fixValue()
            c[color].setInitialValue(1)
            c[color].fixValue()
        #   (5 & 6) - reduce solution space by ignoring the symmetry caused
        #       by cycling the graph colors
        for color in colors:
            problem += c[color] <= lpSum(x[node][color] for node in nodes)
        for color in colors[:-1]:
            problem += c[color + 1] <= c[color]

        stats = _solve_ilp_problem(problem, solver)

        if not stats.has_solution:
            raise ValueError("Solution could not be found via ILP, use another method.")

        node_colors = {}
        for node in nodes:
            for i in colors:
                if round(value(x[node][i])) == 1:
                    node_colors[node] = i

        # reduce the solution by removing unused colors
        sorted_unique_values = sorted(set(node_colors.values()))
        coloring_mapping = {val: i for i, val in enumerate(sorted_unique_values)}
        minimal_coloring = {
            key: coloring_mapping[node_colors[key]] for key in node_colors
        }

        return self._split_from_graph_coloring(minimal_coloring)

    def _split_ports_ilp_min_input_mux_graph_color(
        self,
        read_ports: int,
        write_ports: int,
        total_ports: int,
        processing_elements: list["ProcessingElement"],
        max_colors: int | None = None,
        solver: LpSolver | None = None,
    ) -> list["ProcessCollection"]:
        # create new exclusion graph. Nodes are Processes
        exclusion_graph = self.exclusion_graph_from_ports(
            read_ports, write_ports, total_ports
        )
        nodes = list(exclusion_graph.nodes())
        edges = list(exclusion_graph.edges())

        if max_colors is None:
            # get an initial estimate using NetworkX greedy graph coloring
            coloring = nx.coloring.greedy_color(
                exclusion_graph, strategy="saturation_largest_first"
            )
            max_colors = len(set(coloring.values()))

        colors = range(max_colors)

        pe_out_ports = [
            f"{pe.entity_name}.out.{port_index}"
            for pe in processing_elements
            for port_index in range(pe.output_count)
        ]

        # minimize the amount of input muxes connecting PEs to memories
        # by minimizing the amount of PEs connected to each memory

        problem = LpProblem()
        # binary variables:
        #   x[node, color] - whether node is colored in a certain color
        x = problem.add_variable_dicts("x", (nodes, colors), cat=LpBinary)
        #   c[color] - whether color is used
        c = problem.add_variable_dicts("c", colors, cat=LpBinary)
        #   y[pe, color] - whether a color has nodes generated from a certain pe
        y = problem.add_variable_dicts("y", (pe_out_ports, colors), cat=LpBinary)

        problem += lpSum(y[port][i] for port in pe_out_ports for i in colors)

        # constraints:
        #   (1) - nodes have exactly one color
        for node in nodes:
            problem += lpSum(x[node][i] for i in colors) == 1
        #   (2) - adjacent nodes cannot have the same color
        for u, v in edges:
            for color in colors:
                problem += x[u][color] + x[v][color] <= 1
        #   (3) - only permit assignments if color is used
        for node in nodes:
            for color in colors:
                problem += x[node][color] <= c[color]
        #   (4) - if node is colored then enable the PE which generates that node
        for node in nodes:
            port = _get_source_port(node, processing_elements)
            for color in colors:
                problem += x[node][color] <= y[port][color]
        #   (5) - reduce solution space by assigning colors to the largest clique
        max_clique = next(nx.find_cliques(exclusion_graph))
        for color, node in enumerate(max_clique):
            x[node][color].setInitialValue(1)
            x[node][color].fixValue()
            c[color].setInitialValue(1)
            c[color].fixValue()
        #   (6 & 7) - reduce solution space by ignoring the symmetry caused
        #       by cycling the graph colors
        for color in colors:
            problem += c[color] <= lpSum(x[node][color] for node in nodes)
        for color in colors[:-1]:
            problem += c[color + 1] <= c[color]

        stats = _solve_ilp_problem(problem, solver)

        if not stats.has_solution:
            raise ValueError("Solution could not be found via ILP, use another method.")

        node_colors = {}
        for node in nodes:
            for i in colors:
                if round(value(x[node][i])) == 1:
                    node_colors[node] = i

        # reduce the solution by removing unused colors
        sorted_unique_values = sorted(set(node_colors.values()))
        coloring_mapping = {val: i for i, val in enumerate(sorted_unique_values)}
        minimal_coloring = {
            key: coloring_mapping[node_colors[key]] for key in node_colors
        }

        return self._split_from_graph_coloring(minimal_coloring)

    def _split_ports_ilp_min_output_mux_graph_color(
        self,
        read_ports: int,
        write_ports: int,
        total_ports: int,
        processing_elements: list["ProcessingElement"],
        max_colors: int | None = None,
        solver: LpSolver | None = None,
    ) -> list["ProcessCollection"]:
        # create new exclusion graph. Nodes are Processes
        exclusion_graph = self.exclusion_graph_from_ports(
            read_ports, write_ports, total_ports
        )
        nodes = list(exclusion_graph.nodes())
        edges = list(exclusion_graph.edges())

        if max_colors is None:
            # get an initial estimate using NetworkX greedy graph coloring
            coloring = nx.coloring.greedy_color(
                exclusion_graph, strategy="saturation_largest_first"
            )
            max_colors = len(set(coloring.values()))

        colors = range(max_colors)

        pe_in_ports = [
            f"{pe.entity_name}.in.{port_index}"
            for pe in processing_elements
            for port_index in range(pe.input_count)
        ]

        problem = LpProblem()
        # minimize the amount of output muxes connecting PEs to memories
        # by minimizing the amount of PEs connected to each memory

        # binary variables:
        #   x[node, color] - whether node is colored in a certain color
        x = problem.add_variable_dicts("x", (nodes, colors), cat=LpBinary)
        #   c[color] - whether color is used
        c = problem.add_variable_dicts("c", colors, cat=LpBinary)
        #   y[pe, color] - whether a color has nodes writing to a certain PE
        y = problem.add_variable_dicts("y", (pe_in_ports, colors), cat=LpBinary)
        problem += lpSum(y[port][i] for port in pe_in_ports for i in colors)

        # constraints:
        #   (1) - nodes have exactly one color
        for node in nodes:
            problem += lpSum(x[node][i] for i in colors) == 1
        #   (2) - adjacent nodes cannot have the same color
        for u, v in edges:
            for color in colors:
                problem += x[u][color] + x[v][color] <= 1
        #   (3) - only permit assignments if color is used
        for node in nodes:
            for color in colors:
                problem += x[node][color] <= c[color]
        #   (4) - if node is colored then enable the PE reads from that node (variable)
        for node in nodes:
            port = _get_destination_port(node, processing_elements)
            for color in colors:
                problem += x[node][color] <= y[port][color]
        #   (5) - reduce solution space by assigning colors to the largest clique
        max_clique = next(nx.find_cliques(exclusion_graph))
        for color, node in enumerate(max_clique):
            x[node][color].setInitialValue(1)
            x[node][color].fixValue()
            c[color].setInitialValue(1)
            c[color].fixValue()
        #   (6 & 7) - reduce solution space by ignoring the symmetry caused
        #       by cycling the graph colors
        for color in colors:
            problem += c[color] <= lpSum(x[node][color] for node in nodes)
        for color in colors[:-1]:
            problem += c[color + 1] <= c[color]

        stats = _solve_ilp_problem(problem, solver)

        if not stats.has_solution:
            raise ValueError("Solution could not be found via ILP, use another method.")

        node_colors = {}
        for node in nodes:
            for i in colors:
                if round(value(x[node][i])) == 1:
                    node_colors[node] = i

        # reduce the solution by removing unused colors
        sorted_unique_values = sorted(set(node_colors.values()))
        coloring_mapping = {val: i for i, val in enumerate(sorted_unique_values)}
        minimal_coloring = {
            key: coloring_mapping[node_colors[key]] for key in node_colors
        }

        return self._split_from_graph_coloring(minimal_coloring)

    def _split_ports_ilp_min_mux_graph_color(
        self,
        read_ports: int,
        write_ports: int,
        total_ports: int,
        processing_elements: list["ProcessingElement"],
        max_colors: int | None = None,
        solver: LpSolver | None = None,
    ) -> list["ProcessCollection"]:
        # create new exclusion graph. Nodes are Processes
        exclusion_graph = self.exclusion_graph_from_ports(
            read_ports, write_ports, total_ports
        )
        nodes = list(exclusion_graph.nodes())
        edges = list(exclusion_graph.edges())

        if max_colors is None:
            # get an initial estimate using NetworkX greedy graph coloring
            coloring = nx.coloring.greedy_color(
                exclusion_graph, strategy="saturation_largest_first"
            )
            max_colors = len(set(coloring.values()))

        colors = range(max_colors)

        pe_in_ports = [
            f"{pe.entity_name}.in.{port_index}"
            for pe in processing_elements
            for port_index in range(pe.input_count)
        ]
        pe_out_ports = [
            f"{pe.entity_name}.out.{port_index}"
            for pe in processing_elements
            for port_index in range(pe.output_count)
        ]

        # minimize the amount of total muxes connecting PEs to memories
        # by minimizing the amount of PEs connected to each memory (input & output)

        problem = LpProblem()
        # binary variables:
        #   x[node, color] - whether node is colored in a certain color
        x = problem.add_variable_dicts("x", (nodes, colors), cat=LpBinary)
        #   c[color] - whether color is used
        c = problem.add_variable_dicts("c", colors, cat=LpBinary)
        #   y[pe, color] - whether a color has nodes generated from a certain pe
        y = problem.add_variable_dicts("y", (pe_out_ports, colors), cat=LpBinary)
        #   z[pe, color] - whether a color has nodes writing to a certain PE
        z = problem.add_variable_dicts("z", (pe_in_ports, colors), cat=LpBinary)
        problem += lpSum([y[port][i] for port in pe_out_ports for i in colors]) + lpSum(
            [z[port][i] for port in pe_in_ports for i in colors]
        )

        # constraints:
        #   (1) - nodes have exactly one color
        for node in nodes:
            problem += lpSum(x[node][i] for i in colors) == 1
        #   (2) - adjacent nodes cannot have the same color
        for u, v in edges:
            for color in colors:
                problem += x[u][color] + x[v][color] <= 1
        #   (3) - only permit assignments if color is used
        for node in nodes:
            for color in colors:
                problem += x[node][color] <= c[color]
        #   (4) - if node is colored then enable the PE port which writes to that node
        for node in nodes:
            port = _get_source_port(node, processing_elements)
            for color in colors:
                problem += x[node][color] <= y[port][color]
        #   (5) - if node is colored then enable the PE port which reads from that node
        for node in nodes:
            port = _get_destination_port(node, processing_elements)
            for color in colors:
                problem += x[node][color] <= z[port][color]
        #   (6) - reduce solution space by assigning colors to the largest clique
        max_clique = next(nx.find_cliques(exclusion_graph))
        for color, node in enumerate(max_clique):
            x[node][color].setInitialValue(1)
            x[node][color].fixValue()
            c[color].setInitialValue(1)
            c[color].fixValue()
        #   (7 & 8) - reduce solution space by ignoring the symmetry caused
        #       by cycling the graph colors
        for color in colors:
            problem += c[color] <= lpSum(x[node][color] for node in nodes)
        for color in colors[:-1]:
            problem += c[color + 1] <= c[color]

        stats = _solve_ilp_problem(problem, solver)

        if not stats.has_solution:
            raise ValueError("Solution could not be found via ILP, use another method.")

        node_colors = {}
        for node in nodes:
            for i in colors:
                if round(value(x[node][i])) == 1:
                    node_colors[node] = i

        # reduce the solution by removing unused colors
        sorted_unique_values = sorted(set(node_colors.values()))
        coloring_mapping = {val: i for i, val in enumerate(sorted_unique_values)}
        minimal_coloring = {
            key: coloring_mapping[node_colors[key]] for key in node_colors
        }

        return self._split_from_graph_coloring(minimal_coloring)

    def _split_from_graph_coloring(
        self,
        coloring: dict[Process, int],
    ) -> list["ProcessCollection"]:
        """
        Split :class:`Process` objects into a set of :class:`ProcessesCollection`
        objects based on a provided graph coloring.

        Resulting :class:`ProcessCollection` will have the same schedule time and cyclic
        property as self.

        Parameters
        ----------
        coloring : dict
            Process->int (color) mappings

        Returns
        -------
        list[:class:`~b_asic.resources.ProcessCollection`]
            One collection per color, containing the processes assigned that color.
            Each collection preserves the schedule time and cyclic setting.
        """
        process_collection_set_list: list[list[Process]] = [
            [] for _ in range(max(coloring.values()) + 1)
        ]
        for process, color in coloring.items():
            process_collection_set_list[color].append(process)
        return [
            ProcessCollection(process_collection_set, self._schedule_time, self._cyclic)
            for process_collection_set in process_collection_set_list
        ]

    @_with_default_plot_font
    def _repr_svg_(self) -> str:
        """
        Generate an SVG_ of the resource collection.

        This is automatically displayed in e.g. Jupyter Qt console.
        """
        fig, ax = plt.subplots(layout="constrained")
        self.plot(ax=ax, show_markers=False)
        f = io.StringIO()
        fig.savefig(f, format="svg")  # type: ignore
        plt.close(fig)
        return f.getvalue()

    # SVG is valid HTML. This is useful for e.g. sphinx-gallery
    _repr_html_ = _repr_svg_

    def __repr__(self) -> str:
        return (
            f"ProcessCollection({self._collection}, {self._schedule_time},"
            f" {self._cyclic})"
        )

    def __iter__(self) -> Iterator[Process]:
        return iter(self._collection)

    def _ilp_graph_color_assignment(
        self,
        max_colors: int | None = None,
        solver: LpSolver | None = None,
    ) -> list["ProcessCollection"]:
        for process in self:
            if process.execution_time > self.schedule_time:
                raise ValueError(
                    f"{process} has execution time greater than the schedule time."
                    " Call ProcessCollection.split_into_chains() first"
                )

        cell_assignment: dict[int, ProcessCollection] = {}
        exclusion_graph = self.exclusion_graph_from_execution_time()

        nodes = list(exclusion_graph.nodes())
        edges = list(exclusion_graph.edges())

        if max_colors is None:
            # get an initial estimate using NetworkX greedy graph coloring
            coloring = nx.coloring.greedy_color(
                exclusion_graph, strategy="saturation_largest_first"
            )
            max_colors = len(set(coloring.values()))
        colors = range(max_colors)

        # find the minimal amount of colors (memories)

        problem = LpProblem()
        # binary variables:
        #   x[node, color] - whether node is colored in a certain color
        x = problem.add_variable_dicts("x", (nodes, colors), cat=LpBinary)
        #   c[color] - whether color is used
        c = problem.add_variable_dicts("c", colors, cat=LpBinary)

        problem += lpSum(c[i] for i in colors)

        # constraints:
        #   (1) - nodes have exactly one color
        for node in nodes:
            problem += lpSum(x[node][i] for i in colors) == 1
        #   (2) - adjacent nodes cannot have the same color
        for u, v in edges:
            for color in colors:
                problem += x[u][color] + x[v][color] <= 1
        #   (3) - only permit assignments if color is used
        for node in nodes:
            for color in colors:
                problem += x[node][color] <= c[color]
        #   (4) - reduce solution space by assigning colors to the largest clique
        max_clique = next(nx.find_cliques(exclusion_graph))
        for color, node in enumerate(max_clique):
            x[node][color].setInitialValue(1)
            x[node][color].fixValue()
            c[color].setInitialValue(1)
            c[color].fixValue()
        #   (5 & 6) - reduce solution space by ignoring the symmetry caused
        #       by cycling the graph colors
        for color in colors:
            problem += c[color] <= lpSum(x[node][color] for node in nodes)
        for color in colors[:-1]:
            problem += c[color + 1] <= c[color]

        stats = _solve_ilp_problem(problem, solver)

        if not stats.has_solution:
            raise ValueError("Solution could not be found via ILP, use another method.")

        node_colors = {}
        for node in nodes:
            for i in colors:
                if round(value(x[node][i])) == 1:
                    node_colors[node] = i

        # reduce the solution by removing unused colors
        sorted_unique_values = sorted(set(node_colors.values()))
        coloring_mapping = {val: i for i, val in enumerate(sorted_unique_values)}
        coloring = {key: coloring_mapping[node_colors[key]] for key in node_colors}

        for process, cell in coloring.items():
            if cell not in cell_assignment:
                cell_assignment[cell] = ProcessCollection([], self._schedule_time)
            cell_assignment[cell].add_process(process)
        return list(cell_assignment.values())

    def _greedy_graph_color_assignment(
        self,
        coloring_strategy: str = "saturation_largest_first",
        *,
        coloring: dict[Process, int] | None = None,
    ) -> list["ProcessCollection"]:
        """
        Perform assignment of the processes in this collection using greedy graph coloring.

        Two or more processes can share a single resource if, and only if, they have no
        overlapping execution time.

        Parameters
        ----------
        coloring_strategy : str, default: "saturation_largest_first"
            Graph coloring strategy passed to
            :func:`networkx.algorithms.coloring.greedy_color`.
        coloring : dict, optional
            An optional graph coloring, dictionary with Process and its associated color
            (int). If a graph coloring is not provided through this parameter, one will
            be created when calling this method.

        Returns
        -------
        list[:class:`~b_asic.resources.ProcessCollection`]
            Collections grouping processes assigned to the same resource by graph
            coloring, with no overlapping execution times within each collection.
        """
        for process in self:
            if process.execution_time > self.schedule_time:
                raise ValueError(
                    f"{process} has execution time greater than the schedule time."
                    " Call ProcessCollection.split_into_chains() first"
                )

        cell_assignment: dict[int, ProcessCollection] = {}
        exclusion_graph = self.exclusion_graph_from_execution_time()
        if coloring is None:
            coloring = nx.coloring.greedy_color(
                exclusion_graph, strategy=coloring_strategy
            )
        for process, cell in coloring.items():
            if cell not in cell_assignment:
                cell_assignment[cell] = ProcessCollection([], self._schedule_time)
            cell_assignment[cell].add_process(process)
        return list(cell_assignment.values())

    def _left_edge_assignment(self) -> list["ProcessCollection"]:
        """
        Perform assignment of the processes in this collection using the left-edge
        algorithm.

        Two or more processes can share a single resource if, and only if, they have no
        overlapping execution time.

        Raises :class:`ValueError` if any process in this collection has an execution
        time which is greater than the collection schedule time.

        Returns
        -------
        list[:class:`~b_asic.resources.ProcessCollection`]
            Collections grouping processes assigned to the same resource by the
            left-edge algorithm, with no overlapping execution times within each collection.
        """
        port_conflicts = self._physical_port_exclusion_graph()
        assignment: list[ProcessCollection] = []
        for next_process in sorted(self):
            if next_process.execution_time > self.schedule_time:
                raise ValueError(
                    f"{next_process} has execution time greater than the schedule time."
                    " Call ProcessCollection.split_into_chains() first"
                )
            if next_process.execution_time == self.schedule_time:
                assignment.append(
                    ProcessCollection(
                        (next_process,),
                        schedule_time=self.schedule_time,
                        cyclic=self._cyclic,
                    )
                )
            else:
                next_process_stop_time = (
                    next_process.start_time + next_process.execution_time
                ) % self._schedule_time
                insert_to_new_cell = True
                for cell_assignment in assignment:
                    insert_to_this_cell = True
                    for process in cell_assignment:
                        if port_conflicts.has_edge(next_process, process):
                            insert_to_this_cell = False
                            break
                        # The next_process start_time is always greater than or equal to
                        # the start time of all other assigned processes
                        process_end_time = process.start_time + process.execution_time
                        if next_process.start_time < process_end_time:
                            insert_to_this_cell = False
                            break
                        if (
                            next_process.start_time
                            > next_process_stop_time
                            > process.start_time
                        ):
                            insert_to_this_cell = False
                            break
                    if insert_to_this_cell:
                        cell_assignment.add_process(next_process)
                        insert_to_new_cell = False
                        break
                if insert_to_new_cell:
                    assignment.append(
                        ProcessCollection(
                            (next_process,),
                            schedule_time=self.schedule_time,
                            cyclic=self._cyclic,
                        )
                    )
        return assignment

    def _left_edge_min_mux_assignment(
        self,
        direct_variables: "ProcessCollection",
    ) -> list["ProcessCollection"]:
        # 1. Cluster operations based on PE to PE communication (direct_variables)
        # Key: (source TypeName, output port index) -> list of destination processes
        # that receive a direct variable from that specific output port.
        op_to_proc: dict = {
            proc.operation: proc for proc in self if isinstance(proc, OperatorProcess)
        }
        clusters: dict[TypeName, dict[int, list[OperatorProcess]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for direct_variable in direct_variables:
            if not isinstance(direct_variable, MemoryVariable):
                continue
            write_port = direct_variable.write_port  # source port
            src_type = write_port.operation.type_name()
            port_index = write_port.index
            for read_port in direct_variable.read_ports:
                dst_proc = op_to_proc.get(read_port.operation)
                if dst_proc is not None:
                    clusters[src_type][port_index].append(dst_proc)

        for src_type, port_dict in clusters.items():
            print(f"Source type: {src_type}")
            for port_index, dst_procs in port_dict.items():
                print(f"  Port index: {port_index}")
                for dst_proc in dst_procs:
                    print(f"    Destination process: {dst_proc}")

        # 2. Sort the processes based on the clustering
        for port_dict in clusters.values():
            for dst_procs in port_dict.values():
                # Sort the dst_procs based on their start time (or any other criteria)
                dst_procs.sort(key=lambda proc: proc.start_time)

        print("Sorted processes based on clustering:")
        for src_type, port_dict in clusters.items():
            print(f"Source type: {src_type}")
            for port_index, dst_procs in port_dict.items():
                print(f"  Port index: {port_index}")
                for dst_proc in dst_procs:
                    print(f"    Destination process: {dst_proc}")

        # 3. Perform sequential left-edge assignment based on the sorted processes
        raise NotImplementedError

    def generate_memory_based_storage_vhdl(
        self,
        filename: str,
        entity_name: str,
        word_length: int,
        assignment: list["ProcessCollection"],
        read_ports: int = 1,
        write_ports: int = 1,
        total_ports: int = 2,
        *,
        input_sync: bool = True,
        adr_mux_size: int | None = None,
        adr_pipe_depth: int | None = None,
    ) -> None:
        """
        Generate VHDL code for memory-based storage of processes (MemoryVariables).

        Parameters
        ----------
        filename : str
            Filename of output file.
        entity_name : str
            Name used for the VHDL entity.
        word_length : int
            Word length of the memory variable objects.
        assignment : list
            A possible cell assignment to use when generating the memory based storage.
            The cell assignment is a dictionary int to ProcessCollection where the
            integer corresponds to the cell to assign all MemoryVariables in
            corresponding process collection.
            If unset, each MemoryVariable will be assigned to a unique single cell.
        read_ports : int, default: 1
            The number of read ports used when splitting process collection based on
            memory variable access. If total ports in unset, this parameter has to be
            set and total_ports is assumed to be read_ports + write_ports.
        write_ports : int, default: 1
            The number of write ports used when splitting process collection based on
            memory variable access. If total ports is unset, this parameter has to be
            set and total_ports is assumed to be read_ports + write_ports.
        total_ports : int, default: 2
            The total number of ports used when splitting process collection based on
            memory variable access.
        input_sync : bool, default: True
            Add registers to the input signals (enable signal and data input signals).
            Adding registers to the inputs allow pipelining of address generation
            (which is added automatically). For large interleavers, this can improve
            timing significantly.
        adr_mux_size : int, optional
            Size of multiplexer if using address generation pipelining. Set to `None`
            for no multiplexer pipelining. If any other value than `None`, `input_sync`
            must also be set.
        adr_pipe_depth : int, optional
            Depth of address generation pipelining. Set to `None` for no multiplexer
            pipelining. If any other value than None, `input_sync` must also be set.
        """
        # Check that entity name is a valid VHDL identifier
        if not is_valid_vhdl_identifier(entity_name):
            raise KeyError(f"{entity_name} is not a valid identifier")

        # Check that this is a ProcessCollection of (Plain)MemoryVariables
        is_memory_variable = all(
            isinstance(process, MemoryVariable) for process in self._collection
        )
        is_plain_memory_variable = all(
            isinstance(process, PlainMemoryVariable) for process in self._collection
        )
        if not (is_memory_variable or is_plain_memory_variable):
            raise ValueError(
                "HDL can only be generated for ProcessCollection of"
                " (Plain)MemoryVariables"
            )

        # Sanitize port settings
        read_ports, write_ports, total_ports = _sanitize_port_option(
            read_ports, write_ports, total_ports
        )

        # Make sure the provided assignment (List[ProcessCollection]) only
        # contains memory variables from this (self).
        for collection in assignment:
            for mv in collection:
                if mv not in self:
                    raise ValueError(f"{mv!r} is not part of {self!r}.")

        # Make sure that concurrent reads/writes do not surpass the port setting
        needed_write_ports = self.read_ports_bound()
        needed_read_ports = self.write_ports_bound()
        if needed_write_ports > write_ports + 1:
            raise ValueError(
                f"More than {write_ports} write ports needed ({needed_write_ports})"
                " to generate HDL for this ProcessCollection"
            )
        if needed_read_ports > read_ports + 1:
            raise ValueError(
                f"More than {read_ports} read ports needed ({needed_read_ports}) to"
                " generate HDL for this ProcessCollection"
            )

        # Sanitize the address logic pipeline settings
        if adr_mux_size is not None and adr_pipe_depth is not None:
            if adr_mux_size < 1:
                raise ValueError(
                    f"adr_mux_size={adr_mux_size} need to be greater than zero"
                )
            if adr_pipe_depth < 0:
                raise ValueError(
                    f"adr_pipe_depth={adr_pipe_depth} needs to be non-negative"
                )
            if not input_sync:
                raise ValueError("input_sync needs to be set to use address pipelining")
            if not math.log2(adr_mux_size).is_integer():
                raise ValueError(
                    f"adr_mux_size={adr_mux_size} needs to be integer power of two"
                )
            if adr_mux_size**adr_pipe_depth > assignment[0].schedule_time:
                raise ValueError(
                    f"adr_mux_size={adr_mux_size}, adr_pipe_depth={adr_pipe_depth} => "
                    "more multiplexer inputs than schedule_time="
                    f"{assignment[0].schedule_time}"
                )
        else:
            if adr_mux_size is not None or adr_pipe_depth is not None:
                raise ValueError(
                    "both or none of adr_mux_size and adr_pipe_depth needs to be set"
                )

        with Path(filename).open("w") as f:
            from b_asic.code_printer.vhdl import common  # noqa: PLC0415
            from b_asic.research.interleaver_codegen import (  # noqa: PLC0415
                memory_based_storage_architecture,
                memory_based_storage_entity,
            )

            common.b_asic_preamble(f)
            common.ieee_header(f)
            memory_based_storage_entity(
                f, entity_name=entity_name, collection=self, word_length=word_length
            )
            memory_based_storage_architecture(
                f,
                assignment=assignment,
                entity_name=entity_name,
                word_length=word_length,
                read_ports=read_ports,
                write_ports=write_ports,
                total_ports=total_ports,
                input_sync=input_sync,
                adr_mux_size=1 if adr_mux_size is None else adr_mux_size,
                adr_pipe_depth=0 if adr_pipe_depth is None else adr_pipe_depth,
            )

    def split_on_length(
        self, length: int = 0
    ) -> tuple["ProcessCollection", "ProcessCollection"]:
        """
        Split into two ProcessCollections based on execution time length.

        Parameters
        ----------
        length : int, default: 0
            The execution time length to split on. Length is inclusive for the smaller
            collection.

        Returns
        -------
        tuple(:class:`~b_asic.resources.ProcessCollection`, :class:`~b_asic.resources.ProcessCollection`)
            A tuple of two ProcessCollections, one with shorter than or equal execution
            times and one with longer execution times.
        """
        short: list[Process] = []
        long: list[Process] = []
        for process in self.collection:
            if process.execution_time <= length:
                short.append(process)
            else:
                if isinstance(process, MemoryProcess):
                    # Split this MemoryProcess into two new processes
                    p_short, p_long = process.split_on_length(length)
                    if p_short is not None:
                        short.append(p_short)
                    if p_long is not None:
                        long.append(p_long)
                else:
                    # Not a MemoryProcess: has only a single read
                    long.append(process)
        return (
            ProcessCollection(short, self.schedule_time, self._cyclic),
            ProcessCollection(long, self.schedule_time, self._cyclic),
        )

    def unfold(self, factor: int) -> "ProcessCollection":
        """
        Repeat memory variables over an integer number of schedule periods.

        Lifetimes and operation ports are preserved. Only storage is unfolded;
        processing elements can continue to repeat on their original period.
        Relay ports in existing chains are reconnected to the corresponding
        copies, including transfers across the unfolded period boundary.

        Parameters
        ----------
        factor : int
            Positive number of original periods in the resulting memory period.

        Returns
        -------
        :class:`~b_asic.resources.ProcessCollection`
            Memory variables with schedule time ``factor * self.schedule_time``.
            The cyclic setting is preserved; physical ports must be reassigned.
        """
        if isinstance(factor, bool) or not isinstance(factor, int) or factor < 1:
            raise ValueError("factor must be a positive integer")
        if any(not isinstance(process, MemoryProcess) for process in self):
            raise TypeError("Only memory variables can be unfolded")
        if factor == 1:
            return ProcessCollection(self, self.schedule_time, self._cyclic)

        copies = {
            (process, iteration): type(process)(
                process.start_time + iteration * self.schedule_time,
                process.write_port,
                dict(process.reads),
                name=f"{process.name}_unfold{iteration}",
            )
            for process in self
            for iteration in range(factor)
        }
        for (process, _iteration), copy in copies.items():
            reads = {}
            for port, delay in process.reads.items():
                if not isinstance(port, MemoryInputPort):
                    reads[port] = delay
                    continue
                destination = port.destination_variable
                if destination not in self:
                    raise ValueError("Unfold all connected chain variables together")
                destination_iteration = (
                    (copy.start_time + delay - destination.start_time)
                    // self.schedule_time
                ) % factor
                target = copies[destination, destination_iteration]
                reads[MemoryInputPort(target)] = delay
                target._write_port = MemoryOutputPort(copy)
            copy._reads = reads
            copy._read_ports = list(reads)
        return ProcessCollection(
            copies.values(), self.schedule_time * factor, self._cyclic
        )

    def split_into_chains(
        self,
        max_length: int | None = None,
        *,
        strategy: Literal["fixed", "min_ports"] = "fixed",
    ) -> "ProcessCollection":
        """
        Split long-lived memory variables into chains of shorter variables.

        Each :class:`~b_asic.process.MemoryVariable` with
        ``execution_time > max_length`` is replaced by a chain of variables,
        each with ``execution_time <= max_length``.

        Parameters
        ----------
        max_length : int, optional
            Maximum allowed execution time for any variable in the result.
            Defaults to ``self.schedule_time``.
        strategy : {'fixed', 'min_ports'}, default: 'fixed'
            Use maximum-length segments, or greedily place each relay to
            minimize peak combined, read, and write load, then squared load.
            Ties prefer later splits. Variables are processed in start-time
            order. Both strategies use the minimum number of segments per
            variable; ``min_ports`` does not guarantee a global optimum.

        Returns
        -------
        :class:`~b_asic.resources.ProcessCollection`
            New collection with the same ``schedule_time`` and ``cyclic``
            settings, but all variables within ``max_length``.
        """
        if max_length is None:
            max_length = self.schedule_time
        if (
            isinstance(max_length, bool)
            or not isinstance(max_length, int)
            or max_length < 1
        ):
            raise ValueError("max_length must be a positive integer")
        if strategy not in ("fixed", "min_ports"):
            raise ValueError(f"Invalid chain split strategy {strategy!r}")

        read_load = Counter(self.read_port_accesses())
        write_load = Counter(self.write_port_accesses())
        total_load = read_load + write_load
        peak_reads = max(read_load.values(), default=0)
        peak_writes = max(write_load.values(), default=0)
        peak_total = max(total_load.values(), default=0)

        def relay_cost(process: MemoryVariable, split: int) -> tuple[int, ...]:
            cycle = (process.start_time + split) % self.schedule_time
            extra_read = int(split not in process.reads.values())
            extra = extra_read + 1
            return (
                max(peak_total, total_load[cycle] + extra),
                max(peak_reads, read_load[cycle] + extra_read),
                max(peak_writes, write_load[cycle] + 1),
                2 * total_load[cycle] * extra + extra * extra,
                -split,
            )

        result: list[Process] = []
        for process in sorted(self):
            if process.execution_time <= max_length:
                result.append(process)
                continue

            if isinstance(process, PlainMemoryVariable):
                raise TypeError(
                    f"{process} is a PlainMemoryVariable with execution_time"
                    f" {process.execution_time} > max_length {max_length}."
                    " PlainMemoryVariable does not support chaining."
                )

            if not isinstance(process, MemoryVariable):
                result.append(process)
                continue

            length = process.execution_time
            segment_count = (length + max_length - 1) // max_length
            boundaries = [0]
            for index in range(1, segment_count):
                earliest = max(
                    boundaries[-1] + 1, length - (segment_count - index) * max_length
                )
                latest = min(
                    boundaries[-1] + max_length, length - (segment_count - index)
                )
                split = (
                    latest
                    if strategy == "fixed"
                    else min(
                        range(earliest, latest + 1),
                        key=lambda time: relay_cost(process, time),
                    )
                )
                boundaries.append(split)
                cycle = (process.start_time + split) % self.schedule_time
                extra_read = int(split not in process.reads.values())
                read_load[cycle] += extra_read
                write_load[cycle] += 1
                total_load[cycle] += extra_read + 1
                peak_reads = max(peak_reads, read_load[cycle])
                peak_writes = max(peak_writes, write_load[cycle])
                peak_total = max(peak_total, total_load[cycle])
            boundaries.append(length)

            # Build in reverse so each relay's destination already exists.
            chain: list[MemoryVariable] = []
            for k in range(segment_count - 1, -1, -1):
                start, end = boundaries[k : k + 2]
                write_time = (process.start_time + start) % self.schedule_time
                reads_k: dict = {
                    port: delay - start
                    for port, delay in process.reads.items()
                    if (start < delay <= end) or (k == 0 and delay == 0)
                }
                if k < segment_count - 1:
                    relay = MemoryInputPort(chain[0])
                    reads_k[relay] = end - start
                chain.insert(
                    0,
                    MemoryVariable(
                        write_time,
                        process.write_port,
                        reads_k,
                        name=f"{process.name}_chain{k}",
                    ),
                )

            # Fix write_ports for all links after the first
            for k in range(1, segment_count):
                chain[k]._write_port = MemoryOutputPort(chain[k - 1])

            result.extend(chain)

        return ProcessCollection(result, self.schedule_time, self._cyclic)

    def generate_register_based_storage_vhdl(
        self,
        filename: str,
        word_length: int,
        entity_name: str,
        read_ports: int = 1,
        write_ports: int = 1,
        total_ports: int = 2,
    ) -> None:
        """
        Generate VHDL code for register-based storage of processes (MemoryVariables).

        This is based on Forward-Backward Register Allocation.

        Parameters
        ----------
        filename : str
            Filename of output file.
        word_length : int
            Word length of the memory variable objects.
        entity_name : str
            Name used for the VHDL entity.
        read_ports : int, default: 1
            The number of read ports used when splitting process collection based on
            memory variable access. If total ports in unset, this parameter has to be
            set and total_ports is assumed to be read_ports + write_ports.
        write_ports : int, default: 1
            The number of write ports used when splitting process collection based on
            memory variable access. If total ports is unset, this parameter has to be
            set and total_ports is assumed to be read_ports + write_ports.
        total_ports : int, default: 2
            The total number of ports used when splitting process collection based on
            memory variable access.

        References
        ----------
        - K. Parhi: VLSI Digital Signal Processing Systems: Design and
          Implementation, Ch. 6.3.2
        """
        # Check that entity name is a valid VHDL identifier
        if not is_valid_vhdl_identifier(entity_name):
            raise KeyError(f"{entity_name} is not a valid identifier")

        # Check that this is a ProcessCollection of (Plain)MemoryVariables
        is_memory_variable = all(
            isinstance(process, MemoryVariable) for process in self._collection
        )
        is_plain_memory_variable = all(
            isinstance(process, PlainMemoryVariable) for process in self._collection
        )
        if not (is_memory_variable or is_plain_memory_variable):
            raise ValueError(
                "HDL can only be generated for ProcessCollection of"
                " (Plain)MemoryVariables"
            )

        # Sanitize port settings
        read_ports, write_ports, total_ports = _sanitize_port_option(
            read_ports, write_ports, total_ports
        )

        # Create the forward-backward table
        forward_backward_table = _ForwardBackwardTable(self)

        with Path(filename).open("w") as f:
            from b_asic.code_printer.vhdl import common  # noqa: PLC0415
            from b_asic.research.interleaver_codegen import (  # noqa: PLC0415
                register_based_storage_architecture,
                register_based_storage_entity,
            )

            common.b_asic_preamble(f)
            common.ieee_header(f)
            register_based_storage_entity(
                f, entity_name=entity_name, collection=self, word_length=word_length
            )
            register_based_storage_architecture(
                f,
                forward_backward_table=forward_backward_table,
                entity_name=entity_name,
                word_length=word_length,
                read_ports=read_ports,
                write_ports=write_ports,
                total_ports=total_ports,
            )

    def get_by_type_name(self, type_name: TypeName) -> "ProcessCollection":
        """
        Return a new ProcessCollection containing only processes of the given type name.

        Parameters
        ----------
        type_name : :data:`~b_asic.types.TypeName`
            The TypeName of the operation to extract.

        Returns
        -------
        :class:`~b_asic.resources.ProcessCollection`
            Collection containing operator processes whose operations have the given
            type name, preserving the schedule time and cyclic setting.
        """
        return ProcessCollection(
            {
                process
                for process in self._collection
                if isinstance(process, OperatorProcess)
                and process.operation.type_name() == type_name
            },
            self._schedule_time,
            self._cyclic,
        )

    def get_by_type(self, process_type: type[Process]) -> "ProcessCollection":
        """
        Return a new ProcessCollection containing only processes of the given type.

        Parameters
        ----------
        process_type : type
            The :class:`~b_asic.process.Process` subclass to filter by.

        Returns
        -------
        :class:`~b_asic.resources.ProcessCollection`
            Collection containing processes whose operations match *process_type*,
            preserving the schedule time and cyclic setting.
        """
        return ProcessCollection(
            {
                process
                for process in self._collection
                if isinstance(process.operation, process_type)
            },
            self._schedule_time,
            self._cyclic,
        )

    def processing_element_bound(self) -> int:
        """
        Get the lower-bound on the number of processing elements.

        Returns
        -------
        int
            The maximum number of concurrent executions times.
        """
        return max(self.total_execution_times().values())

    def read_ports_bound(self) -> int:
        """
        Get the lower-bound on the number of read ports.

        Returns
        -------
        int
            The maximum number of concurrent reads.
        """
        return max(self.read_port_accesses().values(), default=0)

    def read_port_accesses(self) -> dict[int, int]:
        reads = list(
            itertools.chain.from_iterable(
                [read_time % self.schedule_time for read_time in process.read_times]
                for process in self._collection
            )
        )
        return dict(sorted(Counter(reads).items()))

    def write_ports_bound(self) -> int:
        """
        Get the lower-bound on the number of write ports.

        Returns
        -------
        int
            The maximum number of concurrent writes.
        """
        return max(self.write_port_accesses().values(), default=0)

    def write_port_accesses(self) -> dict[int, int]:
        writes = [
            process.start_time % self.schedule_time for process in self._collection
        ]
        return dict(sorted(Counter(writes).items()))

    def total_ports_bound(self) -> int:
        """
        Get the lower-bound on the number of total ports.

        Returns
        -------
        int
            The maximum number of concurrent reads and writes.
        """
        return max(self.total_port_accesses().values(), default=0)

    def total_port_accesses(self) -> dict[int, int]:
        accesses = sum(
            (
                [read_time % self.schedule_time for read_time in process.read_times]
                for process in self._collection
            ),
            [process.start_time % self.schedule_time for process in self._collection],
        )

        return dict(sorted(Counter(accesses).items()))

    @_with_default_plot_font
    def show_port_accesses(self, title: str = "") -> None:
        """
        Show read, write, and total accesses.

        Parameters
        ----------
        title : str, optional
            Figure title.
        """
        fig, axes = plt.subplots(3, 1, layout="constrained")
        self.plot_port_accesses(axes)
        if title:
            fig.suptitle(title)
        fig.show()  # type: ignore

    def plot_port_accesses(self, axes) -> None:
        """
        Plot read, write, and total accesses.

        These are plotted as bar graphs.

        Parameters
        ----------
        axes : list of three :class:`matplotlib.axes.Axes`
            Three Axes to plot in.
        """
        axes[0].bar(*zip(*self.read_port_accesses().items(), strict=True))
        axes[0].set_title("Read port accesses")
        axes[1].bar(*zip(*self.write_port_accesses().items(), strict=True))
        axes[1].set_title("Write port accesses")
        axes[2].bar(*zip(*self.total_port_accesses().items(), strict=True))
        axes[2].set_title("Total port accesses")
        for ax in axes:
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
            ax.yaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
            ax.set_xlim(-0.5, self.schedule_time - 0.5)

    def from_name(self, name: str) -> Process:
        """
        Get a :class:`~b_asic.process.Process` from its name.

        Parameters
        ----------
        name : str
            The name of the process to retrieve.

        Raises
        ------
        :class:`KeyError`
            If no processes with ``name`` is found in this collection.
        """
        name_to_proc = {p.name: p for p in self.collection}
        if name in name_to_proc:
            return name_to_proc[name]
        raise KeyError(f"{name} not in {self}")

    def total_execution_times(self) -> dict[int, int]:
        c: Counter[int] = Counter()
        for process in self._collection:
            times = (
                ((process.start_time + time) % self._schedule_time)
                for time in range(process.execution_time)
            )
            c.update(times)

        return dict(sorted(c.items()))

    @_with_default_plot_font
    def show_total_execution_times(self, title: str = "") -> None:
        """
        Show total execution time for each time slot.

        Parameters
        ----------
        title : str, optional
            Figure title.
        """
        fig, ax = plt.subplots(1, 1, layout="constrained")
        self.plot_total_execution_times(ax)
        if title:
            fig.suptitle(title)
        fig.show()  # type: ignore

    def plot_total_execution_times(self, ax) -> None:
        """
        Plot total execution times for each time slot.

        This is plotted as a bar graph.

        Parameters
        ----------
        ax : :class:`matplotlib.axes.Axes`
            The Axes to plot in.
        """
        ax.bar(*zip(*self.total_execution_times().items(), strict=True))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
        ax.set_xlim(-0.5, self.schedule_time - 0.5)
