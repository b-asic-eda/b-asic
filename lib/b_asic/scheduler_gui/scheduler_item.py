#!/usr/bin/env python3
"""
B-ASIC Scheduler-GUI Scheduler Item Module.

Contains the scheduler_gui SchedulerItem class for drawing and
maintaining a schedule.
"""

from collections import defaultdict
from copy import copy
from typing import cast

# QGraphics and QPainter imports
from qtpy.QtCore import QPointF, QRectF, Qt, Signal
from qtpy.QtGui import QBrush, QColor, QFont, QPainterPath, QPen
from qtpy.QtWidgets import (
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsItemGroup,
    QGraphicsPathItem,
    QGraphicsSimpleTextItem,
)

from b_asic.gui_utils.theme import current_theme

# B-ASIC
from b_asic.operation import Operation
from b_asic.port import InputPort
from b_asic.schedule import Schedule
from b_asic.scheduler_gui._preferences import (
    FONT,
    OPERATION_GAP,
    OPERATION_HEIGHT,
    SCHEDULE_INDENT,
)
from b_asic.scheduler_gui.axes_item import AxesItem
from b_asic.scheduler_gui.operation_item import OperationItem
from b_asic.scheduler_gui.scheduler_event import SchedulerEvent
from b_asic.scheduler_gui.signal_item import SignalItem
from b_asic.types import GraphID
from b_asic.utility_operations import DontCare, Sink


class SchedulerItem(SchedulerEvent, QGraphicsItemGroup):
    """
    A class to represent a schedule in a QGraphicsScene.

    This class is a
    subclass of QGraphicsItemGroup and contains the objects, axes from
    AxesItem, as well as components from OperationItem. It
    also inherits from SchedulerEvent, which acts as a filter for events
    to OperationItem objects.

    Parameters
    ----------
    schedule : :class:`~b_asic.schedule.Schedule`
        The Schedule to draw.

    warnings : bool, default: True
        Whether to draw processes with execution time longer than schedule time in
        a different color.

    show_port_numbers : bool, default: False
        Whether to show port numbers on the operations.

    parent : QGraphicsItem, optional
        The parent. Passed to the constructor of QGraphicsItemGroup.
    """

    _axes: AxesItem | None
    _operation_items: dict[str, OperationItem]
    _x_axis_indent: float
    _event_items: list[QGraphicsItem]
    _signal_dict: dict[OperationItem, set[SignalItem]]

    def __init__(
        self,
        schedule: Schedule,
        warnings: bool = True,
        show_port_numbers: bool = False,
        parent: QGraphicsItem | None = None,
    ) -> None:
        """
        Construct a SchedulerItem.

        *parent* is passed to QGraphicsItemGroup's constructor.
        """
        # QGraphicsItemGroup.__init__(self, self)
        # SchedulerEvent.__init__(self)
        super().__init__(parent=parent)
        # if isinstance(parent, QGraphicsItem):
        #     super().__init__(parent=parent)
        # else:
        #     super().__init__(parent=self)
        self._schedule = schedule
        self._parent = parent
        self._warnings = not warnings  # To trigger redraw
        self._show_port_numbers = not show_port_numbers  # To trigger redraw
        self._axes = None
        self._operation_items = {}
        self._x_axis_indent = SCHEDULE_INDENT
        self._event_items = []
        self._signal_dict = defaultdict(set)
        self._wrap_ghosts: list[QGraphicsItem] = []
        self._active_item: OperationItem | None = None
        self._show_wrap_ghosts_always = False
        self._make_graph()
        self.set_warnings(warnings)
        self.set_port_numbers(show_port_numbers)
        self._schedule_changed = Signal()

    def clear(self) -> None:
        """
        Set all children's parent to 'None' and delete the children objects.
        """
        self._clear_wrap_ghosts()
        self._event_items = []
        for item in self.childItems():
            item.setParentItem(None)
            del item

    def is_component_valid_pos(self, item: OperationItem, pos: float) -> bool:
        """
        Take in a component position and return True if the new position is valid.

        Parameters
        ----------
        item : :class:`~b_asic.scheduler_gui.operation_item.OperationItem`
            The component.
        pos : float
            The x-position to check.
        """
        earliest, latest = self._component_start_bounds(item)
        return earliest <= round(pos - self._x_axis_indent) <= latest

    def _component_start_bounds(self, item: OperationItem) -> tuple[int, int]:
        """Return the inclusive range of permitted displayed start times."""
        origin = self._display_start_time(item.graph_id)
        backward, forward = self.schedule.slacks(item.graph_id)
        earliest, latest = origin - backward, origin + forward
        if self.schedule.cyclic:
            # One position before the left edge allows wrapping.
            return max(-1, earliest), latest
        return max(0, earliest), min(
            latest, self.schedule.schedule_time - item.operation.latency
        )

    def _clamp_component_steps(self, item: OperationItem, steps: int) -> int:
        """Intersect the cursor movement with the legal range, without scanning slots."""
        current = round(item.x() - self._x_axis_indent)
        earliest, latest = self._component_start_bounds(item)
        low = max(earliest - current, min(0, steps))
        high = min(latest - current, max(0, steps))
        if low > high:
            return 0
        return high if steps > 0 else low

    def _operation_move(
        self, item: OperationItem, pos: float | None = None
    ) -> tuple[int, int]:
        """Return the snapped start time and move used by validation, preview and drop."""
        start_time = round((item.x() if pos is None else pos) - self._x_axis_indent)
        return start_time, start_time - self._display_start_time(item.graph_id)

    def _redraw_all_lines(self) -> None:
        """Redraw all lines in schedule."""
        for signal in self._get_all_signals():
            signal.update_path()

    def _color_change(self, color: QColor, name: str) -> None:
        """Change inactive color of operation item *."""
        for op in self.components:
            if name in ("all operations", op.operation.type_name()):
                op._set_background(color)
                op._inactive_color = color

    def _font_change(self, font: QFont) -> None:
        """Update font in the schedule."""
        for op in self.components:
            op.set_font(font)

    def _font_color_change(self, color: QColor) -> None:
        """Update font color in the schedule."""
        for op in self.components:
            op.set_font_color(color)

    def _redraw_lines(self, item: OperationItem) -> None:
        """Update lines connected to *item*."""
        schedule = self.schedule
        _, move_time = self._operation_move(item)
        if move_time:
            # Preview the laps that will be committed when the item is dropped.
            schedule = copy(schedule)
            schedule._start_times = self.schedule.start_times.copy()
            schedule._laps = self.schedule.laps.copy()
            schedule.move_operation(item.graph_id, move_time)
        for signal in self._signal_dict[item]:
            signal.update_path(schedule)
        if self._show_wrap_ghosts_always:
            self._refresh_all_wrap_ghosts()
        elif self._active_item is item:
            self._show_wrap_ghosts(item)

    def _get_all_signals(self) -> set[SignalItem]:
        s = set()
        for signals in self._signal_dict.values():
            s.update(signals)
        return s

    def set_warnings(self, warnings: bool = True) -> None:
        """
        Set warnings for long execution times.

        Parameters
        ----------
        warnings : bool, default: True
            Whether to draw processes with execution time longer than schedule time in
            a different color.
        """
        if warnings != self._warnings:
            self._warnings = warnings
            for signal in self._get_all_signals():
                signal.set_inactive()

    def set_port_numbers(self, port_numbers: bool = True) -> None:
        """
        Set if port numbers are shown.

        Parameters
        ----------
        port_numbers : bool, default: True
            Whether to show port numbers on the operations.
        """
        if port_numbers != self._show_port_numbers:
            self._show_port_numbers = port_numbers
            for item in self._operation_items.values():
                item.set_show_port_numbers(port_numbers)

    def set_item_active(self, item: OperationItem) -> None:
        """
        Set *item* as active.

        This means draw it and connecting signals in special colors.

        Parameters
        ----------
        item : :class:`~b_asic.scheduler_gui.operation_item.OperationItem`
            The item to set as active.
        """
        self._active_item = item
        item.set_active()
        for signal in self._signal_dict[item]:
            signal.set_active()
        if self._show_wrap_ghosts_always:
            self._refresh_all_wrap_ghosts()
        else:
            self._show_wrap_ghosts(item)

    def set_item_inactive(self, item: OperationItem) -> None:
        """
        Set *item* as inactive.

        This means draw it and connecting signals in standard colors.

        Parameters
        ----------
        item : :class:`~b_asic.scheduler_gui.operation_item.OperationItem`
            The item to set as active.
        """
        item.set_inactive()
        for signal in self._signal_dict[item]:
            signal.set_inactive()
        self._active_item = None
        if self._show_wrap_ghosts_always:
            self._refresh_all_wrap_ghosts()
        else:
            self._clear_wrap_ghosts()

    def _clear_wrap_ghosts(self) -> None:
        for ghost in self._wrap_ghosts:
            ghost.setParentItem(None)
            scene = ghost.scene()
            if scene is not None:
                scene.removeItem(ghost)
        self._wrap_ghosts.clear()

    def set_show_all_wrap_ghosts(self, visible: bool) -> None:
        """Toggle persistent previews for every wrapped signal."""
        self._show_wrap_ghosts_always = visible
        if visible:
            self._refresh_all_wrap_ghosts()
        elif self._active_item is not None:
            self._show_wrap_ghosts(self._active_item)
        else:
            self._clear_wrap_ghosts()

    def _refresh_all_wrap_ghosts(self) -> None:
        self._clear_wrap_ghosts()
        for item in self.components:
            self._show_wrap_ghosts(item, clear=False, outgoing_only=True)

    def _show_wrap_ghosts(
        self, item: OperationItem, clear: bool = True, outgoing_only: bool = False
    ) -> None:
        """Show faint copies of wrapped signal neighbors at the opposite edge."""
        if clear:
            self._clear_wrap_ghosts()
        period = self.schedule.schedule_time
        if not self.schedule.cyclic or period <= 0:
            return
        colors = current_theme()
        raw_start = item.x() - self._x_axis_indent
        raw_bounds = item._latency_path.boundingRect().translated(raw_start, 0)
        if raw_bounds.left() < 0 or raw_bounds.right() > period:
            body_path = item._latency_path
            bounds = body_path.boundingRect()
            outside = QPainterPath()
            if raw_bounds.left() < 0:
                left_clip = QPainterPath()
                left_clip.addRect(
                    QRectF(
                        bounds.left(),
                        bounds.top() - 1,
                        -raw_start - bounds.left(),
                        bounds.height() + 2,
                    )
                )
                outside.addPath(body_path.intersected(left_clip))
            if raw_bounds.right() > period:
                right_clip = QPainterPath()
                right_clip.addRect(
                    QRectF(
                        period - raw_start,
                        bounds.top() - 1,
                        bounds.right() - (period - raw_start),
                        bounds.height() + 2,
                    )
                )
                outside.addPath(body_path.intersected(right_clip))
            full_body = QGraphicsPathItem(outside, self)
            full_body.setPos(item.pos())
            fill = QColor(colors.selection)
            fill.setAlpha(55)
            full_body.setBrush(QBrush(fill))
            pen_color = QColor(colors.wire_active)
            pen_color.setAlpha(150)
            full_body.setPen(QPen(pen_color, 2 / OperationItem._scale, Qt.DashLine))
            full_body.setZValue(1.45)
            full_body.setAcceptedMouseButtons(Qt.NoButton)
            self._wrap_ghosts.append(full_body)
        for signal in self._signal_dict[item]:
            if outgoing_only and signal._src_operation is not item:
                continue
            outgoing = signal._src_operation is item
            other = signal._dest_operation if outgoing else signal._src_operation
            port_key = signal._dest_key if outgoing else signal._src_key
            selected_port_key = signal._src_key if outgoing else signal._dest_key
            raw_endpoint = raw_start + item._ports[selected_port_key]["pos"].x()
            other_start = other.x() - self._x_axis_indent
            other_endpoint = other_start + other._ports[port_key]["pos"].x()
            # Place the neighbor in the cycle that preserves the full signal
            # lifetime, using unwrapped port positions even during a drag.
            lifetime = signal._lifetime if outgoing else -signal._lifetime
            cycles = round((raw_endpoint + lifetime - other_endpoint) / period)
            operation_crossed = raw_endpoint < 0 or raw_endpoint > period
            if not cycles and not signal._wraps and not operation_crossed:
                continue

            # Use the canonical, unwrapped body and port coordinates. Current
            # display fragments can represent another cycle after prior movement.
            body = QGraphicsPathItem(other._latency_path, self)
            body.setPos(other.x() + cycles * period, other.y())
            fill = QColor(colors.selection)
            fill.setAlpha(55)
            body.setBrush(QBrush(fill))
            pen_color = QColor(colors.wire_active)
            pen_color.setAlpha(150)
            body.setPen(QPen(pen_color, 2 / OperationItem._scale, Qt.DashLine))
            body.setZValue(1.5)
            body.setAcceptedMouseButtons(Qt.NoButton)
            label = QGraphicsSimpleTextItem(other.graph_id, body)
            label.setScale(1 / OperationItem._scale)
            label.setBrush(colors.text)
            scaled_label_center = label.boundingRect().center() * label.scale()
            center = body.boundingRect().center() - scaled_label_center
            label.setPos(center)
            label.setAcceptedMouseButtons(Qt.NoButton)
            body.setToolTip(f"Wrapped connection to {other.graph_id}")
            self._wrap_ghosts.append(body)

            port_data = other._ports[port_key]
            port = port_data["item"]
            ghost_port = QGraphicsEllipseItem(port.rect(), body)
            ghost_port.setBrush(pen_color)
            ghost_port.setPen(QPen(pen_color, 0))
            ghost_port.setPos(port_data["pos"])
            ghost_port.setAcceptedMouseButtons(Qt.NoButton)

            connector = QGraphicsPathItem(self)
            ghost_endpoint = ghost_port.mapToItem(self, ghost_port.rect().center())
            if operation_crossed or not signal._wraps:
                endpoint = item.mapToItem(self, item._ports[selected_port_key]["pos"])
            else:
                endpoint = signal._wrap_end if outgoing else signal._wrap_start
            connector_start, connector_end = (
                (endpoint, ghost_endpoint) if outgoing else (ghost_endpoint, endpoint)
            )
            connector_path = QPainterPath(connector_start)
            if abs(connector_start.x() - connector_end.x()) <= 0.1:
                control_1 = QPointF(connector_start.x() + 0.5, connector_start.y())
                control_2 = QPointF(connector_start.x() - 0.5, connector_end.y())
            else:
                midpoint = (connector_start.x() + connector_end.x()) / 2
                control_1 = QPointF(midpoint, connector_start.y())
                control_2 = QPointF(midpoint, connector_end.y())
            connector_path.cubicTo(control_1, control_2, connector_end)
            connector.setPath(connector_path)
            connector.setPen(QPen(pen_color, 2 / OperationItem._scale))
            connector.setZValue(1.4)
            connector.setAcceptedMouseButtons(Qt.NoButton)
            self._wrap_ghosts.append(connector)

    def set_new_start_time(self, item: OperationItem) -> None:
        """
        Set new start time for *item*.

        Parameters
        ----------
        item : :class:`~b_asic.scheduler_gui.operation_item.OperationItem`
            The item to set as active.
        """
        _, move_time = self._operation_move(item)
        if move_time:
            self.schedule.move_operation(item.graph_id, move_time)
            print(f"schedule.move_operation({item.graph_id!r}, {move_time})")

    def is_valid_delta_time(self, delta_time: int) -> bool:
        """
        Return True if the schedule time can be changed by *delta_time*.

        Parameters
        ----------
        delta_time : int
            The time difference to check for.
        """
        if self.schedule is None:
            raise ValueError("No schedule installed.")
        return self.schedule._can_set_schedule_time(
            self.schedule.schedule_time + delta_time, allow_cyclic_wrap=True
        )

    def change_schedule_time(self, delta_time: int) -> None:
        """
        Change the schedule time by *delta_time* and redraw the graph.

        Parameters
        ----------
        delta_time : int
            The time difference to change the schedule time with.
        """
        if self._axes is None:
            raise RuntimeError("No AxesItem!")
        if self.schedule is None:
            raise ValueError("No schedule installed.")
        self.schedule.set_schedule_time(
            self.schedule.schedule_time + delta_time, allow_cyclic_wrap=True
        )
        if delta_time:
            print(f"schedule.set_schedule_time({self.schedule.schedule_time})")
        self._axes.set_width(self._axes.width + delta_time)
        self._redraw_all()

    @property
    def schedule(self) -> Schedule:
        """The schedule."""
        return self._schedule

    @property
    def axes(self) -> AxesItem | None:
        return self._axes

    @property
    def components(self) -> list[OperationItem]:
        return list(self._operation_items.values())

    @property
    def event_items(self) -> list[QGraphicsItem]:
        """Return a list of objects that receives events."""
        return self._event_items

    def _display_start_time(self, graph_id: GraphID) -> int:
        """Return the start time on the displayed side of a cyclic boundary."""
        start_time = self.schedule.start_time_of_operation(graph_id)
        if self.schedule.cyclic:
            start_time = int(
                self._operation_items[graph_id]._wrapped_start_time(
                    start_time, self.schedule.schedule_time
                )
            )
        return start_time

    def _set_position(self, graph_id) -> None:
        op_item = self._operation_items[graph_id]
        op_item.setPos(
            self._x_axis_indent + self._display_start_time(graph_id),
            self.schedule._get_y_plot_location(
                graph_id, OPERATION_HEIGHT, OPERATION_GAP
            ),
        )
        op_item._update_cycle_paths()

    def reorder(
        self, *, shorter_connections: bool = False, pack_rows: bool = False
    ) -> None:
        """Reorder operation rows and redraw their signals."""
        if shorter_connections:
            self.schedule.sort_y_locations_on_connections(pack_rows=pack_rows)
        else:
            self.schedule.reset_y_locations()
            self.schedule.sort_y_locations_on_start_times(pack_rows=pack_rows)
        self._compact_y_locations()
        for graph_id in self._operation_items:
            self._set_position(graph_id)
        self._redraw_all_lines()
        self._update_axes()

    def _compact_y_locations(self) -> None:
        locations = self.schedule._y_locations
        for graph_id in list(locations):
            if graph_id not in self._operation_items:
                del locations[graph_id]
        rows = sorted({row for row in locations.values() if row is not None})
        remapping = {row: index for index, row in enumerate(rows)}
        for graph_id, row in locations.items():
            if row is not None:
                locations[graph_id] = remapping[row]

    def _execution_time_plot(self, type_name: str) -> None:
        self._signals.execution_time_plot.emit(type_name)

    def _total_execution_time_plot(self, type_name: str) -> None:
        self._signals.total_execution_time_plot.emit(type_name)

    def _redraw_all(self) -> None:
        for graph_id in self._operation_items:
            self._set_position(graph_id)
        self._redraw_all_lines()
        for signal in self._get_all_signals():
            signal.set_inactive()
        self._update_axes()

    def refresh(self) -> None:
        """Refresh the existing items after timing or port-order changes."""
        for item in self.components:
            item.refresh()
        self._redraw_all()

    def refresh_theme(self) -> None:
        """Apply the current semantic theme to all graphics in the schedule."""
        for item in self.components:
            item.refresh_theme()
        for signal in self._get_all_signals():
            signal.refresh_theme()
        if self._axes is not None:
            self._axes.refresh_theme()
        if not FONT.changed:
            self._font_color_change(current_theme().text)
        self.update()

    def _update_axes(self, build=False) -> None:
        # build axes
        schedule_time = self.schedule.schedule_time
        y_pos_min = (
            self.schedule._get_minimum_height(OPERATION_HEIGHT, OPERATION_GAP)
            if self._operation_items
            else 0
        )
        if self._axes is None or build:
            self._axes = AxesItem(schedule_time, y_pos_min + 0.5)
            self._event_items += self._axes.event_items
        else:
            self._axes.set_width(schedule_time)
            self._axes.set_height(y_pos_min + 0.5)
        self._axes.setPos(0, y_pos_min + OPERATION_HEIGHT + OPERATION_GAP)

    def _make_graph(self) -> None:
        """Make a new graph out of the stored attributes."""
        # build components
        for graph_id in self.schedule.start_times:
            operation = cast(Operation, self.schedule._sfg.find_by_id(graph_id))
            if isinstance(operation, (DontCare, Sink)):
                continue
            component = OperationItem(operation, height=OPERATION_HEIGHT, parent=self)
            self._operation_items[graph_id] = component
        self._compact_y_locations()
        for graph_id, component in self._operation_items.items():
            self._set_position(graph_id)
            self._event_items += component.event_items

        # self._axes.width = schedule_time

        # add axes and components
        self._update_axes(build=True)
        self.addToGroup(self._axes)
        for component in self.components:
            self.addToGroup(component)

        # add signals
        for component in self.components:
            for output_port in component.operation.outputs:
                for signal in output_port.signals:
                    destination = cast(InputPort, signal.destination)
                    if destination.operation.graph_id not in self._operation_items:
                        continue
                    destination_component = self._operation_items[
                        destination.operation.graph_id
                    ]
                    gui_signal = SignalItem(
                        component, destination_component, signal, self
                    )
                    self.addToGroup(gui_signal)
                    self._signal_dict[component].add(gui_signal)
                    self._signal_dict[destination_component].add(gui_signal)

    def _swap_io_of_operation(self, graph_id: GraphID) -> None:
        self._schedule.swap_io_of_operation(graph_id)
        print(f"schedule.swap_io_of_operation({graph_id!r})")
        self._signals.reopen.emit()
