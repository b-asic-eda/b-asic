#!/usr/bin/env python3
"""
B-ASIC Scheduler-GUI Operation Item Module.

Contains the scheduler_gui OperationItem class for drawing and maintain an operation
in the schedule.
"""

import math
from typing import TYPE_CHECKING, TypedDict

# QGraphics and QPainter imports
from qtpy.QtCore import QPointF, QRectF, Qt
from qtpy.QtGui import QBrush, QColor, QCursor, QFont, QPainterPath, QPen
from qtpy.QtWidgets import (
    QAction,
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsItemGroup,
    QGraphicsPathItem,
    QGraphicsSimpleTextItem,
    QMenu,
)

# B-ASIC
from b_asic.core_operations import Constant
from b_asic.graph_component import GraphID
from b_asic.gui_utils.icons import get_icon
from b_asic.gui_utils.theme import BORDER_WIDTH, corner_radius, current_theme
from b_asic.operation import Operation
from b_asic.scheduler_gui._preferences import (
    ACTIVE_COLOR_TYPE,
    EXECUTION_TIME_COLOR_TYPE,
    FONT,
    LATENCY_COLOR_TYPE,
    OPERATION_HEIGHT,
    SIGNAL_COLOR_TYPE,
    SIGNAL_WARNING_COLOR_TYPE,
)
from b_asic.special_operations import Input, Output
from b_asic.types import ShapeCoordinates
from b_asic.utility_operations import DontCare, Sink

if TYPE_CHECKING:
    from b_asic.scheduler_gui.scheduler_item import SchedulerItem


class _Port(TypedDict):
    """Unwrapped position and graphics belonging to one operation port."""

    pos: QPointF
    item: QGraphicsEllipseItem
    number: QGraphicsSimpleTextItem


class OperationItem(QGraphicsItemGroup):
    f"""
    Class to represent an operation in a graph.

    Parameters
    ----------
    operation : :class:`~b_asic.operation.Operation`
        The operation.
    parent : :class:`~b_asic.scheduler_gui.scheduler_item.SchedulerItem`
        Parent passed to QGraphicsItemGroup
    height : float, default: {OPERATION_HEIGHT}
        The height of the operation.
    """

    _scale: float = 1.0
    """Static, changed from MainWindow."""
    _operation: Operation
    _height: float
    _ports: dict[str, _Port]
    _latency_path: QPainterPath
    _execution_time_path: QPainterPath | None
    _latency_item: QGraphicsPathItem
    _execution_time_item: QGraphicsPathItem
    _label_item: QGraphicsSimpleTextItem
    _label_center: QPointF
    _inactive_color: QColor = LATENCY_COLOR_TYPE.DEFAULT

    def __init__(
        self,
        operation: Operation,
        parent: "SchedulerItem",
        height: float = OPERATION_HEIGHT,
    ) -> None:
        """
        Construct a OperationItem.

        *parent* is passed to QGraphicsItemGroup's constructor.
        """
        super().__init__(parent=parent)
        self._operation = operation
        self._height = height
        operation._check_all_latencies_set()
        self._ports = {}
        self._execution_time_path = None
        self._parent = parent

        self.setFlag(QGraphicsItem.ItemIsMovable)  # mouse move events
        self.setFlag(QGraphicsItem.ItemIsSelectable)  # mouse move events
        self.setFlag(QGraphicsItem.ItemSendsGeometryChanges)
        # self.setAcceptHoverEvents(True)                 # mouse hover events
        self.setAcceptedMouseButtons(
            Qt.MouseButton.LeftButton | Qt.MouseButton.RightButton
        )  # accepted buttons for movements
        self.setCursor(
            QCursor(Qt.CursorShape.OpenHandCursor)
        )  # default cursor when hovering over object

        if SIGNAL_COLOR_TYPE.changed:
            self._port_filling_brush = QBrush(SIGNAL_COLOR_TYPE.current_color)
            self._port_outline_pen = QPen(SIGNAL_COLOR_TYPE.current_color)
        else:
            self._port_filling_brush = QBrush(SIGNAL_COLOR_TYPE.DEFAULT)
            self._port_outline_pen = QPen(SIGNAL_COLOR_TYPE.DEFAULT)
        self._port_outline_pen.setWidthF(0)

        if SIGNAL_WARNING_COLOR_TYPE.changed:
            self._port_filling_brush_warning = QBrush(
                SIGNAL_WARNING_COLOR_TYPE.current_color
            )
            self._port_outline_pen_warning = QPen(
                SIGNAL_WARNING_COLOR_TYPE.current_color
            )
        else:
            self._port_filling_brush_warning = QBrush(SIGNAL_WARNING_COLOR_TYPE.DEFAULT)
            self._port_outline_pen_warning = QPen(SIGNAL_WARNING_COLOR_TYPE.DEFAULT)
        self._port_outline_pen_warning.setWidthF(0)

        self._make_component()

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            self._update_cycle_paths()
        return super().itemChange(change, value)

    def boundingRect(self) -> QRectF:
        """Include fragments moved outside the group's original bounds."""
        return super().boundingRect().united(self.childrenBoundingRect())

    def shape(self) -> QPainterPath:
        """Limit hit testing to the visible operation body."""
        shape = self._latency_item.mapToItem(self, self._latency_item.path())
        if shape.isEmpty():
            center = self._latency_item.mapToItem(
                self, self._latency_item.boundingRect().center()
            )
            shape.addRoundedRect(
                QRectF(center.x() - 0.25, 0, 0.5, self._height),
                0.1,
                0.1,
            )
        return shape

    def clear(self) -> None:
        """Remove the child graphics from both the group and its scene."""
        for item in self.childItems():
            scene = item.scene()
            item.setParentItem(None)
            if scene is not None:
                scene.removeItem(item)

    def refresh(self) -> None:
        """Rebuild child graphics only when operation geometry has changed."""
        coordinates = (
            *self._operation.get_plot_coordinates(),
            self._operation.get_input_coordinates(),
            self._operation.get_output_coordinates(),
            self._placeholder_port_keys(),
        )
        if coordinates == self._plot_coordinates:
            return
        font = self._label_item.font()
        label_brush = self._label_item.brush()
        background = self._latency_item.brush()
        show_numbers = any(port["number"].isVisible() for port in self._ports.values())
        self.clear()
        self._execution_time_path = None
        self._make_component()
        self.set_font(font)
        self._label_item.setBrush(label_brush)
        self._latency_item.setBrush(background)
        self.set_show_port_numbers(show_numbers)

    @property
    def graph_id(self) -> GraphID:
        """GraphID of the operation that the item corresponds to."""
        return self._operation.graph_id

    @property
    def name(self) -> str:
        """Name of the operation that the item corresponds to."""
        return self._operation.name

    @property
    def operation(self) -> Operation:
        """The operation that the item corresponds to."""
        return self._operation

    @property
    def height(self) -> float:
        """
        Get or set the current component height.

        Setting the height to a new value will update the component automatically.
        """
        return self._height

    @height.setter
    def height(self, height: float) -> None:
        """
        Set height.

        Parameters
        ----------
        height : float
            The new height.
        """
        if self._height != height:
            self.clear()
            self._height = height
            self._make_component()

    @property
    def event_items(self) -> list[QGraphicsItem]:
        """List of objects that receives events."""
        return [self]

    def get_port_location(self, key: str) -> QPointF:
        """
        Return the location specified by *key*.

        Parameters
        ----------
        key : str
            The port key.

        Returns
        -------
        QPointF
            Position of the port identified by *key*, in the parent item coordinate system.
        """
        return self._ports[key]["item"].mapToItem(self.parentItem(), QPointF())

    def set_active(self) -> None:
        """Set the item as active, i.e., draw it in special colors."""
        schedule = self._parent.schedule
        start_time = self.x() - self._parent._x_axis_indent
        bounds = self._latency_path.boundingRect().translated(start_time, 0)
        wraps = schedule.cyclic and (
            bounds.left() < 0 or bounds.right() > schedule.schedule_time
        )
        if wraps:
            self._set_background(
                LATENCY_COLOR_TYPE.current_color
                if LATENCY_COLOR_TYPE.changed
                else LATENCY_COLOR_TYPE.DEFAULT
            )
        elif ACTIVE_COLOR_TYPE.changed:
            self._set_background(ACTIVE_COLOR_TYPE.current_color, muted=False)
        else:
            self._set_background(ACTIVE_COLOR_TYPE.DEFAULT, muted=False)
        self.set_font_color(QColor("#10231f"))
        self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))

    def set_inactive(self) -> None:
        """Set the item as inactive, i.e., draw it in standard colors."""
        if LATENCY_COLOR_TYPE.changed:
            self._set_background(self._inactive_color)
        else:
            self._set_background(LATENCY_COLOR_TYPE.DEFAULT)
        self.set_font_color(
            FONT.color if FONT.changed else QColor(current_theme().text)
        )
        self.setCursor(QCursor(Qt.CursorShape.OpenHandCursor))

    def set_font(self, font: QFont) -> None:
        """Set the items font settings to *font*."""
        self._label_item.prepareGeometryChange()
        self._label_item.setFont(font)
        self._position_label()

    def _position_label(self) -> None:
        center = QPointF(self._label_center)
        center -= self._label_item.boundingRect().center() / self._scale
        self._label_item.setPos(self._latency_item.pos() + center)

    def set_font_color(self, color: QColor) -> None:
        """Set the items font color settings to *color*."""
        self._label_item.prepareGeometryChange()
        self._label_item.setBrush(color)

    def refresh_theme(self) -> None:
        """Refresh semantic colors while preserving user color overrides."""
        colors = current_theme()
        latency, execution_time = self._operation.get_plot_coordinates()
        self._latency_path = self._create_path(latency)
        if execution_time:
            self._execution_time_path = self._create_path(execution_time)
        self._update_cycle_paths()
        self._port_filling_brush = QBrush(
            SIGNAL_COLOR_TYPE.current_color
            if SIGNAL_COLOR_TYPE.changed
            else colors.wire
        )
        self._port_outline_pen = QPen(
            SIGNAL_COLOR_TYPE.current_color
            if SIGNAL_COLOR_TYPE.changed
            else colors.wire
        )
        self._port_filling_brush_warning = QBrush(
            SIGNAL_WARNING_COLOR_TYPE.current_color
            if SIGNAL_WARNING_COLOR_TYPE.changed
            else colors.wire_warning
        )
        self._port_outline_pen_warning = QPen(
            SIGNAL_WARNING_COLOR_TYPE.current_color
            if SIGNAL_WARNING_COLOR_TYPE.changed
            else colors.wire_warning
        )
        self._port_outline_pen.setWidthF(0)
        self._port_outline_pen_warning.setWidthF(0)
        self._latency_item.setPen(QPen(colors.border, BORDER_WIDTH / self._scale))
        for port in self._ports.values():
            port["item"].setBrush(self._port_filling_brush)
            port["item"].setPen(self._port_outline_pen)
            port["number"].setBrush(colors.text)
        if self._execution_time_path is not None:
            execution_color = (
                EXECUTION_TIME_COLOR_TYPE.current_color
                if EXECUTION_TIME_COLOR_TYPE.changed
                else EXECUTION_TIME_COLOR_TYPE.DEFAULT
            )
            pen = QPen(execution_color, 3 / self._scale, Qt.SolidLine)
            self._execution_time_item.setPen(pen)
            self._execution_time_item.setBrush(QBrush())
        self.set_inactive()

    def set_show_port_numbers(self, port_number: bool = True) -> None:
        """Set if port numbers are shown."""
        for port in self._ports.values():
            port["number"].setVisible(port_number)

    def set_port_active(self, key: str) -> None:
        """Set the port as active, i.e., draw it in special colors."""
        item = self._ports[key]["item"]
        if ACTIVE_COLOR_TYPE.changed:
            self._port_filling_brush_active = QBrush(ACTIVE_COLOR_TYPE.current_color)
            self._port_outline_pen_active = QPen(ACTIVE_COLOR_TYPE.current_color)
        else:
            self._port_filling_brush_active = QBrush(ACTIVE_COLOR_TYPE.DEFAULT)
            self._port_outline_pen_active = QPen(ACTIVE_COLOR_TYPE.DEFAULT)

        self._port_outline_pen_active.setWidthF(0)
        item.setBrush(self._port_filling_brush_active)
        item.setPen(self._port_outline_pen_active)

    def set_port_inactive(self, key: str, warning: bool = False) -> None:
        """Set the port as inactive, i.e., draw it in standard colors."""
        item = self._ports[key]["item"]
        item.setBrush(
            self._port_filling_brush_warning if warning else self._port_filling_brush
        )
        item.setPen(
            self._port_outline_pen_warning if warning else self._port_outline_pen
        )

    def _set_background(self, color: QColor, muted: bool = True) -> None:
        del muted
        brush = QBrush(color)
        self._latency_item.setBrush(brush)

    def _placeholder_port_keys(self) -> dict[str, str]:
        markers = {}
        for port in self._operation.inputs:
            if any(
                isinstance(signal.source.operation, DontCare) for signal in port.signals
            ):
                markers[f"in{port.index}"] = "DontCare"
        for port in self._operation.outputs:
            if any(
                isinstance(signal.destination.operation, Sink)
                for signal in port.signals
            ):
                markers[f"out{port.index}"] = "Sink"
        return markers

    def _create_path(self, points: ShapeCoordinates) -> QPainterPath:
        """Create an operation path with the current corner radius."""
        coordinates = [QPointF(x, y * self._height) for x, y in points]
        path = QPainterPath(coordinates[0])
        for point in coordinates[1:]:
            path.lineTo(point)
        path.closeSubpath()
        bounds = path.boundingRect()
        corners = {(round(point.x(), 9), round(point.y(), 9)) for point in coordinates}
        rectangle_corners = {
            (round(x, 9), round(y, 9))
            for x in (bounds.left(), bounds.right())
            for y in (bounds.top(), bounds.bottom())
        }
        if corners == rectangle_corners:
            radius = min(
                corner_radius() / self._scale,
                bounds.width() / 2,
                bounds.height() / 2,
            )
            if radius:
                path = QPainterPath()
                path.addRoundedRect(bounds, radius, radius, Qt.AbsoluteSize)
        elif not isinstance(self._operation, (Input, Constant, DontCare, Output, Sink)):
            vertices = (
                coordinates[:-1] if coordinates[-1] == coordinates[0] else coordinates
            )
            radius = corner_radius() / self._scale
            if not radius:
                return path
            entries: list[QPointF] = []
            exits: list[QPointF] = []
            for index, vertex in enumerate(vertices):
                previous = vertices[index - 1]
                following = vertices[(index + 1) % len(vertices)]
                incoming = previous - vertex
                outgoing = following - vertex
                incoming_length = math.hypot(incoming.x(), incoming.y())
                outgoing_length = math.hypot(outgoing.x(), outgoing.y())
                if not incoming_length or not outgoing_length:
                    entries.append(QPointF(vertex))
                    exits.append(QPointF(vertex))
                    continue
                distance = min(
                    radius,
                    incoming_length * 0.3,
                    outgoing_length * 0.3,
                )
                entries.append(vertex + incoming * (distance / incoming_length))
                exits.append(vertex + outgoing * (distance / outgoing_length))
            path = QPainterPath(entries[0])
            for index, vertex in enumerate(vertices):
                if index:
                    path.lineTo(entries[index])
                path.quadTo(vertex, exits[index])
            path.closeSubpath()
        return path

    def _make_component(self) -> None:
        """Make a new component out of the stored attributes."""
        self._ports.clear()
        latency_outline_pen = QPen(current_theme().border)  # used by component outline
        latency_outline_pen.setWidthF(2 / self._scale)
        latency_outline_pen.setJoinStyle(Qt.RoundJoin)

        port_size = 7 / self._scale  # the diameter of a port

        if EXECUTION_TIME_COLOR_TYPE.changed:
            execution_time_color = QColor(EXECUTION_TIME_COLOR_TYPE.current_color)
        else:
            execution_time_color = QColor(EXECUTION_TIME_COLOR_TYPE.DEFAULT)
        execution_time_color.setAlpha(200)  # 0-255
        execution_time_pen = QPen()  # used by execution time outline
        execution_time_pen.setColor(execution_time_color)
        execution_time_pen.setWidthF(3 / self._scale)
        execution_time_pen.setStyle(Qt.SolidLine)

        latency, execution_time = self._operation.get_plot_coordinates()
        input_coordinates = self._operation.get_input_coordinates()
        output_coordinates = self._operation.get_output_coordinates()
        placeholder_ports = self._placeholder_port_keys()
        self._plot_coordinates = (
            latency,
            execution_time,
            input_coordinates,
            output_coordinates,
            placeholder_ports,
        )
        latency_path = self._create_path(latency)
        self._latency_path = latency_path
        # addToGroup preserves scene coordinates. Parent new graphics here so
        # their coordinates stay local even when refreshing a positioned operation.
        self._latency_item = QGraphicsPathItem(latency_path, self)
        self._latency_item.setPen(latency_outline_pen)

        if execution_time:
            execution_time_path = self._create_path(execution_time)
            self._execution_time_path = execution_time_path
            self._execution_time_item = QGraphicsPathItem(execution_time_path, self)
            self._execution_time_item.setPen(execution_time_pen)
            self._execution_time_item.setBrush(QBrush())

        # component item
        self._set_background(LATENCY_COLOR_TYPE.DEFAULT)  # used by component filling

        def create_ports(io_coordinates: ShapeCoordinates, prefix: str) -> None:
            """Draw port markers."""
            for i, (x, y) in enumerate(io_coordinates):
                pos = QPointF(x, y * self._height)
                key = f"{prefix}{i}"
                new_port = QGraphicsEllipseItem(
                    -port_size / 2, -port_size / 2, port_size, port_size, self
                )
                new_port.setPen(self._port_outline_pen)
                new_port.setBrush(self._port_filling_brush)
                new_port.setPos(pos)
                if key in placeholder_ports:
                    new_port.setToolTip(placeholder_ports[key])
                    marker_path = QPainterPath()
                    marker_path.moveTo(-port_size, -port_size)
                    marker_path.lineTo(port_size, port_size)
                    marker_path.moveTo(-port_size, port_size)
                    marker_path.lineTo(port_size, -port_size)
                    marker = QGraphicsPathItem(marker_path, new_port)
                    marker.setPen(self._port_outline_pen)
                # Add port numbers
                port_item = QGraphicsSimpleTextItem(str(i), self)
                port_item.setScale(port_item.scale() / self._scale)
                port_item.setBrush(current_theme().text)
                self._ports[key] = {"pos": pos, "item": new_port, "number": port_item}

        create_ports(input_coordinates, "in")
        create_ports(output_coordinates, "out")

        # op-id/label
        self._label_item = QGraphicsSimpleTextItem(self._operation.graph_id, self)
        self._label_item.setBrush(
            FONT.color if FONT.changed else QColor(current_theme().text)
        )
        self._label_item.setScale(self._label_item.scale() / self._scale)
        self._label_center = self._latency_item.boundingRect().center()
        self._position_label()

        # item group, consist of component_item, port_items and execution_time_item
        self.addToGroup(self._latency_item)
        for port in self._ports.values():
            self.addToGroup(port["item"])
            self.addToGroup(port["number"])
        self.addToGroup(self._label_item)
        if execution_time:
            self.addToGroup(self._execution_time_item)

        self.set_inactive()
        self._update_cycle_paths()

    def _update_cycle_paths(self) -> None:
        self.prepareGeometryChange()
        schedule = self._parent.schedule
        start_time = self.x() - self._parent._x_axis_indent
        period = schedule.schedule_time if schedule.cyclic else 0
        display_start = self._wrapped_start_time(start_time, period)
        offset = display_start - start_time
        preserve_boundary_shape = (
            isinstance(self._operation, Input | Constant | DontCare)
            and math.isclose(display_start, 0, abs_tol=1e-9)
        ) or (
            isinstance(self._operation, Output | Sink)
            and math.isclose(display_start, period, abs_tol=1e-9)
        )

        def fragments(path: QPainterPath) -> list[QPainterPath]:
            paths = (
                [path]
                if preserve_boundary_shape or period <= 0
                else self._cycle_path_fragments(path, display_start, period)
            )
            return [fragment.translated(offset, 0) for fragment in paths]

        latency_fragments = fragments(self._latency_path)
        if period > 0 and (
            self._latency_path.boundingRect().translated(start_time, 0).left() < 0
            or self._latency_path.boundingRect().translated(start_time, 0).right()
            > period
        ):
            self._set_background(
                LATENCY_COLOR_TYPE.current_color
                if LATENCY_COLOR_TYPE.changed
                else LATENCY_COLOR_TYPE.DEFAULT
            )
        self._update_port_positions(start_time, display_start, period)

        self._latency_item.setPath(self._combine_path_fragments(latency_fragments))
        largest_fragment = max(
            latency_fragments,
            key=lambda fragment: fragment.boundingRect().width(),
            default=self._latency_path,
        )
        self._label_center = largest_fragment.boundingRect().center()
        self._position_label()

        if self._execution_time_path is not None:
            self._execution_time_item.setPath(
                self._combine_path_fragments(fragments(self._execution_time_path))
            )
        self._update_tooltip()

    def _update_tooltip(self) -> None:
        """Describe the operation's schedule metadata on hover."""
        schedule = self._parent.schedule
        duration = self._operation.execution_time
        self.setToolTip(
            "<b>{}</b><br>Start cycle: {}<br>Duration: {}<br>Latency: {}".format(
                self._operation.graph_id,
                schedule.laps.get(self._operation.graph_id, 0),
                duration if duration is not None else "not set",
                self._operation.latency,
            )
        )

    def _wrapped_start_time(self, start_time: float, period: int) -> float:
        """Choose the same displayed cycle during dragging and after dropping."""
        if period <= 0:
            return start_time
        wrapped = start_time % period
        if math.isclose(wrapped, 0, abs_tol=1e-9):
            return period if isinstance(self._operation, Output | Sink) else 0
        return wrapped

    def _update_port_positions(
        self, start_time: float, display_start: float, period: int
    ) -> None:
        for key, port in self._ports.items():
            pos = port["pos"]
            port_time = display_start + pos.x()
            if period > 0 and (port_time > period or port_time < 0):
                port_time %= period
            port_x = port_time - start_time
            port["item"].setPos(port_x, pos.y())

            port_number = port["number"]
            center = port_number.boundingRect().center() / self._scale
            x_offset = center.x() if key.startswith("in") else -3 * center.x()
            port_number.setPos(QPointF(port_x + x_offset, pos.y() - center.y()))

    @staticmethod
    def _cycle_path_fragments(
        path: QPainterPath, start_time: float, period: int
    ) -> list[QPainterPath]:
        bounds = path.boundingRect()
        clip = QRectF(
            -start_time,
            bounds.top() - 1,
            period,
            bounds.height() + 2,
        )
        clip_path = QPainterPath()
        clip_path.addRect(clip)
        first_cycle = math.ceil((-start_time - bounds.right()) / period)
        last_cycle = math.floor((period - start_time - bounds.left()) / period)
        fragments = []

        for cycle in range(first_cycle, last_cycle + 1):
            cycle_path = path.translated(cycle * period, 0)
            fragment = (
                cycle_path
                if clip.contains(cycle_path.boundingRect())
                else cycle_path.intersected(clip_path)
            )
            if not fragment.isEmpty() and (
                bounds.width() == 0 or fragment.boundingRect().width() > 0
            ):
                fragments.append(fragment)

        return fragments

    @staticmethod
    def _combine_path_fragments(fragments: list[QPainterPath]) -> QPainterPath:
        combined_path = QPainterPath()
        for fragment in fragments:
            combined_path.addPath(fragment)
        return combined_path

    def _open_context_menu(self) -> None:
        """Create and open context menu."""
        menu = QMenu()
        swap = QAction(get_icon("swap"), "Swap")
        menu.addAction(swap)
        swap.setEnabled(self._operation.is_swappable)
        swap.triggered.connect(self._swap_io)
        slacks = self._parent.schedule.slacks(self._operation.graph_id)
        asap = QAction(get_icon("asap"), "Move as soon as possible")
        asap.triggered.connect(self._move_asap)
        asap.setEnabled(slacks[0] > 0)
        menu.addAction(asap)
        alap = QAction(get_icon("alap"), "Move as late as possible")
        alap.triggered.connect(self._move_alap)
        alap.setEnabled(slacks[1] > 0)
        menu.addAction(alap)
        menu.addSeparator()
        execution_time_plot = QAction(
            f"Show execution times for {self._operation.type_name()}"
        )
        menu.addAction(execution_time_plot)
        execution_time_plot.triggered.connect(self._execution_time_plot)
        total_execution_time_plot = QAction(
            f"Show total execution times for {self._operation.type_name()}"
        )
        menu.addAction(total_execution_time_plot)
        total_execution_time_plot.triggered.connect(self._total_execution_time_plot)
        menu.exec_(self.cursor().pos())

    def _swap_io(self, event=None) -> None:
        self._parent._swap_io_of_operation(self._operation.graph_id)

    def _execution_time_plot(self, event=None) -> None:
        self._parent._execution_time_plot(self._operation.type_name())

    def _total_execution_time_plot(self, event=None) -> None:
        self._parent._total_execution_time_plot(self._operation.type_name())

    def _move_asap(self, event=None) -> None:
        graph_id = self._operation.graph_id
        self._parent.schedule.move_operation_asap(graph_id)
        print(f"schedule.move_operation_asap({graph_id!r})")
        self._parent._signals.reopen.emit()

    def _move_alap(self, event=None) -> None:
        graph_id = self._operation.graph_id
        self._parent.schedule.move_operation_alap(graph_id)
        print(f"schedule.move_operation_alap({graph_id!r})")
        self._parent._signals.reopen.emit()
