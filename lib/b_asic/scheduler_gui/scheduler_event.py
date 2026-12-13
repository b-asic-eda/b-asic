#!/usr/bin/env python3
"""
B-ASIC Scheduler-GUI Graphics Scheduler Event Module.

Contains the scheduler_ui SchedulerEvent class containing event filters and
handlers for SchedulerItem objects.
"""

import math
from collections.abc import Callable
from typing import overload

# QGraphics and QPainter imports
from qtpy.QtCore import QEvent, QObject, QPointF, Qt, Signal
from qtpy.QtWidgets import QGraphicsItem, QGraphicsSceneMouseEvent

from b_asic.schedule import Schedule
from b_asic.scheduler_gui._preferences import OPERATION_GAP, OPERATION_HEIGHT
from b_asic.scheduler_gui.axes_item import AxesItem
from b_asic.scheduler_gui.operation_item import OperationItem
from b_asic.scheduler_gui.timeline_item import TimelineItem


class SchedulerEvent:
    """
    Event filter and handlers for SchedulerItem.

    Parameters
    ----------
    parent : QGraphicsItem, optional
        The parent QGraphicsItem.
    """

    class Signals(QObject):
        """A class representing signals."""

        component_selected = Signal(str)
        schedule_time_changed = Signal()
        component_moved = Signal(str)
        redraw_all = Signal()
        reopen = Signal()
        execution_time_plot = Signal(str)
        total_execution_time_plot = Signal(str)
        TextSignal = Signal(str)

    _axes: AxesItem | None
    _current_pos: QPointF
    _delta_time: int
    _signals: Signals
    _schedule: Schedule
    _old_op_position: int = -1

    def __init__(self, parent: QGraphicsItem | None = None) -> None:
        super().__init__(parent=parent)
        self._signals = self.Signals()

    def _clamp_component_steps(self, item: OperationItem, steps: int) -> int:
        raise NotImplementedError

    def is_valid_delta_time(self, delta_time: int) -> bool:
        raise NotImplementedError

    def change_schedule_time(self, delta_time: int) -> None:
        raise NotImplementedError

    def set_item_active(self, item: OperationItem) -> None:
        raise NotImplementedError

    def set_item_inactive(self, item: OperationItem) -> None:
        raise NotImplementedError

    ###########
    # Filters #
    ###########
    @overload
    def installSceneEventFilters(self, filterItems: QGraphicsItem) -> None: ...

    @overload
    def installSceneEventFilters(self, filterItems: list[QGraphicsItem]) -> None: ...

    def installSceneEventFilters(self, filterItems) -> None:
        """
        Install an event filter for *filterItems* on 'self'.

        This causes all events for *filterItems* to first pass through
        :meth:`sceneEventFilter`. *filterItems* can be one object or a list of objects.
        """
        item: OperationItem
        for item in filterItems:
            item.installSceneEventFilter(self)

    @overload
    def removeSceneEventFilters(self, filterItems: QGraphicsItem) -> None: ...

    @overload
    def removeSceneEventFilters(self, filterItems: list[QGraphicsItem]) -> None: ...

    def removeSceneEventFilters(self, filterItems) -> None:
        """
        Remove an event filter on *filterItems* from *self*.

        *filterItems* can be one object or a list of objects.
        """
        item: OperationItem
        for item in filterItems:
            item.removeSceneEventFilter(self)

    def sceneEventFilter(self, item: QGraphicsItem, event: QEvent) -> bool:
        """
        Return True if the event was filtered (i.e. stopped), otherwise False.

        If False is returned, the event is forwarded to the appropriate child in
        the event chain.
        """
        if isinstance(item, OperationItem):  # one component
            switch = {
                QEvent.GraphicsSceneMouseMove: self.operation_mouseMoveEvent,
                QEvent.GraphicsSceneMousePress: self.operation_mousePressEvent,
                QEvent.GraphicsSceneMouseRelease: self.operation_mouseReleaseEvent,
            }
            handler = switch.get(event.type())

        elif isinstance(item, TimelineItem):  # the timeline
            switch = {
                QEvent.GraphicsSceneMouseMove: self.timeline_mouseMoveEvent,
                QEvent.GraphicsSceneMousePress: self.timeline_mousePressEvent,
                QEvent.GraphicsSceneMouseRelease: self.timeline_mouseReleaseEvent,
            }
            handler = switch.get(event.type())

        else:
            raise TypeError(
                f"Received an unexpected event '{event.type()}' "
                f"from an '{type(item).__name__}' object."
            )

        if handler is not None:
            handler(event)
            return True
        return False

    #################################
    # Event Handlers: OperationItem #
    #################################

    @staticmethod
    def _snap_steps(delta: float) -> int:
        return round(delta) if abs(delta) > 0.505 else 0

    @staticmethod
    def _drag_delta(delta: float, is_valid: Callable[[int], bool]) -> int:
        """Snap a cursor movement and stop at the nearest permitted position."""
        steps = SchedulerEvent._snap_steps(delta)
        direction = 1 if steps > 0 else -1
        while steps and not is_valid(steps):
            steps -= direction
        return steps

    def operation_mouseMoveEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        """Preview the operation and its wires at the snapped cursor position."""
        item: OperationItem = self.scene().mouseGrabberItem()
        if self._move_operation_to_cursor(item, event):
            self._redraw_lines(item)

    def _move_operation_to_cursor(
        self, item: OperationItem, event: QGraphicsSceneMouseEvent
    ) -> bool:
        # Use the scheduler's coordinates, not the moving item's local origin.
        delta = self.mapFromScene(event.scenePos()) - self._current_pos
        dx = self._snap_steps(delta.x())
        if dx:
            dx = self._clamp_component_steps(item, dx)
        row_height = OPERATION_GAP + OPERATION_HEIGHT
        dy = round(2 * delta.y() / row_height) / 2
        current_row = self._schedule.get_y_location(item.graph_id)
        self._insert_at_top = current_row + dy < 0
        dy = max(dy, -current_row)
        if dx or dy:
            movement = QPointF(dx, dy * row_height)
            item.setPos(item.pos() + movement)
            self._current_pos += movement
            self._schedule.set_y_location(item.graph_id, current_row + dy)
            return True
        return False

    def operation_mousePressEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        """
        Change the cursor to ClosedHandCursor or open context menu.

        This is used when grabbing an object and stores the current position in item's
        parent coordinates. *event* will by default be accepted, and this item is then
        the mouse grabber. This allows the item to receive future move, release and
        double-click events.
        """
        item: OperationItem = self.scene().mouseGrabberItem()
        if event.button() == Qt.MouseButton.LeftButton:
            self._insert_at_top = False
            self._old_op_position = self._schedule.get_y_location(
                item.operation.graph_id
            )
            self._signals.component_selected.emit(item.graph_id)
            self._current_pos = self.mapFromScene(event.scenePos())
            self.set_item_active(item)
            event.accept()
        else:  # Right-button
            item._open_context_menu()
            self._signals.redraw_all.emit()

    def operation_mouseReleaseEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        """Change the cursor to OpenHandCursor when releasing an object."""
        if event.button() != Qt.MouseButton.LeftButton:
            return

        item: OperationItem = self.scene().mouseGrabberItem()
        # A fast drag can deliver a release beyond the last move event.
        self._move_operation_to_cursor(item, event)
        self.set_new_start_time(item)
        self.set_item_inactive(item)
        pos_y = self._schedule.get_y_location(item.operation.graph_id)
        # Check move in y-direction
        if pos_y != self._old_op_position or self._insert_at_top:
            insert = (pos_y % 1) != 0 or self._insert_at_top
            pos_y = max(math.ceil(pos_y), 0)
            self._schedule.move_y_location(
                item.operation.graph_id,
                pos_y,
                insert,
            )
            print(
                f"schedule.move_y_location({item.operation.graph_id!r},"
                f" {pos_y}, {insert})"
            )
            self._signals.redraw_all.emit()
        self._set_position(item.graph_id)
        self._redraw_lines(item)
        self._signals.component_moved.emit(item.graph_id)

    ###################################
    # Event Handlers: GraphicsLineTem #
    ###################################
    def timeline_mouseMoveEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        """
        Set the position of the graphical element in the graphic scene.

        This translates coordinates of the cursor within the graphic element in the
        coordinate system of the parent object. The object can only move
        horizontally in x-axis scale steps.
        """
        item: TimelineItem = self.scene().mouseGrabberItem()
        delta_x = (item.mapToParent(event.pos()) - self._current_pos).x()
        dx = self._drag_delta(
            delta_x, lambda steps: self.is_valid_delta_time(self._delta_time + steps)
        )
        if dx:
            item.setX(item.x() + dx)
            self._current_pos.setX(self._current_pos.x() + dx)
            self._delta_time += dx
            item.set_text(self._delta_time)

    def timeline_mousePressEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        """
        Store the current position in item's parent coordinates.

        *event* will by default be accepted, and this item is then the mouse grabber.
        This allows the item to receive future move, release and double-click events.
        """
        item: TimelineItem = self.scene().mouseGrabberItem()
        self._delta_time = 0
        item.set_text(self._delta_time)
        item.show_label()
        self._current_pos = item.mapToParent(event.pos())
        event.accept()

    def timeline_mouseReleaseEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        """Update the schedule time."""
        item: TimelineItem = self.scene().mouseGrabberItem()
        item.hide_label()
        if self._delta_time != 0:
            self.change_schedule_time(self._delta_time)
            self._signals.schedule_time_changed.emit()
