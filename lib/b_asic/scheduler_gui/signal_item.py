"""
B-ASIC Scheduler-GUI Signal Item Module.

Contains the scheduler_gui SignalItem class for drawing and maintaining a signal
in the schedule.
"""

from typing import TYPE_CHECKING

from qtpy.QtCore import QPointF, Qt
from qtpy.QtGui import QPainterPath, QPen
from qtpy.QtWidgets import QGraphicsPathItem

# B-ASIC
from b_asic.scheduler_gui._preferences import (
    ACTIVE_COLOR_TYPE,
    SIGNAL_COLOR_TYPE,
    SIGNAL_WARNING_COLOR_TYPE,
    SIGNAL_WIDTH,
    SIGNAL_WIDTH_ACTIVE,
    SIGNAL_WIDTH_WARNING,
    ColorDataType,
)
from b_asic.scheduler_gui.operation_item import OperationItem
from b_asic.signal import Signal

if TYPE_CHECKING:
    from b_asic.schedule import Schedule
    from b_asic.scheduler_gui.scheduler_item import SchedulerItem


class SignalItem(QGraphicsPathItem):
    """
    Class representing a signal in the scheduler GUI.

    Parameters
    ----------
    src_operation : :class:`~b_asic.scheduler_gui.operation_item.OperationItem`
        The operation that the signal is drawn from.
    dest_operation : :class:`~b_asic.scheduler_gui.operation_item.OperationItem`
        The operation that the signal is drawn to.
    signal : :class:`~b_asic.signal.Signal`
        The signal on the SFG level.
    parent : QGraphicsItem, optional
        The parent QGraphicsItem passed to QGraphicsPathItem.
    """

    _src_operation: OperationItem
    _dest_operation: OperationItem
    _signal: Signal
    _active_pen: QPen
    _inactive_pen: QPen

    def __init__(
        self,
        src_operation: OperationItem,
        dest_operation: OperationItem,
        signal: Signal,
        parent: "SchedulerItem",
    ) -> None:
        super().__init__(parent=parent)
        self._src_operation = src_operation
        self._dest_operation = dest_operation
        self._signal = signal
        self._active = False
        self._wraps = False
        self._wrap_end = QPointF()
        self._wrap_start = QPointF()
        self._refresh_pens()
        self._parent = parent
        self.update_path()
        self.set_inactive()

    def update_path(self, schedule: "Schedule | None" = None) -> None:
        """
        Create a new path after moving connected operations, using *schedule* if given.
        """
        self._src_key = f"out{self._signal.source.index}"
        self._dest_key = f"in{self._signal.destination.index}"
        source_point = self._src_operation.get_port_location(self._src_key)
        dest_point = self._dest_operation.get_port_location(self._dest_key)
        path = QPainterPath(source_point)
        source_x = source_point.x()
        source_y = source_point.y()
        dest_x = dest_point.x()
        dest_y = dest_point.y()
        if schedule is None:
            schedule = self._parent.schedule
        # Boundary aliases (an input at T drawn at 0, or an output at 0 drawn
        # at T) change the displayed lap count. Preserve the signal's lifetime
        # rather than using the stored laps with different endpoint coordinates.
        self._lifetime = schedule._input_slacks(self._signal.destination)[self._signal]
        displayed_gap = dest_x - source_x
        wraps = displayed_gap < -1e-9 or (
            schedule.cyclic
            and schedule.schedule_time > 0
            and self._lifetime - displayed_gap >= schedule.schedule_time - 1e-9
        )
        self._wraps = wraps
        if wraps:
            offset = self._parent._x_axis_indent
            self._wrap_end = QPointF(schedule.schedule_time + offset, source_y)
            self._wrap_start = QPointF(offset, dest_y)
            path.lineTo(self._wrap_end)
            path.moveTo(self._wrap_start)
            path.lineTo(dest_x, dest_y)
        else:
            if abs(source_x - dest_x) <= 0.1:  # "== 0"
                ctrl_point1 = QPointF(source_x + 0.5, source_y)
                ctrl_point2 = QPointF(source_x - 0.5, dest_y)
            else:
                mid_x = (source_x + dest_x) / 2
                ctrl_point1 = QPointF(mid_x, source_y)
                ctrl_point2 = QPointF(mid_x, dest_y)

            path.cubicTo(ctrl_point1, ctrl_point2, dest_point)
        self.setPath(path)

    def _refresh_pens(self) -> None:
        """Create pens."""

        def make_pen(color: ColorDataType, width: float) -> QPen:
            pen = QPen(color.current_color if color.changed else color.DEFAULT)
            pen.setWidthF(width)
            return pen

        self._active_pen = make_pen(ACTIVE_COLOR_TYPE, SIGNAL_WIDTH_ACTIVE)
        self._active_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        self._active_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        self._inactive_pen = make_pen(SIGNAL_COLOR_TYPE, SIGNAL_WIDTH)
        self._warning_pen = make_pen(SIGNAL_WARNING_COLOR_TYPE, SIGNAL_WIDTH_WARNING)

    def refresh_theme(self) -> None:
        """Refresh wire pens after a theme change."""
        self._refresh_pens()
        self.set_inactive()

    def set_active(self) -> None:
        """
        Set the signal color to represent that a connected operation is selected.
        """
        self._active = True
        self.setPen(self._active_pen)
        self.setZValue(2)
        self.update()
        self._src_operation.set_port_active(self._src_key)
        self._dest_operation.set_port_active(self._dest_key)

    def set_inactive(self) -> None:
        """Set the signal color to the default color."""
        self._active = False
        self.setZValue(0)
        warning = self._parent._warnings and (
            self._parent._schedule._input_slacks(self._signal.destination)[self._signal]
            > self._parent._schedule.schedule_time
        )
        self.setPen(self._warning_pen if warning else self._inactive_pen)
        self.setToolTip(
            "Warning: this connection exceeds the schedule period" if warning else ""
        )
        self._src_operation.set_port_inactive(self._src_key, warning)
        self._dest_operation.set_port_inactive(self._dest_key, warning)

    def paint(self, painter, option, widget=None) -> None:
        """Add explicit boundary markers to selected wrapped wires."""
        if self._active and self._wraps:
            painter.save()
            marker_radius = SIGNAL_WIDTH_ACTIVE
            painter.setBrush(self._active_pen.color())
            painter.setPen(QPen(self._active_pen.color(), 0))
            for point in (self._wrap_end, self._wrap_start):
                painter.drawEllipse(point, marker_radius, marker_radius)
            painter.restore()
        super().paint(painter, option, widget)
