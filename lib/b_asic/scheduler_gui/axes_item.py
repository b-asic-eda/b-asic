"""
B-ASIC Scheduler-gui Axes Item Module.

Contains the scheduler-gui AxesItem class for drawing and maintaining the
axes in a graph.
"""

import math

# QGraphics and QPainter imports
from qtpy.QtCore import QPointF, Qt
from qtpy.QtGui import QBrush, QPen, QPolygonF
from qtpy.QtWidgets import (
    QGraphicsItem,
    QGraphicsItemGroup,
    QGraphicsLineItem,
    QGraphicsPolygonItem,
    QGraphicsSimpleTextItem,
)

# B-ASIC
from b_asic.gui_utils.theme import current_theme
from b_asic.scheduler_gui._preferences import SCHEDULE_INDENT
from b_asic.scheduler_gui.timeline_item import TimelineItem

MAJOR_TICK_INTERVAL = 5
MIN_TICK_LABEL_SPACING = 48


class AxesItem(QGraphicsItemGroup):
    f"""
    A class to represent axes in a graph.

    Parameters
    ----------
    width : int >= 0
        Width in time units.
    height : float
    width_indent : float, default: {SCHEDULE_INDENT}
    height_indent : float, default: {SCHEDULE_INDENT}
    width_padding : float, default: 0.6
    height_padding : float, default: 0.5
    parent : QGraphicsItem, optional
        Passed to QGraphicsItemGroup.
    """

    _scale: float = 1.0
    """Static, changed from MainWindow."""
    _width: int
    _width_indent: float
    _width_padding: float
    _height: float
    _height_indent: float
    _height_padding: float
    _x_axis: QGraphicsLineItem
    _x_label: QGraphicsSimpleTextItem
    _x_arrow: QGraphicsPolygonItem
    _x_scale: list[QGraphicsLineItem]
    _x_scale_labels: list[QGraphicsSimpleTextItem]
    _x_ledger: list[QGraphicsLineItem | TimelineItem]
    _x_label_offset: float
    _y_axis: QGraphicsLineItem
    _event_items: list[QGraphicsItem]
    _base_pen: QPen
    _minor_tick_pen: QPen
    _major_tick_pen: QPen
    _ledger_pen: QPen
    _major_ledger_pen: QPen
    _timeline_pen: QPen

    def __init__(
        self,
        width: int,
        height: float,
        width_indent: float = SCHEDULE_INDENT,
        height_indent: float = SCHEDULE_INDENT,
        width_padding: float = 0.6,
        height_padding: float = 0.5,
        parent: QGraphicsItem | None = None,
    ) -> None:
        """
        Class for an AxesItem.

        *parent* is passed to QGraphicsItemGroup's constructor.
        """
        super().__init__(parent=parent)
        self.setZValue(-10)
        if width < 0:
            raise ValueError(f"'width' greater or equal to 0 expected, got: {width}.")
        if height < 0:
            raise ValueError(f"'height' greater or equal to 0 expected, got: {height}.")

        self._width = width
        self._height = height
        self._width_indent = width_indent
        self._height_indent = height_indent
        self._width_padding = width_padding
        self._height_padding = height_padding
        self._x_axis = QGraphicsLineItem()
        self._x_label = QGraphicsSimpleTextItem()
        self._x_arrow = QGraphicsPolygonItem()
        self._x_scale = []
        self._x_scale_labels = []
        self._x_ledger = []
        self._x_label_offset = 0.2
        self._y_axis = QGraphicsLineItem()
        self._event_items = []

        self._base_pen = QPen(current_theme().text)
        self._base_pen.setWidthF(2 / self._scale)
        self._base_pen.setJoinStyle(Qt.PenJoinStyle.MiterJoin)
        self._minor_tick_pen = QPen(current_theme().text_muted)
        self._minor_tick_pen.setWidthF(1 / self._scale)
        self._major_tick_pen = QPen(current_theme().text_muted)
        self._major_tick_pen.setWidthF(0)
        self._ledger_pen = QPen(current_theme().border)
        self._ledger_pen.setWidthF(0)  # 0 = cosmetic pen 1px width
        self._ledger_pen.setStyle(Qt.PenStyle.DotLine)
        self._major_ledger_pen = QPen(current_theme().text_muted)
        self._major_ledger_pen.setWidthF(0)
        self._major_ledger_pen.setStyle(Qt.PenStyle.DashLine)
        self._timeline_pen = QPen(current_theme().wire)
        self._timeline_pen.setWidthF(2 / self._scale)
        self._timeline_pen.setStyle(Qt.PenStyle.DashLine)

        self._make_base()

    def refresh_theme(self) -> None:
        """Refresh axis colors after the application theme changes."""
        colors = current_theme()
        self._base_pen.setColor(colors.text)
        self._minor_tick_pen.setColor(colors.text_muted)
        self._major_tick_pen.setColor(colors.text_muted)
        self._ledger_pen.setColor(colors.border)
        self._major_ledger_pen.setColor(colors.text_muted)
        self._timeline_pen.setColor(colors.wire)
        for index, item in enumerate(self._x_ledger):
            item.setPen(
                self._timeline_pen
                if index == len(self._x_ledger) - 1
                else (
                    self._major_ledger_pen
                    if index % MAJOR_TICK_INTERVAL == 0
                    else self._ledger_pen
                )
            )
        for item in (self._x_axis, self._y_axis, self._x_arrow):
            item.setPen(self._base_pen)
        for index, item in enumerate(self._x_scale):
            item.setPen(
                self._major_tick_pen
                if index % MAJOR_TICK_INTERVAL == 0
                else self._minor_tick_pen
            )
        self._x_arrow.setBrush(colors.text)
        for item in self._x_scale_labels:
            item.setBrush(colors.text)
        self._x_label.setBrush(colors.text)
        for item in self._x_ledger:
            if isinstance(item, TimelineItem):
                item.set_text_color(colors.text)
        self.update()

    def set_tick_label_density(self, pixels_per_time: float) -> None:
        """Show every label when readable; otherwise retain major labels."""
        show_all = pixels_per_time >= MIN_TICK_LABEL_SPACING
        label_scale = 1 / self._scale
        for index, label in enumerate(self._x_scale_labels):
            is_major = index % MAJOR_TICK_INTERVAL == 0
            show_minor = show_all or is_major
            label.setVisible(show_minor)
            self._x_scale[index].setVisible(show_minor)
            ledger = self._x_ledger[index]
            if not isinstance(ledger, TimelineItem):
                ledger.setVisible(show_minor)
            label.setScale(label_scale * (2.0 if is_major and not show_all else 1.0))
            font = label.font()
            font.setBold(is_major and not show_all)
            label.setFont(font)
        self.update()

    def clear(self) -> None:
        """Set all children's parent to None and delete the axes."""
        # TODO: update, needed?
        # self._timeline.setParentItem(None)
        self._event_items = []

    @property
    def width(self) -> int:
        """
        Get or set the current x-axis width.

        Setting the width to a new value will update the axes automatically.
        """
        return self._width

    @property
    def height(self) -> float:
        """
        Get or set the current y-axis height.

        Setting the height to a new value will update the axes automatically.
        """
        return self._height

    @property
    def event_items(self) -> list[QGraphicsItem]:
        """Return a list of objects that receives events."""
        return [self._x_ledger[-1]]

    def _register_event_item(self, item: QGraphicsItem) -> None:
        """Register an object that receives events."""
        self._event_items.append(item)

    def set_height(self, height: float) -> None:
        """
        Set height of y-axis.

        Parameters
        ----------
        height : float >= 0
            New height of y-axis.
        """
        if height < 0:
            raise ValueError(f"'height' greater or equal to 0 expected, got: {height}.")
        if self._height != height:
            self._height = height
            self._update_yaxis()

    def set_width(self, width: int) -> None:
        """
        Set width of x-axis in time units.

        Parameters
        ----------
        width : int >= 0
            New width of x-axis in time units.
        """
        if width < 0:
            raise ValueError(f"'width' greater or equal to 0 expected, got: {width}.")

        delta_width = width - self._width

        if delta_width > 0:
            for _ in range(delta_width):
                self._append_x_tick()
                self._width += 1
        elif delta_width < 0:
            for _ in range(abs(delta_width)):
                self._pop_x_tick()
                self._width -= 1
        self._x_ledger[-1].setX(self._width_indent + self._width)

    def _pop_x_tick(self) -> None:
        # TODO: docstring

        # remove the next to last x_scale, x_scale_labels and x_ledger
        x_scale = self._x_scale.pop(-2)
        x_scale_labels = self._x_scale_labels.pop(-2)
        x_ledger = self._x_ledger.pop(-2)
        x_scale.setParentItem(None)
        x_scale_labels.setParentItem(None)
        x_ledger.setParentItem(None)
        del x_scale
        del x_scale_labels
        del x_ledger

        # move timeline x_scale and x_scale_labels (timeline already moved by event)
        self._x_scale[-1].setX(self._x_scale[-1].x() - 1)
        self._x_scale_labels[-1].setX(self._x_scale_labels[-1].x() - 1)
        self._x_scale_labels[-1].setText(str(len(self._x_scale) - 1))

        # move arrow, x-axis label and decrease x-axis
        self._x_arrow.setX(self._x_arrow.x() - 1)
        self._x_label.setX(self._x_label.x() - 1)
        self._x_axis.setLine(
            0, 0, self._width_indent + self._width - 1 + self._width_padding, 0
        )

    def _append_x_tick(self) -> None:
        # TODO: docstring

        index = len(self._x_scale)
        is_timeline = True
        if index != 0:
            index -= 1
            is_timeline = False

        # make a new x-tick
        # x-axis scale line
        is_major = index % MAJOR_TICK_INTERVAL == 0
        tick_height = 0.07 if is_major else 0.05
        self._x_scale.insert(index, QGraphicsLineItem(0, 0, 0, tick_height))
        self._x_scale[index].setPen(
            self._major_tick_pen if is_major else self._minor_tick_pen
        )
        pos = self.mapToScene(QPointF(self._width_indent + index, 0))
        self._x_scale[index].setPos(pos)
        self.addToGroup(self._x_scale[index])

        # x-axis scale number
        self._x_scale_labels.insert(index, QGraphicsSimpleTextItem(str(index)))
        self._x_scale_labels[index].setBrush(current_theme().text)
        self._x_scale_labels[index].setScale(1 / self._scale)
        x_pos = self._width_indent + index
        x_pos -= (
            self.mapRectFromItem(
                self._x_scale_labels[index],
                self._x_scale_labels[index].boundingRect(),
            ).width()
            / 2
        )
        pos = self.mapToScene(QPointF(x_pos, self._x_label_offset))
        self._x_scale_labels[index].setPos(pos)
        self.addToGroup(self._x_scale_labels[index])

        line_type = TimelineItem if is_timeline else QGraphicsLineItem
        self._x_ledger.insert(
            index,
            line_type(
                0,
                0,
                0,
                -(self._height_indent + self._height + self._height_padding),
            ),
        )
        # x-axis vertical ledger
        if is_timeline:  # last line is a timeline
            self._x_ledger[index].setPen(self._timeline_pen)
            self._x_ledger[index].set_text_scale(1.05 / self._scale)
            self._x_ledger[index].set_text_color(current_theme().text)
            self._register_event_item(self._x_ledger[index])
        else:
            self._x_ledger[index].setPen(
                self._major_ledger_pen if is_major else self._ledger_pen
            )
            self._x_ledger[index].setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        pos = self.mapToScene(QPointF(self._width_indent + index, 0))
        self._x_ledger[index].setPos(pos)
        self.addToGroup(self._x_ledger[index])
        self._x_ledger[index].stackBefore(self._x_axis)

        # expand x-axis and move arrow,x-axis label, last x-scale, last x-scale-label
        if not is_timeline:
            # expand x-axis, move arrow and x-axis label
            self._x_axis.setLine(
                0, 0, self._width_indent + index + 1 + self._width_padding, 0
            )
            self._x_arrow.setX(self._x_arrow.x() + 1)
            self._x_label.setX(self._x_label.x() + 1)
            # move last x-scale and x-scale-label
            self._x_scale_labels[index + 1].setX(
                self._x_scale_labels[index + 1].x() + 1
            )
            self._x_scale_labels[index + 1].setText(str(index + 1))
            self._x_scale[index + 1].setX(self._x_scale[index + 1].x() + 1)

    def _update_yaxis(self) -> None:
        height = self._height_indent + self._height + self._height_padding
        for ledger in self._x_ledger:
            ledger.setLine(0, 0, 0, -height)
        self._y_axis.setLine(
            0,
            0,
            0,
            -(height + 0.05),
        )
        self._y_axis.setPen(self._base_pen)

    def _make_base(self) -> None:
        # x axis
        self._x_axis.setLine(0, 0, self._width_indent + self._width_padding, 0)
        self._x_axis.setPen(self._base_pen)
        self.addToGroup(self._x_axis)

        # x-axis arrow
        arrow_size = 8 / self._scale
        point_0 = QPointF(0, math.sin(math.pi / 6) * arrow_size)
        point_1 = QPointF(arrow_size, 0)
        point_2 = QPointF(0, -math.sin(math.pi / 6) * arrow_size)
        polygon = QPolygonF([point_0, point_1, point_2])
        self._x_arrow.setPolygon(polygon)
        self._x_arrow.setPen(self._base_pen)
        self._x_arrow.setBrush(QBrush(Qt.SolidPattern))
        self._x_arrow.setPos(self._width_indent + self._width_padding, 0)
        self.addToGroup(self._x_arrow)

        # x-axis label
        self._x_label.setText("time")
        self._x_label.setBrush(current_theme().text)
        self._x_label.setScale(1 / self._scale)
        x_pos = self._width_indent + 0 + self._width_padding  # end of x-axis
        x_pos += (
            self.mapRectFromItem(self._x_arrow, self._x_arrow.boundingRect()).width()
            / 2
        )  # + half arrow width
        x_pos -= (
            self.mapRectFromItem(self._x_label, self._x_label.boundingRect()).width()
            / 2
        )  # - center of label
        self._x_label.setPos(x_pos, self._x_label_offset)
        self.addToGroup(self._x_label)

        # x-axis timeline
        self._append_x_tick()
        for _ in range(self._width):
            self._append_x_tick()
        pos = self._x_ledger[-1].pos()
        self._x_ledger[-1].setPos(pos + QPointF(self._width, 0))  # move timeline

        # y-axis
        self._update_yaxis()
        self.addToGroup(self._y_axis)
