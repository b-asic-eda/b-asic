"""I/O-latency table for the Scheduling GUI."""

from collections.abc import Mapping

from natsort import natsorted
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QAbstractItemView,
    QAbstractScrollArea,
    QHeaderView,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from b_asic.graph_component import GraphID


class IOLatencyWindow(QWidget):
    """Display the calculated latency between input/output pairs."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._table = QTableWidget(self)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._table.setSizeAdjustPolicy(
            QAbstractScrollArea.SizeAdjustPolicy.AdjustToContentsOnFirstShow
        )
        self._table.setAlternatingRowColors(True)
        self._table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )

        layout = QVBoxLayout(self)
        layout.addWidget(self._table)

    def refresh(self, schedule) -> None:
        """Show the current schedule's I/O latencies and operation names."""
        names = {
            operation.graph_id: operation.name
            for operation in schedule.sfg.operations
            if operation.name
        }
        self.set_io_latency(schedule.get_io_latency(), names)

    @property
    def table(self) -> QTableWidget:
        """The table containing the I/O-latency values."""
        return self._table

    def set_io_latency(
        self,
        io_latency: Mapping[GraphID, Mapping[GraphID, int]],
        names: Mapping[GraphID, str] | None = None,
    ) -> None:
        """Replace the table contents with *io_latency*."""
        names = names or {}

        def label(graph_id: GraphID) -> str:
            return names.get(graph_id) or str(graph_id)

        input_ids = natsorted(natsorted(io_latency), key=label)
        output_ids = natsorted(
            natsorted(
                dict.fromkeys(
                    output_id
                    for output_latencies in io_latency.values()
                    for output_id in output_latencies
                )
            ),
            key=label,
        )

        self._table.clear()
        self._table.clearSpans()
        self._table.setColumnCount(max(len(output_ids), 1))
        self._table.setHorizontalHeaderLabels(list(map(label, output_ids)))

        if not input_ids or not output_ids:
            self._table.setRowCount(1)
            self._table.setVerticalHeaderLabels([""])
            self._table.setSpan(0, 0, 1, self._table.columnCount())
            self._table.setItem(0, 0, QTableWidgetItem("No input/output paths"))
            return

        self._table.setRowCount(len(input_ids))
        self._table.setVerticalHeaderLabels(list(map(label, input_ids)))
        for row, input_id in enumerate(input_ids):
            for column, output_id in enumerate(output_ids):
                latency = io_latency[input_id].get(output_id, "-")
                latency_item = QTableWidgetItem(str(latency))
                latency_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self._table.setItem(row, column, latency_item)

        self._table.resizeRowsToContents()
