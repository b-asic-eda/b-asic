"""SFG scene interaction and rendering."""

from qtpy.QtCore import QRectF, Qt
from qtpy.QtWidgets import QGraphicsScene

from b_asic.gui_utils.svg import export_scene_svg
from b_asic.sfg_gui._preferences import GRID


class ConnectionScene(QGraphicsScene):
    def __init__(self, window, parent=None) -> None:
        super().__init__(parent)
        self.window = window

    def export_svg(self, filename: str) -> None:
        """Render visible graph items without the view's grid or pending wire."""
        preview = self.window._connection_preview
        bounds = QRectF()
        for item in self.items():
            if item is not preview and item.isVisible() and item.effectiveOpacity():
                bounds = bounds.united(item.sceneBoundingRect())
        source = bounds.adjusted(-GRID, -GRID, GRID, GRID).toAlignedRect()
        try:
            if preview is not None:
                preview.hide()
            export_scene_svg(self, filename, QRectF(source), self.window.logicalDpiX())
        finally:
            if preview is not None:
                preview.show()

    def mouseMoveEvent(self, event) -> None:
        self.window._preview_connection(event.scenePos())
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event) -> None:
        if self.window._starting_port is not None and event.button() == Qt.RightButton:
            self.window._cancel_connection()
            event.accept()
            return
        super().mousePressEvent(event)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Escape:
            self.window._cancel_connection()
            event.accept()
            return
        super().keyPressEvent(event)
