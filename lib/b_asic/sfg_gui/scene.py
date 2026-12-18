"""SFG scene interaction and rendering."""

from qtpy.QtCore import QIODevice, QRectF, QSaveFile, Qt
from qtpy.QtGui import QPainter
from qtpy.QtSvg import QSvgGenerator
from qtpy.QtWidgets import QGraphicsScene

from b_asic.gui_utils.theme import current_theme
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
        target = QRectF(0, 0, source.width(), source.height())

        output = QSaveFile(filename)
        if not output.open(QIODevice.WriteOnly):
            raise OSError(output.errorString())
        generator = QSvgGenerator()
        generator.setOutputDevice(output)
        generator.setResolution(self.window.logicalDpiX())
        generator.setSize(source.size())
        generator.setViewBox(target)
        painter = QPainter()
        if not painter.begin(generator):
            raise OSError("Could not start SVG painter")
        try:
            if preview is not None:
                preview.hide()
            painter.fillRect(target, current_theme().canvas)
            self.render(painter, target, QRectF(source))
        finally:
            painter.end()
            if preview is not None:
                preview.show()
        if not output.commit():
            raise OSError(output.errorString())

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
