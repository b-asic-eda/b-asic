"""SVG export for Qt graphics scenes."""

from qtpy.QtCore import QIODevice, QRectF, QSaveFile
from qtpy.QtGui import QPainter
from qtpy.QtSvg import QSvgGenerator
from qtpy.QtWidgets import QGraphicsScene

from b_asic.gui_utils.theme import current_theme


def export_scene_svg(
    scene: QGraphicsScene,
    filename: str,
    source: QRectF,
    dpi: int,
    *,
    scale: float = 1.0,
) -> None:
    """Write a scene region atomically, at *scale* pixels per scene unit."""
    target = QRectF(0, 0, source.width() * scale, source.height() * scale)
    output = QSaveFile(filename)
    if not output.open(QIODevice.WriteOnly):
        raise OSError(output.errorString())
    generator = QSvgGenerator()
    generator.setOutputDevice(output)
    generator.setResolution(dpi)
    generator.setSize(target.toAlignedRect().size())
    generator.setViewBox(target)
    painter = QPainter()
    if not painter.begin(generator):
        raise OSError("Could not start SVG painter")
    try:
        painter.fillRect(target, current_theme().canvas)
        scene.render(painter, target, source)
    finally:
        painter.end()
    if not output.commit():
        raise OSError(output.errorString())
