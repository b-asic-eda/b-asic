"""MPLWindow is a dialog that provides an Axes for plotting in."""

from matplotlib.axes import Axes
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from numpy import ndarray
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QDialog, QVBoxLayout, QWidget

from b_asic._preferences import _with_default_plot_font


class MPLWidget(QWidget):
    """Embeddable Matplotlib canvas and navigation toolbar."""

    @_with_default_plot_font
    def __init__(self, subplots: tuple[int, int] = (1, 1)) -> None:
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._plot_fig = Figure(figsize=(5, 4), layout="constrained")
        self._plot_axes = self._plot_fig.subplots(*subplots)

        self._plot_canvas = FigureCanvas(self._plot_fig)
        self._toolbar = NavigationToolbar(self._plot_canvas, self)

        layout.addWidget(self._toolbar)
        layout.addWidget(self._plot_canvas)

    @property
    def axes(self) -> Axes | ndarray:
        return self._plot_axes

    def redraw(self) -> None:
        self._plot_canvas.draw()


class MPLWindow(QDialog):
    """Standalone dialog exposing the same plot axes as an embedded canvas."""

    def __init__(
        self, title: str = "B-ASIC", subplots: tuple[int, int] = (1, 1)
    ) -> None:
        super().__init__()
        self.setWindowFlags(
            Qt.WindowTitleHint
            | Qt.WindowCloseButtonHint
            | Qt.WindowMinimizeButtonHint
            | Qt.WindowMaximizeButtonHint
        )
        self.setWindowTitle(title)
        self._plot = MPLWidget(subplots)
        QVBoxLayout(self).addWidget(self._plot)

    @property
    def axes(self) -> Axes | ndarray:
        return self._plot.axes

    def redraw(self) -> None:
        self._plot.redraw()
