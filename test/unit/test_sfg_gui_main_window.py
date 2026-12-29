"""SFG editor selection, simulation, and precedence graph actions."""

import gc
import weakref
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from graphviz import Digraph

pytest.importorskip("qtpy.QtWidgets", exc_type=ImportError)

from qtpy.QtCore import QEvent, QPointF, QRectF, QSettings, Qt, QThread
from qtpy.QtGui import QImage, QPainter
from qtpy.QtSvg import QSvgRenderer
from qtpy.QtWidgets import QDialog, QPushButton

from b_asic.data_type import NumRepresentation
from b_asic.port import InputPort, OutputPort
from b_asic.quantization import OverflowMode, QuantizationMode
from b_asic.sfg import SFG
from b_asic.sfg_gui import main_window
from b_asic.sfg_gui.main_window import SFGMainWindow
from b_asic.sfg_gui.simulation_worker import SimulationWorker
from b_asic.special_operations import Input
from b_asic.special_operations import Output as SFGOutput


@pytest.fixture
def sfg_window(qtbot, monkeypatch, tmp_path):
    settings = QSettings(str(tmp_path / "sfg.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(main_window, "QSettings", lambda: settings)
    widget = SFGMainWindow()
    qtbot.addWidget(widget)
    return widget


@pytest.fixture
def loaded_sfg_window(sfg_window, sfg_two_tap_fir):
    sfg_window._load_sfg(sfg_two_tap_fir)
    return sfg_window


def test_deleting_editor_releases_routing_engine(qapp, sfg_two_tap_fir):
    window = SFGMainWindow()
    window._load_sfg(sfg_two_tap_fir)
    engine = weakref.ref(window._native.engine)
    window.simulate_sfg()
    window._simulation_dialog.reject()
    window._simulation_dialog.deleteLater()
    window.close()
    window.deleteLater()
    del window
    qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    gc.collect()

    assert engine() is None


@pytest.mark.parametrize(
    ("action", "title"), [("save_as", "Save SFG"), ("export_python", "Export Python")]
)
def test_save_selection_releases_routing_engine(
    qapp, sfg_two_tap_fir, monkeypatch, tmp_path, action, title
):
    window = SFGMainWindow()
    window._load_sfg(sfg_two_tap_fir)
    source = Input()
    graph = SFG([source], [SFGOutput(source)], name="second")
    window._load_sfg(graph)
    window._checkpoint_paths[graph] = tmp_path / "second.bsfg"
    engine = weakref.ref(window._native.engine)
    dialogs = []

    def cancel_save(parent, caption, filename, file_filter):
        dialogs.append(caption)
        return "", ""

    monkeypatch.setattr(main_window.QFileDialog, "getSaveFileName", cancel_save)
    getattr(window._ui, action).trigger()
    window.sfg_widget._sfg_combo_box.setCurrentText(graph.name)
    window.sfg_widget._ok_button.click()
    assert dialogs == [title]
    window.sfg_widget.deleteLater()
    window.close()
    window.deleteLater()
    del window
    qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    gc.collect()

    assert engine() is None


@pytest.mark.parametrize("with_saved_positions", [False, True])
def test_loading_sfg_zooms_to_fit_after_window_is_shown(
    sfg_window, sfg_two_tap_fir, monkeypatch, qtbot, with_saved_positions
):
    zoom_calls = []
    monkeypatch.setattr(sfg_window, "_zoom_to_fit", lambda: zoom_calls.append(True))
    positions = (
        {
            operation.graph_id: (index * 500, index * 300)
            for index, operation in enumerate(sfg_two_tap_fir.split())
        }
        if with_saved_positions
        else None
    )

    sfg_window._load_sfg(sfg_two_tap_fir, positions)
    zoom_calls.clear()

    sfg_window.show()
    qtbot.waitUntil(lambda: zoom_calls == [True])
    assert zoom_calls == [True]
    if positions is not None:
        for operation, button in sfg_window._drag_buttons.items():
            proxy = sfg_window._drag_operation_scenes[button]
            assert (proxy.scenePos().x(), proxy.scenePos().y()) == positions[
                operation.graph_id
            ]


def test_start_editor_opens_maximized(monkeypatch):
    events = []

    class Application:
        @staticmethod
        def exec_():
            events.append("exec")

    class ApplicationType:
        @staticmethod
        def instance():
            return Application

    class Window:
        def __init__(self):
            self._sfg_dict = {}

        @staticmethod
        def showMaximized():
            events.append("show")

        @staticmethod
        def _load_sfg(sfg):
            events.append(("load", sfg))

    monkeypatch.setattr(main_window, "QApplication", ApplicationType)
    monkeypatch.setattr(main_window, "SFGMainWindow", Window)

    sfg = object()
    assert main_window.start_editor(sfg) == {}
    assert events == ["show", ("load", sfg), "exec"]


def _assert_selected(widget, selected):
    assert set(widget._pressed_operations) == set(selected)
    assert len(widget._pressed_operations) == len(selected)
    for button in widget._drag_buttons.values():
        assert button.pressed == (button in selected)


@pytest.mark.parametrize(
    ("action_name", "message"),
    [
        ("select_all", "No operations to select"),
        ("unselect_all", "No operations to unselect"),
        ("export_svg", "No operations to export"),
        ("actionSimulateSFG", "No SFG to simulate"),
        ("actionShowPC", "No SFG to show"),
    ],
)
def test_actions_without_operations(sfg_window, action_name, message):
    getattr(sfg_window._ui, action_name).trigger()

    assert sfg_window._statusbar.currentMessage() == message
    assert not sfg_window._pressed_operations
    assert not sfg_window._plot
    assert not hasattr(sfg_window, "_simulation_dialog")
    assert not hasattr(sfg_window, "_precedence_graph_dialog")


def test_export_svg_renders_whole_canvas(sfg_window, monkeypatch, tmp_path):
    source = Input(name="Left")
    destination = SFGOutput(name="Right")
    sfg_window.add_operation(source, position=(-900, -100))
    sfg_window.add_operation(destination, position=(900, -100))
    port = sfg_window._drag_buttons[source].port_list[0]
    sfg_window._connect_button(port, sfg_window._drag_buttons[destination].port_list[0])
    sfg_window._graphics_view.scale(3, 3)
    sfg_window._grid_action.setChecked(True)
    sfg_window._port_clicked(port)
    sfg_window._preview_connection(QPointF(5000, 5000))
    monkeypatch.setattr(
        main_window.QFileDialog,
        "getSaveFileName",
        lambda *_: (str(tmp_path / "drawing"), "*.svg"),
    )

    action = sfg_window._ui.export_svg
    assert action in sfg_window._ui.file_menu.actions()
    action.trigger()

    path = tmp_path / "drawing.svg"
    renderer = QSvgRenderer(str(path))
    assert renderer.isValid()
    assert 1800 < renderer.viewBox().width() < 2500
    svg = ET.parse(path).getroot()
    labels = "".join(svg.itertext())
    assert "Left" in labels
    assert "Right" in labels
    # Only the connecting wire crosses the middle of the drawing.
    image = QImage(renderer.viewBox().size(), QImage.Format_ARGB32)
    painter = QPainter(image)
    renderer.render(painter)
    painter.end()
    middle = image.width() // 2
    assert any(
        image.pixel(middle, y) != image.pixel(middle, 0) for y in range(image.height())
    )
    assert sfg_window._connection_preview.isVisible()
    assert sfg_window._graphics_view.transform().m11() == 3
    assert str(path) in sfg_window._statusbar.currentMessage()


def test_export_svg_respects_hidden_labels(sfg_window, monkeypatch, tmp_path):
    source = Input(name="InputLabel")
    graph = SFG([source], [SFGOutput(source)], name="GraphLabel")
    sfg_window.add_operation(graph)
    sfg_window._check_show_names.trigger()
    sfg_window._check_show_port_names.trigger()
    path = tmp_path / "drawing.SVG"
    monkeypatch.setattr(
        main_window.QFileDialog, "getSaveFileName", lambda *_: (str(path), "*.svg")
    )
    sfg_window._ui.export_svg.trigger()
    svg = ET.parse(path).getroot()
    labels = "".join(svg.itertext())
    assert "GraphLabel" not in labels
    assert "InputLabel" not in labels
    assert svg.find(".//{*}path") is not None


def test_export_svg_cancelled(loaded_sfg_window, monkeypatch):
    monkeypatch.setattr(main_window.QFileDialog, "getSaveFileName", lambda *_: ("", ""))
    loaded_sfg_window.update_statusbar("Ready")
    loaded_sfg_window._ui.export_svg.trigger()
    assert loaded_sfg_window._statusbar.currentMessage() == "Ready"


def test_export_svg_write_failure(loaded_sfg_window, monkeypatch, tmp_path):
    path = tmp_path / "missing" / "drawing.svg"
    monkeypatch.setattr(
        main_window.QFileDialog, "getSaveFileName", lambda *_: (str(path), "*.svg")
    )
    loaded_sfg_window._ui.export_svg.trigger()
    assert not path.exists()
    assert "Failed to export SVG" in loaded_sfg_window._statusbar.currentMessage()


def test_click_selects_operation_and_replaces_previous_selection(
    loaded_sfg_window, qtbot
):
    widget = loaded_sfg_window
    first, second, *_ = widget._drag_buttons.values()
    _assert_selected(widget, [])

    qtbot.mouseClick(first, Qt.MouseButton.LeftButton)
    _assert_selected(widget, [first])

    qtbot.mouseClick(first, Qt.MouseButton.LeftButton)
    _assert_selected(widget, [first])

    qtbot.mouseClick(second, Qt.MouseButton.LeftButton)
    _assert_selected(widget, [second])


def test_control_click_selects_and_unselects_individual_operations(
    loaded_sfg_window, qtbot
):
    widget = loaded_sfg_window
    first, second, *_ = widget._drag_buttons.values()

    for button, selected in (
        (first, [first]),
        (second, [first, second]),
        (first, [second]),
        (second, []),
    ):
        qtbot.mouseClick(
            button, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ControlModifier
        )
        _assert_selected(widget, selected)


def test_nested_sfg_can_be_expanded_and_closed(sfg_window, sfg_two_tap_fir, qtbot):
    sfg_window._insert_generated_sfg(sfg_two_tap_fir)
    button = sfg_window._drag_buttons[sfg_two_tap_fir]
    assert not button.findChild(QPushButton, "expandSfgButton")

    qtbot.mouseDClick(button, Qt.MouseButton.LeftButton)
    expanded = sfg_window._expanded_sfg_windows[button]
    assert expanded.isVisible()
    assert {op.graph_id for op in expanded._drag_buttons} == {
        op.graph_id for op in sfg_two_tap_fir.split()
    }

    expanded.close()
    assert not expanded.isVisible()

    assert button.operation.input_count == sfg_two_tap_fir.input_count
    assert button.operation.output_count == sfg_two_tap_fir.output_count


def test_nested_sfg_port_names_fit_flip_and_toggle(sfg_window):
    source = Input(name="a_very_long_input_name")
    graph = SFG([source], [SFGOutput(source, name="result"), SFGOutput(source)])
    sfg_window.add_operation(graph)
    button = sfg_window._drag_buttons[graph]
    inputs = [p for p in button.port_list if isinstance(p.port, InputPort)]
    outputs = [p for p in button.port_list if isinstance(p.port, OutputPort)]
    assert [p.name_label.text() for p in inputs + outputs] == [
        "a_very_long_input_name",
        "result",
        "",
    ]
    assert "Input 0 (a_very_long_input_name)" in inputs[0].toolTip()
    assert "Output 1:" in outputs[1].toolTip()
    proxy = button.graphicsProxyWidget()
    symbol_rect = button._symbol.mapRectToItem(proxy, button._symbol.boundingRect())

    for flipped in (False, True):
        if flipped:
            button.flip_horizontal()
        for port in (inputs[0], outputs[0]):
            rect = port.name_label.mapRectToItem(proxy, port.name_label.boundingRect())
            assert proxy.boundingRect().contains(rect)
            assert not rect.intersects(symbol_rect)
            assert (rect.center().x() < symbol_rect.center().x()) == (
                isinstance(port.port, InputPort) != flipped
            )

    def render_label():
        bounds = inputs[0].name_label.sceneBoundingRect()
        image = QImage(
            int(bounds.width()) + 2, int(bounds.height()) + 2, QImage.Format_ARGB32
        )
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        sfg_window._scene.render(
            painter, QRectF(image.rect()), bounds.adjusted(-1, -1, 1, 1)
        )
        painter.end()
        return image

    before = render_label()
    old_size = button.size()
    sfg_window._check_show_port_names.setChecked(False)
    assert not inputs[0].name_label.isVisible()
    assert render_label() != before
    assert button.size() == old_size
    sfg_window.add_operation(SFG([source], [SFGOutput(source, name="another")]))
    new_button = list(sfg_window._drag_buttons.values())[-1]
    assert not new_button.port_list[0].name_label.isVisible()
    sfg_window._check_show_port_names.setChecked(True)
    assert inputs[0].name_label.isVisible()
    assert new_button.port_list[0].name_label.isVisible()
    assert not outputs[1].name_label.isVisible()


def test_expanded_sfg_port_rename_updates_label_and_size(sfg_window, qtbot):
    source = Input(name="x")
    graph = SFG([source], [SFGOutput(source, name="y")])
    sfg_window.add_operation(graph)
    button = sfg_window._drag_buttons[graph]
    outside = Input()
    sfg_window.add_operation(outside, position=(-300, 72))
    sfg_window._connect_button(
        sfg_window._drag_buttons[outside].port_list[0], button.port_list[0]
    )
    arrow = next(iter(sfg_window._arrow_ports))
    initial_width = button.width()
    qtbot.mouseDClick(button, Qt.MouseButton.LeftButton)
    expanded = sfg_window._expanded_sfg_windows[button]
    input_button = next(
        child
        for child in expanded._drag_buttons.values()
        if isinstance(child.operation, Input)
    )
    input_button.show_properties_window()
    properties = input_button._properties_window
    properties._edit_name.setText("renamed_to_a_much_longer_input")
    properties.save_properties()
    port = button.port_list[0]
    assert port.name_label.text() == "renamed_to_a_much_longer_input"
    assert "renamed_to_a_much_longer_input" in port.toolTip()
    assert button.width() > initial_width
    assert arrow.destination_port_button is port
    assert arrow.signal.destination is port.port
    assert arrow.path().currentPosition() == port.anchor()


def test_multiline_sfg_port_names_fit_without_overlap(sfg_window):
    source = Input(name="first\nsecond\nthird\nfourth")
    other = Input(name="other")
    graph = SFG([source, other], [SFGOutput(source)])
    sfg_window.add_operation(graph)
    button = sfg_window._drag_buttons[graph]
    proxy = button.graphicsProxyWidget()
    labels = [
        port.name_label.mapRectToItem(proxy, port.name_label.boundingRect())
        for port in button.port_list[:2]
    ]
    assert all(proxy.boundingRect().contains(rect) for rect in labels)
    assert not labels[0].intersects(labels[1])


def test_expanded_sfg_retains_removed_operation_after_reopen(
    sfg_window, sfg_two_tap_fir, qtbot
):
    sfg_window._insert_generated_sfg(sfg_two_tap_fir)
    button = sfg_window._drag_buttons[sfg_two_tap_fir]
    qtbot.mouseDClick(button, Qt.MouseButton.LeftButton)
    expanded = sfg_window._expanded_sfg_windows[button]

    removed = next(iter(expanded._drag_buttons.values()))
    removed.remove()
    expanded.close()
    qtbot.mouseDClick(button, Qt.MouseButton.LeftButton)
    assert sfg_window._expanded_sfg_windows[button] is expanded
    assert expanded.isVisible()
    assert removed.operation not in expanded._drag_buttons
    qtbot.mouseDClick(button, Qt.MouseButton.LeftButton)
    assert not expanded.isVisible()


def test_expanded_io_immediately_updates_collapsed_ports(
    sfg_window, sfg_two_inputs_two_outputs, qtbot
):
    sfg = sfg_two_inputs_two_outputs
    sfg_window._insert_generated_sfg(sfg)
    button = sfg_window._drag_buttons[sfg]
    qtbot.mouseDClick(button, Qt.MouseButton.LeftButton)
    expanded = sfg_window._expanded_sfg_windows[button]

    input_button = next(
        child
        for child in expanded._drag_buttons.values()
        if isinstance(child.operation, Input)
    )
    input_button.remove()
    assert button.operation.input_count == 1
    assert button.operation.output_count == 2
    assert (
        len([port for port in button.port_list if isinstance(port.port, InputPort)])
        == 1
    )
    assert (
        len([port for port in button.port_list if isinstance(port.port, OutputPort)])
        == 2
    )

    expanded.add_operation(Input())
    qtbot.wait(10)
    assert button.operation.input_count == 2
    assert (
        len([port for port in button.port_list if isinstance(port.port, InputPort)])
        == 2
    )
    input_ports = [
        port for port in button.port_list if isinstance(port.port, InputPort)
    ]
    assert len({(port.x(), port.y()) for port in input_ports}) == 2
    assert all(port.scene() is sfg_window._scene for port in input_ports)

    expanded.add_operation(Input())
    expanded.add_operation(Input())
    expanded.add_operation(SFGOutput())
    qtbot.wait(10)
    assert button.operation.input_count == 4
    assert button.operation.output_count == 3
    assert (
        len([port for port in button.port_list if isinstance(port.port, InputPort)])
        == 4
    )
    assert (
        len([port for port in button.port_list if isinstance(port.port, OutputPort)])
        == 3
    )
    expanded.close()
    assert button.operation.input_count == 4
    assert (
        len([port for port in button.port_list if isinstance(port.port, InputPort)])
        == 4
    )


def test_scene_selection_updates_selected_operations(loaded_sfg_window):
    widget = loaded_sfg_window
    first, second, *_ = widget._drag_buttons.values()

    first.graphicsProxyWidget().setSelected(True)
    _assert_selected(widget, [first])
    second.graphicsProxyWidget().setSelected(True)
    _assert_selected(widget, [first, second])
    first.graphicsProxyWidget().setSelected(False)
    _assert_selected(widget, [second])
    widget._scene.clearSelection()
    _assert_selected(widget, [])


@pytest.mark.parametrize("initial_count", [0, 1, None], ids=["none", "one", "all"])
def test_select_all_action(loaded_sfg_window, qtbot, initial_count):
    widget = loaded_sfg_window
    buttons = list(widget._drag_buttons.values())
    for button in buttons[:initial_count]:
        qtbot.mouseClick(
            button, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ControlModifier
        )

    for _ in range(2):
        widget._ui.select_all.trigger()
        _assert_selected(widget, buttons)
        assert widget._statusbar.currentMessage() == "Selected all operations"


@pytest.mark.parametrize("initial_count", [0, 1, None], ids=["none", "one", "all"])
def test_unselect_all_action(loaded_sfg_window, qtbot, initial_count):
    widget = loaded_sfg_window
    buttons = list(widget._drag_buttons.values())
    for button in buttons[:initial_count]:
        qtbot.mouseClick(
            button, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ControlModifier
        )

    for _ in range(2):
        widget._ui.unselect_all.trigger()
        _assert_selected(widget, [])
        assert widget._statusbar.currentMessage() == "Unselected all operations"


def test_simulation_plot_runs_on_gui_thread(loaded_sfg_window, qtbot, monkeypatch):
    from b_asic.signal_generator import Impulse

    widget = loaded_sfg_window
    sfg = widget._sfg_dict["twotapfir"]
    plot_calls = []

    class Plot:
        def __init__(self, sim_result, sfg):
            plot_calls.append(("create", QThread.currentThread()))

        def show(self):
            plot_calls.append(("show", QThread.currentThread()))

    # Record the thread without creating a QWidget there, so regressions fail
    # with an assertion instead of aborting the macOS test process.
    monkeypatch.setattr(main_window, "PlotWindow", Plot)
    worker = SimulationWorker(
        sfg,
        {"input_values": [Impulse()], "iteration_count": 5, "all_results": True},
    )
    thread = QThread()
    worker.moveToThread(thread)
    thread.started.connect(worker.start_simulation)
    worker.finished.connect(widget._show_plot_window)
    worker.finished.connect(thread.quit)
    worker.finished.connect(worker.deleteLater)

    try:
        with qtbot.waitSignal(thread.finished, timeout=10000):
            thread.start()
        qtbot.waitUntil(lambda: len(plot_calls) == 2)
        assert plot_calls == [("create", widget.thread()), ("show", widget.thread())]
    finally:
        thread.quit()
        assert thread.wait(10000), "Simulation thread did not stop"


@pytest.mark.parametrize("show_plot", [False, True])
@pytest.mark.parametrize("all_results", [False, True])
def test_simulate_sfg_and_display_results(
    loaded_sfg_window, qtbot, monkeypatch, show_plot, all_results
):
    widget = loaded_sfg_window
    sfg = widget._sfg_dict["twotapfir"]
    widget._ui.actionSimulateSFG.trigger()
    dialog = widget._simulation_dialog
    qtbot.addWidget(dialog)
    assert dialog.isVisible()
    assert dialog.windowTitle() == "Simulate SFG"
    assert set(dialog._input_fields) == {sfg}

    fields = dialog._input_fields[sfg]
    assert fields["iteration_count"].value() == 100
    assert fields["show_plot"].isChecked()
    assert fields["all_results"].isChecked()
    fields["iteration_count"].setValue(5)
    fields["show_plot"].setChecked(show_plot)
    fields["all_results"].setChecked(all_results)
    fields["input_grid"].itemAtPosition(0, 1).widget().setCurrentText("Impulse")

    # Connect before starting the real worker so even fast simulations are captured.
    simulations = []

    def create_worker(sfg, properties):
        worker = SimulationWorker(sfg, properties)
        worker.finished.connect(simulations.append)
        return worker

    monkeypatch.setattr(main_window, "SimulationWorker", create_worker)
    thread = QThread()
    thread_destroyed = []
    thread.destroyed.connect(lambda: thread_destroyed.append(True))
    monkeypatch.setattr(main_window, "QThread", lambda: thread)

    try:
        with qtbot.waitSignal(thread.finished, timeout=10000):
            qtbot.mouseClick(dialog._simulate_btn, Qt.MouseButton.LeftButton)
        qtbot.waitUntil(lambda: len(simulations) == 1)

        assert not dialog.isVisible()
        assert dialog.result() == QDialog.DialogCode.Accepted
        properties = dialog.properties[sfg]
        assert properties["iteration_count"] == 5
        assert properties["show_plot"] == show_plot
        assert properties["all_results"] == (show_plot or all_results)
        simulation = simulations[0]
        assert simulation.sfg.name == "twotapfir"
        assert simulation.iteration == 5

        if show_plot or all_results:
            np.testing.assert_array_equal(
                simulation.results["out0"], [0.5, 0.5, 0, 0, 0]
            )

            assert len(simulation.results) == len(widget._drag_buttons)
            assert all(len(values) == 5 for values in simulation.results.values())
        else:
            assert not simulation.results

        if show_plot:
            qtbot.waitUntil(lambda: simulation in widget._plot)
            plot = widget._plot[simulation]
            assert plot.isVisible()
            assert plot.windowTitle() == "Simulation results: twotapfir"
            assert plot._checklist.count() == len(simulation.results)
            output = simulation.sfg.output_operations[0]
            output_label = (
                f"{output.name} ({output.graph_id})" if output.name else output.graph_id
            )
            line = plot._lines[output_label]["time"].markerline
            assert plot._lines[output_label]["time"].get_label() == output_label
            np.testing.assert_array_equal(line.get_xdata(), np.arange(5))
            np.testing.assert_array_equal(line.get_ydata(), [0.5, 0.5, 0, 0, 0])
        else:
            assert not widget._plot
    finally:
        if not thread_destroyed:
            thread.quit()
            assert thread.wait(10000), "Simulation thread did not stop"
        for plot in widget._plot.values():
            qtbot.addWidget(plot)


@pytest.mark.parametrize(
    "graph_order", [(0,), (0, 1, 2), (2, 1, 0)], ids=["no-input", "forward", "reverse"]
)
def test_simulation_dialog_inputs_per_sfg(
    sfg_window, qtbot, sfg_two_tap_fir, sfg_two_inputs_two_outputs, graph_order
):
    from b_asic import SFG, Constant, Output
    from b_asic.sfg_gui.simulate_sfg_window import SimulateSFGWindow

    graphs = [
        SFG([], [Output(Constant(7))]),
        sfg_two_tap_fir,
        sfg_two_inputs_two_outputs,
    ]
    dialog = SimulateSFGWindow(sfg_window)
    qtbot.addWidget(dialog)
    for index in graph_order:
        dialog.add_sfg_to_dialog(graphs[index])
        dialog._input_fields[graphs[index]]["iteration_count"].setValue(3)

    if 1 in graph_order:
        grid = dialog._input_fields[graphs[1]]["input_grid"]
        grid.itemAtPosition(0, 1).widget().setCurrentText("Impulse")
    if 2 in graph_order:
        grid = dialog._input_fields[graphs[2]]["input_grid"]
        grid.itemAtPosition(0, 1).widget().setCurrentText("Impulse")
        grid.itemAtPosition(1, 1).widget().setCurrentText("Step")

    with qtbot.waitSignal(dialog.simulate):
        qtbot.mouseClick(dialog._simulate_btn, Qt.MouseButton.LeftButton)

    expected = ([7, 7, 7], [0.5, 0.5, 0], [2, 1, 1])
    for index in graph_order:
        graph = graphs[index]
        properties = dialog.properties[graph]
        assert len(properties["input_values"]) == graph.input_count
        worker = SimulationWorker(graph, properties)
        with qtbot.waitSignal(worker.finished) as signal:
            worker.start_simulation()
        np.testing.assert_array_equal(signal.args[0].results["out0"], expected[index])


@pytest.mark.parametrize(
    ("num_repr", "word_lengths", "is_complex"),
    [
        (NumRepresentation.FIXED_POINT, (1, 4), False),
        (NumRepresentation.FLOATING_POINT, (4, 8), True),
    ],
)
def test_simulation_dialog_configures_finite_word_length(
    sfg_window, qtbot, num_repr, word_lengths, is_complex
):
    from b_asic import SFG, Constant, Input, Output
    from b_asic.sfg_gui.simulate_sfg_window import SimulateSFGWindow

    if is_complex:
        source = Input()
        graph = SFG([source], [Output(source)])
    else:
        graph = SFG([], [Output(Constant(0.3))])
    dialog = SimulateSFGWindow(sfg_window)
    qtbot.addWidget(dialog)
    dialog.add_sfg_to_dialog(graph)
    fields = dialog._input_fields[graph]

    fields["data_type"].setCurrentIndex(fields["data_type"].findData(num_repr))
    fields["word_length_1"].setValue(word_lengths[0])
    fields["word_length_2"].setValue(word_lengths[1])
    fields["is_complex"].setChecked(is_complex)
    if num_repr is NumRepresentation.FIXED_POINT:
        fields["quantization"].setCurrentIndex(
            fields["quantization"].findData(QuantizationMode.ROUNDING)
        )
        fields["overflow"].setCurrentIndex(
            fields["overflow"].findData(OverflowMode.SATURATION)
        )

    with qtbot.waitSignal(dialog.simulate):
        qtbot.mouseClick(dialog._simulate_btn, Qt.MouseButton.LeftButton)

    data_type = dialog.properties[graph]["data_type"]
    assert data_type.num_repr is num_repr
    assert data_type.wl == word_lengths
    assert data_type.is_complex is is_complex
    if num_repr is NumRepresentation.FIXED_POINT:
        assert data_type.quantization_mode is QuantizationMode.ROUNDING
        assert data_type.overflow_mode is OverflowMode.SATURATION

    worker = SimulationWorker(graph, dialog.properties[graph])
    with qtbot.waitSignal(worker.finished) as signal:
        worker.start_simulation()
    simulation = signal.args[0]
    assert simulation._data_type is data_type
    assert len(simulation.results["out0"]) == 100


@pytest.mark.parametrize(
    "num_repr",
    [NumRepresentation.FIXED_POINT, NumRepresentation.FLOATING_POINT],
)
def test_simulation_results_support_constant_input_with_real_data_type(
    sfg_window, qtbot, num_repr
):
    from b_asic import SFG, Input, Output
    from b_asic.sfg_gui.simulate_sfg_window import SimulateSFGWindow

    source = Input()
    graph = SFG([source], [Output(source)])
    dialog = SimulateSFGWindow(sfg_window)
    qtbot.addWidget(dialog)
    dialog.add_sfg_to_dialog(graph)
    fields = dialog._input_fields[graph]
    fields["data_type"].setCurrentIndex(fields["data_type"].findData(num_repr))

    with qtbot.waitSignal(dialog.simulate):
        qtbot.mouseClick(dialog._simulate_btn, Qt.MouseButton.LeftButton)

    worker = SimulationWorker(graph, dialog.properties[graph])
    with qtbot.waitSignal(worker.finished) as signal:
        worker.start_simulation()

    results = signal.args[0].results
    constant = dialog.properties[graph]["input_values"][0](0)
    assert constant == 1.0
    assert isinstance(constant, float)
    assert len(results["out0"]) == 100
    expected = -1.0 if num_repr is NumRepresentation.FIXED_POINT else 1.0
    np.testing.assert_allclose(complex(results["out0"][0]), expected, atol=2**-10)


def test_cancel_simulation(loaded_sfg_window, qtbot):
    widget = loaded_sfg_window
    widget._ui.actionSimulateSFG.trigger()
    dialog = widget._simulation_dialog
    qtbot.addWidget(dialog)

    with qtbot.waitSignal(dialog.rejected):
        dialog.reject()

    assert not dialog.isVisible()
    assert not dialog.properties
    assert not hasattr(widget, "_thread")
    assert not widget._plot


def test_show_precedence_graph_with_one_sfg(loaded_sfg_window, qtbot, monkeypatch):
    widget = loaded_sfg_window
    graphs = []
    monkeypatch.setattr(Digraph, "view", lambda graph: graphs.append(graph.source))
    widget._ui.actionShowPC.trigger()
    dialog = widget._precedence_graph_dialog
    qtbot.addWidget(dialog)

    assert dialog.isVisible()
    assert dialog.windowTitle() == "Show precedence graph"
    assert len(dialog._check_box_dict) == 1
    check_box, name = next(iter(dialog._check_box_dict.items()))
    assert name == "twotapfir"
    assert check_box.isChecked()

    with qtbot.waitSignal(dialog.pc):
        qtbot.mouseClick(
            dialog._show_precedence_graph_button, Qt.MouseButton.LeftButton
        )

    assert graphs == [widget._sfg_dict[name].precedence_graph.source]
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert not dialog.isVisible()


@pytest.mark.parametrize(
    "selected_names", [[], ["twotapfir"], ["delay"], ["twotapfir", "delay"]]
)
def test_show_precedence_graph_for_selected_sfgs(
    loaded_sfg_window, sfg_delay, qtbot, monkeypatch, selected_names
):
    widget = loaded_sfg_window
    sfg_delay.name = "delay"
    widget._load_sfg(sfg_delay)
    graphs = []
    monkeypatch.setattr(Digraph, "view", lambda graph: graphs.append(graph.source))
    widget._ui.actionShowPC.trigger()
    dialog = widget._precedence_graph_dialog
    qtbot.addWidget(dialog)

    assert dialog.isVisible()
    assert set(dialog._check_box_dict.values()) == {"twotapfir", "delay"}
    for check_box, name in dialog._check_box_dict.items():
        assert not check_box.isChecked()
        check_box.setChecked(name in selected_names)

    with qtbot.waitSignal(dialog.pc):
        qtbot.mouseClick(
            dialog._show_precedence_graph_button, Qt.MouseButton.LeftButton
        )

    assert graphs == [
        widget._sfg_dict[name].precedence_graph.source for name in selected_names
    ]
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert not dialog.isVisible()


def test_cancel_precedence_graph(loaded_sfg_window, qtbot, monkeypatch):
    widget = loaded_sfg_window
    graphs = []
    monkeypatch.setattr(Digraph, "view", lambda graph: graphs.append(graph.source))
    widget._ui.actionShowPC.trigger()
    dialog = widget._precedence_graph_dialog
    qtbot.addWidget(dialog)

    with qtbot.waitSignal(dialog.rejected):
        dialog.reject()

    assert not dialog.isVisible()
    assert not graphs
