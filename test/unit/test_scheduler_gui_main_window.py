"""Scheduler window actions, dialogs, plots, and schedule persistence."""

import sys
import xml.etree.ElementTree as ET
from collections import deque
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("qtpy.QtWidgets", exc_type=ImportError)

from qtpy.QtCore import QSettings, Qt
from qtpy.QtSvg import QSvgRenderer
from qtpy.QtWidgets import QMessageBox

from b_asic.core_operations import Addition, ConstantMultiplication
from b_asic.schedule import Schedule
from b_asic.scheduler_gui import main_window
from b_asic.scheduler_gui.main_window import ScheduleMainWindow
from b_asic.sfg import SFG
from b_asic.special_operations import Delay, Input, Output


@pytest.fixture
def scheduler_window(qtbot, monkeypatch, tmp_path):
    settings_path = str(tmp_path / "scheduler.ini")
    monkeypatch.setattr(
        main_window,
        "QSettings",
        lambda: QSettings(settings_path, QSettings.Format.IniFormat),
    )
    main_window.QSettings().setValue("scheduler/hide_exit_dialog", True)
    widget = ScheduleMainWindow()
    qtbot.addWidget(
        widget, before_close_func=lambda window: window.hide_exit_dialog(True)
    )
    return widget


@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        ("one.bsched", ["one.bsched"]),
        (deque(["one.bsched", "two.py"]), ["one.bsched", "two.py"]),
        (["one.bsched", None, 42], []),
        (["a", "b", "c", "d", "e"], ["b", "c", "d", "e"]),
        (42, []),
    ],
)
def test_recent_files_normalize_history(scheduler_window, stored, expected):
    settings = main_window.QSettings()
    settings.setValue("scheduler/recentFiles", stored)
    scheduler_window._update_recent_file_list()
    actions = scheduler_window._recent_files_actions
    assert [a.data().filePath() for a in actions if a.isVisible()] == expected

    scheduler_window._update_recent_file_list(Path("new.bsched"))
    scheduler_window._update_recent_file_list("new.bsched")
    expected = [*expected, "new.bsched"][-4:]
    assert settings.value("scheduler/recentFiles") == expected
    assert [a.text() for a in actions if a.isVisible()] == expected


def test_recent_files_hide_stale_actions_on_read_error(scheduler_window, monkeypatch):
    scheduler_window._update_recent_file_list("old.bsched")
    settings = main_window.QSettings()
    read_value = settings.value

    def read(key, *args, **kwargs):
        if key == "scheduler/recentFiles" and settings.contains(key):
            raise TypeError("unable to convert a C++ 'QVariantList' instance")
        return read_value(key, *args, **kwargs)

    monkeypatch.setattr(settings, "value", read)
    monkeypatch.setattr(main_window, "QSettings", lambda: settings)
    scheduler_window._update_recent_file_list()
    assert not settings.contains("scheduler/recentFiles")
    assert all(not a.isVisible() for a in scheduler_window._recent_files_actions)
    monkeypatch.setattr(settings, "value", read_value)
    scheduler_window._update_recent_file_list("new.bsched")
    assert settings.value("scheduler/recentFiles") == ["new.bsched"]


def _assert_bar_values(axes, values):
    assert [bar.get_x() + bar.get_width() / 2 for bar in axes.patches] == (
        pytest.approx(list(values))
    )
    assert [bar.get_height() for bar in axes.patches] == pytest.approx(
        list(values.values())
    )


def test_unfold_action_copies_schedule_and_supports_undo(scheduler_window, monkeypatch):
    window = scheduler_window
    assert not window.actionUnfold.isEnabled()
    source = Input()
    schedule = Schedule(
        SFG([source], [Output(source)]),
        schedule_time=4,
        start_times={"in0": 0, "out0": 1},
        laps={},
    )
    window.open(schedule)
    window.info_table_update_component("out0")
    assert window.actionUnfold.isEnabled()

    answers = iter([False, True])

    def choose_factor(parent, title, label, default, minimum):
        assert (default, minimum) == (2, 1)
        return default, next(answers)

    monkeypatch.setattr(main_window.QInputDialog, "getInt", choose_factor)
    window.actionUnfold.trigger()
    assert not window.actionUndo.isEnabled()
    window.actionUnfold.trigger()
    assert window.schedule.schedule_time == 8
    assert window.schedule.start_times == {
        "in0_0": 0,
        "out0_0": 1,
        "in0_1": 4,
        "out0_1": 5,
    }
    assert window._graph.schedule is window.schedule
    window.info_table_update_component("out0_1")
    window.actionUndo.trigger()
    assert window.schedule.start_times == schedule.start_times
    window.actionRedo.trigger()
    assert window.schedule.start_times["out0_1"] == 5
    window.close_schedule()
    assert not window.actionUnfold.isEnabled()


def test_info_can_float_close_and_reopen(scheduler_window, qtbot):
    widget = scheduler_window
    widget.show()
    qtbot.waitExposed(widget)
    dock = widget._info_dock
    assert widget.info_table.isVisible()
    dock.setFloating()
    assert dock.isInFloatingContainer()

    dock.closeDockWidget()
    assert not widget.menu_node_info.isChecked()
    widget.menu_node_info.trigger()
    assert widget.menu_node_info.isChecked()
    assert widget.info_table.isVisible()
    widget.menu_node_info.trigger()
    assert dock.isClosed()


def test_plots_can_share_a_floating_container_without_tabs(
    scheduler_window, qtbot, secondorder_iir_schedule_with_execution_times
):
    widget = scheduler_window
    widget.show()
    qtbot.waitExposed(widget)
    widget.open(secondorder_iir_schedule_with_execution_times)
    widget.action_view_variables.trigger()
    first = widget._panels["variables"]
    widget.action_view_port_accesses.trigger()
    second = widget._panels["storage-ports"]
    assert first.dockAreaWidget() is not second.dockAreaWidget()
    assert first.dockContainer() is second.dockContainer()

    first.setFloating()
    container = first.floatingDockContainer()
    area = main_window.ads.DockWidgetArea
    widget._dock_manager.addDockWidget(
        area.RightDockWidgetArea, second, first.dockAreaWidget()
    )
    widget._dock_manager.addDockWidget(
        area.BottomDockWidgetArea, widget._info_dock, second.dockAreaWidget()
    )
    assert (
        first.dockContainer()
        is second.dockContainer()
        is widget._info_dock.dockContainer()
    )
    assert second.floatingDockContainer() is container
    for dock in (first, second, widget._info_dock):
        assert dock.dockAreaWidget().dockWidgetsCount() == 1
        assert dock.dockAreaWidget().allowedAreas() == area.OuterDockAreas

    widget.action_view_variables.trigger()
    assert widget._panels["variables"] is first
    widget.close_schedule()
    assert not widget._panels
    assert widget.info_table.isVisible()


def test_info_table_updates_selected_operation(scheduler_window):
    source = Input()
    gain = ConstantMultiplication(0.5, source, name="Gain", latency=2)
    widget = scheduler_window
    widget.open(Schedule(SFG([source], [Output(gain)])))
    assert widget.info_table.item(1, 1).text() == "2"
    assert widget.info_table.item(2, 1).text() == "False"

    widget._graph._signals.component_selected.emit("cmul0")
    rows = {
        widget.info_table.item(row, 0).text(): widget.info_table.item(row, 1).text()
        for row in range(widget.info_table.rowCount())
        if widget.info_table.item(row, 1) is not None
    }
    assert rows["ID"] == "cmul0"
    assert rows["Name"] == "Gain"
    assert rows["value"] == "0.5"
    assert rows["Forward slack"] == "0"
    assert rows["Backward slack"] == "0"

    widget._graph._signals.component_selected.emit("in0")
    assert not widget.info_table.findItems("Gain", Qt.MatchFlag.MatchExactly)
    assert not widget.info_table.findItems("value", Qt.MatchFlag.MatchExactly)
    assert widget.info_table.findItems("in0", Qt.MatchFlag.MatchExactly)


@pytest.mark.parametrize("answer", ["Yes", "No"])
@pytest.mark.parametrize("do_not_ask_again", [False, True])
def test_exit_confirmation_and_do_not_ask_again(
    scheduler_window, qtbot, monkeypatch, answer, do_not_ask_again
):
    widget = scheduler_window
    widget.menu_exit_dialog.trigger()
    prompts = []

    def answer_dialog(box):
        prompts.append(box)
        # QMessageBox ignores window titles on macOS.
        assert "Confirm Exit" in box.text()
        assert "Are you sure you want to exit?" in box.text()
        assert box.standardButtons() == QMessageBox.Yes | QMessageBox.No
        assert box.checkBox().text() == "Do not ask again"
        assert not box.checkBox().isChecked()
        box.checkBox().setChecked(do_not_ask_again)
        return getattr(QMessageBox.StandardButton, answer)

    monkeypatch.setattr(QMessageBox, "exec_", answer_dialog)
    widget.show()
    qtbot.waitExposed(widget)
    accepted = answer == "Yes"
    assert widget.close() == accepted
    assert widget.isVisible() != accepted
    assert len(prompts) == 1
    settings = main_window.QSettings()
    hidden = accepted and do_not_ask_again
    assert settings.value("scheduler/hide_exit_dialog", type=bool) == hidden
    assert settings.contains("scheduler/size") == accepted

    widget._read_settings()
    assert widget.menu_exit_dialog.isChecked() == hidden
    widget.show()
    assert widget.close() == accepted
    assert len(prompts) == (1 if hidden else 2)


def test_hide_exit_dialog_menu_persists_both_states(scheduler_window):
    widget = scheduler_window
    for checked in (False, True):
        widget.menu_exit_dialog.trigger()
        assert widget.menu_exit_dialog.isChecked() == checked
        assert (
            main_window.QSettings().value("scheduler/hide_exit_dialog", type=bool)
            == checked
        )
        widget._read_settings()
        assert widget.menu_exit_dialog.isChecked() == checked


def test_exit_with_confirmation_disabled_does_not_show_dialog(
    scheduler_window, monkeypatch
):
    def unexpected_dialog(_box):
        pytest.fail("The exit dialog must stay hidden")

    monkeypatch.setattr(QMessageBox, "exec_", unexpected_dialog)
    assert scheduler_window.close()
    assert main_window.QSettings().contains("scheduler/size")


@pytest.mark.parametrize(
    ("action_name", "panel_key", "title"),
    [
        (
            "action_view_variables",
            "variables",
            "Execution times for variables",
        ),
        (
            "action_total_execution_times_of_variables",
            "total-variables",
            "Total execution times for variables",
        ),
        (
            "action_view_port_accesses",
            "storage-ports",
            "Port accesses for storage",
        ),
    ],
)
def test_variable_plots_display_refresh_and_close(
    scheduler_window,
    qtbot,
    secondorder_iir_schedule_with_execution_times,
    action_name,
    panel_key,
    title,
):
    widget = scheduler_window
    widget.show()
    action = getattr(widget, action_name)
    assert not action.isEnabled()
    widget.open(secondorder_iir_schedule_with_execution_times)
    assert action.isEnabled()
    action.trigger()
    dock = widget._panels[panel_key]
    dialog = dock.widget()
    assert dialog.isVisible()
    assert dock.windowTitle() == title

    for refresh in (False, True):
        if refresh:
            widget._graph.change_schedule_time(1)
            widget._graph._signals.schedule_time_changed.emit()
        assert widget._panels[panel_key].widget() is dialog
        variables = widget.schedule.get_memory_variables()
        if action_name == "action_view_variables":
            assert {text.get_text() for text in dialog.axes.texts} == {
                str(variable) for variable in variables
            }
            assert len(dialog.axes.texts) == len(variables)
            assert dialog.axes.get_xlim() == (0, widget.schedule.schedule_time)
        elif action_name == "action_total_execution_times_of_variables":
            _assert_bar_values(dialog.axes, variables.total_execution_times())
            assert dialog.axes.get_xlim() == (
                -0.5,
                widget.schedule.schedule_time - 0.5,
            )
        else:
            _, stored_variables = variables.split_on_length()
            assert [axes.get_title() for axes in dialog.axes] == [
                "Read port accesses",
                "Write port accesses",
                "Total port accesses",
            ]
            for axes, values in zip(
                dialog.axes,
                (
                    stored_variables.read_port_accesses(),
                    stored_variables.write_port_accesses(),
                    stored_variables.total_port_accesses(),
                ),
                strict=True,
            ):
                _assert_bar_values(axes, values)
                assert axes.get_xlim() == (-0.5, widget.schedule.schedule_time - 0.5)

    dock.closeDockWidget()
    assert dock.isClosed()
    action.trigger()
    assert widget._panels[panel_key] is dock
    assert dialog.isVisible()


@pytest.mark.parametrize("type_name", ["add", "cmul"])
@pytest.mark.parametrize("total", [False, True])
def test_operation_type_plots_display_refresh_and_close(
    scheduler_window,
    qtbot,
    secondorder_iir_schedule_with_execution_times,
    type_name,
    total,
):
    widget = scheduler_window
    widget.open(secondorder_iir_schedule_with_execution_times)
    widget.show()
    if total:
        menu = widget.menu_view_total_execution_times_of_type
        key = f"total-execution:{type_name}"
        title = f"Total execution times for {type_name}"
    else:
        menu = widget.menu_view_execution_times
        key = f"execution:{type_name}"
        title = f"Execution times for {type_name}"
    action = next(action for action in menu.actions() if action.text() == type_name)
    action.trigger()
    dock = widget._panels[key]
    dialog = dock.widget()
    assert dialog.isVisible()
    assert dock.windowTitle() == title

    for refresh in (False, True):
        if refresh:
            widget._graph.change_schedule_time(1)
            widget._graph._signals.schedule_time_changed.emit()
        assert widget._panels[key].widget() is dialog
        operations = widget.schedule.get_operations().get_by_type_name(type_name)
        if total:
            _assert_bar_values(dialog.axes, operations.total_execution_times())
            assert dialog.axes.get_xlim() == (
                -0.5,
                widget.schedule.schedule_time - 0.5,
            )
        else:
            assert {text.get_text() for text in dialog.axes.texts} == {
                str(operation) for operation in operations
            }
            assert len(dialog.axes.texts) == len(operations)
            assert dialog.axes.get_xlim() == (0, widget.schedule.schedule_time)

    dock.closeDockWidget()
    assert dock.isClosed()


def test_exit_closes_all_plot_windows(
    scheduler_window, qtbot, secondorder_iir_schedule_with_execution_times
):
    widget = scheduler_window
    widget.open(secondorder_iir_schedule_with_execution_times)
    widget.action_view_variables.trigger()
    widget.action_total_execution_times_of_variables.trigger()
    widget.action_view_port_accesses.trigger()
    for menu in (
        widget.menu_view_execution_times,
        widget.menu_view_total_execution_times_of_type,
    ):
        next(action for action in menu.actions() if action.text() == "add").trigger()
    widget.show()
    docks = list(widget._panels.values())
    assert len(docks) == 5
    docks[0].setFloating()
    assert all(dock.isVisible() for dock in docks)

    assert widget.close()
    assert not widget._panels
    assert all(not dock.isVisible() for dock in docks)


def test_status_bar_can_be_toggled(scheduler_window, qtbot):
    widget = scheduler_window
    widget.show()
    qtbot.waitExposed(widget)
    for visible in (False, True):
        widget.actionStatus_bar.trigger()
        assert widget.actionStatus_bar.isChecked() == visible
        assert widget.statusbar.isVisible() == visible


def test_full_screen_can_be_toggled(scheduler_window, qtbot):
    widget = scheduler_window
    widget.show()
    qtbot.waitExposed(widget)
    assert not widget.isFullScreen()
    widget.actionToggle_full_screen.trigger()
    qtbot.waitUntil(widget.isFullScreen)
    widget.actionToggle_full_screen.trigger()
    qtbot.waitUntil(lambda: not widget.isFullScreen())
    assert widget.isVisible()


def test_port_numbers_can_be_toggled(scheduler_window, secondorder_iir_schedule):
    widget = scheduler_window
    assert not widget.action_show_port_numbers.isEnabled()
    widget.open(secondorder_iir_schedule)
    numbers = [
        port["number"]
        for operation in widget._graph._operation_items.values()
        for port in operation._ports.values()
    ]
    assert numbers
    for visible in (True, False):
        widget.action_show_port_numbers.trigger()
        assert widget.action_show_port_numbers.isChecked() == visible
        assert all(number.isVisible() == visible for number in numbers)
    widget.close_schedule()
    assert not widget.action_show_port_numbers.isEnabled()


def test_execution_time_warnings_can_be_toggled(scheduler_window):
    source, feedback = Input(), Delay()
    accumulator = (source + feedback) * 0.5
    feedback <<= Delay(Delay(accumulator))
    sfg = SFG([source], [Output(feedback)])
    sfg.set_latency_of_type_name(Addition.type_name(), 1)
    sfg.set_latency_of_type_name(ConstantMultiplication.type_name(), 1)
    widget = scheduler_window
    widget.open(Schedule(sfg, cyclic=True))
    signal = next(
        signal
        for signal in widget._graph._get_all_signals()
        if signal._dest_operation.graph_id == "add0"
        and signal._src_operation.graph_id == "cmul0"
    )
    assert signal.pen() == signal._warning_pen
    for enabled in (False, True):
        widget.action_incorrect_execution_time.trigger()
        assert widget.action_incorrect_execution_time.isChecked() == enabled
        assert signal.pen() == (
            signal._warning_pen if enabled else signal._inactive_pen
        )
        for operation, key in (
            (signal._src_operation, signal._src_key),
            (signal._dest_operation, signal._dest_key),
        ):
            assert operation._ports[key]["item"].brush() == (
                operation._port_filling_brush_warning
                if enabled
                else operation._port_filling_brush
            )


@pytest.mark.parametrize("filename", ["schedule", "schedule.bsched"])
def test_save_and_open_schedule_round_trip(
    scheduler_window, monkeypatch, tmp_path, secondorder_iir_schedule, filename
):
    widget = scheduler_window
    widget.open(secondorder_iir_schedule)
    prompts = []

    def choose_save_file(*_args, **_kwargs):
        prompts.append(filename)
        return str(tmp_path / filename), "B-ASIC schedule (*.bsched)"

    monkeypatch.setattr(main_window.QFileDialog, "getSaveFileName", choose_save_file)
    widget.menu_save.trigger()
    path = tmp_path / "schedule.bsched"
    assert path.is_file()
    assert widget._file_name == str(path)
    assert widget.statusbar.currentMessage() == "Schedule saved successfully"

    widget._graph.change_schedule_time(1)
    widget._graph._signals.schedule_time_changed.emit()
    expected_time = widget.schedule.schedule_time
    expected_starts = dict(widget.schedule.start_times)
    expected_laps = dict(widget.schedule.laps)
    widget.menu_save.trigger()
    assert prompts == [filename]
    saved = Schedule.load(path)
    assert isinstance(saved, Schedule)
    assert saved.schedule_time == expected_time
    assert saved.start_times == expected_starts
    assert saved.laps == expected_laps

    widget.close_schedule()
    assert widget.schedule is None
    monkeypatch.setattr(
        main_window.QFileDialog,
        "getOpenFileName",
        lambda *_args: (str(path), "B-ASIC schedule (*.bsched)"),
    )
    widget.menu_open.trigger()
    assert widget.schedule.schedule_time == expected_time
    assert widget.schedule.start_times == expected_starts
    assert widget.schedule.laps == expected_laps
    assert widget.schedule.cyclic == saved.cyclic
    assert widget._graph is not None
    assert widget._file_name == str(path)
    assert widget.info_table.item(1, 1).text() == str(expected_time)
    assert widget.menu_save.isEnabled()
    assert widget.menu_save_as.isEnabled()
    assert widget.statusbar.currentMessage() == "Schedule loaded successfully"
    settings = main_window.QSettings()
    assert settings.value("scheduler/last_opened_file") == str(path)
    assert str(path) in settings.value("scheduler/recentFiles")


def test_python_export_preserves_checkpoint_path(
    scheduler_window, monkeypatch, tmp_path, secondorder_iir_schedule
):
    widget = scheduler_window
    path = secondorder_iir_schedule.save(tmp_path / "filter")
    widget._open_schedule_file(str(path))
    script = tmp_path / "export.py"
    monkeypatch.setattr(
        main_window.QFileDialog, "getSaveFileName", lambda *_: (str(script), "*.py")
    )
    widget.menu_export_python.trigger()
    assert widget._file_name == str(path)
    before = script.read_bytes()
    widget._load_from_file(str(script))
    assert widget._file_name is None
    assert widget.schedule.start_times == secondorder_iir_schedule.start_times
    other = tmp_path / "new.bsched"
    monkeypatch.setattr(
        main_window.QFileDialog, "getSaveFileName", lambda *_: (str(other), "*.bsched")
    )
    widget.save()
    assert other.is_file()
    assert script.read_bytes() == before


def test_save_as_preserves_original_schedule_file(
    scheduler_window, monkeypatch, tmp_path, secondorder_iir_schedule
):
    widget = scheduler_window
    widget.open(secondorder_iir_schedule)
    original = tmp_path / "original.bsched"
    renamed = tmp_path / "renamed.bsched"
    filenames = iter((str(original), str(renamed)))
    monkeypatch.setattr(
        main_window.QFileDialog,
        "getSaveFileName",
        lambda *_args, **_kwargs: (next(filenames), "B-ASIC schedule (*.bsched)"),
    )
    widget.menu_save_as.trigger()
    original_bytes = original.read_bytes()
    widget._graph.change_schedule_time(1)
    widget._graph._signals.schedule_time_changed.emit()
    widget.menu_save_as.trigger()
    assert widget._file_name == str(renamed)
    assert original.read_bytes() == original_bytes
    assert Schedule.load(renamed).schedule_time == widget.schedule.schedule_time


@pytest.mark.parametrize("suffix", ["", ".SVG"])
def test_export_svg_renders_full_schedule(
    scheduler_window, monkeypatch, tmp_path, secondorder_iir_schedule, suffix
):
    widget = scheduler_window
    action = widget.menu_export_svg
    assert action in widget.menuFile.actions()
    assert not action.isEnabled()
    widget.open(secondorder_iir_schedule)
    assert action.isEnabled()
    widget.view.scale(0.25, 0.25)
    widget._update_tick_label_density()
    transform = widget.view.transform()
    minor_tick = widget._graph.axes._x_scale_labels[1]
    assert not minor_tick.isVisible()
    monkeypatch.setattr(
        main_window.QFileDialog,
        "getSaveFileName",
        lambda *_: (str(tmp_path / f"drawing{suffix}"), "*.svg"),
    )
    action.trigger()

    path = tmp_path / ("drawing" + (suffix or ".svg"))
    renderer = QSvgRenderer(str(path))
    assert renderer.isValid()
    assert renderer.viewBox().width() > widget.schedule.schedule_time * widget._scale
    svg = ET.parse(path).getroot()
    labels = {item.text for item in svg.findall(".//{*}text")}
    assert set(widget.schedule.start_times) <= labels
    assert {"time", "1", str(widget.schedule.schedule_time)} <= labels
    assert svg.find(".//{*}path") is not None
    assert svg.find(".//{*}image") is None
    # Timeline dashes must be shorter than a time unit, not several cycles long.
    dashed = svg.findall(".//*[@stroke-dasharray]")
    assert dashed
    for element in dashed:
        pattern = element.attrib["stroke-dasharray"].replace(",", " ").split()
        assert max(map(float, pattern)) < 1
    assert str(path) in widget.statusbar.currentMessage()
    assert widget.view.transform() == transform
    assert not minor_tick.isVisible()
    assert widget._file_name is None
    assert main_window.QSettings().value("scheduler/recentFiles") is None
    widget.close_schedule()
    assert not action.isEnabled()


def test_export_svg_write_failure(
    scheduler_window, monkeypatch, tmp_path, secondorder_iir_schedule
):
    widget = scheduler_window
    widget.open(secondorder_iir_schedule)
    timeline = widget._graph.axes._x_ledger[-1]
    original_pen = timeline.pen()
    path = tmp_path / "missing" / "drawing.svg"
    monkeypatch.setattr(
        main_window.QFileDialog, "getSaveFileName", lambda *_: (str(path), "*.svg")
    )
    widget.menu_export_svg.trigger()
    assert not path.exists()
    assert timeline.pen() == original_pen
    assert "Failed to export SVG" in widget.statusbar.currentMessage()


@pytest.mark.parametrize(
    "action_name", ["menu_save", "menu_save_as", "menu_export_svg"]
)
def test_cancel_save_leaves_schedule_unchanged(
    scheduler_window, monkeypatch, tmp_path, secondorder_iir_schedule, action_name
):
    widget = scheduler_window
    widget.open(secondorder_iir_schedule)
    schedule = widget.schedule
    monkeypatch.setattr(
        main_window.QFileDialog,
        "getSaveFileName",
        lambda *_args, **_kwargs: ("", ""),
    )
    getattr(widget, action_name).trigger()
    assert widget.schedule is schedule
    assert widget._file_name is None
    assert not list(tmp_path.glob("*.bsched"))
    assert not list(tmp_path.glob("*.svg"))
    assert main_window.QSettings().value("scheduler/recentFiles") is None
    assert widget.statusbar.currentMessage() == "Schedule loaded successfully"


@pytest.mark.parametrize("action_name", ["menu_open", "menu_load_from_file"])
@pytest.mark.parametrize("filename", ["", "unused.bsched"])
def test_cancel_open_leaves_schedule_unchanged(
    scheduler_window, monkeypatch, secondorder_iir_schedule, action_name, filename
):
    widget = scheduler_window
    widget.open(secondorder_iir_schedule)
    schedule, graph = widget.schedule, widget._graph
    monkeypatch.setattr(
        main_window.QFileDialog, "getOpenFileName", lambda *_args: (filename, "")
    )
    getattr(widget, action_name).trigger()
    assert widget.schedule is schedule
    assert widget._graph is graph
    assert widget._file_name is None
    assert main_window.QSettings().value("scheduler/last_opened_file") is None


@pytest.mark.parametrize("contents", [None, b"invalid JSON", b"{}"])
def test_open_invalid_schedule_preserves_current_schedule(
    scheduler_window, monkeypatch, tmp_path, secondorder_iir_schedule, contents
):
    path = tmp_path / "invalid.bsched"
    if contents is not None:
        path.write_bytes(contents)
    widget = scheduler_window
    widget.open(secondorder_iir_schedule)
    schedule, graph = widget.schedule, widget._graph
    warnings = []
    monkeypatch.setattr(
        main_window.QFileDialog,
        "getOpenFileName",
        lambda *_args: (str(path), "B-ASIC schedule (*.bsched)"),
    )
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args))
    widget.menu_open.trigger()
    assert len(warnings) == 1
    assert warnings[0][1] == "Could not open schedule"
    assert path.name in warnings[0][2]
    assert widget.schedule is schedule
    assert widget._graph is graph
    assert widget._file_name is None
    assert main_window.QSettings().value("scheduler/last_opened_file") is None
    assert main_window.QSettings().value("scheduler/recentFiles") is None


@pytest.mark.filterwarnings("error::DeprecationWarning")
@pytest.mark.parametrize(
    ("multiple", "accepted"), [(False, True), (True, True), (True, False)]
)
def test_load_schedule_from_python_file(
    scheduler_window, monkeypatch, tmp_path, multiple, accepted
):
    path = tmp_path / f"python_schedules_{multiple}_{accepted}.py"
    source = (
        "from b_asic import ConstantMultiplication, Input, Output, SFG, Schedule\n"
        "source = Input()\n"
        "operation = ConstantMultiplication(0.5, source, latency=2)\n"
        "first = Schedule(SFG([source], [Output(operation)]))\n"
    )
    if multiple:
        source += "second = first.increase_time_resolution(2)\n"
    path.write_text(source)
    selections = []

    def choose_schedule(_parent, _title, _label, names, _index, _editable):
        selections.append(list(names))
        return "second", accepted

    monkeypatch.setattr(
        main_window.QFileDialog,
        "getOpenFileName",
        lambda *_args: (str(path), "Python Files (*.py *.py3)"),
    )
    monkeypatch.setattr(main_window.QInputDialog, "getItem", choose_schedule)
    widget = scheduler_window
    widget.menu_load_from_file.trigger()
    assert selections == ([["first", "second"]] if multiple else [])
    if accepted:
        assert widget.schedule.schedule_time == (4 if multiple else 2)
        assert widget._file_name is None
        assert main_window.QSettings().value("scheduler/last_opened_file") == str(path)
        assert widget.statusbar.currentMessage() == "Schedule loaded successfully"
    else:
        assert widget.schedule is None
        assert widget._graph is None
        assert widget._file_name is None
        assert not widget.menu_save.isEnabled()


def test_load_python_schedule_with_dataclass(scheduler_window, tmp_path):
    path = tmp_path / "schedule_with_dataclass.py"
    path.write_text(
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n"
        "from b_asic import ConstantMultiplication, Input, Output, SFG, Schedule\n"
        "@dataclass\n"
        "class Configuration:\n"
        "    coefficient: float = 0.5\n"
        "source = Input()\n"
        "operation = ConstantMultiplication(Configuration().coefficient, source, latency=2)\n"
        "schedule = Schedule(SFG([source], [Output(operation)]))\n"
    )

    scheduler_window._load_from_file(str(path))

    assert scheduler_window.schedule.schedule_time == 2
    assert scheduler_window._file_name is None


@pytest.mark.parametrize("cached", [False, True])
def test_failed_python_import_preserves_current_schedule_and_module(
    scheduler_window, monkeypatch, tmp_path, secondorder_iir_schedule, cached
):
    path = tmp_path / "broken_python_schedule.py"
    path.write_text("raise RuntimeError('Cannot create schedule')\n")
    previous_module = ModuleType(path.stem)
    if cached:
        monkeypatch.setitem(sys.modules, path.stem, previous_module)
    widget = scheduler_window
    widget.open(secondorder_iir_schedule)
    schedule, graph = widget.schedule, widget._graph

    widget._load_from_file(str(path))

    assert widget.schedule is schedule
    assert widget._graph is graph
    assert widget._file_name is None
    assert main_window.QSettings().value("scheduler/recentFiles") is None
    if cached:
        assert sys.modules[path.stem] is previous_module
    else:
        assert path.stem not in sys.modules
