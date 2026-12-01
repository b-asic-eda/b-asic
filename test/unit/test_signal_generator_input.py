"""Signal generator GUI configuration and input validation."""

import logging
from unittest.mock import Mock

import pytest

pytest.importorskip("qtpy.QtWidgets", exc_type=ImportError)

from qtpy.QtGui import QTextCursor
from qtpy.QtWidgets import QWidget

from b_asic.sfg_gui.signal_generator_input import _GENERATOR_MAPPING
from b_asic.signal_generator import Chirp, ComplexExponential, Periodic
from b_asic.signal_generator_expression import GENERATOR_CLASSES


@pytest.fixture
def make_input(qtbot):
    widgets = []

    def create(name):
        widget = QWidget()
        widgets.append(widget)
        qtbot.addWidget(widget)
        layout = _GENERATOR_MAPPING[name](logging.getLogger(__name__))
        widget.setLayout(layout)
        return layout

    return create


def test_complex_exponential_input(make_input):
    layout = make_input("ComplexExponential")
    layout.frequency_input.setText("-0.5")
    layout.phase_input.setText("0.5")
    generator = layout.get_generator()
    assert isinstance(generator, ComplexExponential)
    assert generator(0) == pytest.approx(1j)
    assert generator(1) == pytest.approx(1)


def test_chirp_input(make_input):
    layout = make_input("Chirp")
    layout.start_frequency_input.setText("1.0")
    layout.end_frequency_input.setText("0.0")
    layout.duration_spin_box.setValue(4)
    layout.phase_input.setText("0.5")
    generator = layout.get_generator()
    assert isinstance(generator, Chirp)
    assert generator(0) == pytest.approx(1)
    assert generator(2) == pytest.approx(0)
    layout.duration_spin_box.setValue(0)
    assert layout.duration_spin_box.value() == 1


@pytest.mark.parametrize("name", ["Chirp", "ComplexExponential"])
def test_oscillator_input_defaults_and_invalid_text(make_input, caplog, name):
    layout = make_input(name)
    reference = layout.get_generator()
    if name == "Chirp":
        layout.start_frequency_input.setText("invalid")
        layout.end_frequency_input.setText("")
    else:
        layout.frequency_input.setText("invalid")
    layout.phase_input.setText("invalid")
    generator = layout.get_generator()
    for time in [0, 1, 10]:
        assert generator(time) == pytest.approx(reference(time))
    assert "Cannot parse" in caplog.text


def test_periodic_input(make_input, caplog):
    layout = make_input("Periodic")
    layout.input_sequence.setText("1, 2j, invalid, -3")
    generator = layout.get_generator()
    assert isinstance(generator, Periodic)
    assert [generator(n) for n in range(-1, 5)] == [-3, 1, 2j, -3, 1, 2j]
    assert "Skipping value" in caplog.text


@pytest.mark.parametrize("text", ["", "invalid"])
def test_periodic_input_empty_fallback(make_input, text):
    layout = make_input("Periodic")
    layout.input_sequence.setText(text)
    generator = layout.get_generator()
    assert generator(-1) == generator(0) == generator(1) == 0


def test_zeropad_input_still_pads(make_input):
    layout = make_input("ZeroPad")
    layout.input_sequence.setText("1, 2j")
    generator = layout.get_generator()
    assert [generator(n) for n in range(-1, 4)] == [0, 1, 2j, 0, 0]


def test_expression_input_configure_and_add(make_input):
    layout = make_input("Expression")
    assert {
        layout.generator_combo.itemText(index)
        for index in range(layout.generator_combo.count())
    } == set(GENERATOR_CLASSES)
    layout.generator_combo.setCurrentText("Sinusoid")
    layout.parameter_inputs["frequency"].setText("0.5")
    layout.add_button.click()
    layout.generator_combo.setCurrentText("Constant")
    layout.parameter_inputs["constant"].setText("2j")
    layout.add_button.click()
    generator = layout.get_generator()
    assert generator(0) == pytest.approx(2j)
    assert generator(1) == pytest.approx(1 + 2j)


def test_expression_input_nested_generator(make_input):
    layout = make_input("Expression")
    layout.generator_combo.setCurrentText("Delay")
    layout.parameter_inputs["generator"].setText("Periodic([1, 2j])")
    layout.parameter_inputs["delay"].setText("2")
    layout.expression_input.setPlainText("0.5 * ")
    layout.expression_input.moveCursor(QTextCursor.MoveOperation.End)
    layout.add_button.click()
    assert layout.get_generator()(3) == 1j


def test_expression_input_replace_selection(make_input):
    layout = make_input("Expression")
    layout.expression_input.setPlainText("0.5 * Step()")
    cursor = layout.expression_input.textCursor()
    cursor.setPosition(6)
    cursor.movePosition(QTextCursor.MoveOperation.End, QTextCursor.MoveMode.KeepAnchor)
    layout.expression_input.setTextCursor(cursor)
    layout.generator_combo.setCurrentText("Impulse")
    layout.add_button.click()
    assert layout.get_generator()(0) == 0.5
    assert layout.get_generator()(1) == 0


def test_expression_input_errors(make_input):
    layout = make_input("Expression")
    layout.expression_input.setPlainText("__import__('os')")
    layout.check_button.click()
    assert "Error:" in layout.status_label.text()
    with pytest.raises(ValueError, match="Only signal generator constructors"):
        layout.get_generator()
    original = layout.expression_input.toPlainText()
    layout.generator_combo.setCurrentText("Chirp")
    layout.parameter_inputs["duration"].setText("0")
    layout.add_button.click()
    assert layout.expression_input.toPlainText() == original
    assert "positive" in layout.status_label.text()


def test_expression_input_save_load(make_input, tmp_path):
    layout = make_input("Expression")
    expression = "0.5 * (Sinusoid(0.1) + ComplexExponential(0.2)) + Gaussian(seed=42)"
    layout.expression_input.setPlainText(expression)
    path = tmp_path / "expression.txt"
    layout.save_expression(path)
    restored = make_input("Expression")
    restored.load_expression(path)
    assert restored.expression_input.toPlainText() == expression
    original, loaded = layout.get_generator(), restored.get_generator()
    for time in range(10):
        assert loaded(time) == original(time)


def test_expression_load_does_not_evaluate(make_input, tmp_path):
    layout = make_input("Expression")
    expression = "FromFile('missing-file.txt')"
    path = tmp_path / "expression.txt"
    path.write_text(expression, encoding="utf-8")
    layout.load_expression(path)
    assert layout.expression_input.toPlainText() == expression


def test_expression_dialogs(make_input, monkeypatch, tmp_path):
    from b_asic.sfg_gui.signal_generator_input import QFileDialog

    path = tmp_path / "expression.txt"
    layout = make_input("Expression")
    layout.expression_input.setPlainText("Periodic([1, 2j])")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(path), ""))
    layout.save_button.click()
    layout.expression_input.clear()
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    layout.load_button.click()
    assert layout.get_generator()(1) == 2j
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: ("", ""))
    layout.load_button.click()
    assert layout.get_generator()(1) == 2j


def test_expression_load_error_preserves_input(make_input, monkeypatch, tmp_path):
    from b_asic.sfg_gui.signal_generator_input import QFileDialog

    layout = make_input("Expression")
    layout.expression_input.setPlainText("Step()")
    path = tmp_path / "missing.txt"
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    layout.load_button.click()
    assert "Error:" in layout.status_label.text()
    assert layout.expression_input.toPlainText() == "Step()"


@pytest.mark.parametrize("valid", [True, False])
def test_simulation_expression_validation(qtbot, valid):
    from b_asic.sfg_gui.simulate_sfg_window import SimulateSFGWindow

    dialog = SimulateSFGWindow(Mock(_logger=logging.getLogger(__name__)))
    qtbot.addWidget(dialog)
    sfg = Mock()
    sfg.name = "Expression test"
    sfg.input_count = 1
    dialog.add_sfg_to_dialog(sfg)
    grid = dialog._input_fields[sfg]["input_grid"]
    grid.itemAtPosition(0, 1).widget().setCurrentText("Expression")
    layout = grid.itemAtPosition(0, 2)
    layout.expression_input.setPlainText("2 * Step()" if valid else "Sinusoid(")
    simulate = Mock()
    dialog.simulate.connect(simulate)
    dialog.save_properties()
    if valid:
        simulate.assert_called_once()
        assert dialog.properties[sfg]["input_values"][0](1) == 2
    else:
        simulate.assert_not_called()
        assert dialog.properties == {}
        assert "Error:" in layout.status_label.text()


@pytest.mark.parametrize("name", sorted(GENERATOR_CLASSES))
def test_expression_picker_all_generators(make_input, tmp_path, name):
    layout = make_input("Expression")
    layout.generator_combo.setCurrentText(name)
    if name == "FromFile":
        path = tmp_path / "input.txt"
        path.write_text("1\n2\n", encoding="utf-8")
        layout.parameter_inputs["path"].setText(repr(str(path)))
    layout.add_button.click()
    assert layout.expression_input.toPlainText().startswith(f"{name}(")
    assert layout.get_generator()(0) is not None
