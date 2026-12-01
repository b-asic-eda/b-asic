"""Signal generator GUI configuration and input validation."""

import logging

import pytest

pytest.importorskip("qtpy.QtWidgets", exc_type=ImportError)

from qtpy.QtWidgets import QWidget

from b_asic.sfg_gui.signal_generator_input import _GENERATOR_MAPPING
from b_asic.signal_generator import Chirp, ComplexExponential, Periodic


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
