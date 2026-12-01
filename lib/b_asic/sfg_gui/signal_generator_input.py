"""
B-ASIC GUI Signal Generator Input Module.

Contains classes for signal generator input.
"""

import inspect
from pathlib import Path

from qtpy.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QWidget,
)

from b_asic.signal_generator import (
    Chirp,
    ComplexExponential,
    Constant,
    FromFile,
    Gaussian,
    Impulse,
    Periodic,
    SignalGenerator,
    Sinusoid,
    Step,
    Uniform,
    ZeroPad,
)
from b_asic.signal_generator_expression import (
    GENERATOR_CLASSES,
    parse_signal_expression,
)


class SignalGeneratorInput(QGridLayout):
    """Abstract class for graphically configuring and generating signal generators."""

    def __init__(self, logger, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._logger = logger

    def get_generator(self) -> SignalGenerator:
        """Return the SignalGenerator based on the graphical input."""
        raise NotImplementedError

    def _parse_number(
        self,
        string,
        _type: type[float] | type[int] | type[complex],
        name,
        default: float,
    ) -> float | int | complex:
        string = string.strip()
        try:
            if not string:
                return default
            return _type(string)
        except ValueError:
            self._logger.warning(
                "Cannot parse %s: %s not a %s, setting to %s",
                name,
                string,
                _type.__name__,
                default,
            )
            return default


class DelayInput(SignalGeneratorInput):
    """
    Abstract class for graphically configuring and generating signal generators that
    have a single delay parameter.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.delay_label = QLabel("Delay")
        self.addWidget(self.delay_label, 0, 0)
        self.delay_spin_box = QSpinBox()
        self.delay_spin_box.setRange(0, 2147483647)
        self.addWidget(self.delay_spin_box, 0, 1)

    def get_generator(self) -> SignalGenerator:
        raise NotImplementedError


class ImpulseInput(DelayInput):
    """
    Class for graphically configuring and generating an
    :class:`~b_asic.signal_generators.Impulse` signal generator.
    """

    def get_generator(self) -> SignalGenerator:
        return Impulse(self.delay_spin_box.value())


class StepInput(DelayInput):
    """
    Class for graphically configuring and generating a
    :class:`~b_asic.signal_generators.Step` signal generator.
    """

    def get_generator(self) -> SignalGenerator:
        return Step(self.delay_spin_box.value())


class ZeroPadInput(SignalGeneratorInput):
    """
    Class for graphically configuring and generating a
    :class:`~b_asic.signal_generators.ZeroPad` signal generator.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.input_label = QLabel("Input")
        self.addWidget(self.input_label, 0, 0)
        self.input_sequence = QLineEdit()
        self.input_sequence.setPlaceholderText("0.1, -0.2, 0.7")
        self.addWidget(self.input_sequence, 0, 1)

    def _parse_sequence(self) -> list[complex]:
        input_values = []
        for val in self.input_sequence.text().split(","):
            val = val.strip()
            try:
                if not val:
                    val = 0
                val = complex(val)
            except ValueError:
                self._logger.warning("Skipping value: %s, not a digit.", val)
                continue
            input_values.append(val)
        return input_values

    def get_generator(self) -> SignalGenerator:
        return ZeroPad(self._parse_sequence())


class PeriodicInput(ZeroPadInput):
    """Graphically configure a :class:`~b_asic.signal_generator.Periodic`."""

    def get_generator(self) -> SignalGenerator:
        values = self._parse_sequence()
        if not values:
            self._logger.warning("Periodic input is empty, setting to 0.")
            values = [0j]
        return Periodic(values)


class FromFileInput(SignalGeneratorInput):
    """
    Class for graphically configuring and generating a
    :class:`~b_asic.signal_generators.FromFile` signal generator.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.file_label = QLabel("Browse")
        self.addWidget(self.file_label, 0, 0)
        self.file_browser = QPushButton("No file selected")
        self.file_browser.clicked.connect(
            lambda i: self.get_input_file(i, self.file_browser)
        )
        self.addWidget(self.file_browser, 0, 1)

    def get_generator(self) -> SignalGenerator:
        return FromFile(self.file_browser.text())

    def get_input_file(self, i, file_browser) -> None:
        module, _ = QFileDialog().getOpenFileName()
        file_browser.setText(module)


class SinusoidInput(SignalGeneratorInput):
    """
    Class for graphically configuring and generating a
    :class:`~b_asic.signal_generators.Sinusoid` signal generator.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.frequency_label = QLabel("Frequency")
        self.addWidget(self.frequency_label, 0, 0)
        self.frequency_input = QLineEdit()
        self.frequency_input.setText("0.1")
        self.addWidget(self.frequency_input, 0, 1)

        self.phase_label = QLabel("Phase")
        self.addWidget(self.phase_label, 1, 0)
        self.phase_input = QLineEdit()
        self.phase_input.setText("0.0")
        self.addWidget(self.phase_input, 1, 1)

    def get_generator(self) -> SignalGenerator:
        frequency = self._parse_number(
            self.frequency_input.text(), float, "Frequency", 0.1
        )
        phase = self._parse_number(self.phase_input.text(), float, "Phase", 0.0)
        return Sinusoid(frequency, phase)


class ComplexExponentialInput(SinusoidInput):
    """Graphically configure a :class:`~b_asic.signal_generator.ComplexExponential`."""

    def get_generator(self) -> SignalGenerator:
        frequency = self._parse_number(
            self.frequency_input.text(), float, "Frequency", 0.1
        )
        phase = self._parse_number(self.phase_input.text(), float, "Phase", 0.0)
        return ComplexExponential(frequency, phase)


class ChirpInput(SignalGeneratorInput):
    """Graphically configure a :class:`~b_asic.signal_generator.Chirp`."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.start_frequency_label = QLabel("Start frequency")
        self.addWidget(self.start_frequency_label, 0, 0)
        self.start_frequency_input = QLineEdit()
        self.start_frequency_input.setText("0.0")
        self.start_frequency_input.setToolTip("Normalized frequency: 1 is Nyquist")
        self.addWidget(self.start_frequency_input, 0, 1)

        self.end_frequency_label = QLabel("End frequency")
        self.addWidget(self.end_frequency_label, 1, 0)
        self.end_frequency_input = QLineEdit()
        self.end_frequency_input.setText("1.0")
        self.end_frequency_input.setToolTip("Normalized frequency: 1 is Nyquist")
        self.addWidget(self.end_frequency_input, 1, 1)

        self.duration_label = QLabel("Duration (sample intervals)")
        self.addWidget(self.duration_label, 2, 0)
        self.duration_spin_box = QSpinBox()
        self.duration_spin_box.setRange(1, 2147483647)
        self.duration_spin_box.setValue(100)
        self.duration_spin_box.setToolTip(
            "Time at which the end frequency is reached; the sweep continues afterward"
        )
        self.addWidget(self.duration_spin_box, 2, 1)

        self.phase_label = QLabel("Phase")
        self.addWidget(self.phase_label, 3, 0)
        self.phase_input = QLineEdit()
        self.phase_input.setText("0.0")
        self.phase_input.setToolTip("Phase in units of pi radians")
        self.addWidget(self.phase_input, 3, 1)

    def get_generator(self) -> SignalGenerator:
        start_frequency = self._parse_number(
            self.start_frequency_input.text(), float, "Start frequency", 0.0
        )
        end_frequency = self._parse_number(
            self.end_frequency_input.text(), float, "End frequency", 1.0
        )
        phase = self._parse_number(self.phase_input.text(), float, "Phase", 0.0)
        return Chirp(
            start_frequency, end_frequency, self.duration_spin_box.value(), phase
        )


class GaussianInput(SignalGeneratorInput):
    """
    Class for graphically configuring and generating a
    :class:`~b_asic.signal_generators.Gaussian` signal generator.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.scale_label = QLabel("Standard deviation")
        self.addWidget(self.scale_label, 0, 0)
        self.scale_input = QLineEdit()
        self.scale_input.setText("1.0")
        self.addWidget(self.scale_input, 0, 1)

        self.loc_label = QLabel("Average value")
        self.addWidget(self.loc_label, 1, 0)
        self.loc_input = QLineEdit()
        self.loc_input.setText("0.0")
        self.addWidget(self.loc_input, 1, 1)

        self.seed_label = QLabel("Seed")
        self.addWidget(self.seed_label, 2, 0)
        self.seed_spin_box = QSpinBox()
        self.seed_spin_box.setRange(0, 2147483647)
        self.addWidget(self.seed_spin_box, 2, 1)

    def get_generator(self) -> SignalGenerator:
        scale = self._parse_number(
            self.scale_input.text(), float, "Standard deviation", 1.0
        )
        loc = self._parse_number(self.loc_input.text(), float, "Average value", 0.0)
        return Gaussian(self.seed_spin_box.value(), loc, scale)


class UniformInput(SignalGeneratorInput):
    """
    Class for graphically configuring and generating a
    :class:`~b_asic.signal_generators.Uniform` signal generator.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.low_label = QLabel("Lower bound")
        self.addWidget(self.low_label, 0, 0)
        self.low_input = QLineEdit()
        self.low_input.setText("-1.0")
        self.addWidget(self.low_input, 0, 1)

        self.high_label = QLabel("Upper bound")
        self.addWidget(self.high_label, 1, 0)
        self.high_input = QLineEdit()
        self.high_input.setText("1.0")
        self.addWidget(self.high_input, 1, 1)

        self.seed_label = QLabel("Seed")
        self.addWidget(self.seed_label, 2, 0)
        self.seed_spin_box = QSpinBox()
        self.seed_spin_box.setRange(0, 2147483647)
        self.addWidget(self.seed_spin_box, 2, 1)

    def get_generator(self) -> SignalGenerator:
        low = self._parse_number(self.low_input.text(), float, "Lower bound", -1.0)
        high = self._parse_number(self.high_input.text(), float, "Upper bound", 1.0)
        return Uniform(self.seed_spin_box.value(), low, high)


class ConstantInput(SignalGeneratorInput):
    """
    Class for graphically configuring and generating a
    :class:`~b_asic.signal_generators.Constant` signal generator.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.constant_label = QLabel("Constant")
        self.addWidget(self.constant_label, 0, 0)
        self.constant_input = QLineEdit()
        self.constant_input.setText("1.0")
        self.addWidget(self.constant_input, 0, 1)

    def get_generator(self) -> SignalGenerator:
        constant = self._parse_number(
            self.constant_input.text(), complex, "Constant", 1.0
        )
        if isinstance(constant, complex) and constant.imag == 0:
            constant = constant.real
        return Constant(constant)


class ExpressionInput(SignalGeneratorInput):
    """Edit, configure, save, and load composed signal generator expressions."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.addWidget(QLabel("Expression"), 0, 0)
        self.expression_input = QPlainTextEdit()
        self.expression_input.setPlaceholderText(
            "0.5 * Sinusoid(0.1) + Gaussian(seed=42)"
        )
        self.expression_input.setMaximumHeight(85)
        self.expression_input.setToolTip(
            "Combine generators with +, -, *, / and parentheses. "
            "Numbers, complex values, lists, and keyword arguments are supported."
        )
        self.addWidget(self.expression_input, 0, 1, 1, 3)

        self.generator_combo = QComboBox()
        self.generator_combo.addItems(sorted(GENERATOR_CLASSES))
        self.addWidget(QLabel("Generator"), 1, 0)
        self.addWidget(self.generator_combo, 1, 1, 1, 2)
        self.add_button = QPushButton("Add")
        self.add_button.setToolTip("Insert the configured generator at the text cursor")
        self.addWidget(self.add_button, 1, 3)
        self.configuration_widget = None
        self.parameter_inputs: dict[str, QLineEdit] = {}
        self.generator_combo.currentTextChanged.connect(self._configure_generator)
        self._configure_generator(self.generator_combo.currentText())

        self.check_button = QPushButton("Check")
        self.save_button = QPushButton("Save expression…")
        self.load_button = QPushButton("Load expression…")
        self.addWidget(self.check_button, 3, 1)
        self.addWidget(self.save_button, 3, 2)
        self.addWidget(self.load_button, 3, 3)
        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        self.addWidget(self.status_label, 4, 0, 1, 4)

        self.add_button.clicked.connect(self._add_generator)
        self.check_button.clicked.connect(self._check_expression)
        self.save_button.clicked.connect(self._save_dialog)
        self.load_button.clicked.connect(self._load_dialog)
        self.expression_input.textChanged.connect(self.status_label.clear)

    def _configure_generator(self, name: str) -> None:
        if self.configuration_widget is not None:
            self.removeWidget(self.configuration_widget)
            self.configuration_widget.deleteLater()
        self.configuration_widget = QWidget()
        form = QFormLayout(self.configuration_widget)
        form.setContentsMargins(0, 0, 0, 0)
        self.parameter_inputs = {}
        generator = GENERATOR_CLASSES[name]
        self.generator_combo.setToolTip(inspect.getdoc(generator) or "")
        examples = {
            "frequency": "0.1",
            "start_frequency": "0.0",
            "end_frequency": "1.0",
            "duration": "100",
            "data": "[1, 0, -1]",
            "generator": "Sinusoid(0.1)",
            "factor": "2",
            "path": "'input.txt'",
        }
        for parameter in inspect.signature(generator).parameters.values():
            field = QLineEdit()
            default = parameter.default
            field.setText(
                examples.get(parameter.name, "")
                if default is inspect.Parameter.empty
                else repr(default)
            )
            field.setToolTip(
                "Enter an expression, e.g. 0.1, [1, 2j], or Sinusoid(0.1). "
                "Put file paths in quotes. Frequency and phase use units of pi."
            )
            form.addRow(parameter.name.replace("_", " ").capitalize(), field)
            self.parameter_inputs[parameter.name] = field
        self.addWidget(self.configuration_widget, 2, 1, 1, 3)

    def _report_error(self, error: Exception) -> None:
        self.status_label.setText(f"Error: {error}")
        self._logger.warning("Signal expression: %s", error)

    def _add_generator(self) -> None:
        name = self.generator_combo.currentText()
        arguments = ", ".join(
            f"{name}={field.text().strip()}"
            for name, field in self.parameter_inputs.items()
        )
        expression = f"{name}({arguments})"
        try:
            parse_signal_expression(expression)
        except ValueError as exc:
            self._report_error(exc)
            return
        cursor = self.expression_input.textCursor()
        # At the end of an existing operand, append a sum as a useful default.
        before = self.expression_input.toPlainText()[: cursor.position()].rstrip()
        if not cursor.hasSelection() and before and before[-1] not in "+-*/(,":
            expression = " + " + expression
        self.expression_input.insertPlainText(expression)
        self.expression_input.setFocus()

    def get_generator(self) -> SignalGenerator:
        try:
            generator = parse_signal_expression(self.expression_input.toPlainText())
        except ValueError as exc:
            self._report_error(exc)
            raise
        self.status_label.setText("Expression is valid")
        return generator

    def _check_expression(self) -> None:
        try:
            self.get_generator()
        except ValueError:
            return

    def save_expression(self, path: str | Path) -> None:
        """Save the expression text, including unfinished edits, as UTF-8."""
        Path(path).write_text(self.expression_input.toPlainText(), encoding="utf-8")
        self.status_label.setText("Expression saved")

    def load_expression(self, path: str | Path) -> None:
        """Load expression text without evaluating it or reading referenced data files."""
        with Path(path).open(encoding="utf-8") as source:
            expression = source.read(65537)
        if len(expression) > 65536:
            raise ValueError("Signal expression is too long")
        self.expression_input.setPlainText(expression)
        self.status_label.setText("Expression loaded; use Check to validate")

    def _save_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self.parentWidget(),
            "Save signal expression",
            "",
            "Text files (*.txt);;All files (*)",
        )
        if path:
            try:
                self.save_expression(path)
            except (OSError, UnicodeError) as exc:
                self._report_error(exc)

    def _load_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self.parentWidget(),
            "Load signal expression",
            "",
            "Text files (*.txt);;All files (*)",
        )
        if path:
            try:
                self.load_expression(path)
            except (OSError, UnicodeError, ValueError) as exc:
                self._report_error(exc)


_GENERATOR_MAPPING = {
    "Chirp": ChirpInput,
    "ComplexExponential": ComplexExponentialInput,
    "Constant": ConstantInput,
    "Gaussian": GaussianInput,
    "Impulse": ImpulseInput,
    "Periodic": PeriodicInput,
    "Sinusoid": SinusoidInput,
    "Step": StepInput,
    "Uniform": UniformInput,
    "ZeroPad": ZeroPadInput,
    "FromFile": FromFileInput,
    "Expression": ExpressionInput,
}
