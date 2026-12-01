"""
B-ASIC GUI Signal Generator Input Module.

Contains classes for signal generator input.
"""

from qtpy.QtWidgets import (
    QFileDialog,
    QGridLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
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
}
