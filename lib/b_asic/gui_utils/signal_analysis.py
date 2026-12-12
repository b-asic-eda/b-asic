"""Sample-domain and spectral analyses for simulation traces."""

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from qtpy.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QVBoxLayout,
)
from scipy import fft, signal

from b_asic._preferences import _with_default_plot_font


def _amplitude_spectrum(samples):
    """Return a Hann-windowed peak-amplitude spectrum in cycles per sample."""
    size = len(samples)
    window = signal.windows.hann(size, sym=False)
    tapered = samples * window / window.sum()
    if np.isrealobj(samples):
        amplitude = np.abs(fft.rfft(tapered))
        # DC and (for even lengths) Nyquist have no negative-frequency partner.
        amplitude[1 : (size + 1) // 2] *= 2
        return fft.rfftfreq(size), amplitude
    return fft.fftshift(fft.fftfreq(size)), np.abs(fft.fftshift(fft.fft(tapered)))


def _welch_options(samples, onesided):
    # Keep multiple overlapping segments even for short records.
    size = min(256, len(samples), max(2, len(samples) // 2))
    return {
        "window": "hann",
        "nperseg": size,
        "noverlap": size // 2,
        "detrend": False,
        "return_onesided": onesided,
    }


def _plot_transfer(figure, reference, output):
    """Plot the H1 estimate and magnitude-squared coherence on the same grid."""
    options = _welch_options(
        reference, np.isrealobj(reference) and np.isrealobj(output)
    )
    freq, pxx = signal.welch(reference, **options)
    _, pyy = signal.welch(output, **options)
    _, pxy = signal.csd(reference, output, **options)
    # Don't divide by numerical leakage in bins without input excitation.
    excited = pxx > np.finfo(float).eps * pxx.max()
    transfer = np.full(pxy.shape, np.nan, dtype=complex)
    np.divide(pxy, pxx, out=transfer, where=excited)
    coherent_bins = excited & (pyy > np.finfo(float).eps * pyy.max())
    coherence = np.full(freq.shape, np.nan)
    coherence[coherent_bins] = (
        np.abs(pxy[coherent_bins])
        / np.sqrt(pxx[coherent_bins])
        / np.sqrt(pyy[coherent_bins])
    ) ** 2
    gain, phase, quality = figure.subplots(3, 1, sharex=True)
    order = np.argsort(freq)
    gain.plot(freq[order], np.abs(transfer[order]))
    gain.set_ylabel("Gain")
    phase.plot(
        freq[order],
        np.where(np.abs(transfer[order]) > 0, np.angle(transfer[order]), np.nan),
    )
    phase.set_ylabel("Phase (rad)")
    quality.plot(freq[order], np.clip(coherence[order], 0, 1))
    quality.set(
        ylabel="Coherence", ylim=(-0.05, 1.05), xlabel="Frequency (cycles/sample)"
    )


class SignalAnalysisDialog(QDialog):
    """Analyze the original samples of one signal or a reference/output pair."""

    def __init__(self, results, selected, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Signal analysis")
        self.resize(760, 600)
        self._results = results
        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)
        self._analysis = QComboBox()
        for label, key in (
            ("FFT amplitude spectrum (Hann window)", "fft"),
            ("Welch power spectral density", "psd"),
            ("Spectrogram", "spectrogram"),
            ("Cross-correlation", "correlation"),
            ("Transfer function and coherence", "transfer"),
        ):
            self._analysis.addItem(label, key)
        form.addRow("&Analysis:", self._analysis)
        self._source_label = QLabel()
        self._source = QComboBox()
        self._output = QComboBox()
        names = list(dict.fromkeys([*selected, *results]))
        for selector in (self._source, self._output):
            selector.addItems(names)
        self._output.setCurrentIndex(1 if len(names) > 1 else -1)
        self._source_label.setBuddy(self._source)
        form.addRow(self._source_label, self._source)
        self._output_label = QLabel("&Output:")
        self._output_label.setBuddy(self._output)
        form.addRow(self._output_label, self._output)
        self._status = QLabel()
        self._status.setWordWrap(True)
        layout.addWidget(self._status)
        self._figure = Figure(layout="compressed")
        self._canvas = FigureCanvas(self._figure)
        self._toolbar = NavigationToolbar(self._canvas, self)
        layout.addWidget(self._toolbar)
        layout.addWidget(self._canvas)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        for selector in (self._analysis, self._source, self._output):
            selector.currentIndexChanged.connect(self._refresh)
        self._refresh()

    def _samples(self, selector):
        if selector.currentIndex() < 0:
            raise ValueError("Choose a signal for each input.")
        values = np.asarray(self._results[selector.currentText()])
        if not len(values):
            raise ValueError("The selected signal contains no samples.")
        if not np.all(np.isfinite(values)):
            raise ValueError("Analysis requires finite samples.")
        if np.iscomplexobj(values) and np.any(values.imag):
            return values.astype(complex, copy=False)
        return values.real.astype(float, copy=False)

    @_with_default_plot_font
    def _refresh(self, _index: int = -1) -> None:
        mode = self._analysis.currentData()
        paired = mode in ("correlation", "transfer")
        self._source_label.setText("&Reference:" if paired else "&Signal:")
        self._output.setVisible(paired)
        self._output_label.setVisible(paired)
        self._figure.clear()
        status = ""
        try:
            samples = self._samples(self._source)
            if paired:
                status = self._plot_pair(mode, samples)
                self._figure.suptitle(
                    f"{self._source.currentText()} → {self._output.currentText()}"
                )
            else:
                self._plot_signal(mode, samples)
                self._figure.suptitle(self._source.currentText())
        except ValueError as exc:
            status = str(exc)
        self._status.setText(status)
        self._status.setVisible(bool(status))
        self._toolbar.update()
        self._canvas.draw_idle()

    def _plot_pair(self, mode, reference):
        if (
            self._output.currentIndex() < 0
            or self._output.currentText() == self._source.currentText()
        ):
            raise ValueError(
                "Choose two different signals for the reference and output."
            )
        output = self._samples(self._output)
        if len(reference) != len(output):
            raise ValueError(
                "Choose signals on the same sample grid with equal sample counts."
            )
        if mode == "transfer":
            if len(reference) < 4:
                raise ValueError(
                    "Transfer estimation needs at least four samples per signal."
                )
            _plot_transfer(self._figure, reference, output)
            return "Use aligned signals at the same sample rate. Unexcited frequency bins are omitted."
        lags = signal.correlation_lags(len(output), len(reference))
        correlation = signal.correlate(output, reference)
        axes = self._figure.subplots()
        marker = "." if len(lags) == 1 else None
        if np.iscomplexobj(correlation):
            axes.plot(lags, correlation.real, label="Real", marker=marker)
            axes.plot(lags, correlation.imag, label="Imaginary", marker=marker)
            axes.legend()
        else:
            axes.plot(lags, correlation, marker=marker)
        axes.set(xlabel="Lag (samples)", ylabel="Cross-correlation")
        return "Use the same sample rate. Positive lag means the output trails the reference."

    def _plot_signal(self, mode, samples):
        if mode == "spectrogram" and len(samples) < 4:
            raise ValueError("A spectrogram needs at least four samples.")
        axes = self._figure.subplots()
        if mode == "fft":
            freq, amplitude = _amplitude_spectrum(samples)
            axes.plot(freq, amplitude, marker="." if len(freq) == 1 else None)
            axes.set(xlabel="Frequency (cycles/sample)", ylabel="Peak amplitude")
            return
        options = _welch_options(samples, np.isrealobj(samples))
        if mode == "psd":
            freq, power = signal.welch(samples, **options)
            order = np.argsort(freq)
            axes.plot(freq[order], power[order], marker="." if len(freq) == 1 else None)
            axes.set(
                xlabel="Frequency (cycles/sample)",
                ylabel="PSD (power per cycle/sample)",
            )
        else:
            freq, times, power = signal.spectrogram(samples, **options)
            order = np.argsort(freq)
            mesh = axes.pcolormesh(times, freq[order], power[order], shading="auto")
            self._figure.colorbar(mesh, ax=axes, label="PSD (power per cycle/sample)")
            axes.set(xlabel="Sample", ylabel="Frequency (cycles/sample)")
