"""
B-ASIC Signal Generator Module.

These can be used as input to Simulation to algorithmically provide signal values.
Especially, all classes defined here will act as a callable which accepts an integer
time index and returns the value at that time.

It is worth noting that the standard basic arithmetic operations do work on these,
so one can, e.g., write ``0.5 * Step()`` to get a step input with height 0.5.
This is handled by a number of private generator classes. Check out the source code
if you want more information.
"""

import cmath
import math
from collections.abc import Sequence
from numbers import Number

import numpy as np

from b_asic.types import Num


class SignalGenerator:
    """
    Base class for signal generators.

    Handles operator overloading and defines the ``__call__`` method that should
    be overridden.
    """

    def __call__(self, time: int) -> complex:
        raise NotImplementedError

    def __add__(self, other) -> "_AddGenerator":
        if isinstance(other, Number):
            return _AddGenerator(self, Constant(other))
        if isinstance(other, SignalGenerator):
            return _AddGenerator(self, other)
        raise TypeError(f"Cannot add {other!r} to {type(self)}")

    def __radd__(self, other) -> "_AddGenerator":
        if isinstance(other, Number):
            return _AddGenerator(Constant(other), self)
        raise TypeError(f"Cannot add {type(self)} to {other!r}")

    def __sub__(self, other) -> "_SubGenerator":
        if isinstance(other, Number):
            return _SubGenerator(self, Constant(other))
        if isinstance(other, SignalGenerator):
            return _SubGenerator(self, other)
        raise TypeError(f"Cannot subtract {other!r} from {type(self)}")

    def __rsub__(self, other) -> "_SubGenerator":
        if isinstance(other, Number):
            return _SubGenerator(Constant(other), self)
        raise TypeError(f"Cannot subtract {type(self)} from {other!r}")

    def __mul__(self, other) -> "_MulGenerator":
        if isinstance(other, Number):
            return _MulGenerator(self, Constant(other))
        if isinstance(other, SignalGenerator):
            return _MulGenerator(self, other)
        raise TypeError(f"Cannot multiply {type(self)} with {other!r}")

    def __rmul__(self, other) -> "_MulGenerator":
        if isinstance(other, Number):
            return _MulGenerator(Constant(other), self)
        raise TypeError(f"Cannot multiply {other!r} with {type(self)}")

    def __truediv__(self, other) -> "_DivGenerator":
        if isinstance(other, Number):
            return _DivGenerator(self, Constant(other))
        if isinstance(other, SignalGenerator):
            return _DivGenerator(self, other)
        raise TypeError(f"Cannot divide {type(self)} with {other!r}")

    def __rtruediv__(self, other) -> "_DivGenerator":
        if isinstance(other, Number):
            return _DivGenerator(Constant(other), self)
        raise TypeError(f"Cannot divide {other!r} with {type(self)}")


class Impulse(SignalGenerator):
    """
    Signal generator that creates an impulse at a given delay.

    Parameters
    ----------
    delay : int, default: 0
        The delay before the signal goes to 1 for one sample.
    """

    __slots__ = ("_delay",)

    _delay: int

    def __init__(self, delay: int = 0) -> None:
        self._delay = delay

    def __call__(self, time: int) -> complex:
        return 1 if time == self._delay else 0

    def __repr__(self) -> str:
        return f"Impulse({self._delay})" if self._delay else "Impulse()"


class Step(SignalGenerator):
    """
    Signal generator that creates a step at a given delay.

    Parameters
    ----------
    delay : int, default: 0
        The delay before the signal goes to 1.
    """

    __slots__ = ("_delay",)

    _delay: int

    def __init__(self, delay: int = 0) -> None:
        self._delay = delay

    def __call__(self, time: int) -> complex:
        return 1 if time >= self._delay else 0

    def __repr__(self) -> str:
        return f"Step({self._delay})" if self._delay else "Step()"


class Constant(SignalGenerator):
    """
    Signal generator that outputs a constant value.

    Parameters
    ----------
    constant : complex, default: 1.0
        The constant.
    """

    __slots__ = ("_constant",)

    _constant: complex

    def __init__(self, constant: complex = 1.0) -> None:
        self._constant = constant

    def __call__(self, time: int) -> complex:
        return self._constant

    def __str__(self) -> str:
        return f"{self._constant}"


class ZeroPad(SignalGenerator):
    """
    Signal generator that pads a sequence with zeros.

    Parameters
    ----------
    data : 1-D array
        The data that should be padded.
    """

    __slots__ = ("_data", "_len")

    _data: Sequence[complex]
    _len: int

    def __init__(self, data: Sequence[complex]) -> None:
        self._data = data
        self._len = len(data)

    def __call__(self, time: int) -> complex:
        if 0 <= time < self._len:
            return self._data[time]
        return 0.0

    def __repr__(self) -> str:
        return f"ZeroPad({self._data})"


class Periodic(SignalGenerator):
    """
    Signal generator that repeats a non-empty sequence indefinitely.

    The sequence repeats for negative time indices as well, so time -1 returns
    the last value of the sequence.

    Parameters
    ----------
    data : 1-D array
        The non-empty sequence to repeat.

    Raises
    ------
    ValueError
        If the sequence is empty.
    """

    __slots__ = ("_data", "_len")

    _data: Sequence[complex]
    _len: int

    def __init__(self, data: Sequence[complex]) -> None:
        if len(data) == 0:
            raise ValueError("Periodic requires a non-empty sequence")
        self._data = data
        self._len = len(data)

    def __call__(self, time: int) -> complex:
        return self._data[time % self._len]

    def __repr__(self) -> str:
        return f"Periodic({self._data!r})"


class FromFile(SignalGenerator):
    """
    Signal generator that reads from file and pads a sequence with zeros.

    File should be of type .txt or .csv and contain a single column vector

    Parameters
    ----------
    path : str
        Path to input file.
    """

    __slots__ = ("_data", "_len", "_path")

    _path: str
    _data: list[Num]
    _len: int

    def __init__(self, path: str) -> None:
        self._path = path
        data: list[Num] = np.loadtxt(path, dtype=complex).tolist()
        self._data = data
        self._len = len(data)

    def __call__(self, time: int) -> complex:
        if 0 <= time < self._len:
            return self._data[time]
        return 0.0

    def __repr__(self) -> str:
        return f"FromFile({self._path!r})"


class Sinusoid(SignalGenerator):
    """
    Signal generator that generates a sinusoid.

    Parameters
    ----------
    frequency : float
        The normalized frequency of the sinusoid. Should normally be in the
        interval [0, 1], where 1 corresponds to half the sample rate.
    phase : float, default: 0.0
        The normalized phase offset.
    """

    __slots__ = ("_frequency", "_phase")

    _frequency: float
    _phase: float

    def __init__(self, frequency: float, phase: float = 0.0) -> None:
        self._frequency = frequency
        self._phase = phase

    def __call__(self, time: int) -> complex:
        return math.sin(math.pi * (self._frequency * time + self._phase))

    def __repr__(self) -> str:
        return (
            f"Sinusoid({self._frequency}, {self._phase})"
            if self._phase
            else f"Sinusoid({self._frequency})"
        )


class ComplexExponential(SignalGenerator):
    """
    Signal generator that generates a unit-magnitude complex exponential.

    Returns ``exp(1j * pi * (frequency * time + phase))``.

    Parameters
    ----------
    frequency : float
        The normalized frequency. A value of 1 corresponds to half the sample
        rate. Negative values give negative-frequency complex exponentials.
    phase : float, default: 0.0
        The phase offset in units of pi radians.
    """

    __slots__ = ("_frequency", "_phase")

    _frequency: float
    _phase: float

    def __init__(self, frequency: float, phase: float = 0.0) -> None:
        self._frequency = frequency
        self._phase = phase

    def __call__(self, time: int) -> complex:
        return cmath.exp(1j * math.pi * (self._frequency * time + self._phase))

    def __repr__(self) -> str:
        return (
            f"ComplexExponential({self._frequency}, {self._phase})"
            if self._phase
            else f"ComplexExponential({self._frequency})"
        )


class Chirp(SignalGenerator):
    """
    Signal generator that generates a sinusoid with a linear frequency sweep.

    The instantaneous normalized frequency is ``start_frequency`` at time 0 and
    ``end_frequency`` at time ``duration``. The sweep continues outside this
    interval, including at negative time indices; the output is not gated.

    Parameters
    ----------
    start_frequency : float
        The normalized frequency at time 0. A value of 1 corresponds to half
        the sample rate.
    end_frequency : float
        The normalized frequency at time ``duration``.
    duration : int
        The positive number of sample intervals over which to sweep.
    phase : float, default: 0.0
        The phase offset in units of pi radians.

    Notes
    -----
    The output is ``sin(pi * (start_frequency * time +
    (end_frequency - start_frequency) * time**2 / (2 * duration) + phase))``.

    Raises
    ------
    ValueError
        If the duration is not positive.
    """

    __slots__ = ("_duration", "_end_frequency", "_phase", "_start_frequency")

    _start_frequency: float
    _end_frequency: float
    _duration: int
    _phase: float

    def __init__(
        self,
        start_frequency: float,
        end_frequency: float,
        duration: int,
        phase: float = 0.0,
    ) -> None:
        if duration <= 0:
            raise ValueError("Chirp duration must be positive")
        self._start_frequency = start_frequency
        self._end_frequency = end_frequency
        self._duration = duration
        self._phase = phase

    def __call__(self, time: int) -> complex:
        sweep = (self._end_frequency - self._start_frequency) / self._duration
        return math.sin(
            math.pi
            * (self._start_frequency * time + 0.5 * sweep * time**2 + self._phase)
        )

    def __repr__(self) -> str:
        args = f"{self._start_frequency}, {self._end_frequency}, {self._duration}"
        if self._phase:
            args += f", {self._phase}"
        return f"Chirp({args})"


class Gaussian(SignalGenerator):
    """
    Signal generator with Gaussian noise.

    See :py:meth:`numpy.random.Generator.normal` for further details.

    Parameters
    ----------
    seed : int, optional
        The seed of the random number generator.
    loc : float, default: 0.0
        The average value of the noise.
    scale : float, default: 1.0
        The standard deviation of the noise.
    """

    __slots__ = ("_loc", "_rng", "_scale", "_seed")

    _seed: int | None
    _loc: float
    _scale: float

    def __init__(
        self, seed: int | None = None, loc: float = 0.0, scale: float = 1.0
    ) -> None:
        self._rng = np.random.default_rng(seed)
        self._seed = seed
        self._loc = loc
        self._scale = scale

    def __call__(self, time: int) -> complex:
        return self._rng.normal(self._loc, self._scale)

    def __repr__(self) -> str:
        ret_list = []
        if self._seed is not None:
            ret_list.append(f"seed={self._seed}")
        if self._loc:
            ret_list.append(f"loc={self._loc}")
        if self._scale != 1.0:
            ret_list.append(f"scale={self._scale}")
        args = ", ".join(ret_list)
        return f"Gaussian({args})"


class Uniform(SignalGenerator):
    """
    Signal generator with uniform noise.

    See :py:meth:`numpy.random.Generator.normal` for further details.

    Parameters
    ----------
    seed : int, optional
        The seed of the random number generator.
    low : float, default: -1.0
        The lower value of the uniform range.
    high : float, default: 1.0
        The upper value of the uniform range.
    """

    __slots__ = ("_high", "_low", "_rng", "_seed")

    _seed: int | None
    _low: float
    _high: float

    def __init__(
        self, seed: int | None = None, low: float = -1.0, high: float = 1.0
    ) -> None:
        self._rng = np.random.default_rng(seed)
        self._seed = seed
        self._low = low
        self._high = high

    def __call__(self, time: int) -> complex:
        return self._rng.uniform(self._low, self._high)

    def __repr__(self) -> str:
        ret_list = []
        if self._seed is not None:
            ret_list.append(f"seed={self._seed}")
        if self._low != -1.0:
            ret_list.append(f"low={self._low}")
        if self._high != 1.0:
            ret_list.append(f"high={self._high}")
        args = ", ".join(ret_list)
        return f"Uniform({args})"


class Delay(SignalGenerator):
    """
    Signal generator that delays the value of another signal generator.

    This can be used to easily delay a sequence during simulation.

    .. note:: Although the purpose is to delay, it is also possible to look ahead by
              providing a negative delay.

    Parameters
    ----------
    generator : :class:`~b_asic.signal_generator.SignalGenerator`
        The signal generator to delay the output of.
    delay : int, default: 1
        The number of time units to delay the generated signal.
    """

    __slots__ = ("_delay", "_generator")

    _generator: SignalGenerator
    _delay: int

    def __init__(self, generator: SignalGenerator, delay: int = 1) -> None:
        self._generator = generator
        self._delay = delay

    def __call__(self, time: int) -> complex:
        return self._generator(time - self._delay)

    def __repr__(self) -> str:
        return f"Delay({self._generator!r}, {self._delay})"


class _AddGenerator(SignalGenerator):
    """
    Signal generator that adds two signals.
    """

    __slots__ = ("_a", "_b")

    _a: SignalGenerator
    _b: SignalGenerator

    def __init__(self, a: SignalGenerator, b: SignalGenerator) -> None:
        self._a = a
        self._b = b

    def __call__(self, time: int) -> complex:
        return self._a(time) + self._b(time)

    def __repr__(self) -> str:
        return f"{self._a} + {self._b}"


class _SubGenerator(SignalGenerator):
    """
    Signal generator that subtracts two signals.
    """

    __slots__ = ("_a", "_b")

    _a: SignalGenerator
    _b: SignalGenerator

    def __init__(self, a: SignalGenerator, b: SignalGenerator) -> None:
        self._a = a
        self._b = b

    def __call__(self, time: int) -> complex:
        return self._a(time) - self._b(time)

    def __repr__(self) -> str:
        return f"{self._a} - {self._b}"


class _MulGenerator(SignalGenerator):
    """
    Signal generator that multiplies two signals.
    """

    __slots__ = ("_a", "_b")

    _a: SignalGenerator
    _b: SignalGenerator

    def __init__(self, a: SignalGenerator, b: SignalGenerator) -> None:
        self._a = a
        self._b = b

    def __call__(self, time: int) -> complex:
        return self._a(time) * self._b(time)

    def __repr__(self) -> str:
        a = (
            f"({self._a})"
            if isinstance(self._a, (_AddGenerator, _SubGenerator))
            else f"{self._a}"
        )
        b = (
            f"({self._b})"
            if isinstance(self._b, (_AddGenerator, _SubGenerator))
            else f"{self._b}"
        )
        return f"{a} * {b}"


class _DivGenerator(SignalGenerator):
    """
    Signal generator that divides two signals.
    """

    __slots__ = ("_a", "_b")

    _a: SignalGenerator
    _b: SignalGenerator

    def __init__(self, a: SignalGenerator, b: SignalGenerator) -> None:
        self._a = a
        self._b = b

    def __call__(self, time: int) -> complex:
        return self._a(time) / self._b(time)

    def __repr__(self) -> str:
        a = (
            f"({self._a})"
            if isinstance(self._a, (_AddGenerator, _SubGenerator))
            else f"{self._a}"
        )
        b = (
            f"({self._b})"
            if isinstance(
                self._b,
                (_AddGenerator, _SubGenerator, _MulGenerator, _DivGenerator),
            )
            else f"{self._b}"
        )
        return f"{a} / {b}"


class Upsample(SignalGenerator):
    """
    Signal generator that upsamples the value of a signal generator or a sequence.

    *factor* - 1 zeros are inserted between every value. If a sequence, it will
    automatically be zero-padded.

    Parameters
    ----------
    data : :class:`~b_asic.signal_generator.SignalGenerator` or 1-D array
        The signal generator or array to upsample.
    factor : int
        Upsampling factor.
    phase : int, default 0
        The phase of the upsampling.
    """

    __slots__ = ("_factor", "_generator", "_phase")

    _generator: SignalGenerator | Sequence[complex]
    _factor: int
    _phase: int

    def __init__(
        self,
        data: SignalGenerator | Sequence[complex],
        factor: int,
        phase: int = 0,
    ) -> None:
        if not isinstance(data, SignalGenerator):
            data = ZeroPad(data)
        self._generator = data
        self._factor = factor
        self._phase = phase

    def __call__(self, time: int) -> complex:
        index = (time - self._phase) / self._factor
        if int(index) == index:
            return self._generator(int(index))
        else:
            return 0.0

    def __repr__(self) -> str:
        return f"Upsample({self._generator!r}, {self._factor}, {self._phase})"


class Downsample(SignalGenerator):
    """
    Signal generator that downsamples the value of a signal generator or a sequence.

    Return every *factor*:th value. If a sequence, it will automatically be zero-padded.

    Parameters
    ----------
    data : :class:`~b_asic.signal_generator.SignalGenerator` or 1-D array
        The signal generator or array to downsample.
    factor : int
        Downsampling factor.
    phase : int, default 0
        The phase of the downsampling.
    """

    __slots__ = ("_factor", "_generator", "_phase")

    _generator: SignalGenerator | Sequence[complex]
    _factor: int
    _phase: int

    def __init__(
        self,
        data: SignalGenerator | Sequence[complex],
        factor: int,
        phase: int = 0,
    ) -> None:
        if not isinstance(data, SignalGenerator):
            data = ZeroPad(data)
        self._generator = data
        self._factor = factor
        self._phase = phase

    def __call__(self, time: int) -> complex:
        index = time * self._factor + self._phase
        return self._generator(index)

    def __repr__(self) -> str:
        return f"Downsample({self._generator!r}, {self._factor}, {self._phase})"
