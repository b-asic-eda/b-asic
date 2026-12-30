"""
B-ASIC FFT Operations Module.

Contains FFT rotations and butterfly operations.
"""

import cmath
import math
import operator
from collections.abc import Sequence
from typing import TYPE_CHECKING

from b_asic.core_operations import ConstantMultiplication
from b_asic.graph_component import Name, TypeName
from b_asic.operation import AbstractOperation
from b_asic.port import SignalSourceProvider
from b_asic.types import Num

if TYPE_CHECKING:
    from b_asic.sfg import SFG


def _twiddle(resolution: int, position: int) -> complex:
    """Return a forward FFT twiddle, keeping quarter turns exact."""
    position %= resolution
    quadrant, remainder = divmod(4 * position, resolution)
    if not remainder:
        return (1, -1j, -1, 1j)[quadrant]
    return cmath.exp(-1j * math.tau * position / resolution)


class _RotationBase(AbstractOperation):
    is_linear = True

    @property
    def resolution(self) -> int:
        """Number of equally spaced points on the unit circle."""
        return self.param("resolution")

    @resolution.setter
    def resolution(self, resolution: int) -> None:
        resolution = operator.index(resolution)
        if resolution < 1:
            raise ValueError("Resolution must be positive.")
        self.set_param("resolution", resolution)

    def _rotate(self, signal, position: int):
        """Keep the rotation explicit when expanding a butterfly into an SFG."""
        if isinstance(signal, SignalSourceProvider):
            return Rotation(self.resolution, position, signal)
        return _twiddle(self.resolution, position) * signal


class _SingleRotation(_RotationBase):
    @property
    def position(self) -> int:
        """Clockwise steps from the point 1 on the unit circle."""
        return self.param("position")

    @position.setter
    def position(self, position: int) -> None:
        self.set_param("position", operator.index(position))

    @property
    def w(self) -> complex:
        """Twiddle factor for the current resolution and position."""
        return _twiddle(self.resolution, self.position)


class Rotation(_SingleRotation):
    r"""
    Rotate a signal by a forward FFT twiddle factor.

    .. math:: y = e^{-2\pi j\,\frac{\mathrm{position}}{\mathrm{resolution}}} x_0

    Parameters
    ----------
    resolution : int
        Positive number of equally spaced points on the unit circle.
    position : int
        Clockwise steps from 1, interpreted modulo the resolution.
    in0 : :class:`~b_asic.port.SignalSourceProvider`, optional
        Signal to rotate.
    name : str, optional
        Operation name.
    latency : int or None, default: 1
        Delay from input to output in time units.
    latency_offsets : dict[str, int], optional
        Latency offsets for the input and output ports.
    execution_time : int or None, default: 1
        Time before the operation can be reused.

    Notes
    -----
    Flattening preserves rotations. Use ``sfg.rewrite(ConstantMultiplication, Rotation)``
    to replace them with numerical constant multipliers.
    """

    def __init__(
        self,
        resolution: int,
        position: int,
        in0: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
    ) -> None:
        """Construct a rotation."""
        super().__init__(
            input_count=1,
            output_count=1,
            name=Name(name),
            input_sources=[in0],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.resolution = resolution
        self.position = position

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("rot")

    @property
    def value(self) -> complex:
        """Numerical coefficient used by the simulator and multiplier rewrite."""
        return self.w

    def evaluate(self, a, data_type=None):
        if isinstance(a, SignalSourceProvider):
            return self.copy(in0=a)
        return a * self.value

    def _rewrite_ConstantMultiplication(self) -> ConstantMultiplication:
        return ConstantMultiplication(self.value, name=self.name)

    def _complex_to_real(self, inputs, sinks, **kwargs):
        return self._rewrite_ConstantMultiplication()._complex_to_real(
            inputs, sinks, **kwargs
        )

    def _sympy(self, inputs, output_index, context):
        sp = context.sp
        return sp.exp(-2 * sp.pi * sp.I * self.position / self.resolution) * inputs[0]


class R2Butterfly(AbstractOperation):
    r"""
    Radix-2 butterfly operation for FFTs.

    Gives the result of adding its two inputs, as well as the result of subtracting the
    second input from the first one. This corresponds to a 2-point DFT.

    .. math::

        y_0 & = x_0 + x_1\\
        y_1 & = x_0 - x_1

    Parameters
    ----------
    in0, in1 : :class:`~b_asic.port.SignalSourceProvider`, optional
        The two signals to compute the 2-point DFT of.
    name : :data:`~b_asic.types.Name`, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency (delay from input to output in time units).
    latency_offsets : dict[str, int], optional
        Used if inputs have different arrival times or if the inputs should arrive
        after the operator has started. For example, ``{"in0": 0, "in1": 1}`` which
        corresponds to *in1* arriving one time unit later than *in0* and one time
        unit later than the operator starts. If not provided and *latency* is provided,
        set to zero. Hence, the previous example can be written as ``{"in1": 1}``
        only.
    execution_time : int or None, default: 1
        Operation execution time (time units before operator can be reused).
    """

    __slots__ = (
        "_execution_time",
        "_in0",
        "_in1",
        "_latency",
        "_latency_offsets",
        "_name",
    )
    _in0: SignalSourceProvider | None
    _in1: SignalSourceProvider | None
    _name: Name
    _latency: int | None
    _latency_offsets: dict[str, int] | None
    _execution_time: int | None

    is_linear = True

    def __init__(
        self,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
    ) -> None:
        """Construct a R2Butterfly operation."""
        super().__init__(
            input_count=2,
            output_count=2,
            name=Name(name),
            input_sources=[in0, in1],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("r2bfly")

    def _lean(self, inputs: Sequence[str], output_index: int = 0) -> str:
        operator = "+" if output_index == 0 else "-"
        return f"({inputs[0]} {operator} {inputs[1]})"

    def _sympy(self, inputs, output_index, context):
        return inputs[0] + inputs[1] if output_index == 0 else inputs[0] - inputs[1]

    def evaluate(self, a, b, data_type=None) -> Num:
        return a + b, a - b

    def _rewrite_AddSub(self) -> "SFG":
        """Compute the sum and difference in parallel, in butterfly output order."""
        from b_asic.core_operations import AddSub  # noqa: PLC0415
        from b_asic.sfg import SFG  # noqa: PLC0415
        from b_asic.special_operations import Input, Output  # noqa: PLC0415

        a, b = Input(), Input()
        outputs = [
            Output(AddSub(is_add, a, b, name=self.name)) for is_add in (True, False)
        ]
        return SFG([a, b], outputs)

    def _sink_propagation(self) -> "SFG | None":
        from b_asic.core_operations import Addition, Subtraction  # noqa: PLC0415
        from b_asic.sfg import SFG  # noqa: PLC0415
        from b_asic.special_operations import Input, Output  # noqa: PLC0415
        from b_asic.utility_operations import DontCare, Sink  # noqa: PLC0415

        unused = [
            all(
                signal.destination is not None
                and isinstance(signal.destination.operation, Sink)
                for signal in output.signals
            )
            for output in self.outputs
        ]
        if all(unused):
            return super()._sink_propagation()
        if not any(unused):
            return None
        inputs = [Input(), Input()]
        kept = 1 if unused[0] else 0
        operation_type = Subtraction if kept else Addition
        operation = operation_type(*inputs, name=self.name)
        outputs = [
            Output(DontCare()) if unused[index] else Output(operation)
            for index in range(2)
        ]
        return SFG(inputs, outputs)


class R2DIFButterfly(_SingleRotation):
    r"""
    Radix-2 decimation-in-frequency butterfly operation for FFTs.

    Compute the sum and difference, then rotate only the difference.

    .. math::

        y_0 & = x_0 + x_1\\
        y_1 & = e^{-2\pi j\,\frac{\mathrm{position}}{\mathrm{resolution}}}(x_0 - x_1)

    Parameters
    ----------
    resolution : int
        Positive number of equally spaced points on the unit circle.
    position : int
        Clockwise steps from 1 for the second output.
    in0, in1 : :class:`~b_asic.port.SignalSourceProvider`, optional
        The two signals to compute the 2-point DFT of.
    name : :data:`~b_asic.types.Name`, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency (delay from input to output in time units).
    latency_offsets : dict[str, int], optional
        Used if inputs have different arrival times or if the inputs should arrive
        after the operator has started. For example, ``{"in0": 0, "in1": 1}`` which
        corresponds to *in1* arriving one time unit later than *in0* and one time
        unit later than the operator starts. If not provided and *latency* is provided,
        set to zero. Hence, the previous example can be written as ``{"in1": 1}``
        only.
    execution_time : int or None, default: 1
        Operation execution time (time units before operator can be reused).
    """

    __slots__ = (
        "_execution_time",
        "_in0",
        "_in1",
        "_latency",
        "_latency_offsets",
        "_name",
    )
    _in0: SignalSourceProvider | None
    _in1: SignalSourceProvider | None
    _name: Name
    _latency: int | None
    _latency_offsets: dict[str, int] | None
    _execution_time: int | None

    def __init__(
        self,
        resolution: int,
        position: int,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
    ) -> None:
        """Construct a R2DIFButterfly operation."""
        super().__init__(
            input_count=2,
            output_count=2,
            name=Name(name),
            input_sources=[in0, in1],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.resolution = resolution
        self.position = position

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("r2difbfly")

    def evaluate(self, a, b, data_type=None) -> tuple[Num, Num]:
        return a + b, self._rotate(a - b, self.position)


class R2DITButterfly(_SingleRotation):
    r"""
    Radix-2 decimation-in-time butterfly operation for FFTs.

    Rotate the second input before computing the sum and difference.

    .. math::

        y_0 & = x_0 + e^{-2\pi j\,\frac{\mathrm{position}}{\mathrm{resolution}}} x_1\\
        y_1 & = x_0 - e^{-2\pi j\,\frac{\mathrm{position}}{\mathrm{resolution}}} x_1

    Parameters
    ----------
    resolution : int
        Positive number of equally spaced points on the unit circle.
    position : int
        Clockwise steps from 1 for the second input.
    in0, in1 : :class:`~b_asic.port.SignalSourceProvider`, optional
        The two signals to compute the 2-point DFT of.
    name : :data:`~b_asic.types.Name`, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency (delay from input to output in time units).
    latency_offsets : dict[str, int], optional
        Used if inputs have different arrival times or if the inputs should arrive
        after the operator has started. For example, ``{"in0": 0, "in1": 1}`` which
        corresponds to *in1* arriving one time unit later than *in0* and one time
        unit later than the operator starts. If not provided and *latency* is provided,
        set to zero. Hence, the previous example can be written as ``{"in1": 1}``
        only.
    execution_time : int or None, default: 1
        Operation execution time (time units before operator can be reused).
    """

    __slots__ = (
        "_execution_time",
        "_in0",
        "_in1",
        "_latency",
        "_latency_offsets",
        "_name",
    )
    _in0: SignalSourceProvider | None
    _in1: SignalSourceProvider | None
    _name: Name
    _latency: int | None
    _latency_offsets: dict[str, int] | None
    _execution_time: int | None

    def __init__(
        self,
        resolution: int,
        position: int,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
    ) -> None:
        """Construct a R2DITButterfly operation."""
        super().__init__(
            input_count=2,
            output_count=2,
            name=Name(name),
            input_sources=[in0, in1],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.resolution = resolution
        self.position = position

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("r2ditbfly")

    def evaluate(self, a, b, data_type=None) -> tuple[Num, Num]:
        tmp_b = self._rotate(b, self.position)
        return a + tmp_b, a - tmp_b


class R2TFButterfly(_RotationBase):
    r"""
    Radix-2 FFT butterfly with a rotation on each output.

    Rotate the sum and difference independently on the same unit-circle grid.

    .. math::

        y_0 & = e^{-2\pi j\,\frac{\mathrm{position0}}{\mathrm{resolution}}}(x_0 + x_1)\\
        y_1 & = e^{-2\pi j\,\frac{\mathrm{position1}}{\mathrm{resolution}}}(x_0 - x_1)

    Parameters
    ----------
    resolution : int
        Positive number of equally spaced points on the unit circle.
    position0, position1 : int
        Clockwise steps from 1 for the sum and difference, respectively.
    in0, in1 : :class:`~b_asic.port.SignalSourceProvider`, optional
        The two signals to compute the 2-point DFT of.
    name : :data:`~b_asic.types.Name`, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency (delay from input to output in time units).
    latency_offsets : dict[str, int], optional
        Used if inputs have different arrival times or if the inputs should arrive
        after the operator has started. For example, ``{"in0": 0, "in1": 1}`` which
        corresponds to *in1* arriving one time unit later than *in0* and one time
        unit later than the operator starts. If not provided and *latency* is provided,
        set to zero. Hence, the previous example can be written as ``{"in1": 1}``
        only.
    execution_time : int or None, default: 1
        Operation execution time (time units before operator can be reused).
    """

    __slots__ = (
        "_execution_time",
        "_in0",
        "_in1",
        "_latency",
        "_latency_offsets",
        "_name",
    )
    _in0: SignalSourceProvider | None
    _in1: SignalSourceProvider | None
    _name: Name
    _latency: int | None
    _latency_offsets: dict[str, int] | None
    _execution_time: int | None

    def __init__(
        self,
        resolution: int,
        position0: int,
        position1: int,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
    ) -> None:
        """Construct a R2TFButterfly operation."""
        super().__init__(
            input_count=2,
            output_count=2,
            name=Name(name),
            input_sources=[in0, in1],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.resolution = resolution
        self.position0 = position0
        self.position1 = position1

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("r2tfbfly")

    def evaluate(self, a, b, data_type=None) -> tuple[Num, Num]:
        return self._rotate(a + b, self.position0), self._rotate(a - b, self.position1)

    @property
    def position0(self) -> int:
        """Clockwise position for the first output."""
        return self.param("position0")

    @position0.setter
    def position0(self, position: int) -> None:
        self.set_param("position0", operator.index(position))

    @property
    def position1(self) -> int:
        """Clockwise position for the second output."""
        return self.param("position1")

    @position1.setter
    def position1(self, position: int) -> None:
        self.set_param("position1", operator.index(position))

    @property
    def w0(self) -> complex:
        """Twiddle factor for the first output."""
        return _twiddle(self.resolution, self.position0)

    @property
    def w1(self) -> complex:
        """Twiddle factor for the second output."""
        return _twiddle(self.resolution, self.position1)


class R4Butterfly(AbstractOperation):
    r"""
    Radix-4 butterfly operation for FFTs.

    This corresponds to a 4-point DFT.

    .. math::

            s0 & = x_0 + x_2\\
            s1 & = x_1 + x_3\\
            s2 & = x_0 - x_2\\
            s3 & = -jx_1 + jx_3\\
            y0 & = s0 + s1\\
            y1 & = s2 + s3\\
            y2 & = s0 - s1\\
            y3 & = s2 - s3

    Parameters
    ----------
    in0, in1, in2, in3 : :class:`~b_asic.port.SignalSourceProvider`, optional
        The four signals to compute the 4-point DFT of.
    name : :data:`~b_asic.types.Name`, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency (delay from input to output in time units).
    latency_offsets : dict[str, int], optional
        Used if inputs have different arrival times or if the inputs should arrive
        after the operator has started. For example, ``{"in0": 0, "in1": 1, "in2": 0, "in3": 0}`` which
        corresponds to *in1* arriving one time unit later than the other inputs and one time
        unit later than the operator starts. If not provided and *latency* is provided,
        set to zero. Hence, the previous example can be written as ``{"in1": 1}``
        only.
    execution_time : int or None, default: 1
        Operation execution time (time units before operator can be reused).
    """

    __slots__ = (
        "_execution_time",
        "_in0",
        "_in1",
        "_in2",
        "_in3",
        "_latency",
        "_latency_offsets",
        "_name",
    )
    _in0: SignalSourceProvider | None
    _in1: SignalSourceProvider | None
    _in2: SignalSourceProvider | None
    _in3: SignalSourceProvider | None
    _name: Name
    _latency: int | None
    _latency_offsets: dict[str, int] | None
    _execution_time: int | None

    is_linear = True

    def __init__(
        self,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        in2: SignalSourceProvider | None = None,
        in3: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
    ) -> None:
        """Construct a R4Butterfly operation."""
        super().__init__(
            input_count=4,
            output_count=4,
            name=Name(name),
            input_sources=[in0, in1, in2, in3],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("r4bfly")

    def evaluate(self, a, b, c, d, data_type=None) -> Num:
        s0 = a + c
        s1 = b + d
        s2 = a - c
        s3 = 1j * (d - b)

        y0 = s0 + s1  # y0 = a + b + c + d
        y1 = s2 + s3  # y1 = a -1j*b - c + 1j*d
        y2 = s0 - s1  # y2 = a - b + c - d
        y3 = s2 - s3  # y3 = a + 1j*b - c - 1j*d
        return y0, y1, y2, y3


class R3Winograd(AbstractOperation):
    r"""
    Three-point Winograd DFT.

    .. math::

            u & = -\frac{2 \pi}{3} \\
            c_{30} & = \cos(u) - 1 \\
            c_{31} & = j \sin(u) \\
            s_0 & = x_1 + x_2 \\
            s_1 & = x_1 - x_2 \\
            s_2 & = s_0 + x_0 \\
            m_0 & = c_{30} s_0 \\
            m_1 & = c_{31} s_1 \\
            s_3 & = s_2 + m_0 \\
            s_4 & = s_3 + m_1 \\
            s_5 & = s_3 - m_1 \\
            y_0 & = s_2 \\
            y_1 & = s_4 \\
            y_2 & = s_5

    Parameters
    ----------
    in0, in1, in2 : :class:`~b_asic.port.SignalSourceProvider`, optional
        The three signals to compute the 3-point DFT of.
    name : :data:`~b_asic.types.Name`, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency (delay from input to output in time units).
    latency_offsets : dict[str, int], optional
        Used if inputs have different arrival times or if the inputs should arrive
        after the operator has started. For example, ``{"in0": 0, "in1": 1, "in2": 0}`` which
        corresponds to *in1* arriving one time unit later than the other inputs and one time
        unit later than the operator starts. If not provided and *latency* is provided,
        set to zero. Hence, the previous example can be written as ``{"in1": 1}``
        only.
    execution_time : int or None, default: 1
        Operation execution time (time units before operator can be reused).
    """

    __slots__ = (
        "_execution_time",
        "_in0",
        "_in1",
        "_in2",
        "_latency",
        "_latency_offsets",
        "_name",
    )
    _in0: SignalSourceProvider | None
    _in1: SignalSourceProvider | None
    _in2: SignalSourceProvider | None
    _name: Name
    _latency: int | None
    _latency_offsets: dict[str, int] | None
    _execution_time: int | None

    is_linear = True

    def __init__(
        self,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        in2: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
    ) -> None:
        """Construct a R3Winograd operation."""
        super().__init__(
            input_count=3,
            output_count=3,
            name=Name(name),
            input_sources=[in0, in1, in2],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("r3win")

    def evaluate(self, a, b, c, data_type=None) -> Num:
        u = -2 * math.pi / 3
        c30 = -1.5  # cos(u) - 1
        c31 = 1j * math.sin(u)

        s0 = b + c
        s1 = b - c
        s2 = s0 + a
        m0 = c30 * s0
        m1 = c31 * s1
        s3 = s2 + m0
        s4 = s3 + m1
        s5 = s3 - m1

        y0 = s2
        y1 = s4
        y2 = s5

        return y0, y1, y2


class R5Winograd(AbstractOperation):
    r"""
    Five-point Winograd DFT.

    Parameters
    ----------
    in0, in1, in2, in3, in4 : :class:`~b_asic.port.SignalSourceProvider`, optional
        The five signals to compute the 5-point DFT of.
    name : :data:`~b_asic.types.Name`, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency (delay from input to output in time units).
    latency_offsets : dict[str, int], optional
        Used if inputs have different arrival times or if the inputs should arrive
        after the operator has started.
        For example, ``{"in0": 0, "in1": 1, "in2": 0, "in3": 0, "in4": 0,}`` which
        corresponds to *in1* arriving one time unit later than the other inputs and one time
        unit later than the operator starts. If not provided and *latency* is provided,
        set to zero. Hence, the previous example can be written as ``{"in1": 1}``
        only.
    execution_time : int or None, default: 1
        Operation execution time (time units before operator can be reused).
    """

    __slots__ = (
        "_execution_time",
        "_in0",
        "_in1",
        "_in2",
        "_in3",
        "_in4",
        "_latency",
        "_latency_offsets",
        "_name",
    )
    _in0: SignalSourceProvider | None
    _in1: SignalSourceProvider | None
    _in2: SignalSourceProvider | None
    _in3: SignalSourceProvider | None
    _in4: SignalSourceProvider | None
    _name: Name
    _latency: int | None
    _latency_offsets: dict[str, int] | None
    _execution_time: int | None

    is_linear = True

    def __init__(
        self,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        in2: SignalSourceProvider | None = None,
        in3: SignalSourceProvider | None = None,
        in4: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
    ) -> None:
        """Construct a R5Winograd operation."""
        super().__init__(
            input_count=5,
            output_count=5,
            name=Name(name),
            input_sources=[in0, in1, in2, in3, in4],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("r5win")

    def evaluate(self, a, b, c, d, e, data_type=None) -> Num:
        # Fast Fourier Transform and Convolution Algorithms-Springer-Verlag
        # Berlin Heidelberg (1982). Page 146

        # Constants
        u = 2 * math.pi / 5
        shift1 = 1 / 4
        M2 = (math.cos(u) - math.cos(2 * u)) / 2
        M3 = math.sin(u)
        M4 = math.sin(u) + math.sin(2 * u)
        M5 = math.sin(u) - math.sin(2 * u)

        # Op 1
        a1 = b + e
        a2 = b - e

        # Op 2
        a3 = c + d
        a4 = c - d

        # Op 3
        a5 = a1 + a3
        a6 = a1 - a3

        # Op 4
        a7 = a + a5
        a8 = a - shift1 * a5

        # Op 5
        a9 = a4 - a2

        # Multiplications
        M2out = M2 * a6
        M3out = 1j * M3 * a9
        M4out = 1j * M4 * a4
        M5out = 1j * M5 * a2

        # Op 6
        a10 = a8 + M2out
        a11 = a8 - M2out

        # Op 7 - Type 2
        a13 = M5out + M3out
        a12 = M4out - M3out

        # Op 8
        a15 = a10 + a12
        a14 = a10 - a12

        # Op 9
        a16 = a11 + a13
        a17 = a11 - a13

        return a7, a14, a16, a17, a15


class R7Winograd(AbstractOperation):
    r"""
    Seven-point Winograd DFT.


    Parameters
    ----------
    in0, in1, in2, in3, in4, in5, in6 : :class:`~b_asic.port.SignalSourceProvider`, optional
        The seven signals to compute the 7-point DFT of.
    name : :data:`~b_asic.types.Name`, optional
        Operation name.
    latency : int or None, default: 1
        Operation latency (delay from input to output in time units).
    latency_offsets : dict[str, int], optional
        Used if inputs have different arrival times or if the inputs should arrive
        after the operator has started.
        For example, ``{"in0": 0, "in1": 1, "in2": 0, "in3": 0, "in4": 0, "in5": 0, "in6": 0,}`` which
        corresponds to *in1* arriving one time unit later than the other inputs and one time
        unit later than the operator starts. If not provided and *latency* is provided,
        set to zero. Hence, the previous example can be written as ``{"in1": 1}``
        only.
    execution_time : int or None, default: 1
        Operation execution time (time units before operator can be reused).
    """

    __slots__ = (
        "_execution_time",
        "_in0",
        "_in1",
        "_in2",
        "_in3",
        "_in4",
        "_in5",
        "_in6",
        "_latency",
        "_latency_offsets",
        "_name",
    )
    _in0: SignalSourceProvider | None
    _in1: SignalSourceProvider | None
    _in2: SignalSourceProvider | None
    _in3: SignalSourceProvider | None
    _in4: SignalSourceProvider | None
    _in5: SignalSourceProvider | None
    _in6: SignalSourceProvider | None
    _name: Name
    _latency: int | None
    _latency_offsets: dict[str, int] | None
    _execution_time: int | None

    is_linear = True

    def __init__(
        self,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        in2: SignalSourceProvider | None = None,
        in3: SignalSourceProvider | None = None,
        in4: SignalSourceProvider | None = None,
        in5: SignalSourceProvider | None = None,
        in6: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = 1,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = 1,
    ) -> None:
        """Construct a R7Winograd operation."""
        super().__init__(
            input_count=7,
            output_count=7,
            name=Name(name),
            input_sources=[in0, in1, in2, in3, in4, in5, in6],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("r7win")

    def evaluate(self, a, b, c, d, e, f, g, data_type=None) -> Num:
        # Constants
        u = -2 * math.pi / 7
        C70 = -((math.cos(u) + math.cos(2 * u) + math.cos(3 * u)) / 3 - 1)
        C71 = (2 * math.cos(u) - math.cos(2 * u) - math.cos(3 * u)) / 3
        C72 = (math.cos(u) - 2 * math.cos(2 * u) + math.cos(3 * u)) / 3
        C73 = (math.cos(u) + math.cos(2 * u) - 2 * math.cos(3 * u)) / 3
        C74 = -((math.sin(u) + math.sin(2 * u) - math.sin(3 * u)) / 3)
        C76 = -((2 * math.sin(u) - math.sin(2 * u) + math.sin(3 * u)) / 3)
        C77 = (math.sin(u) - 2 * math.sin(2 * u) - math.sin(3 * u)) / 3
        C78 = -((math.sin(u) + math.sin(2 * u) + 2 * math.sin(3 * u)) / 3)

        # Op 1
        s1 = g + b
        s2 = g - b

        # Op 2
        s3 = e + d
        s4 = e - d

        # Op 3
        s5 = c + f
        s6 = c - f

        # Op 4
        s7 = s1 + s3
        s10 = s1 - s3

        # Op 5
        # Type 3
        s11 = s3 - s5
        s12 = s1 - s5

        # Op 6
        s15 = s4 + s2
        s13 = s4 - s2

        # Op 7
        # ype 2
        s17 = s2 + s6
        s16 = s4 - s6

        # Op 8
        s8 = s7 + s5

        # Op 9
        s9 = s8 + a

        # Op 10
        s14 = s13 + s6

        # Multiplications
        # m0 = s9
        m1 = C70 * (s8)
        m2 = C71 * (s10)
        m3 = C72 * (s11)
        m4 = C73 * (s12)
        m5 = 1j * C74 * (s14)
        m6 = 1j * C76 * (s15)
        m7 = 1j * C77 * (s16)
        m8 = 1j * C78 * (s17)

        # Op 11
        s18 = s9 - m1

        # Op 12
        s27 = m5 + m6
        s25 = m5 - m6

        # Op 13
        # Type 2
        s29 = m5 + m7
        s26 = s25 - m7

        # Op 14
        s19 = s18 + m2
        s21 = s18 - m2

        # Op 15
        # Type 2
        s20 = s19 + m3
        s23 = s18 - m3

        # Op 16
        # Type 2
        s30 = s29 + m8
        s28 = s27 - m8

        # Op 17
        # Type 2
        s22 = s21 + m4
        s24 = s23 - m4

        # Op 18
        s32 = s20 + s26  # (m0+m1)+m2+m3-m5-m6-m7
        s31 = s20 - s26  # (m0+m1)+m2+m3+m5+m6+m7

        # Op 19
        s34 = s22 + s28  # (m0+m1)-m2-m4-m5+m6+m8
        s33 = s22 - s28  # (m0+m1)-m2-m4+m5-m6-m8

        # Op 20
        s36 = s24 + s30  # (m0+m1)-m3+m4-m5+m7-m8
        s35 = s24 - s30  # (m0+m1)-m3+m4+m5-m7+m8

        return s9, s31, s33, s36, s35, s34, s32
