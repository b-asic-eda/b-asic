"""
B-ASIC WDF Operations Module.

Contains wave digital filter adaptors.
"""

from collections.abc import Iterable
from typing import TYPE_CHECKING

from b_asic.core_operations import (
    Addition,
    Constant,
    ConstantMultiplication,
    Negation,
    Subtraction,
    _zero_inputs,
)
from b_asic.graph_component import Name, TypeName
from b_asic.operation import AbstractOperation
from b_asic.port import SignalSourceProvider
from b_asic.types import Num

if TYPE_CHECKING:
    from b_asic.sfg import SFG


class _Adaptor(AbstractOperation):
    """Shared propagation hooks for stateless WDF adaptors."""

    __slots__ = ()

    def _constant_propagation(self) -> "SFG | None":
        folded = super()._constant_propagation()
        if folded is not None:
            return folded
        zeros = _zero_inputs(self)
        return self._arithmetic_sfg(zeros, set()) if zeros else None

    def _sink_propagation(self) -> "SFG | None":
        from b_asic.utility_operations import Sink  # noqa: PLC0415

        unused = {
            index
            for index, output in enumerate(self.outputs)
            if all(
                signal.destination is not None
                and isinstance(signal.destination.operation, Sink)
                for signal in output.signals
            )
        }
        if len(unused) == self.output_count:
            return super()._sink_propagation()
        return self._arithmetic_sfg(_zero_inputs(self), unused) if unused else None

    def _arithmetic_sfg(self, zeros: set[int], unused: set[int]) -> "SFG":
        from b_asic.sfg import SFG  # noqa: PLC0415
        from b_asic.special_operations import Input, Output  # noqa: PLC0415
        from b_asic.utility_operations import DontCare  # noqa: PLC0415

        inputs = [Input() for _ in self.inputs]
        sources = [
            Constant(0) if i in zeros else source for i, source in enumerate(inputs)
        ]
        results = self._arithmetic_outputs(sources, zeros, unused)
        replacement = SFG(
            inputs,
            [
                Output(DontCare() if index in unused else result)
                for index, result in enumerate(results)
            ],
        )
        # Simplify the generated arithmetic even for a target restricted to
        # adaptor operations, and discard computations for unused outputs.
        return replacement.constant_propagation()

    def _arithmetic_outputs(
        self,
        inputs: list[SignalSourceProvider],
        zeros: set[int],
        unused: set[int],
    ) -> list[SignalSourceProvider]:
        raise NotImplementedError


def _scale(value: Num, source: SignalSourceProvider) -> SignalSourceProvider:
    """Avoid adding a multiplier for trivial coefficients."""
    if value == 0:
        return Constant(0)
    if value == 1:
        return source
    if value == -1:
        return Negation(source)
    return ConstantMultiplication(value, source)


class SymmetricTwoportAdaptor(_Adaptor):
    r"""
    Wave digital filter symmetric twoport-adaptor operation.

    .. math::

        y_0 & = x_1 + \text{value}\times\left(x_1 - x_0\right)\\
        y_1 & = x_0 + \text{value}\times\left(x_1 - x_0\right)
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
    is_swappable = True

    def __init__(
        self,
        value: Num = 0,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = None,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = None,
    ) -> None:
        """Construct a SymmetricTwoportAdaptor operation."""
        super().__init__(
            input_count=2,
            output_count=2,
            name=Name(name),
            input_sources=[in0, in1],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.value = value

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("sym2p")

    def _sympy(self, inputs, output_index, context):
        a, b = inputs
        correction = context.coefficient(self) * (b - a)
        return (b if output_index == 0 else a) + correction

    def evaluate(self, a, b, data_type=None) -> Num:
        tmp = self.value * (b - a)
        return b + tmp, a + tmp

    @property
    def value(self) -> Num:
        """Get the constant value of this operation."""
        return self.param("value")

    @value.setter
    def value(self, value: Num) -> None:
        """Set the constant value of this operation."""
        if -1 <= value <= 1:
            self.set_param("value", value)
        else:
            raise ValueError("value must be between -1 and 1 (inclusive)")

    def swap_io(self, force: bool = False) -> None:
        # Swap inputs and outputs and change sign of coefficient
        self._input_ports.reverse()
        for i, ip in enumerate(self._input_ports):
            ip._index = i
        self._output_ports.reverse()
        for i, op in enumerate(self._output_ports):
            op._index = i
        self.set_param("value", -self.value)

    def _constant_propagation(self) -> "SFG | None":
        folded = super()._constant_propagation()
        if folded is not None:
            return folded
        if self.value == 0:
            from b_asic.sfg import SFG  # noqa: PLC0415
            from b_asic.special_operations import Input, Output  # noqa: PLC0415

            inputs = [Input(), Input()]
            return SFG(inputs, [Output(inputs[1]), Output(inputs[0])])
        return None

    def _arithmetic_outputs(self, inputs, zeros, unused):
        a, b = inputs
        if 0 in zeros:
            tmp = _scale(self.value, b)
        elif 1 in zeros:
            tmp = _scale(-self.value, a)
        else:
            tmp = _scale(self.value, Subtraction(b, a))
        return [Addition(b, tmp), Addition(a, tmp)]


class _SeriesParallelAdaptor(_Adaptor):
    """Series or parallel adaptor with a dependent final port."""

    __slots__ = ()

    is_linear = True
    is_swappable = True
    _reflection_free = False

    def normalize(self) -> None:
        """
        Minimize stored coefficients by swapping port pairs in place.

        Make the largest coefficient implicit, keeping the current dependent
        port on ties. Reflection-free adaptors keep port 1 fixed, so the two
        remaining coefficients sum to 1 instead of 2.
        """
        value = self.param("value")
        scalar = self.input_count == 2 or self._reflection_free
        stored = [value] if scalar else list(value)
        total = 1 if self._reflection_free else 2
        stored_sum = sum(stored)
        index = stored.index(max(stored))
        # Compare before subtracting to avoid breaking ties through roundoff.
        if stored_sum + stored[index] <= total:
            return

        stored[index] = total - stored_sum
        self.set_param("value", stored[0] if scalar else tuple(stored))
        last = self.input_count - 1
        for ports in (self._input_ports, self._output_ports):
            ports[index], ports[last] = ports[last], ports[index]
            ports[index]._index = index
            ports[last]._index = last


class SeriesTwoportAdaptor(_SeriesParallelAdaptor):
    r"""
    Wave digital filter series twoport-adaptor operation.

    .. math::

        y_0 & = x_0 - \text{value}\times\left(x_0 + x_1\right)\\
        y_1 & = x_1 - (2-\text{value})\times\left(x_0 + x_1\right)\\
            & = -2x_0 - x_1 + \text{value}\times\left(x_0 + x_1\right)

    Port 1 is the dependent port.
    """

    def __init__(
        self,
        value: Num = 0,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = None,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = None,
    ):
        """Construct a SeriesTwoportAdaptor operation."""
        super().__init__(
            input_count=2,
            output_count=2,
            name=Name(name),
            input_sources=[in0, in1],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.value = value

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("ser2p")

    def _sympy(self, inputs, output_index, context):
        a, b = inputs
        total = a + b
        first = a - context.coefficient(self) * total
        return first if output_index == 0 else -(total + first)

    def evaluate(self, a, b, data_type=None):
        s = a + b
        val = self.value
        t = val * s
        y0 = a - t
        y1 = -(s + y0)
        return y0, y1

    def _arithmetic_outputs(self, inputs, zeros, unused):
        a, b = inputs
        total = Addition(a, b)
        if 0 in zeros:
            y0 = _scale(-self.value, b)
        elif 1 in zeros:
            y0 = _scale(1 - self.value, a)
        else:
            y0 = Subtraction(a, _scale(self.value, total))
        if 0 not in unused:
            y1 = Negation(Addition(total, y0))
        elif 0 in zeros:
            y1 = _scale(self.value - 1, b)
        elif 1 in zeros:
            y1 = _scale(self.value - 2, a)
        else:
            y1 = Subtraction(b, _scale(2 - self.value, total))
        return [y0, y1]

    @property
    def value(self) -> Num:
        """Get the constant value of this operation."""
        return self.param("value")

    @value.setter
    def value(self, value: Num) -> None:
        """Set the constant value of this operation."""
        if 0 <= value <= 2:
            self.set_param("value", value)
        else:
            raise ValueError("value must be between 0 and 2 (inclusive)")

    def swap_io(self, force: bool = False) -> None:
        # Swap inputs and outputs and, hence, which port is dependent
        self._input_ports.reverse()
        for i, ip in enumerate(self._input_ports):
            ip._index = i
        self._output_ports.reverse()
        for i, op in enumerate(self._output_ports):
            op._index = i
        self.set_param("value", 2 - self.value)


class ParallelTwoportAdaptor(_SeriesParallelAdaptor):
    r"""
    Wave digital filter parallel twoport-adaptor operation.

    .. math::

        y_0 & = - x_0 + \text{value}\times x_0 + (2 - \text{value}) \times x_1\\
            & = 2x_1 - x_0 + \text{value}\times \left(x_0 - x_1\right)\\
        y_1 & = - x_1 + \text{value}\times x_0 + (2 - \text{value}) \times x_1\\
            & = x_1 + \text{value}\times\left(x_0 - x_1\right)

    Port 1 is the dependent port.
    """

    def __init__(
        self,
        value: Num = 0,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = None,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = None,
    ):
        """Construct a ParallelTwoportAdaptor operation."""
        super().__init__(
            input_count=2,
            output_count=2,
            name=Name(name),
            input_sources=[in0, in1],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.value = value

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("par2p")

    def _sympy(self, inputs, output_index, context):
        a, b = inputs
        difference = b - a
        second = b - context.coefficient(self) * difference
        return second + difference if output_index == 0 else second

    def evaluate(self, a, b, data_type=None):
        s = b - a
        val = self.value
        t = val * s
        y1 = b - t
        y0 = y1 + s
        return y0, y1

    def _arithmetic_outputs(self, inputs, zeros, unused):
        a, b = inputs
        if 0 in zeros:
            y1 = _scale(1 - self.value, b)
            y0 = Addition(y1, b)
        elif 1 in zeros:
            y1 = _scale(self.value, a)
            y0 = Subtraction(y1, a)
        else:
            difference = Subtraction(b, a)
            y1 = Subtraction(b, _scale(self.value, difference))
            y0 = Addition(y1, difference)
        return [y0, y1]

    @property
    def value(self) -> Num:
        """Get the constant value of this operation."""
        return self.param("value")

    @value.setter
    def value(self, value: Num) -> None:
        """Set the constant value of this operation."""
        if 0 <= value <= 2:
            self.set_param("value", value)
        else:
            raise ValueError("value must be between 0 and 2 (inclusive)")

    def swap_io(self, force: bool = False) -> None:
        # Swap inputs and outputs and, hence, which port is dependent
        self._input_ports.reverse()
        for i, ip in enumerate(self._input_ports):
            ip._index = i
        self._output_ports.reverse()
        for i, op in enumerate(self._output_ports):
            op._index = i
        self.set_param("value", 2 - self.value)


class SeriesThreeportAdaptor(_SeriesParallelAdaptor):
    r"""
    Wave digital filter series threeport-adaptor operation.

    .. math::

        y_0 & = x_0 - \text{value}_0\times\left(x_0 + x_1 + x_2\right)\\
        y_1 & = x_1 - \text{value}_1\times\left(x_0 + x_1 + x_2\right)\\
        y_2 & = x_2 - \left(2 - \text{value}_0 - \text{value}_1\right)\times\left(x_0
                + x_1 + x_2\right)

    Port 2 is the dependent port.
    """

    def __init__(
        self,
        value: tuple[Num, Num] = (0, 0),
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        in2: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = None,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = None,
    ):
        """Construct a SeriesThreeportAdaptor operation."""
        super().__init__(
            input_count=3,
            output_count=3,
            name=Name(name),
            input_sources=[in0, in1, in2],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.value = value

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("ser3p")

    def _sympy(self, inputs, output_index, context):
        a, b, c = inputs
        total = a + b + c
        first = a - context.coefficient(self, 0) * total
        second = b - context.coefficient(self, 1) * total
        return (first, second, -(first + second + total))[output_index]

    def evaluate(self, a, b, c, data_type=None):
        s = a + b + c
        val0, val1 = self.value
        y0 = a - val0 * s
        y1 = b - val1 * s
        y2 = -(y0 + y1 + s)
        return y0, y1, y2

    def _arithmetic_outputs(self, inputs, zeros, unused):
        a, b, c = inputs
        total = Addition(Addition(a, b), c)
        val0, val1 = self.value
        y0 = Subtraction(a, _scale(val0, total))
        y1 = Subtraction(b, _scale(val1, total))
        y2 = (
            Subtraction(_scale(val0 + val1 - 1, total), Addition(a, b))
            if {0, 1} <= unused
            else Negation(Addition(Addition(y0, y1), total))
        )
        return [y0, y1, y2]

    @property
    def value(self) -> tuple[Num, Num]:
        """Get the constant value of this operation."""
        return self.param("value")

    @value.setter
    def value(self, value: tuple[Num, Num]) -> None:
        """Set the constant value of this operation."""
        if not all(0 <= v <= 2 for v in value):
            raise ValueError("each value must be between 0 and 2 (inclusive)")
        if 0 <= sum(value) <= 2:
            self.set_param("value", value)
        else:
            raise ValueError("sum of values must be between 0 and 2 (inclusive)")


class ReflectionFreeSeriesThreeportAdaptor(_SeriesParallelAdaptor):
    r"""
    Wave digital filter reflection free series threeport-adaptor operation.

    .. math::

        y_0 & = x_0 - \text{value}\times\left(x_0 + x_1 + x_2\right)\\
        y_1 & = -x_0 - x_2\\
        y_2 & = x_2 - \left(1 - \text{value}\right)\times\left(x_0
                + x_1 + x_2\right) \\
            & = -x_0 - x_1 + \text{value}\times\left(x_0
                    + x_1 + x_2\right)

    Port 1 is the reflection-free port and port 2 is the dependent port.
    """

    _reflection_free = True

    def __init__(
        self,
        value: Num = 0,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        in2: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = None,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = None,
    ):
        """Construct a ReflectionFreeSeriesThreeportAdaptor operation."""
        super().__init__(
            input_count=3,
            output_count=3,
            name=Name(name),
            input_sources=[in0, in1, in2],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.value = value

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("rfs3p")

    def _sympy(self, inputs, output_index, context):
        a, b, c = inputs
        total = a + c
        first = a - context.coefficient(self) * (b + total)
        return (first, -total, -(first + b))[output_index]

    def evaluate(self, a, b, c, data_type=None):
        s = a + c
        y1 = -s
        y0 = a - self.value * (b + s)
        y2 = -(y0 + b)
        return y0, y1, y2

    def _arithmetic_outputs(self, inputs, zeros, unused):
        a, b, c = inputs
        total = Addition(a, c)
        y1 = Negation(total)
        product = _scale(self.value, Addition(b, total))
        y0 = Subtraction(a, product)
        y2 = (
            Subtraction(product, Addition(a, b))
            if 0 in unused
            else Negation(Addition(y0, b))
        )
        return [y0, y1, y2]

    @property
    def value(self) -> Num:
        """Get the constant value of this operation."""
        return self.param("value")

    @value.setter
    def value(self, value: Num) -> None:
        """Set the constant value of this operation."""
        if 0 <= value <= 1:
            self.set_param("value", value)
        else:
            raise ValueError("value must be between 0 and 1 (inclusive)")

    def inputs_required_for_output(self, output_index: int) -> Iterable[int]:
        """
        Get the input indices of all inputs in this operation whose values are
        required in order to evaluate the output at the given output index.
        """
        if output_index == 1:
            return (0, 2)
        return super().inputs_required_for_output(output_index)


class ParallelThreePortAdaptor(_SeriesParallelAdaptor):
    r"""
    Wave digital filter parallel threeport-adaptor operation.

    .. math::

        s & = \text{value}_0 x_0 + \text{value}_1 x_1
                + (2 - \text{value}_0 - \text{value}_1) x_2\\
        y_0 & = s - x_0\\
        y_1 & = s - x_1\\
        y_2 & = s - x_2

    Port 2 is the dependent port. Both coefficients must be between 0 and 2
    and their sum must not exceed 2.
    """

    def __init__(
        self,
        value: tuple[Num, Num] = (0, 0),
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        in2: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = None,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = None,
    ):
        """Construct a ParallelThreePortAdaptor operation."""
        super().__init__(
            input_count=3,
            output_count=3,
            name=Name(name),
            input_sources=[in0, in1, in2],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.value = value

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("par3p")

    def _sympy(self, inputs, output_index, context):
        a, b, c = inputs
        difference0 = c - a
        difference1 = c - b
        third = (
            c
            - context.coefficient(self, 0) * difference0
            - context.coefficient(self, 1) * difference1
        )
        return (third + difference0, third + difference1, third)[output_index]

    def evaluate(self, a, b, c, data_type=None):
        val0, val1 = self.value
        difference0 = c - a
        difference1 = c - b
        y2 = c - val0 * difference0 - val1 * difference1
        return y2 + difference0, y2 + difference1, y2

    def _arithmetic_outputs(self, inputs, zeros, unused):
        a, b, c = inputs
        val0, val1 = self.value
        difference0 = Subtraction(c, a)
        difference1 = Subtraction(c, b)
        y2 = Subtraction(
            Subtraction(c, _scale(val0, difference0)), _scale(val1, difference1)
        )
        return [Addition(y2, difference0), Addition(y2, difference1), y2]

    @property
    def value(self) -> tuple[Num, Num]:
        """Get the coefficients of this operation."""
        return self.param("value")

    @value.setter
    def value(self, value: tuple[Num, Num]) -> None:
        """Set the coefficients of this operation."""
        if len(value) != 2:
            raise ValueError("exactly two values must be supplied")
        if not all(0 <= v <= 2 for v in value):
            raise ValueError("each value must be between 0 and 2 (inclusive)")
        if sum(value) > 2:
            raise ValueError("sum of values must be between 0 and 2 (inclusive)")
        self.set_param("value", value)


class ReflectionFreeParallelThreePortAdaptor(_SeriesParallelAdaptor):
    r"""
    Wave digital filter reflection free parallel threeport-adaptor operation.

    .. math::

        y_1 & = \text{value} x_0 + (1 - \text{value}) x_2\\
        y_0 & = y_1 + x_1 - x_0\\
        y_2 & = y_1 + x_1 - x_2

    Port 1 is the reflection-free port and port 2 is the dependent port.
    The coefficient must be between 0 and 1.
    """

    _reflection_free = True

    def __init__(
        self,
        value: Num = 0,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        in2: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = None,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = None,
    ):
        """Construct a ReflectionFreeParallelThreePortAdaptor operation."""
        super().__init__(
            input_count=3,
            output_count=3,
            name=Name(name),
            input_sources=[in0, in1, in2],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.value = value

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("rfp3p")

    def _sympy(self, inputs, output_index, context):
        a, b, c = inputs
        product = context.coefficient(self) * (a - c)
        second = c + product
        return (second + b - a, second, b + product)[output_index]

    def evaluate(self, a, b, c, data_type=None):
        product = self.value * (a - c)
        y1 = c + product
        return y1 + b - a, y1, b + product

    def _arithmetic_outputs(self, inputs, zeros, unused):
        a, b, c = inputs
        product = _scale(self.value, Subtraction(a, c))
        y1 = Addition(c, product)
        return [Subtraction(Addition(y1, b), a), y1, Addition(b, product)]

    @property
    def value(self) -> Num:
        """Get the coefficient of this operation."""
        return self.param("value")

    @value.setter
    def value(self, value: Num) -> None:
        """Set the coefficient of this operation."""
        if not 0 <= value <= 1:
            raise ValueError("value must be between 0 and 1 (inclusive)")
        self.set_param("value", value)

    def inputs_required_for_output(self, output_index: int) -> Iterable[int]:
        """Return input indices required to evaluate the requested output."""
        if output_index == 1:
            return (0, 2)
        return super().inputs_required_for_output(output_index)


class _FourPortAdaptor(_SeriesParallelAdaptor):
    """Four-port adaptor with three independent coefficients."""

    def __init__(
        self,
        value: tuple[Num, Num, Num] = (0, 0, 0),
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        in2: SignalSourceProvider | None = None,
        in3: SignalSourceProvider | None = None,
        name: Name = Name(""),
        latency: int | None = None,
        latency_offsets: dict[str, int] | None = None,
        execution_time: int | None = None,
    ):
        super().__init__(
            input_count=4,
            output_count=4,
            name=Name(name),
            input_sources=[in0, in1, in2, in3],
            latency=latency,
            latency_offsets=latency_offsets,
            execution_time=execution_time,
        )
        self.value = value

    @property
    def value(self) -> tuple[Num, Num, Num]:
        """Return the coefficients of ports 0, 1, and 2."""
        return self.param("value")

    @value.setter
    def value(self, value: tuple[Num, Num, Num]) -> None:
        if len(value) != 3:
            raise ValueError("exactly three values must be supplied")
        if not all(0 <= v <= 2 for v in value):
            raise ValueError("each value must be between 0 and 2 (inclusive)")
        if sum(value) > 2:
            raise ValueError("sum of values must be between 0 and 2 (inclusive)")
        self.set_param("value", tuple(value))

    def _symbolic_weights(self, context):
        values = [context.coefficient(self, i) for i in range(3)]
        return (*values, 2 - sum(values))

    def swap_io(self, force: bool = False) -> None:
        """Reverse the port pairs and their corresponding coefficients."""
        _, v1, v2 = self.value
        self.value = (2 - sum(self.value), v2, v1)
        for ports in (self._input_ports, self._output_ports):
            ports.reverse()
            for index, port in enumerate(ports):
                port._index = index


class SeriesFourPortAdaptor(_FourPortAdaptor):
    r"""
    Wave digital filter series four-port adaptor.

    The three coefficients must be nonnegative and sum to at most 2.
    Port 3 is the dependent port. A coefficient of 1 makes the corresponding
    port reflection-free, e.g. port 1 for ``value=(0.25, 1, 0.5)``.

    .. math::

        s & = x_0 + x_1 + x_2 + x_3\\
        y_0 & = x_0 - \text{value}_0 s\\
        y_1 & = x_1 - \text{value}_1 s\\
        y_2 & = x_2 - \text{value}_2 s\\
        y_3 & = x_3 - (2 - \text{value}_0 - \text{value}_1 - \text{value}_2) s
    """

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("ser4p")

    def _sympy(self, inputs, output_index, context):
        weight = self._symbolic_weights(context)[output_index]
        return inputs[output_index] - weight * sum(inputs)

    def evaluate(self, a, b, c, d, data_type=None):
        v0, v1, v2 = self.value
        total = (a + b) + (c + d)
        y0 = a - v0 * total
        y1 = b - v1 * total
        y2 = c - v2 * total
        return y0, y1, y2, -((y0 + y1) + (y2 + total))

    def _arithmetic_outputs(self, inputs, zeros, unused):
        a, b, c, d = inputs
        total = Addition(Addition(a, b), Addition(c, d))
        v0, v1, v2 = self.value
        y0 = Subtraction(a, _scale(v0, total))
        y1 = Subtraction(b, _scale(v1, total))
        y2 = Subtraction(c, _scale(v2, total))
        # Do not keep discarded outputs alive just to compute the dependent port.
        if unused:
            y3 = Subtraction(d, _scale(2 - sum(self.value), total))
        else:
            y3 = Negation(Addition(Addition(y0, y1), Addition(y2, total)))
        return [y0, y1, y2, y3]


class ParallelFourPortAdaptor(_FourPortAdaptor):
    r"""
    Wave digital filter parallel four-port adaptor.

    The three coefficients must be nonnegative and sum to at most 2.
    Port 3 is the dependent port. A coefficient of 1 makes the corresponding
    port reflection-free, e.g. port 1 for ``value=(0.25, 1, 0.5)``.

    .. math::

        s & = \text{value}_0 x_0 + \text{value}_1 x_1 + \text{value}_2 x_2
              + (2 - \text{value}_0 - \text{value}_1 - \text{value}_2) x_3\\
        y_0 & = s - x_0\\
        y_1 & = s - x_1\\
        y_2 & = s - x_2\\
        y_3 & = s - x_3
    """

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("par4p")

    def _sympy(self, inputs, output_index, context):
        values = self._symbolic_weights(context)
        total = sum(v * x for v, x in zip(values, inputs, strict=True))
        return total - inputs[output_index]

    def evaluate(self, a, b, c, d, data_type=None):
        v0, v1, v2 = self.value
        d0, d1, d2 = d - a, d - b, d - c
        y3 = (d - v0 * d0) - (v1 * d1 + v2 * d2)
        return y3 + d0, y3 + d1, y3 + d2, y3

    def _arithmetic_outputs(self, inputs, zeros, unused):
        a, b, c, d = inputs
        v0, v1, v2 = self.value
        d0, d1, d2 = Subtraction(d, a), Subtraction(d, b), Subtraction(d, c)
        y3 = Subtraction(
            Subtraction(d, _scale(v0, d0)), Addition(_scale(v1, d1), _scale(v2, d2))
        )
        return [Addition(y3, d0), Addition(y3, d1), Addition(y3, d2), y3]
