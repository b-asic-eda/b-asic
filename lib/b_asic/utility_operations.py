"""
B-ASIC Utility Operations Module.

Contains some operations that are not really operations, but needed for other reasons.
"""

import random
from collections.abc import Sequence

import apytypes as apy

from b_asic.graph_component import Name, TypeName
from b_asic.operation import AbstractOperation, ResultKey, _ComplexPair
from b_asic.port import SignalSourceProvider
from b_asic.signal_type import SignalType
from b_asic.types import Num, ShapeCoordinates


class Probe(AbstractOperation):
    """
    Observe a signal under a stable, user-supplied name during simulation.

    A probe has one input and no outputs. Attach it as a branch before creating
    the SFG, for example ``Probe(value, name="accumulator")``. Fetch its trace
    using ``sfg.find_result_keys_by_name("accumulator")`` and ``sim.results``.
    Duplicate names return multiple keys, as for other named operations.

    Probes do not evaluate or quantize their input. They retain observed branches
    during graph simplification, but are removed, together with branches used
    only by probes, before scheduling. Complex-to-real conversion preserves
    the probe's name and reconstructs its complex input for observation only.

    Parameters
    ----------
    in0 : :class:`~b_asic.port.SignalSourceProvider`, optional
        Signal to observe.
    name : :data:`~b_asic.types.Name`, optional
        Name used to look up the recorded signal.
    signal_type : :class:`~b_asic.signal_type.SignalType`, optional
        Logical input type. Inferred from the connected signal when omitted.
    """

    __slots__ = ()
    _polymorphic_signal_types = frozenset(SignalType)
    is_linear = True

    def __init__(
        self,
        in0: SignalSourceProvider | None = None,
        name: Name = "",
        signal_type: SignalType | None = None,
    ) -> None:
        super().__init__(
            input_count=1,
            output_count=0,
            input_sources=[in0],
            name=name,
            latency_offsets={"in0": 0},
            execution_time=0,
        )
        self.signal_type = signal_type

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("probe")

    @property
    def latency(self) -> int:
        return 0

    def key(self, index: int = 0, prefix: str = "") -> ResultKey:
        """Return the observation key; index zero denotes the observed input."""
        if index != 0:
            raise IndexError("A Probe has only one observation (index 0)")
        return ResultKey(prefix or "0")

    def evaluate(self, *args, **kwargs) -> None:
        raise TypeError("Probe records its input without evaluating it")

    def get_plot_coordinates(
        self,
    ) -> tuple[ShapeCoordinates, ShapeCoordinates]:
        outline = ((0, 0.5), (0.25, 1), (0.5, 0.5), (0.25, 0), (0, 0.5))
        return outline, outline


class ComplexToReal(AbstractOperation):
    """
    Split a complex signal into its real and imaginary parts.

    Output 0 is the real part and output 1 is the imaginary part. Both outputs
    are real signals. Used at complex SFG interfaces by
    :meth:`~b_asic.sfg.SFG.complex_to_real` with ``split_io=False``.

    Parameters
    ----------
    in0 : :class:`~b_asic.port.SignalSourceProvider`, optional
        Complex input signal.
    name : :data:`~b_asic.types.Name`, optional
        Operation name.
    """

    __slots__ = ()

    def __init__(
        self, in0: SignalSourceProvider | None = None, name: Name = ""
    ) -> None:
        super().__init__(
            input_count=1,
            output_count=2,
            input_sources=[in0],
            name=name,
            latency=0,
            execution_time=0,
        )

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("c2r")

    def _sympy(self, inputs, output_index, context):
        function = context.sp.re if output_index == 0 else context.sp.im
        return function(inputs[0])

    def evaluate(self, a, data_type=None) -> tuple[Num, Num]:
        if isinstance(a, SignalSourceProvider):
            raise TypeError("ComplexToReal requires a numeric input")
        return (
            self._cast_to_data_type(a.real, data_type),
            self._cast_to_data_type(a.imag, data_type),
        )

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        from b_asic.core_operations import Constant  # noqa: PLC0415

        return [
            _ComplexPair(inputs[0].re, Constant(0)),
            _ComplexPair(inputs[0].im, Constant(0)),
        ]


class RealToComplex(AbstractOperation):
    """
    Join real and imaginary signals into a complex signal.

    Both inputs must be real. Input 0 supplies the real part and input 1 the
    imaginary part. Used at complex SFG interfaces by
    :meth:`~b_asic.sfg.SFG.complex_to_real` with ``split_io=False``.

    Parameters
    ----------
    in0, in1 : :class:`~b_asic.port.SignalSourceProvider`, optional
        Real and imaginary input signals, respectively.
    name : :data:`~b_asic.types.Name`, optional
        Operation name.
    """

    __slots__ = ()

    def __init__(
        self,
        in0: SignalSourceProvider | None = None,
        in1: SignalSourceProvider | None = None,
        name: Name = "",
    ) -> None:
        super().__init__(
            input_count=2,
            output_count=1,
            input_sources=[in0, in1],
            name=name,
            latency=0,
            execution_time=0,
        )

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("r2c")

    def _sympy(self, inputs, output_index, context):
        return inputs[0] + context.sp.I * inputs[1]

    def evaluate(self, a, b, data_type=None) -> Num:
        # Preserve the exact component bits, including formats wider than a
        # Python float. Joining already quantized parts adds no rounding.
        if isinstance(a, apy.APyFixed) and isinstance(b, apy.APyFixed):
            int_bits = max(a.int_bits, b.int_bits)
            frac_bits = max(a.frac_bits, b.frac_bits)
            a = a.cast(int_bits=int_bits, frac_bits=frac_bits)
            b = b.cast(int_bits=int_bits, frac_bits=frac_bits)
            value = apy.APyCFixed(
                (a.to_bits(), b.to_bits()), int_bits=int_bits, frac_bits=frac_bits
            )
            return self._cast_to_data_type(value, data_type)
        if (
            isinstance(a, apy.APyFloat)
            and isinstance(b, apy.APyFloat)
            and (a.exp_bits, a.man_bits, a.bias) == (b.exp_bits, b.man_bits, b.bias)
        ):
            value = apy.APyCFloat(
                (a.sign, b.sign),
                (a.exp, b.exp),
                (a.man, b.man),
                exp_bits=a.exp_bits,
                man_bits=a.man_bits,
                bias=a.bias,
            )
            return self._cast_to_data_type(value, data_type)
        # FastSimulation represents real scalar values as complex numbers too.
        if isinstance(a, complex) and a.imag == 0:
            a = a.real
        if isinstance(b, complex) and b.imag == 0:
            b = b.real
        return self._cast_to_data_type(complex(float(a), float(b)), data_type)

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        sinks.extend((Sink(inputs[0].im), Sink(inputs[1].im)))
        return [_ComplexPair(inputs[0].re, inputs[1].re)]


class DontCare(AbstractOperation):
    """
    Dont-care operation.

    Used for ignoring the input to another operation and thus avoiding dangling input nodes.
    SymPy export uses ``nan`` as a placeholder, which disappears when the
    consuming operation ignores that input.

    Parameters
    ----------
    name : :data:`~b_asic.types.Name`, optional
        Operation name.
    """

    _polymorphic_signal_types = frozenset(SignalType)

    __slots__ = ("_name",)
    _name: Name

    is_linear = True

    def __init__(self, name: Name = "", signal_type: SignalType | None = None) -> None:
        """Construct a DontCare operation."""
        super().__init__(
            input_count=0,
            output_count=1,
            name=name,
            latency_offsets={"out0": 0},
            execution_time=0,
        )
        self.signal_type = signal_type

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("dontcare")

    def _sympy(self, inputs, output_index, context):
        return context.sp.nan

    def evaluate(self, data_type=None) -> float:
        # Evaluate to random to flush out errors
        res = random.random()
        return self._cast_to_data_type(res, data_type)

    @property
    def latency(self) -> int:
        return 0

    def __repr__(self) -> str:
        return "DontCare()"

    def __str__(self) -> str:
        return "dontcare"

    def get_plot_coordinates(
        self,
    ) -> tuple[ShapeCoordinates, ShapeCoordinates]:
        # Doc-string inherited
        return (
            (
                (-0.5, 0),
                (-0.5, 1),
                (-0.25, 1),
                (0, 0.5),
                (-0.25, 0),
                (-0.5, 0),
            ),
            (
                (-0.5, 0),
                (-0.5, 1),
                (-0.25, 1),
                (0, 0.5),
                (-0.25, 0),
                (-0.5, 0),
            ),
        )

    def get_input_coordinates(self) -> ShapeCoordinates:
        # doc-string inherited
        return ()

    def get_output_coordinates(self) -> ShapeCoordinates:
        # doc-string inherited
        return ((0, 0.5),)

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        """Build real and imaginary output pairs for this operation."""
        from b_asic.complex_conversion import _componentwise  # noqa: PLC0415

        return _componentwise(self, inputs, sinks)


class Sink(AbstractOperation):
    """
    Sink operation.

    Used for ignoring the output from another operation to avoid dangling output nodes.

    Parameters
    ----------
    in0 : SignalSourceProvider, optional
        Source of the unused output. A string is accepted as a positional name
        for compatibility with earlier versions.
    name : :data:`~b_asic.types.Name`, optional
        Operation name.
    """

    _polymorphic_signal_types = frozenset(SignalType)

    __slots__ = ("_name",)
    _name: Name

    is_linear = True

    def __init__(
        self,
        in0: SignalSourceProvider | Name | None = None,
        name: Name = "",
        signal_type: SignalType | None = None,
    ) -> None:
        """Construct a Sink operation."""
        if isinstance(in0, str):
            name, in0 = in0, None
        super().__init__(
            input_count=1,
            output_count=0,
            name=name,
            input_sources=[in0],
            latency_offsets={"in0": 0},
            execution_time=0,
        )
        self.signal_type = signal_type

    @classmethod
    def type_name(cls) -> TypeName:
        return TypeName("sink")

    def evaluate(self) -> None:
        raise NotImplementedError

    @property
    def latency(self) -> int:
        return 0

    def __repr__(self) -> str:
        return "Sink()"

    def __str__(self) -> str:
        return "sink"

    def get_plot_coordinates(
        self,
    ) -> tuple[ShapeCoordinates, ShapeCoordinates]:
        # Doc-string inherited
        return (
            ((0, 0), (0, 1), (0.25, 1), (0.5, 0.5), (0.25, 0), (0, 0)),
            ((0, 0), (0, 1), (0.25, 1), (0.5, 0.5), (0.25, 0), (0, 0)),
        )

    def get_input_coordinates(self) -> ShapeCoordinates:
        # doc-string inherited
        return ((0, 0.5),)

    def get_output_coordinates(self) -> ShapeCoordinates:
        # doc-string inherited
        return ()

    def _complex_to_real(
        self, inputs: Sequence[_ComplexPair], sinks: list["Sink"], **kwargs
    ) -> Sequence[_ComplexPair]:
        """Build real and imaginary output pairs for this operation."""
        sinks.extend((Sink(inputs[0].re), Sink(inputs[0].im)))
        return []
