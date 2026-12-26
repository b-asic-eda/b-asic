"""
B-ASIC signal flow graph generators.

This module contains a number of functions generating digital filters.
"""

from collections.abc import Sequence
from typing import Literal

import numpy as np

from b_asic.core_operations import (
    Addition,
    ConstantMultiplication,
    Name,
    Subtraction,
)
from b_asic.port import OutputPort
from b_asic.sfg import SFG
from b_asic.sfg_generators._validation import _positive_int, _validate_choice
from b_asic.special_operations import Compression, Delay, Expansion, Input, Output


def cic(
    factor: int,
    stages: int = 1,
    differential_delay: int = 1,
    name: str | None = None,
    *,
    mode: Literal["decimation", "interpolation"] = "decimation",
    normalize: bool = False,
    phase: int = 0,
    mult_properties: dict[str, int] | dict[str, dict[str, int]] | None = None,
    add_properties: dict[str, int] | dict[str, dict[str, int]] | None = None,
    sub_properties: dict[str, int] | dict[str, dict[str, int]] | None = None,
) -> SFG:
    r"""
    Generate a conventional cascaded integrator-comb (CIC) filter.

    A decimator has ``stages`` integrators, a compression by ``factor``, and
    ``stages`` combs. An interpolator has ``stages`` combs, an expansion by
    ``factor``, and ``stages`` integrators. The combs always operate at the
    lower sample rate, with ``differential_delay`` delays per comb.

    At the higher sample rate, the equivalent FIR transfer function is

    .. math::

        H(z) = \left(\frac{1-z^{-RM}}{1-z^{-1}}\right)^N
             = \left(\sum_{k=0}^{RM-1} z^{-k}\right)^N,

    where :math:`R` is ``factor``, :math:`M` is ``differential_delay``, and
    :math:`N` is ``stages``. No multipliers are used unless normalization
    requires one. All delay states start at zero.
    Integrators and combs
    have zero-based stage names; the optional normalization multiplier is ``gain``.

    Parameters
    ----------
    factor : int
        Positive integer sample-rate conversion factor, :math:`R`.
    stages : int, default: 1
        Positive number of integrator stages and comb stages, :math:`N`.
    differential_delay : int, default: 1
        Positive comb delay at the lower sample rate, :math:`M`.
        Common configurations use 1 or 2.
    name : str, optional
        Graph name. Defaults to ``"CIC decimator"`` or ``"CIC interpolator"``.
    mode : {"decimation", "interpolation"}, default: "decimation"
        Whether to decrease or increase the sample rate.
    normalize : bool, default: False
        Scale the output to preserve the steady-state level of a constant
        input. Decimation uses :math:`1/(RM)^N`; interpolation uses
        :math:`R/(RM)^N` to compensate for zero insertion.
    phase : int, default: 0
        Retained phase for decimation, or nonzero phase for interpolation,
        in the range :math:`0\le p<R`.
    mult_properties : dictionary, optional
        Properties passed to the normalization
        :class:`~b_asic.core_operations.ConstantMultiplication`, if needed.
    add_properties : dictionary, optional
        Properties passed to each integrator's
        :class:`~b_asic.core_operations.Addition`.
    sub_properties : dictionary, optional
        Properties passed to each comb's
        :class:`~b_asic.core_operations.Subtraction`.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        One input ``x`` and one output ``y``. The output rate is :math:`1/R`
        times the input rate for decimation and :math:`R` times it for
        interpolation.

    Notes
    -----
    Simulate the graph with :class:`~b_asic.simulation.Simulation`.
    Use :meth:`~b_asic.sfg.SFG.to_single_rate` before scheduling.

    Examples
    --------
    A three-stage decimator by eight with the usual unit comb delay:

    >>> decimator = cic(8, stages=3)

    An interpolator by four with a two-sample comb delay and unity DC gain:

    >>> interpolator = cic(
    ...     4, stages=3, differential_delay=2, mode="interpolation", normalize=True
    ... )
    """
    for parameter, value in (
        ("factor", factor),
        ("stages", stages),
        ("differential_delay", differential_delay),
    ):
        _positive_int(value, parameter)
    _validate_choice(mode, "mode", ("decimation", "interpolation"))

    converter = (
        Compression(factor, phase=phase, name="decimator")
        if mode == "decimation"
        else Expansion(factor, phase=phase, name="interpolator")
    )

    def integrators(source: OutputPort) -> OutputPort:
        for i in range(stages):
            delay = Delay(name=f"integrator_state[{i}]")
            total = Addition(
                source, delay, **{"name": f"integrator[{i}]", **(add_properties or {})}
            )
            delay.input(0).connect(total)
            source = total.output(0)
        return source

    def combs(source: OutputPort) -> OutputPort:
        for i in range(stages):
            delayed = source
            for k in range(differential_delay):
                delayed = Delay(delayed, name=f"comb_delay[{i},{k}]").output(0)
            source = Subtraction(
                source, delayed, **{"name": f"comb[{i}]", **(sub_properties or {})}
            ).output(0)
        return source

    input_op = Input(name="x")
    before, after = (
        (integrators, combs) if mode == "decimation" else (combs, integrators)
    )
    converter.input(0).connect(before(input_op.output(0)))
    source = after(converter.output(0))
    if normalize:
        gain = (factor * differential_delay) ** stages
        if mode == "interpolation":
            gain //= factor
        if gain != 1:
            source = ConstantMultiplication(
                1 / gain, source, **{"name": "gain", **(mult_properties or {})}
            ).output(0)
    if name is None:
        name = "CIC decimator" if mode == "decimation" else "CIC interpolator"
    return SFG(
        [input_op], [Output(source, name="y")], name=Name(name), _take_ownership=True
    )


def fir(
    coefficients: Sequence[complex],
    name: str | None = None,
    *,
    symmetric: bool = False,
    transposed: bool = False,
    mult_properties: dict[str, int] | dict[str, dict[str, int]] | None = None,
    add_properties: dict[str, int] | dict[str, dict[str, int]] | None = None,
) -> SFG:
    r"""
    Generate a signal flow graph of an FIR filter.

    For impulse response :math:`h_0,\ldots,h_N`, the filter computes

    .. math::

        y[n]=\sum_{i=0}^N h_i x[n-i],\qquad
        H(z)=\sum_{i=0}^N h_i z^{-i}.

    Parameters
    ----------
    coefficients : 1D-array
        Coefficients to use for the FIR filter section.
    name : str, optional
        Graph name. Defaults to ``"Direct-form FIR filter"``.
    symmetric : bool, optional
        Whether to generate a symmetric FIR structure.
    transposed : bool, optional
        Whether to generate a transposed FIR structure.
    mult_properties : dictionary, optional
        Properties passed to :class:`~b_asic.core_operations.ConstantMultiplication`.
    add_properties : dictionary, optional
        Properties passed to :class:`~b_asic.core_operations.Addition`.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        One input ``x`` and one filtered output ``y``.

    Notes
    -----
    Coefficient multipliers are named ``h[i]`` using their original indices,
    including in transposed structures. A symmetric pair shares one multiplier.
    """
    np_coefficients = np.atleast_1d(np.squeeze(np.asarray(coefficients)))
    taps = len(np_coefficients)
    if name is None:
        name = "Direct-form FIR filter"
    if mult_properties is None:
        mult_properties = {}
    if add_properties is None:
        add_properties = {}
    input_op = Input(name="x")
    output = Output(name="y")

    if symmetric and not transposed:
        # Symmetric Direct Form FIR
        delays = [input_op]
        for _ in range(taps - 1):
            delays.append(Delay(delays[-1]))

        add_layer_1 = [
            Addition(delays[i], delays[-i - 1], **add_properties)
            for i in range(taps // 2)
        ]

        if taps == 1:
            muls = [
                ConstantMultiplication(
                    coefficients[0], input_op, **{"name": "h[0]", **mult_properties}
                )
            ]
        else:
            muls = [
                ConstantMultiplication(
                    coefficients[i],
                    add_layer_1[i],
                    **{"name": f"h[{i}]", **mult_properties},
                )
                for i in range(taps // 2)
            ]

        previous_op = muls[0]
        add_layer_2 = []
        for i in range(taps // 2 - 1):
            add_layer_2.append(Addition(previous_op, muls[i + 1], **add_properties))
            previous_op = add_layer_2[-1]

        output <<= add_layer_2[-1] if add_layer_2 else muls[0]
    elif transposed and not symmetric:
        # Transposed Direct Form FIR
        prev_delay = None
        for i, coefficient in enumerate(reversed(np_coefficients)):
            tmp_mul = ConstantMultiplication(
                coefficient,
                input_op,
                **{"name": f"h[{taps - 1 - i}]", **mult_properties},
            )
            tmp_add = (
                tmp_mul
                if prev_delay is None
                else Addition(tmp_mul, prev_delay, **add_properties)
            )
            if i < taps - 1:
                prev_delay = Delay(tmp_add)
        output <<= tmp_add
    elif transposed and symmetric:
        # Transposed Symmetric Direct Form FIR
        prev_delay = None
        cmuls = [
            ConstantMultiplication(
                coef, input_op, **{"name": f"h[{i}]", **mult_properties}
            )
            for i, coef in enumerate(np_coefficients[: (taps + 1) // 2])
        ]
        for i in range(taps):
            tmp_mul = cmuls[i] if i < (taps + 1) // 2 else cmuls[taps - i - 1]
            tmp_add = (
                tmp_mul
                if prev_delay is None
                else Addition(tmp_mul, prev_delay, **add_properties)
            )
            if i < taps - 1:
                prev_delay = Delay(tmp_add)
        output <<= tmp_add
    else:
        # Direct Form FIR
        prev_delay = input_op
        prev_add = None
        for i, coefficient in enumerate(np_coefficients):
            tmp_mul = ConstantMultiplication(
                coefficient, prev_delay, **{"name": f"h[{i}]", **mult_properties}
            )
            prev_add = (
                tmp_mul
                if prev_add is None
                else Addition(tmp_mul, prev_add, **add_properties)
            )
            if i < taps - 1:
                prev_delay = Delay(prev_delay)
        output <<= prev_add

    return SFG([input_op], [output], name=Name(name), _take_ownership=True)


def direct_form_1_iir(
    b: Sequence[complex],
    a: Sequence[complex],
    name: str | None = None,
    *,
    mult_properties: dict[str, int] | dict[str, dict[str, int]] | None = None,
    add_properties: dict[str, int] | dict[str, dict[str, int]] | None = None,
) -> SFG:
    r"""
    Generate a direct-form I IIR filter.

    For :math:`a_0=1`, the transfer function is

    .. math::

        H(z)=\frac{\sum_{i=0}^N b_i z^{-i}}{1+\sum_{i=1}^N a_i z^{-i}}.

    Separate input and output delay lines implement

    .. math::

        y[n]=\sum_{i=0}^N b_i x[n-i]-\sum_{i=1}^N a_i y[n-i].

    Parameters
    ----------
    b : sequence of numbers
        Numerator coefficients :math:`b_0,\ldots,b_N`, with :math:`N\ge 1`.
    a : sequence of numbers
        Denominator coefficients :math:`a_0,\ldots,a_N` of the same length
        as ``b``, with ``a[0] == 1``.
    name : str, optional
        Graph name. Defaults to ``"Direct-form I IIR filter"``.
    mult_properties : dict, optional
        Properties passed to :class:`~b_asic.core_operations.ConstantMultiplication`.
    add_properties : dict, optional
        Properties passed to :class:`~b_asic.core_operations.Addition`.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        One input ``x`` and one filtered output ``y``.

    Notes
    -----
    The graph uses :math:`2N` delays. Feedforward and feedback multipliers are
    named ``b[i]`` and ``-a[i]``, respectively. Unity multipliers are omitted.
    """
    if len(a) < 2 or len(b) < 2:
        raise ValueError(
            "Size of coefficient lists a and b needs to contain at least 2 element."
        )
    if len(a) != len(b):
        raise ValueError("Size of coefficient lists a and b are not the same.")
    if a[0] != 1:
        raise ValueError("The value of a[0] must be 1.")
    if name is None:
        name = "Direct-form I IIR filter"
    if mult_properties is None:
        mult_properties = {}
    if add_properties is None:
        add_properties = {}

    # construct the feed-forward part
    input_op = Input(name="x")
    if b[0] != 1:
        muls = [
            ConstantMultiplication(
                b[0], input_op, **{"name": "b[0]", **mult_properties}
            )
        ]
    else:
        muls = [input_op]
    delays = []
    prev_delay = input_op
    for i, coeff in enumerate(b[1:]):
        prev_delay = Delay(prev_delay)
        delays.append(prev_delay)
        if i < len(b) - 1:
            if coeff != 1:
                muls.append(
                    ConstantMultiplication(
                        coeff, prev_delay, **{"name": f"b[{i + 1}]", **mult_properties}
                    )
                )
            else:
                muls.append(prev_delay)

    op_a = muls[-1]
    for i in range(len(muls) - 1):
        op_a = Addition(op_a, muls[-i - 2], **add_properties)

    # construct the feedback part
    tmp_add = Addition(op_a, None, **add_properties)
    muls = []
    output = Output(name="y")
    output <<= tmp_add

    delays = []
    prev_delay = tmp_add
    for i, coeff in enumerate(a[1:]):
        prev_delay = Delay(prev_delay)
        delays.append(prev_delay)
        if i < len(a) - 1:
            if -coeff != 1:
                muls.append(
                    ConstantMultiplication(
                        -coeff,
                        prev_delay,
                        **{"name": f"-a[{i + 1}]", **mult_properties},
                    )
                )
            else:
                muls.append(prev_delay)

    op_a = muls[-1]
    for i in range(len(muls) - 1):
        op_a = Addition(op_a, muls[-i - 2], **add_properties)

    tmp_add.input(1).connect(op_a)

    return SFG([input_op], [output], name=Name(name), _take_ownership=True)


def direct_form_2_iir(
    b: Sequence[complex],
    a: Sequence[complex],
    name: str | None = None,
    *,
    mult_properties: dict[str, int] | dict[str, dict[str, int]] | None = None,
    add_properties: dict[str, int] | dict[str, dict[str, int]] | None = None,
) -> SFG:
    r"""
    Generate a direct-form II IIR filter.

    For :math:`a_0=1`, the transfer function is

    .. math::

        H(z)=\frac{\sum_{i=0}^N b_i z^{-i}}{1+\sum_{i=1}^N a_i z^{-i}}.

    One delay line stores the intermediate sequence :math:`w[n]`:

    .. math::

        w[n]=x[n]-\sum_{i=1}^N a_i w[n-i],\qquad
        y[n]=\sum_{i=0}^N b_i w[n-i].

    Parameters
    ----------
    b : sequence of numbers
        Numerator coefficients :math:`b_0,\ldots,b_N`, with :math:`N\ge 1`.
    a : sequence of numbers
        Denominator coefficients :math:`a_0,\ldots,a_N` of the same length
        as ``b``, with ``a[0] == 1``.
    name : str, optional
        Graph name. Defaults to ``"Direct-form II IIR filter"``.
    mult_properties : dict, optional
        Properties passed to :class:`~b_asic.core_operations.ConstantMultiplication`.
    add_properties : dict, optional
        Properties passed to :class:`~b_asic.core_operations.Addition`.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        One input ``x`` and one filtered output ``y``.

    Notes
    -----
    The graph uses :math:`N` delays. Feedforward and feedback multipliers are
    named ``b[i]`` and ``-a[i]``, respectively. Unity multipliers are omitted.
    """
    if len(a) < 2 or len(b) < 2:
        raise ValueError(
            "Size of coefficient lists a and b needs to contain at least 2 element."
        )
    if len(a) != len(b):
        raise ValueError("Size of coefficient lists a and b are not the same.")
    if a[0] != 1:
        raise ValueError("The value of a[0] must be 1.")
    if name is None:
        name = "Direct-form II IIR filter"
    if mult_properties is None:
        mult_properties = {}
    if add_properties is None:
        add_properties = {}

    # construct the repeated part of the SFG
    left_adds = []
    right_adds = []
    left_muls = []
    right_muls = []
    delays = [Delay()]
    op_a_left = None
    op_a_right = None
    for i in range(len(a) - 1):
        a_coeff = a[-i - 1]
        b_coeff = b[-i - 1]
        if len(left_muls) != 0:  # not first iteration
            new_delay = Delay()
            delays[-1] <<= new_delay
            delays.append(new_delay)

        if -a_coeff != 1:
            left_muls.append(
                ConstantMultiplication(
                    -a_coeff,
                    delays[-1],
                    **{"name": f"-a[{len(a) - 1 - i}]", **mult_properties},
                )
            )
        else:
            left_muls.append(delays[-1])

        if b_coeff != 1:
            right_muls.append(
                ConstantMultiplication(
                    b_coeff,
                    delays[-1],
                    **{"name": f"b[{len(b) - 1 - i}]", **mult_properties},
                )
            )
        else:
            right_muls.append(delays[-1])

        if len(left_muls) > 1:  # not first iteration
            left_adds.append(Addition(op_a_left, left_muls[-1], **add_properties))
            right_adds.append(Addition(op_a_right, right_muls[-1], **add_properties))
            op_a_left = left_adds[-1]
            op_a_right = right_adds[-1]
        else:
            op_a_left = left_muls[-1]
            op_a_right = right_muls[-1]

    # finalize the SFG
    input_op = Input(name="x")
    if left_adds:
        left_adds.append(Addition(input_op, left_adds[-1], **add_properties))
    else:
        left_adds.append(Addition(input_op, left_muls[-1], **add_properties))
    delays[-1] <<= left_adds[-1]

    if b[0] == 1:
        mul = left_adds[-1]
    else:
        mul = ConstantMultiplication(
            b[0], left_adds[-1], **{"name": "b[0]", **mult_properties}
        )

    if right_adds:
        add = Addition(mul, right_adds[-1], **add_properties)
    else:
        add = Addition(mul, right_muls[-1], **add_properties)
    output = Output(name="y")
    output <<= add
    return SFG([input_op], [output], name=Name(name), _take_ownership=True)
