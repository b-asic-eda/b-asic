"""Finite-block linear auto- and cross-correlation signal flow graphs."""

from b_asic.core_operations import Addition, ComplexConjugate, Multiplication
from b_asic.port import SignalSourceProvider
from b_asic.sfg import SFG
from b_asic.special_operations import Input, MemoryRead, MemoryWrite, Output


def cross_correlation(
    points: int, points_y: int | None = None, *, mem: bool = False
) -> SFG:
    r"""
    Generate the full linear cross-correlation of two input blocks.

    Compute :math:`r_{xy}[k] = \sum_n x[n+k]\overline{y[n]}`, treating
    samples outside either block as zero. The result matches
    ``numpy.correlate(x, y, mode="full")`` for real or complex samples.
    Each graph evaluation processes one complete pair of blocks.

    Parameters
    ----------
    points : int
        Positive number of samples in the first block, ``x``.
    points_y : int, optional
        Positive number of samples in the second block, ``y``. Defaults to
        ``points``.
    mem : bool, default: False
        Use MemoryRead/MemoryWrite instead of Input/Output operations. Input
        addresses hold ``x`` followed by ``y``; output addresses start at zero.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs are ``x[0]`` through ``x[points-1]``, then ``y[0]`` through
        ``y[points_y-1]``. The ``points + points_y - 1`` outputs are named
        ``r[k]`` in increasing lag order, from ``-(points_y-1)`` to
        ``points-1``. Sums are unnormalized and use balanced addition trees.

    See Also
    --------
    auto_correlation
    """
    _validate_points(points, "points")
    if points_y is None:
        points_y = points
    _validate_points(points_y, "points_y")
    x = _inputs(points, "x", 0, mem)
    y = _inputs(points_y, "y", points, mem)
    conjugates = [ComplexConjugate(source) for source in y]
    values = [_sum_products(x, conjugates, lag) for lag in range(1 - points_y, points)]
    return _graph(x + y, values, 1 - points_y, mem)


def auto_correlation(points: int, *, mem: bool = False) -> SFG:
    r"""
    Generate the full linear autocorrelation of an input block.

    Compute :math:`r_{xx}[k] = \sum_n x[n+k]\overline{x[n]}`, treating
    samples outside the block as zero. The result matches
    ``numpy.correlate(x, x, mode="full")`` for real or complex samples.
    Each graph evaluation processes one complete block.

    Parameters
    ----------
    points : int
        Positive number of input samples.
    mem : bool, default: False
        Use MemoryRead/MemoryWrite instead of Input/Output operations. Input
        and output addresses start at zero in their respective port order.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs are named ``x[i]`` in sample order. The ``2 * points - 1``
        outputs are named ``r[k]`` in increasing lag order, from
        ``-(points-1)`` to ``points-1``. Sums are unnormalized. Negative lags
        reuse positive lags through conjugate symmetry, requiring only
        ``points * (points + 1) / 2`` products.

    See Also
    --------
    cross_correlation
    """
    _validate_points(points, "points")
    x = _inputs(points, "x", 0, mem)
    conjugates = [ComplexConjugate(source) for source in x]
    positive = [_sum_products(x, conjugates, lag) for lag in range(points)]
    values = [ComplexConjugate(value) for value in reversed(positive[1:])]
    return _graph(x, values + positive, 1 - points, mem)


def _validate_points(points: int, name: str) -> None:
    if isinstance(points, bool) or not isinstance(points, int):
        raise TypeError(f"{name} must be an integer")
    if points < 1:
        raise ValueError(f"{name} must be positive")


def _inputs(points: int, name: str, offset: int, mem: bool) -> list[Input]:
    return [
        MemoryRead(address=offset + i, name=f"{name}[{i}]")
        if mem
        else Input(name=f"{name}[{i}]")
        for i in range(points)
    ]


def _sum_products(
    x: list[Input], y: list[ComplexConjugate], lag: int
) -> SignalSourceProvider:
    terms: list[SignalSourceProvider] = [
        Multiplication(x[n + lag], y[n])
        for n in range(max(0, -lag), min(len(y), len(x) - lag))
    ]
    while len(terms) > 1:
        terms = [
            Addition(terms[i], terms[i + 1]) for i in range(0, len(terms) - 1, 2)
        ] + (terms[-1:] if len(terms) % 2 else [])
    return terms[0]


def _graph(
    inputs: list[Input], values: list[SignalSourceProvider], first_lag: int, mem: bool
) -> SFG:
    outputs = [
        MemoryWrite(address=i, in0=value, name=f"r[{first_lag + i}]")
        if mem
        else Output(value, name=f"r[{first_lag + i}]")
        for i, value in enumerate(values)
    ]
    return SFG(inputs=inputs, outputs=outputs, _take_ownership=True)
