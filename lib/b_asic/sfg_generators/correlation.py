"""Finite-block linear auto- and cross-correlation signal flow graphs."""

from typing import Literal

from b_asic.sfg import SFG
from b_asic.sfg_generators._matrix_arithmetic import _MatrixArithmetic


def cross_correlation(
    points: int,
    points_y: int | None = None,
    *,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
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
    data_type : {"real", "complex", "split"}, default: "real"
        Use real samples, native complex samples, or complex samples with real
        arithmetic. Split mode replaces each input and output with adjacent
        ``_real`` and ``_imag`` ports, at memory addresses ``2*i`` and ``2*i+1``.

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
    arithmetic = _MatrixArithmetic(data_type, "four", None)
    x = _inputs(arithmetic, points, "x", 0, mem)
    y = _inputs(arithmetic, points_y, "y", points, mem)
    conjugates = [arithmetic.conjugate(source) for source in y]
    values = [_sum_products(x, conjugates, lag) for lag in range(1 - points_y, points)]
    return _graph(arithmetic, values, 1 - points_y, mem)


def auto_correlation(
    points: int,
    *,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
) -> SFG:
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
    data_type : {"real", "complex", "split"}, default: "real"
        Use real samples, native complex samples, or complex samples with real
        arithmetic. Split mode replaces each input and output with adjacent
        ``_real`` and ``_imag`` ports, at memory addresses ``2*i`` and ``2*i+1``.
        The imaginary output at lag zero is always zero.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs are named ``x[i]`` in sample order. The ``2 * points - 1``
        outputs are named ``r[k]`` in increasing lag order, from
        ``-(points-1)`` to ``points-1``. Sums are unnormalized. Negative lags
        reuse positive lags through conjugate symmetry, requiring only
        ``points * (points + 1) / 2`` sample products. In split mode the
        zero-lag terms use two real squares each instead of a complex product.

    See Also
    --------
    cross_correlation
    """
    _validate_points(points, "points")
    arithmetic = _MatrixArithmetic(data_type, "four", None)
    x = _inputs(arithmetic, points, "x", 0, mem)
    conjugates = [arithmetic.conjugate(source) for source in x]
    positive = [_sum_products(x, conjugates, lag) for lag in range(points)]
    negative = [arithmetic.conjugate(value) for value in reversed(positive[1:])]
    return _graph(arithmetic, negative + positive, 1 - points, mem)


def _validate_points(points: int, name: str) -> None:
    if isinstance(points, bool) or not isinstance(points, int):
        raise TypeError(f"{name} must be an integer")
    if points < 1:
        raise ValueError(f"{name} must be positive")


def _inputs(
    arithmetic: _MatrixArithmetic, points: int, name: str, offset: int, mem: bool
):
    return [
        arithmetic.input(
            i, 0, mem, name=f"{name}[{i}]", address=offset + i, real_valued=False
        )
        for i in range(points)
    ]


def _sum_products(x, y, lag: int):
    terms = [x[n + lag] * y[n] for n in range(max(0, -lag), min(len(y), len(x) - lag))]
    while len(terms) > 1:
        terms = [terms[i] + terms[i + 1] for i in range(0, len(terms) - 1, 2)] + (
            terms[-1:] if len(terms) % 2 else []
        )
    return terms[0]


def _graph(arithmetic: _MatrixArithmetic, values, first_lag: int, mem: bool) -> SFG:
    outputs = [
        arithmetic.output(
            i, 0, value, mem, name=f"r[{first_lag + i}]", address=i, real_valued=False
        )
        for i, value in enumerate(values)
    ]
    return arithmetic.graph(outputs, name="")
