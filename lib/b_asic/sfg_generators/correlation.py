"""Finite-block linear auto- and cross-correlation signal flow graphs."""

from typing import Literal

from b_asic.sfg import SFG
from b_asic.sfg_generators._matrix_arithmetic import _MatrixArithmetic
from b_asic.sfg_generators._validation import _positive_int


def cross_correlation(
    points: int,
    points_y: int | None = None,
    name: str | None = None,
    *,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
) -> SFG:
    r"""
    Generate the full linear cross-correlation of two input blocks.

    With zero extension outside the blocks, each evaluation computes

    .. math::

        r_{xy}[k]=\sum_{n=0}^{M-1}x[n+k]\overline{y[n]},
        \qquad 1-M\le k<N.

    This matches ``numpy.correlate(x, y, mode="full")``.

    Parameters
    ----------
    points : int
        Length :math:`N>0` of the first block, ``x``.
    points_y : int, optional
        Length :math:`M>0` of the second block, ``y``. Defaults to :math:`N`.
    name : str, optional
        Graph name. Defaults to ``"N x M cross-correlation"``.
    mem : bool, default: False
        Use MemoryRead/MemoryWrite instead of Input/Output operations. Input
        addresses hold ``x`` followed by ``y``; output addresses start at zero.
    data_type : {"real", "complex", "split"}, default: "real"
        Use real samples, native complex samples, or complex samples with real
        arithmetic. Split mode replaces each input and output with adjacent
        ``_real`` and ``_imag`` ports, at memory addresses :math:`2i` and :math:`2i+1`.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        The :math:`N` inputs ``x[i]`` precede the :math:`M` inputs ``y[i]``,
        each in sample order. The :math:`N+M-1` unnormalized outputs ``r[k]``
        are in increasing lag order.

    Notes
    -----
    Balanced trees sum the overlapping terms, using :math:`NM` sample
    products and :math:`(N-1)(M-1)` additions across all lags.

    See Also
    --------
    auto_correlation
    """
    _positive_int(points, "points")
    if points_y is None:
        points_y = points
    _positive_int(points_y, "points_y")
    arithmetic = _MatrixArithmetic(data_type, "four", None)
    x = _inputs(arithmetic, points, "x", 0, mem)
    y = _inputs(arithmetic, points_y, "y", points, mem)
    conjugates = [arithmetic.conjugate(source) for source in y]
    values = [_sum_products(x, conjugates, lag) for lag in range(1 - points_y, points)]
    return _graph(
        arithmetic,
        values,
        1 - points_y,
        mem,
        f"{points} x {points_y} cross-correlation" if name is None else name,
    )


def auto_correlation(
    points: int,
    name: str | None = None,
    *,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
) -> SFG:
    r"""
    Generate the full linear autocorrelation of an input block.

    With zero extension outside the block, each evaluation computes

    .. math::

        r_{xx}[k]=\sum_{n=0}^{N-1}x[n+k]\overline{x[n]},
        \qquad 1-N\le k<N.

    This matches ``numpy.correlate(x, x, mode="full")``.

    Parameters
    ----------
    points : int
        Block length :math:`N>0`.
    name : str, optional
        Graph name. Defaults to ``"N-point autocorrelation"``.
    mem : bool, default: False
        Use MemoryRead/MemoryWrite instead of Input/Output operations. Input
        and output addresses start at zero in their respective port order.
    data_type : {"real", "complex", "split"}, default: "real"
        Use real samples, native complex samples, or complex samples with real
        arithmetic. Split mode replaces each input and output with adjacent
        ``_real`` and ``_imag`` ports, at memory addresses :math:`2i` and :math:`2i+1`.
        The imaginary output at lag zero is always zero.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        The :math:`N` inputs ``x[i]`` are in sample order. The :math:`2N-1`
        unnormalized outputs ``r[k]`` are in increasing lag order.

    Notes
    -----
    Conjugate symmetry :math:`r_{xx}[-k]=\overline{r_{xx}[k]}` reduces
    the work to :math:`N(N+1)/2` sample products and :math:`N(N-1)/2`
    additions in balanced trees. In split mode each zero-lag term uses two
    real squares instead of a complex product.

    See Also
    --------
    cross_correlation
    """
    _positive_int(points, "points")
    arithmetic = _MatrixArithmetic(data_type, "four", None)
    x = _inputs(arithmetic, points, "x", 0, mem)
    conjugates = [arithmetic.conjugate(source) for source in x]
    positive = [_sum_products(x, conjugates, lag) for lag in range(points)]
    negative = [arithmetic.conjugate(value) for value in reversed(positive[1:])]
    return _graph(
        arithmetic,
        negative + positive,
        1 - points,
        mem,
        f"{points}-point autocorrelation" if name is None else name,
    )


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


def _graph(
    arithmetic: _MatrixArithmetic, values, first_lag: int, mem: bool, name: str
) -> SFG:
    outputs = [
        arithmetic.output(
            i, 0, value, mem, name=f"r[{first_lag + i}]", address=i, real_valued=False
        )
        for i, value in enumerate(values)
    ]
    return arithmetic.graph(outputs, name=name)
