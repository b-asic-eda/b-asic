"""Signal flow graphs for fast transforms."""

from math import sqrt

from b_asic.core_operations import ConstantMultiplication
from b_asic.fft_operations import R2Butterfly
from b_asic.sfg import SFG
from b_asic.sfg_generators._validation import _validate_points
from b_asic.special_operations import Input, MemoryRead, MemoryWrite, Output


def walsh_hadamard_transform(
    points: int, name: str | None = None, *, normalize: bool = False, mem: bool = False
) -> SFG:
    r"""
    Generate a fast Walsh-Hadamard transform in natural (Hadamard) order.

    For real or complex inputs, the transform uses Sylvester order, not
    sequency order. The unnormalized transform is

    .. math::

        X = H_N x,\qquad H_1 = [1],\qquad
        H_{2N} = \begin{bmatrix} H_N & H_N \\ H_N & -H_N \end{bmatrix}.

    Since :math:`H_N^2 = N I_N`, the normalized transform :math:`H_N/\sqrt N`
    is orthonormal and self-inverse.

    Parameters
    ----------
    points : int
        Transform length :math:`N`, a positive power of two.
    name : str, optional
        Graph name. Defaults to ``"N-point Walsh-Hadamard transform"``.
    normalize : bool, default: False
        Scale each output by :math:`1/\sqrt{N}`.
    mem : bool, default: False
        Use MemoryRead/MemoryWrite instead of Input/Output operations. Addresses
        are the corresponding sample indices.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs ``x[i]`` and outputs ``X[i]`` in natural order for :math:`0\le i<N`.

    Notes
    -----
    The graph uses :math:`(N/2)\log_2 N` radix-2 butterflies.
    """
    _validate_points(points)

    inputs = [
        MemoryRead(address=i, name=f"x[{i}]") if mem else Input(name=f"x[{i}]")
        for i in range(points)
    ]
    ports = [source.output(0) for source in inputs]
    distance = 1
    stage = 0
    while distance < points:
        for start in range(0, points, 2 * distance):
            for index in range(start, start + distance):
                butterfly = R2Butterfly(
                    ports[index], ports[index + distance], name=f"bf[{stage},{index}]"
                )
                ports[index], ports[index + distance] = butterfly.outputs
        distance *= 2
        stage += 1
    if normalize and points > 1:
        ports = [
            ConstantMultiplication(1 / sqrt(points), port).output(0) for port in ports
        ]
    outputs = [
        MemoryWrite(address=i, in0=port, name=f"X[{i}]")
        if mem
        else Output(port, name=f"X[{i}]")
        for i, port in enumerate(ports)
    ]
    return SFG(
        inputs=inputs,
        outputs=outputs,
        name=f"{points}-point Walsh-Hadamard transform" if name is None else name,
        _take_ownership=True,
    )
