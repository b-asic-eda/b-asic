"""Signal flow graphs for fast transforms."""

from math import sqrt

from b_asic.core_operations import ConstantMultiplication
from b_asic.fft_operations import R2Butterfly
from b_asic.sfg import SFG
from b_asic.special_operations import Input, MemoryRead, MemoryWrite, Output


def walsh_hadamard_transform(
    points: int, *, normalize: bool = False, mem: bool = False
) -> SFG:
    r"""
    Generate a fast Walsh-Hadamard transform in natural (Hadamard) order.

    Compute :math:`y = H_N x`, where :math:`H_1 = [1]` and
    :math:`H_{2N} = [[H_N, H_N], [H_N, -H_N]]`. This is Sylvester order,
    rather than sequency order. Real and complex samples are supported.

    Parameters
    ----------
    points : int
        Positive power-of-two number of input and output samples.
    normalize : bool, default: False
        Scale each output by ``1 / sqrt(points)`` for an orthonormal,
        self-inverse transform. Without scaling, applying the transform twice
        multiplies the input by ``points``.
    mem : bool, default: False
        Use MemoryRead/MemoryWrite instead of Input/Output operations. Addresses
        are the corresponding sample indices.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Graph with ports named ``x[i]`` and ``X[i]`` in natural order and
        ``points * log2(points) / 2`` radix-2 butterflies.
    """
    if isinstance(points, bool) or not isinstance(points, int):
        raise TypeError("points must be an integer")
    if points < 1 or points & (points - 1):
        raise ValueError("points must be a positive power of two")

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
    return SFG(inputs=inputs, outputs=outputs, _take_ownership=True)
