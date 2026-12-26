"""
B-ASIC signal flow graph generators.

This module contains a number of functions generating FFTs.
"""

from typing import TYPE_CHECKING

import numpy as np

from b_asic.fft_operations import R2Butterfly, Rotation
from b_asic.sfg import SFG
from b_asic.sfg_generators._validation import _validate_points
from b_asic.special_operations import Input, MemoryRead, MemoryWrite, Output

if TYPE_CHECKING:
    from b_asic.port import OutputPort


def radix_2_dif_fft(points: int, name: str | None = None, *, mem: bool = False) -> SFG:
    r"""
    Generate a radix-2 decimation-in-frequency FFT structure.

    The unnormalized discrete Fourier transform is

    .. math::

        X[k] = \sum_{n=0}^{N-1} x[n] W_N^{nk},\qquad
        W_N = e^{-2\pi\mathrm{j}/N}.

    At stage :math:`s`, butterfly :math:`i` within each group maps
    :math:`(a,b)` to :math:`(a+b,(a-b)W_N^{2^s i})`. The final bit reversal
    restores natural frequency order.

    Parameters
    ----------
    points : int
        Transform length :math:`N`, a positive power of two.
    name : str, optional
        Graph name. Defaults to ``"N-point R2 DIF FFT"``.
    mem : bool, default: False
        Use :class:`~b_asic.special_operations.MemoryRead` and
        :class:`~b_asic.special_operations.MemoryWrite` instead of
        :class:`~b_asic.special_operations.Input` and
        :class:`~b_asic.special_operations.Output` operations.
        Each memory address is the corresponding sample index.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs ``x[i]`` and outputs ``X[i]`` in natural order for :math:`0\le i<N`.

    Notes
    -----
    The :math:`(N/2)\log_2 N` butterflies are named ``bf[stage,index]``
    with zero-based indices. Rotations are named ``WN^k`` for :math:`W_N^k`.
    """
    if name is not None and not isinstance(name, str):
        raise TypeError("name must be a string or None; pass mem as a keyword")
    _validate_points(points)

    inputs = [
        MemoryRead(address=i, name=f"x[{i}]") if mem else Input(name=f"x[{i}]")
        for i in range(points)
    ]

    ports = _fft_ports([source.output(0) for source in inputs])
    outputs = [
        MemoryWrite(address=i, in0=port, name=f"X[{i}]")
        if mem
        else Output(port, name=f"X[{i}]")
        for i, port in enumerate(ports)
    ]

    return SFG(
        inputs=inputs,
        outputs=outputs,
        name=f"{points}-point R2 DIF FFT" if name is None else name,
        _take_ownership=True,
    )


def _fft_ports(ports: list["OutputPort"]) -> list["OutputPort"]:
    """Build a natural-order FFT on a power-of-two number of existing ports."""
    for stage in range(len(ports).bit_length() - 1):
        ports = _construct_dif_fft_stage(ports, stage)
    return _get_bit_reversed_ports(ports)


def _construct_dif_fft_stage(
    ports_from_previous_stage: list["OutputPort"],
    stage: int,
):
    ports = ports_from_previous_stage.copy()
    number_of_butterflies = len(ports) // 2
    number_of_groups = 2**stage
    group_size = number_of_butterflies // number_of_groups

    for group_index in range(number_of_groups):
        for bf_index in range(group_size):
            input1_index = group_index * 2 * group_size + bf_index
            input2_index = input1_index + group_size

            input1 = ports[input1_index]
            input2 = ports[input2_index]

            butterfly = R2Butterfly(
                input1,
                input2,
                name=f"bf[{stage},{group_index * group_size + bf_index}]",
            )
            output1, output2 = butterfly.outputs

            position = number_of_groups * bf_index
            if position:
                output2 = Rotation(
                    len(ports), position, output2, name=f"W{len(ports)}^{position}"
                ).output(0)

            ports[input1_index] = output1
            ports[input2_index] = output2

    return ports


def _get_bit_reversed_number(number: int, number_of_bits: int) -> int:
    reversed_number = 0
    for i in range(number_of_bits):
        # mask out the current bit
        shift_num = number
        current_bit = (shift_num >> i) & 1
        # compute the position of the current bit in the reversed string
        reversed_pos = number_of_bits - 1 - i
        # place the current bit in that position
        reversed_number |= current_bit << reversed_pos
    return reversed_number


def _get_bit_reversed_ports(ports: list["OutputPort"]) -> list["OutputPort"]:
    num_of_ports = len(ports)
    bits = int(np.log2(num_of_ports))
    return [ports[_get_bit_reversed_number(i, bits)] for i in range(num_of_ports)]
