"""
Generate sorting networks from two-input, two-output comparators.

Inputs are real-valued, and outputs are ordered from smallest at index zero to
largest at the last index. Every network has fixed, data-independent wiring.
Inputs and outputs are named ``x[i]`` and ``y[i]`` in port order.
"""

from collections.abc import Iterable, Iterator

from b_asic.core_operations import Comparator
from b_asic.port import OutputPort
from b_asic.sfg import SFG
from b_asic.sfg_generators._validation import _positive_int
from b_asic.special_operations import Input, Output


def bubble_sort(size: int, name: str | None = None) -> SFG:
    r"""
    Generate a bubble/insertion sorting network with ascending outputs.

    Each new input is inserted into the sorted prefix by adjacent
    compare-exchanges. The network has :math:`N(N-1)/2` comparators and
    depth :math:`2N-3` for :math:`N\ge 2`. A single input passes through
    unchanged. Size is :math:`O(N^2)` and depth is :math:`O(N)`.

    Parameters
    ----------
    size : int
        Number :math:`N` of inputs and outputs, with :math:`N > 0`.
    name : str, optional
        Graph name. Defaults to ``"N-input Bubble sort"``.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs ``x[i]`` and outputs ``y[i]`` for :math:`0\le i<N`. The
        outputs are a permutation of the inputs with :math:`y_0\le\cdots\le y_{N-1}`.

    See Also
    --------
    insertion_sort
    """
    _validate_size(size)
    pairs = (
        (index - 1, index) for end in range(1, size) for index in range(end, 0, -1)
    )
    return _sorting_network(
        size, pairs, f"{size}-input Bubble sort" if name is None else name
    )


def insertion_sort(size: int, name: str | None = None) -> SFG:
    r"""
    Generate an insertion sorting network with ascending outputs.

    The graph uses the same compare-exchanges as :func:`bubble_sort`.
    It has :math:`N(N-1)/2` comparators and
    depth :math:`2N-3` for :math:`N\ge 2`. A single input passes through
    unchanged. Size is :math:`O(N^2)` and depth is :math:`O(N)`.

    Parameters
    ----------
    size : int
        Number :math:`N` of inputs and outputs, with :math:`N > 0`.
    name : str, optional
        Graph name. Defaults to ``"N-input Insertion sort"``.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs ``x[i]`` and outputs ``y[i]`` for :math:`0\le i<N`. The
        outputs are a permutation of the inputs with :math:`y_0\le\cdots\le y_{N-1}`.
    """
    return bubble_sort(size, f"{size}-input Insertion sort" if name is None else name)


def bitonic_sort(size: int, name: str | None = None) -> SFG:
    r"""
    Generate a Batcher bitonic sorting network with ascending outputs.

    For :math:`N=2^k`, the network uses :math:`Nk(k+1)/4` comparators
    and has depth :math:`k(k+1)/2`. For other sizes, the graph prunes
    comparisons with virtual :math:`+\infty` inputs from the next larger
    power-of-two network. Size is :math:`O(N\log^2 N)` and depth is
    :math:`O(\log^2 N)`.

    Parameters
    ----------
    size : int
        Number :math:`N` of inputs and outputs, with :math:`N > 0`.
    name : str, optional
        Graph name. Defaults to ``"N-input Bitonic sort"``.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs ``x[i]`` and outputs ``y[i]`` for :math:`0\le i<N`. The
        outputs are a permutation of the inputs with :math:`y_0\le\cdots\le y_{N-1}`.
    """
    width = _validate_size(size)
    return _sorting_network(
        size,
        _bitonic_pairs(width),
        f"{size}-input Bitonic sort" if name is None else name,
    )


def shell_sort(size: int, name: str | None = None) -> SFG:
    r"""
    Generate a Shell sorting network using Pratt's gaps, with ascending outputs.

    For each gap :math:`g=2^p 3^q < N` with :math:`p,q\ge 0`, in descending
    order, compare wires :math:`i` and :math:`i+g` in two stages of disjoint comparisons.
    The comparator count is :math:`\sum_g (N-g)=O(N\log^2 N)` and the
    depth is at most twice the number of gaps, or :math:`O(\log^2 N)`.

    Parameters
    ----------
    size : int
        Number :math:`N` of inputs and outputs, with :math:`N > 0`.
    name : str, optional
        Graph name. Defaults to ``"N-input Shell sort"``.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs ``x[i]`` and outputs ``y[i]`` for :math:`0\le i<N`. The
        outputs are a permutation of the inputs with :math:`y_0\le\cdots\le y_{N-1}`.

    References
    ----------
    .. [1] Vaughan R. Pratt, "Shellsort and Sorting Networks", Stanford
       University Computer Science Department, report STAN-CS-72-260, 1972.
    """
    _validate_size(size)
    gaps = []
    power_of_two = 1
    while power_of_two < size:
        gap = power_of_two
        while gap < size:
            gaps.append(gap)
            gap *= 3
        power_of_two *= 2
    # Processing all larger Pratt gaps makes each gap subsequence both
    # 2-sorted and 3-sorted. Any inversions are disjoint adjacent pairs,
    # so even and odd subsequence positions can be processed in two stages.
    pairs = (
        (index, index + gap)
        for gap in sorted(gaps, reverse=True)
        for parity in (0, 1)
        for index in range(size - gap)
        if (index // gap) % 2 == parity
    )
    return _sorting_network(
        size, pairs, f"{size}-input Shell sort" if name is None else name
    )


def odd_even_merge_sort(size: int, name: str | None = None) -> SFG:
    r"""
    Generate a Batcher odd-even merge sorting network with ascending outputs.

    This uses recursive odd-even merging, not odd-even transposition.
    For :math:`N=2^k`, the network uses :math:`Nk(k-1)/4+N-1` comparators
    and has depth :math:`k(k+1)/2`. For other sizes, the graph prunes
    comparisons with virtual :math:`+\infty` inputs from the next larger
    power-of-two network. Size is :math:`O(N\log^2 N)` and depth is
    :math:`O(\log^2 N)`.

    Parameters
    ----------
    size : int
        Number :math:`N` of inputs and outputs, with :math:`N > 0`.
    name : str, optional
        Graph name. Defaults to ``"N-input Odd-even merge sort"``.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs ``x[i]`` and outputs ``y[i]`` for :math:`0\le i<N`. The
        outputs are a permutation of the inputs with :math:`y_0\le\cdots\le y_{N-1}`.
    """
    width = _validate_size(size)
    return _sorting_network(
        size,
        _odd_even_sort_pairs(0, width),
        f"{size}-input Odd-even merge sort" if name is None else name,
    )


def pairwise_sort(size: int, name: str | None = None) -> SFG:
    r"""
    Generate a Parberry pairwise sorting network with ascending outputs.

    For :math:`N=2^k`, the network uses :math:`Nk(k-1)/4+N-1` comparators
    and has depth :math:`k(k+1)/2`. For other sizes, the graph prunes
    comparisons with virtual :math:`+\infty` inputs from the next larger
    power-of-two network. Size is :math:`O(N\log^2 N)` and depth is
    :math:`O(\log^2 N)`.

    Parameters
    ----------
    size : int
        Number :math:`N` of inputs and outputs, with :math:`N > 0`.
    name : str, optional
        Graph name. Defaults to ``"N-input Pairwise sort"``.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs ``x[i]`` and outputs ``y[i]`` for :math:`0\le i<N`. The
        outputs are a permutation of the inputs with :math:`y_0\le\cdots\le y_{N-1}`.

    References
    ----------
    .. [1] Ian Parberry, "The Pairwise Sorting Network", Parallel Processing
       Letters, 2(2,3), 205-211, 1992. https://ianparberry.com/pubs/pairwise.pdf
    """
    width = _validate_size(size)
    return _sorting_network(
        size,
        _pairwise_pairs(list(range(width))),
        f"{size}-input Pairwise sort" if name is None else name,
    )


def _validate_size(size: int) -> int:
    """Validate the channel count and return the next power of two."""
    _positive_int(size, "size")
    return 1 << (size - 1).bit_length()


def _sorting_network(size: int, pairs: Iterable[tuple[int, int]], name: str) -> SFG:
    """Wire compare-exchanges, eliminating virtual positive-infinity inputs."""
    inputs = [Input(name=f"x[{i}]") for i in range(size)]
    ports: list[OutputPort | None] = [source.output(0) for source in inputs]
    ports.extend([None] * ((1 << (size - 1).bit_length()) - size))
    for low, high in pairs:
        # None denotes a virtual +infinity. It may move during descending
        # bitonic stages, so track its location rather than dropping indices.
        if ports[low] is None:
            ports[low], ports[high] = ports[high], None
        elif ports[high] is not None:
            comparator = Comparator(ports[low], ports[high])
            ports[low], ports[high] = comparator.outputs
    outputs = [Output(port, name=f"y[{i}]") for i, port in enumerate(ports[:size])]
    return SFG(inputs=inputs, outputs=outputs, name=name, _take_ownership=True)


def _bitonic_pairs(width: int) -> Iterator[tuple[int, int]]:
    block = 2
    while block <= width:
        distance = block // 2
        while distance:
            for index in range(width):
                other = index ^ distance
                if other > index:
                    yield (index, other) if index & block == 0 else (other, index)
            distance //= 2
        block *= 2


def _odd_even_sort_pairs(start: int, width: int) -> Iterator[tuple[int, int]]:
    if width > 1:
        half = width // 2
        yield from _odd_even_sort_pairs(start, half)
        yield from _odd_even_sort_pairs(start + half, half)
        yield from _odd_even_merge_pairs(start, width, 1)


def _odd_even_merge_pairs(
    start: int, width: int, stride: int
) -> Iterator[tuple[int, int]]:
    step = 2 * stride
    if step < width:
        yield from _odd_even_merge_pairs(start, width, step)
        yield from _odd_even_merge_pairs(start + stride, width, step)
        for index in range(start + stride, start + width - stride, step):
            yield index, index + stride
    else:
        yield start, start + stride


def _pairwise_pairs(indices: list[int]) -> Iterator[tuple[int, int]]:
    if len(indices) < 2:
        return
    for index in range(0, len(indices), 2):
        yield indices[index], indices[index + 1]
    yield from _pairwise_pairs(indices[::2])
    yield from _pairwise_pairs(indices[1::2])
    # Merge sorted pairs by repeatedly halving their maximum separation.
    distance = len(indices) // 4
    while distance:
        for index in range(len(indices) // 2 - distance):
            yield indices[2 * index + 1], indices[2 * (index + distance)]
        distance //= 2
