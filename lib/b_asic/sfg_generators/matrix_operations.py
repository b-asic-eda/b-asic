"""
B-ASIC signal flow graph generators.

This module contains a number of functions generating SFGs for matrix operations.

For two-matrix products with ``mem=True``, A, B, and C use separate named
memories in row-major order starting at zero. A has :math:`MN` locations with
address :math:`iN + j`; B has :math:`NP` locations with address :math:`iP + j`;
C has :math:`MP` locations with address :math:`iP + j`. Indices are zero-based.
The input order is all of A followed by all of B; outputs follow C's row order.
The Gram matrix generator instead reads A once and writes G, packed by default.
"""

from typing import Literal

from b_asic.core_operations import (
    MAD,
    Addition,
    Constant,
    Multiplication,
    Subtraction,
)
from b_asic.sfg import SFG
from b_asic.sfg_generators._matrix_arithmetic import _Expression, _MatrixArithmetic
from b_asic.sfg_generators._validation import _positive_int, _validate_pe
from b_asic.sfg_generators.matrix_decomposition import (
    _general_matrix_input,
    _gram_matrix,
)
from b_asic.special_operations import Input, MemoryRead, MemoryWrite, Output
from b_asic.utility_operations import DontCare


def matrix_multiplication(
    M: int,
    N: int | None = None,
    P: int | None = None,
    name: str | None = None,
    *,
    mad_properties: dict[str, int] | dict[str, dict[str, int]] | None = None,
    mem: bool = False,
) -> SFG:
    r"""
    Generate a graph for the matrix product :math:`C=AB` using dot products.

    For :math:`A` of size :math:`M\times N` and :math:`B` of size :math:`N\times P`,
    the :math:`M\times P` product has entries

    .. math::

        C_{ij}=\sum_{k=0}^{N-1} A_{ik}B_{kj},\qquad 0\le i<M,\quad 0\le j<P.

    Partial sums ``C[i,j,k]`` accumulate terms through index :math:`k`.

    Parameters
    ----------
    M : int
        Positive number of rows in :math:`A`.
    N : int, optional
        Positive number of columns in :math:`A` and rows in :math:`B`.
        Defaults to :math:`M`.
    P : int, optional
        Positive number of columns in :math:`B`. Defaults to :math:`M`.
    name : str, optional
        Graph name. Defaults to ``"Matrix-multiplication"``.
    mad_properties : dictionary, optional
        Properties passed to :class:`~b_asic.core_operations.MAD`.
    mem : bool, default: False
        Use :class:`~b_asic.special_operations.MemoryRead` and
        :class:`~b_asic.special_operations.MemoryWrite` instead of
        :class:`~b_asic.special_operations.Input` and
        :class:`~b_asic.special_operations.Output`. Matrices use separate
        memories named ``A``, ``B``, and ``C``, in row-major order starting at
        address zero. Entry :math:`A_{i,j}` has address :math:`iN + j`; entries
        :math:`B_{i,j}` and :math:`C_{i,j}` have address :math:`iP + j`. Memory
        sizes are :math:`MN`, :math:`NP`, and :math:`MP`, respectively.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        The :math:`MN` inputs ``A[i,j]`` precede the :math:`NP` inputs ``B[i,j]``.
        The :math:`MP` outputs are named ``C[i,j]``. All matrices use row-major
        order with zero-based indices.
    """
    N = M if N is None else N
    P = M if P is None else P
    _positive_int(M, "M")
    _positive_int(N, "N")
    _positive_int(P, "P")
    if name is None:
        name = "Matrix-multiplication"
    if mad_properties is None:
        mad_properties = {}

    A = [
        [
            MemoryRead(i * N + j, memory_name="A", name=f"A[{i},{j}]")
            if mem
            else Input(f"A[{i},{j}]")
            for j in range(N)
        ]
        for i in range(M)
    ]
    B = [
        [
            MemoryRead(i * P + j, memory_name="B", name=f"B[{i},{j}]")
            if mem
            else Input(f"B[{i},{j}]")
            for j in range(P)
        ]
        for i in range(N)
    ]

    C = []
    for i in range(M):
        for j in range(P):
            tmp = DontCare()
            for k in range(N):
                tmp = MAD(
                    A[i][k],
                    B[k][j],
                    tmp,
                    do_add=(k != 0),
                    **{"name": f"C[{i},{j},{k}]", **mad_properties},
                )
            C.append(
                MemoryWrite(i * P + j, tmp, memory_name="C", name=f"C[{i},{j}]")
                if mem
                else Output(tmp, f"C[{i},{j}]")
            )

    inputs = [elem for row in A for elem in row] + [elem for row in B for elem in row]
    outputs = C

    return SFG(inputs, outputs, name=name, _take_ownership=True)


def gram_matrix(
    M: int,
    N: int | None = None,
    name: str | None = None,
    *,
    packed: bool = True,
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Compute the column Gram matrix :math:`G=A^H A` of an :math:`M\times N` matrix.

    Compute only the :math:`N(N+1)/2` distinct inner products

    .. math::

        G_{ij}=\sum_{k=0}^{M-1}\overline{A_{ki}}A_{kj},\qquad 0\le j\le i<N.

    The result is symmetric for real inputs and Hermitian for complex inputs.
    No symmetry or rank assumption is made about :math:`A`.

    Parameters
    ----------
    M : int
        Positive number of rows of A.
    N : int, optional
        Positive number of columns of A. Defaults to M.
    name : str, optional
        Graph name. Defaults to ``"Gram matrix"``.
    packed : bool, default: True
        Output the lower triangle in row order, including the diagonal.
        Set to False for full row-major output. Upper entries reuse the
        conjugated lower entries without additional dot products.
    pe : {"addsub", "mads", None}, optional
        Use AddSub, multiply-add/subtract, or separate arithmetic operations.
    mem : bool, default: False
        Use named memories A and G. Input address :math:`iN+j` corresponds
        to :math:`A_{ij}`. Output :math:`G_{ij}` has packed address
        :math:`i(i+1)/2+j` or full address :math:`iN+j`.
    data_type : {"real", "complex", "split"}, default: "real"
        Real, native complex or split real arithmetic. Split interfaces
        interleave real and imaginary parts at addresses :math:`2p` and
        :math:`2p+1`. Imaginary diagonal outputs are zero.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Split complex product implementation. Diagonal terms always use
        just two real squares per complex input.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        :math:`MN` row-major entries ``A[i,j]`` and :math:`N(N+1)/2` packed
        or :math:`N^2` full entries ``G[i,j]``. The packed layout matches
        :func:`cholesky_decomposition`.
    """
    N = M if N is None else N
    _positive_int(M, "M")
    _positive_int(N, "N")
    _validate_pe(pe)
    if not isinstance(packed, bool):
        raise TypeError("packed must be a bool")
    a = _MatrixArithmetic(data_type, multiplication_method, pe)
    matrix = _general_matrix_input(M, a, mem, columns=N, memory_name="A")
    gram = _gram_matrix(matrix, a)
    outputs = [
        a.output(
            i,
            j,
            a.real_part(gram[i][i]) if i == j else a.matrix_entry(gram, i, j),
            mem,
            name=f"G[{i},{j}]",
            memory_name="G",
            address=None if packed else i * N + j,
        )
        for i in range(N)
        for j in range(i + 1 if packed else N)
    ]
    return a.graph(outputs, "Gram matrix" if name is None else name)


def strassen_matrix_multiplication(
    M: int,
    N: int | None = None,
    P: int | None = None,
    name: str | None = None,
    *,
    mult_properties: dict[str, int] | dict[str, dict[str, int]] | None = None,
    add_properties: dict[str, int] | dict[str, dict[str, int]] | None = None,
    sub_properties: dict[str, int] | dict[str, dict[str, int]] | None = None,
    mem: bool = False,
) -> SFG:
    r"""
    Generate a graph for the matrix product :math:`C=AB` using Strassen recursion.

    For :math:`A` of size :math:`M\times N` and :math:`B` of size :math:`N\times P`,
    the :math:`M\times P` product has entries

    .. math::

        C_{ij}=\sum_{k=0}^{N-1} A_{ik}B_{kj},\qquad 0\le i<M,\quad 0\le j<P.

    After padding, partition each matrix into four equal blocks. Compute
    seven products recursively and assemble the output quadrants as

    .. math::

        \begin{aligned}
        T_1 &= (A_{00}+A_{11})(B_{00}+B_{11}), &
        T_2 &= (A_{10}+A_{11})B_{00}, \\
        T_3 &= A_{00}(B_{01}-B_{11}), &
        T_4 &= A_{11}(B_{10}-B_{00}), \\
        T_5 &= (A_{00}+A_{01})B_{11}, &
        T_6 &= (A_{10}-A_{00})(B_{00}+B_{01}), \\
        T_7 &= (A_{01}-A_{11})(B_{10}+B_{11}).
        \end{aligned}

    .. math::

        C=\begin{bmatrix}
            T_1+T_4-T_5+T_7 & T_3+T_5 \\
            T_2+T_4 & T_1-T_2+T_3+T_6
        \end{bmatrix}.

    Parameters
    ----------
    M : int
        Positive number of rows in :math:`A`.
    N : int, optional
        Positive number of columns in :math:`A` and rows in :math:`B`.
        Defaults to :math:`M`.
    P : int, optional
        Positive number of columns in :math:`B`. Defaults to :math:`M`.
    name : str, optional
        Graph name. Defaults to ``"Strassen matrix-multiplication"``.
    mult_properties : dictionary, optional
        Properties passed to every :class:`~b_asic.core_operations.Multiplication`,
        such as ``latency``, ``latency_offsets``, and ``execution_time``.
    add_properties : dictionary, optional
        Properties passed to every :class:`~b_asic.core_operations.Addition`.
    sub_properties : dictionary, optional
        Properties passed to every :class:`~b_asic.core_operations.Subtraction`.
        If omitted, use ``add_properties`` for subtractions as well.
    mem : bool, default: False
        Use :class:`~b_asic.special_operations.MemoryRead` and
        :class:`~b_asic.special_operations.MemoryWrite` instead of
        :class:`~b_asic.special_operations.Input` and
        :class:`~b_asic.special_operations.Output`. Matrices use separate
        memories named ``A``, ``B``, and ``C``, in row-major order starting at
        address zero. Entry :math:`A_{i,j}` has address :math:`iN + j`; entries
        :math:`B_{i,j}` and :math:`C_{i,j}` have address :math:`iP + j`. Memory
        sizes are :math:`MN`, :math:`NP`, and :math:`MP`, respectively.
        Internal padding occupies no memory locations.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        The :math:`MN` inputs ``A[i,j]`` precede the :math:`NP` inputs ``B[i,j]``.
        The :math:`MP` outputs are named ``C[i,j]``. All matrices use row-major
        order with zero-based indices.

    Notes
    -----
    For square power-of-two matrices, the work satisfies
    :math:`W(N)=7W(N/2)+O(N^2)`, hence :math:`W(N)=O(N^{\log_2 7})`.

    Each dimension is independently zero-padded to the next power of two.
    Padding adds no external inputs or outputs. Scalar products with a
    known zero operand are omitted during graph construction.
    Recursion uses seven block products until a block dimension is one, when
    conventional multiplication is used. Padding may add arithmetic operations;
    the graph is not guaranteed to be smaller than conventional multiplication.
    Scalar products are named ``M1/p[i,j,k]``, ..., ``M7/p[i,j,k]`` for the
    seven block products. Further recursion extends the path, for example
    ``M1/M2/p[i,j,k]``. Indices are local to the scalar multiplication block.

    References
    ----------
    .. [1] V. Strassen, "Gaussian elimination is not optimal", Numerische
       Mathematik, 13, 354-356, 1969. https://doi.org/10.1007/BF02165411
    """
    N = M if N is None else N
    P = M if P is None else P
    _positive_int(M, "M")
    _positive_int(N, "N")
    _positive_int(P, "P")
    mult_properties = {} if mult_properties is None else mult_properties
    add_properties = {} if add_properties is None else add_properties
    sub_properties = add_properties if sub_properties is None else sub_properties

    a = [
        [
            MemoryRead(i * N + j, memory_name="A", name=f"A[{i},{j}]")
            if mem
            else Input(f"A[{i},{j}]")
            for j in range(N)
        ]
        for i in range(M)
    ]
    b = [
        [
            MemoryRead(i * P + j, memory_name="B", name=f"B[{i},{j}]")
            if mem
            else Input(f"B[{i},{j}]")
            for j in range(P)
        ]
        for i in range(N)
    ]
    padded_m, padded_n, padded_p = (
        1 << (value - 1).bit_length() for value in (M, N, P)
    )
    zero = Constant(0)
    padded_a = [
        [a[i][j] if i < M and j < N else zero for j in range(padded_n)]
        for i in range(padded_m)
    ]
    padded_b = [
        [b[i][j] if i < N and j < P else zero for j in range(padded_p)]
        for i in range(padded_n)
    ]

    def combine(left, right, *, subtract=False):
        operation = Subtraction if subtract else Addition
        properties = sub_properties if subtract else add_properties

        def entry(x, y):
            # Keep zero blocks recognizable through recursive combinations.
            if y is zero:
                return x
            if x is zero and not subtract:
                return y
            # A later product may discard this whole sum because its other
            # operand is padding. Emit only expressions used by real outputs.
            return _Expression(lambda: operation(x.source, y.source, **properties))

        return [
            [entry(x, y) for x, y in zip(lrow, rrow, strict=True)]
            for lrow, rrow in zip(left, right, strict=True)
        ]

    def split(matrix):
        rows, cols = len(matrix) // 2, len(matrix[0]) // 2
        return (
            [row[:cols] for row in matrix[:rows]],
            [row[cols:] for row in matrix[:rows]],
            [row[:cols] for row in matrix[rows:]],
            [row[cols:] for row in matrix[rows:]],
        )

    def multiply(left, right, prefix=""):
        rows, inner, cols = len(left), len(right), len(right[0])
        if min(rows, inner, cols) == 1:

            def dot(i, col):
                indices = [
                    k
                    for k in range(inner)
                    if left[i][k] is not zero and right[k][col] is not zero
                ]
                if not indices:
                    return zero

                def build():
                    total = None
                    for k in indices:
                        product = Multiplication(
                            left[i][k].source,
                            right[k][col].source,
                            **{"name": f"{prefix}p[{i},{col},{k}]", **mult_properties},
                        )
                        total = (
                            product
                            if total is None
                            else Addition(total, product, **add_properties)
                        )
                    return total

                return _Expression(build)

            return [[dot(i, col) for col in range(cols)] for i in range(rows)]

        a11, a12, a21, a22 = split(left)
        b11, b12, b21, b22 = split(right)
        product1 = multiply(combine(a11, a22), combine(b11, b22), prefix + "M1/")
        product2 = multiply(combine(a21, a22), b11, prefix + "M2/")
        product3 = multiply(a11, combine(b12, b22, subtract=True), prefix + "M3/")
        product4 = multiply(a22, combine(b21, b11, subtract=True), prefix + "M4/")
        product5 = multiply(combine(a11, a12), b22, prefix + "M5/")
        product6 = multiply(
            combine(a21, a11, subtract=True), combine(b11, b12), prefix + "M6/"
        )
        product7 = multiply(
            combine(a12, a22, subtract=True), combine(b21, b22), prefix + "M7/"
        )

        c11 = combine(
            combine(combine(product1, product4), product5, subtract=True), product7
        )
        c12 = combine(product3, product5)
        c21 = combine(product2, product4)
        c22 = combine(
            combine(combine(product1, product2, subtract=True), product3), product6
        )
        return [lrow + rrow for lrow, rrow in zip(c11, c12, strict=True)] + [
            lrow + rrow for lrow, rrow in zip(c21, c22, strict=True)
        ]

    result = multiply(padded_a, padded_b)
    inputs = [elem for row in a for elem in row] + [elem for row in b for elem in row]
    outputs = [
        MemoryWrite(i * P + j, result[i][j].source, memory_name="C", name=f"C[{i},{j}]")
        if mem
        else Output(result[i][j].source, f"C[{i},{j}]")
        for i in range(M)
        for j in range(P)
    ]
    return SFG(
        inputs,
        outputs,
        name="Strassen matrix-multiplication" if name is None else name,
        _take_ownership=True,
    )
