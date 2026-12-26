r"""
B-ASIC signal flow graph generators.

This module contains a number of functions generating SFGs for matrix inversion.

With ``data_type="complex"`` or ``data_type="split"``, the dense factorization
generators invert Hermitian input matrices by default. Their default
``data_type="real"`` uses symmetric matrices.
:func:`schur_matrix_inverse` additionally supports general
and complex symmetric matrices through its ``structure`` argument.
Cholesky algorithms require positive definite input matrices.
The QR generator supports symmetric or Hermitian nonsingular matrices, with
``method="householder"`` or ``method="givens"`` selecting the decomposition.
Scalar inverses use explicit :class:`~b_asic.core_operations.Reciprocal`
operations marked real-valued: Hermitian LDLT pivots and block determinants
are real, while other complex pivots use conjugates and reciprocal magnitudes.
Real matrices have real-valued input and output interfaces; Hermitian
matrices have real-valued diagonal interfaces, including memory interfaces.
When only the real part of a product is needed, including diagonal inverse
updates, it is generated directly in split mode regardless of the selected
complex multiplication method.

When ``mem=True``, dense symmetric and Hermitian input matrices and their
inverses use the same packed lower-triangular layout in the default unnamed
memory. For zero-based row and
column indices :math:`i \ge j`, the address is :math:`\frac{i(i+1)}{2} + j`. Thus addresses
0, 1, 2, 3, 4, 5 correspond to entries (0, 0), (1, 0), (1, 1), (2, 0), (2, 1),
(2, 2), respectively. Each matrix occupies :math:`\frac{N(N+1)}{2}` locations;
upper-triangular entries follow by symmetry, or conjugate symmetry when
``data_type="complex"`` or ``data_type="split"``. Split graphs store each real
component at twice the packed address and its imaginary component at the next
address, occupying :math:`N(N+1)` real locations. Block and tile algorithms use
this same external layout regardless of their internal partitioning. Schur
inversion with ``structure="general"`` instead uses full row-major interfaces.
The specialized structured generators have compact interfaces. Toeplitz
inversion takes the first column and, for general matrices, the remaining
first-row entries; Hankel inversion takes the anti-diagonal values.
Vandermonde inversion takes the interpolation nodes. Tridiagonal and bidiagonal
inversion take the nonzero diagonals. Triangular inversion takes the selected
packed triangle. Their block Toeplitz and block tridiagonal counterparts take
the corresponding dense generating blocks, with packed diagonal blocks for
symmetric or Hermitian matrices. See each function's input and output layouts.

For example, generate a Hermitian inverse directly in real arithmetic with
three real multiplications per general complex product using::

    sfg = ldlt_matrix_inverse(4, data_type="split", multiplication_method="three")
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from b_asic.sfg import SFG
from b_asic.sfg_generators._matrix_arithmetic import _MatrixArithmetic
from b_asic.sfg_generators.matrix_decomposition import (
    _cholesky_decomposition,
    _ldlt_decomposition,
    _magnitude,
    _qr_addsub,
    _qr_factorization,
    _qr_mac,
    _qr_reciprocal,
    _qr_rotate,
    _validate_qr_arguments,
)


def toeplitz_matrix_inverse(
    N: int,
    name: str | None = None,
    *,
    method: Literal["levinson", "qr"] = "levinson",
    structure: Literal["general", "symmetric", "hermitian"] = "general",
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Generate an SFG for inversion of a Toeplitz matrix.

    Parameters
    ----------
    N : int
        Positive matrix dimension.
    name : str, optional
        Graph name, defaulting to "Toeplitz matrix-inversion".
    method : {"levinson", "qr"}, default: "levinson"
        Levinson recurrences compute the first and last inverse columns;
        a displacement recurrence fills the inverse in O(N**2) operations.
        All leading principal submatrices must be nonsingular. "qr" expands
        the Toeplitz matrix and uses Householder QR, allowing zero leading
        principal minors in a nonsingular matrix at greater arithmetic cost.
    structure : {"general", "symmetric", "hermitian"}, default: "general"
        General inputs are the first column c[0], ..., c[N-1], followed by
        the first row r[1], ..., r[N-1] (the common diagonal is supplied once).
        Symmetric and Hermitian inputs supply only the first column; the
        first row follows by transpose or conjugate transpose, respectively.
        A Hermitian diagonal is real. General outputs are the full inverse
        in row-major order; structured outputs use packed lower row order.
    pe : {"addsub", "mads", None}, optional
        AddSub, multiply-add/subtract, or separate arithmetic operations.
    mem : bool, default: False
        Use MemoryRead/MemoryWrite interfaces, with consecutive addresses in
        the orders above, starting at zero in the default unnamed memory.
    data_type : {"real", "complex", "split"}, default: "real"
        Scalar representation. Split interfaces interleave real and imaginary
        components, including zero imaginary components of real diagonals.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Complex multiplication implementation for split arithmetic.

    Notes
    -----
    No dynamic pivoting is performed. Levinson inversion can be unstable for
    indefinite or poorly conditioned matrices. Structure is an input assumption.
    """
    _validate_qr_arguments(N, "householder", pe)
    if method not in ("levinson", "qr"):
        raise ValueError('method must be "levinson" or "qr"')
    if structure not in ("general", "symmetric", "hermitian"):
        raise ValueError('structure must be "general", "symmetric", or "hermitian"')
    a = _MatrixArithmetic(data_type, multiplication_method, pe)
    real_diagonal = data_type == "real" or structure == "hermitian"
    column = [
        a.input(
            i, 0, mem, name=f"c[{i}]", address=i, real_valued=real_diagonal and i == 0
        )
        for i in range(N)
    ]
    row = [column[0]] + [
        a.input(0, j, mem, name=f"r[{j}]", address=N + j - 1, real_valued=False)
        if structure == "general"
        else a.conjugate(column[j])
        if structure == "hermitian"
        else column[j]
        for j in range(1, N)
    ]
    result = _toeplitz_inverse(column, row, a, method)
    outputs = []
    for i in range(N):
        for j in range(N if structure == "general" else i + 1):
            value = result[i][j]
            if real_diagonal and i == j:
                value = a.real_part(value)
            outputs.append(
                a.output(
                    i,
                    j,
                    value,
                    mem,
                    address=len(outputs),
                    real_valued=real_diagonal and i == j,
                )
            )
    return a.graph(outputs, name if name is not None else "Toeplitz matrix-inversion")


def _toeplitz_inverse(column, row, a, method):
    """Invert Toeplitz entries without creating input or output interfaces."""
    N = len(column)
    if method == "qr":
        matrix = [
            [column[i - j] if i >= j else row[j - i] for j in range(N)]
            for i in range(N)
        ]
        return _qr_inverse(matrix, a, "householder", "eqs", lower_only=False)
    zero, one = a.constant(0), a.constant(1)
    first = last = [_qr_reciprocal(a, column[0])]
    for n in range(1, N):
        # The padded columns [first, 0] and [0, last] have residuals
        # e_0 + alpha*e_n and beta*e_0 + e_n in the larger system.
        alpha = beta = None
        for k in range(n):
            alpha = _qr_mac(a, alpha, column[n - k], first[k])
            beta = _qr_mac(a, beta, row[k + 1], last[k])
        scale = _qr_reciprocal(a, _qr_mac(a, one, alpha, beta, False))
        f, b = [*first, zero], [zero, *last]
        first = [
            _qr_mac(a, None, _qr_mac(a, f[k], alpha, b[k], False), scale)
            for k in range(n + 1)
        ]
        last = [
            _qr_mac(a, None, _qr_mac(a, b[k], beta, f[k], False), scale)
            for k in range(n + 1)
        ]
    result = [[None] * N for _ in range(N)]
    result[0] = list(reversed(last))
    for i in range(N):
        result[i][0] = first[i]
    # Gohberg-Semencul displacement identity, accumulated along diagonals.
    scale = _qr_reciprocal(a, first[0])
    for i in range(1, N):
        for j in range(1, N):
            delta = _qr_mac(
                a,
                _qr_mac(a, None, first[i], last[N - 1 - j]),
                last[i - 1],
                first[N - j],
                False,
            )
            result[i][j] = _qr_mac(a, result[i - 1][j - 1], delta, scale)
    return result


def hankel_matrix_inverse(
    N: int,
    name: str | None = None,
    *,
    method: Literal["levinson", "qr"] = "levinson",
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Generate an SFG inverting a Hankel matrix by reduction to Toeplitz form.

    Parameters
    ----------
    N : int
        Positive matrix dimension. Supply 2*N-1 inputs h[k], with
        H[i,j] = h[i+j]. These are the first column followed by the remaining
        last-row entries. The inverse is symmetric, including for complex
        inputs, and outputs use packed lower-triangular row order.
    name : str, optional
        Graph name, defaulting to "Hankel matrix-inversion".
    method : {"levinson", "qr"}, default: "levinson"
        Reverse columns to obtain the Toeplitz matrix T = H*J. Use quadratic
        Levinson inversion, or Householder QR. Levinson requires every leading
        principal submatrix of T to be nonsingular, which is a condition on
        the reversed matrix, not H. QR requires only nonsingularity of H.
        Reverse rows of T inverse to obtain H inverse.
    pe : {"addsub", "mads", None}, optional
        AddSub, multiply-add/subtract, or separate arithmetic operations.
    mem : bool, default: False
        Use MemoryRead/MemoryWrite with consecutive input and packed output
        addresses starting at zero in the default unnamed memory.
    data_type : {"real", "complex", "split"}, default: "real"
        Scalar representation. Complex diagonals are permitted. Split
        interfaces interleave real and imaginary components per scalar entry.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Complex multiplication implementation for split arithmetic.

    Notes
    -----
    No dynamic pivoting is generated. Levinson inversion can be unstable for
    indefinite or poorly conditioned matrices.
    """
    _validate_qr_arguments(N, "householder", pe)
    if method not in ("levinson", "qr"):
        raise ValueError('method must be "levinson" or "qr"')
    a = _MatrixArithmetic(data_type, multiplication_method, pe)
    entries = [
        a.input(0, k, mem, name=f"h[{k}]", address=k, real_valued=False)
        for k in range(2 * N - 1)
    ]
    inverse = _toeplitz_inverse(entries[N - 1 :], entries[N - 1 :: -1], a, method)
    outputs = [
        a.output(i, j, inverse[N - 1 - i][j], mem, real_valued=False)
        for i in range(N)
        for j in range(i + 1)
    ]
    return a.graph(outputs, name if name is not None else "Hankel matrix-inversion")


def tridiagonal_matrix_inverse(
    N: int,
    name: str | None = None,
    *,
    structure: Literal["general", "symmetric", "hermitian"] = "general",
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Generate an SFG using continuant recurrences for tridiagonal inversion.

    Parameters
    ----------
    N : int
        Positive matrix dimension.
    name : str, optional
        Graph name, defaulting to "Tridiagonal matrix-inversion".
    structure : {"general", "symmetric", "hermitian"}, default: "general"
        Inputs are the main diagonal d[0:N], subdiagonal l[0:N-1], and,
        for general matrices, superdiagonal u[0:N-1], in that order.
        A[i+1,i] = l[i] and A[i,i+1] = u[i]. For symmetric or Hermitian
        matrices, infer u from l by identity or conjugation. Hermitian main
        diagonals are real. General outputs are the full, generally dense
        inverse in row-major order; structured outputs use packed lower
        row order. Complex symmetric diagonals may be complex.
    pe : {"addsub", "mads", None}, optional
        AddSub, multiply-add/subtract, or separate arithmetic operations.
    mem : bool, default: False
        Use MemoryRead/MemoryWrite with consecutive input and output addresses
        in the orders above, starting at zero in the default unnamed memory.
    data_type : {"real", "complex", "split"}, default: "real"
        Scalar representation. Split interfaces interleave real and imaginary
        components, including zero imaginary parts of Hermitian diagonals.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Complex multiplication implementation for split arithmetic.

    Notes
    -----
    Leading and trailing principal determinants (continuants) and products of
    off-diagonal entries give the inverse in O(N**2) arithmetic. Only the full
    determinant is inverted, so zero intermediate principal minors and zero
    off-diagonal entries are supported. The matrix must be nonsingular.
    Determinant recurrences are unscaled and can overflow or underflow.
    """
    _validate_qr_arguments(N, "householder", pe)
    if structure not in ("general", "symmetric", "hermitian"):
        raise ValueError('structure must be "general", "symmetric", or "hermitian"')
    a = _MatrixArithmetic(data_type, multiplication_method, pe)
    real_diagonal = data_type == "real" or structure == "hermitian"
    diagonal = [
        a.input(i, i, mem, name=f"d[{i}]", address=i, real_valued=real_diagonal)
        for i in range(N)
    ]
    lower = [
        a.input(i + 1, i, mem, name=f"l[{i}]", address=N + i, real_valued=False)
        for i in range(N - 1)
    ]
    upper = [
        a.input(i, i + 1, mem, name=f"u[{i}]", address=2 * N - 1 + i, real_valued=False)
        if structure == "general"
        else a.conjugate(lower[i])
        if structure == "hermitian"
        else lower[i]
        for i in range(N - 1)
    ]
    products = [
        _qr_mac(
            a,
            None,
            lower[i],
            upper[i],
            real_valued=real_diagonal and structure != "general",
        )
        for i in range(N - 1)
    ]
    one = a.constant(1)
    # leading[k] = det(A[:k, :k]); trailing[k] = det(A[k:, k:]).
    leading = [one, diagonal[0]]
    trailing = [None] * N + [one]
    trailing[N - 1] = diagonal[-1]
    for i in range(1, N):
        leading.append(
            _qr_mac(
                a,
                _qr_mac(a, None, diagonal[i], leading[-1]),
                products[i - 1],
                leading[-2],
                False,
            )
        )
    for i in range(N - 2, -1, -1):
        trailing[i] = _qr_mac(
            a,
            _qr_mac(a, None, diagonal[i], trailing[i + 1]),
            products[i],
            trailing[i + 2],
            False,
        )
    # Hermitian continuants are real; do not generate complex scalar inverses.
    inverse_det = (
        a.reciprocal(a.real_part(leading[N]), real_valued=True)
        if real_diagonal
        else _qr_reciprocal(a, leading[N])
    )
    left = [_qr_mac(a, None, leading[i], inverse_det) for i in range(N)]
    result = [[None] * N for _ in range(N)]
    for i in range(N):
        result[i][i] = _qr_mac(a, None, left[i], trailing[i + 1])
        # Maintain signed off-diagonal products without dividing by entries.
        below = above = a.constant(1)
        for j in range(i + 1, N):
            below = _qr_mac(a, None, below, lower[j - 1], False)
            result[j][i] = _qr_mac(
                a, None, _qr_mac(a, None, left[i], below), trailing[j + 1]
            )
            if structure == "general":
                above = _qr_mac(a, None, above, upper[j - 1], False)
                result[i][j] = _qr_mac(
                    a, None, _qr_mac(a, None, left[i], above), trailing[j + 1]
                )
    outputs = []
    for i in range(N):
        for j in range(N if structure == "general" else i + 1):
            value = result[i][j]
            if real_diagonal and i == j:
                value = a.real_part(value)
            outputs.append(
                a.output(
                    i,
                    j,
                    value,
                    mem,
                    address=len(outputs),
                    real_valued=real_diagonal and i == j,
                )
            )
    return a.graph(
        outputs, name if name is not None else "Tridiagonal matrix-inversion"
    )


def block_toeplitz_matrix_inverse(
    N: int,
    name: str | None = None,
    *,
    block_size: int = 2,
    structure: Literal["general", "symmetric", "hermitian"] = "general",
    leaf_method: Literal["analytical", "ldlt", "cholesky", "qr"] = "qr",
    leaf_options: Mapping[str, str] | None = None,
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Generate a block Toeplitz inverse using block Levinson recurrences.

    Parameters
    ----------
    N : int
        Total scalar matrix dimension, a positive multiple of block_size.
    name : str, optional
        Graph name, defaulting to "Block Toeplitz matrix-inversion".
    block_size : int, default: 2
        Positive dimension of each square block. Write M = N // block_size.
    structure : {"general", "symmetric", "hermitian"}, default: "general"
        Supply first-column blocks C[0], ..., C[M-1], followed, for general
        matrices, by first-row blocks R[1], ..., R[M-1]. Block (i,j) is
        C[i-j] for i >= j and R[j-i] otherwise. Each block uses scalar row
        order. For symmetric or Hermitian matrices, only C[0]'s lower triangle
        is supplied, and R[k] = C[k].T or C[k].H is inferred. Other C blocks
        remain full, with no internal symmetry assumption. General outputs
        use full scalar row-major order; structured outputs use the scalar
        packed lower triangle, rather than block-by-block order.
    leaf_method : {"analytical", "ldlt", "cholesky", "qr"}, default: "qr"
        Method for block Schur inverses. Analytical supports block sizes 1
        and 2. QR supports every structure. LDLT requires symmetric or
        Hermitian structure; Cholesky requires real symmetric or Hermitian
        positive definite matrices.
    leaf_options : mapping, optional
        Block inverse options, as for schur_matrix_inverse: QR accepts method
        and mode; LDLT and Cholesky accept mode. Analytical accepts no options.
    pe : {"addsub", "mads", None}, optional
        Arithmetic selection, propagated to all block operations and inverses.
    mem : bool, default: False
        Use MemoryRead/MemoryWrite in the default unnamed memory. Addresses
        start at zero independently for the input and output orders above.
    data_type : {"real", "complex", "split"}, default: "real"
        Scalar representation. Only Hermitian scalar diagonals are forced
        real for complex data. Split components are interleaved per entry.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Split complex multiplication implementation, including block inverses.

    Notes
    -----
    Ordered block Levinson recurrences compute the first and last block rows
    and columns. A block displacement identity fills the inverse. For M blocks
    of size B, arithmetic costs O(M**2 * B**3). No block commutativity is
    assumed. Every leading block principal submatrix must be nonsingular;
    there is no dynamic block pivoting. Leaf methods impose their additional
    pivot assumptions. Levinson recurrences can be numerically unstable.
    """
    ops = _BlockInverse(
        N,
        block_size,
        structure,
        leaf_method,
        leaf_options,
        pe,
        mem,
        data_type,
        multiplication_method,
    )
    m = N // block_size
    column = [ops.read(f"C[{k}]", diagonal=k == 0) for k in range(m)]
    row = [column[0]] + [
        ops.read(f"R[{k}]") if structure == "general" else ops.transpose(column[k])
        for k in range(1, m)
    ]
    front = back = column[0]
    first = last = first_row = last_row = [ops.inverse(front)]
    for n in range(1, m):
        alpha = beta = gamma = delta = None
        for k in range(n):
            alpha = ops.product(column[n - k], first[k], alpha)
            beta = ops.product(row[k + 1], last[k], beta)
            if structure == "general":
                gamma = ops.product(first_row[k], row[n - k], gamma)
                delta = ops.product(last_row[k], column[k + 1], delta)
        # These are true block Schur pivots, retaining input symmetry. The
        # normalization matrices I-beta*alpha themselves need not be Hermitian.
        new_front = ops.product(
            beta, ops.product(alpha, front), front, is_add=False, diagonal=True
        )
        new_back = ops.product(
            alpha, ops.product(beta, back), back, is_add=False, diagonal=True
        )
        front_inverse, back_inverse = ops.inverse(new_front), ops.inverse(new_back)
        right_front = ops.product(front, front_inverse)
        right_back = ops.product(back, back_inverse)
        new_first = [front_inverse] + [
            ops.product(
                ops.product(
                    last[k - 1], alpha, first[k] if k < n else None, is_add=False
                ),
                right_front,
            )
            for k in range(1, n + 1)
        ]
        new_last = [
            ops.product(
                ops.product(first[k], beta, last[k - 1] if k else None, is_add=False),
                right_back,
            )
            for k in range(n)
        ] + [back_inverse]
        if structure == "general":
            left_front = ops.product(front_inverse, front)
            left_back = ops.product(back_inverse, back)
            # Both row updates use the previous inverse's boundary rows.
            old_first_row, old_last_row = first_row, last_row
            first_row = [front_inverse] + [
                ops.product(
                    left_front,
                    ops.product(
                        gamma,
                        old_last_row[k - 1],
                        old_first_row[k] if k < n else None,
                        is_add=False,
                    ),
                )
                for k in range(1, n + 1)
            ]
            last_row = [
                ops.product(
                    left_back,
                    ops.product(
                        delta,
                        old_first_row[k],
                        old_last_row[k - 1] if k else None,
                        is_add=False,
                    ),
                )
                for k in range(n)
            ] + [back_inverse]
        else:
            first_row = [ops.transpose(value) for value in new_first]
            last_row = [ops.transpose(value) for value in new_last]
        first, last = new_first, new_last
        front, back = new_front, new_back
    result = [[None] * m for _ in range(m)]
    for i in range(m):
        result[i][0], result[0][i] = first[i], first_row[i]
    # Block displacement identity: X[i,j] - X[i-1,j-1] equals
    # first[i]*front*first_row[j] - last[i-1]*back*last_row[j-1].
    forward = [ops.product(first[i], front) for i in range(1, m)]
    backward = [ops.product(last[i], back) for i in range(m - 1)]
    for i in range(1, m):
        for j in range(1, m if structure == "general" else i + 1):
            value = ops.product(forward[i - 1], first_row[j], result[i - 1][j - 1])
            result[i][j] = ops.product(
                backward[i - 1], last_row[j - 1], value, is_add=False, diagonal=i == j
            )
            if structure != "general" and i != j:
                result[j][i] = ops.transpose(result[i][j])
    return ops.graph(
        result, name if name is not None else "Block Toeplitz matrix-inversion"
    )


def block_tridiagonal_matrix_inverse(
    N: int,
    name: str | None = None,
    *,
    block_size: int = 2,
    structure: Literal["general", "symmetric", "hermitian"] = "general",
    leaf_method: Literal["analytical", "ldlt", "cholesky", "qr"] = "qr",
    leaf_options: Mapping[str, str] | None = None,
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Generate a block tridiagonal inverse by block Thomas elimination.

    Parameters
    ----------
    N : int
        Total scalar matrix dimension, a positive multiple of block_size.
    name : str, optional
        Graph name, defaulting to "Block tridiagonal matrix-inversion".
    block_size : int, default: 2
        Positive dimension of square blocks. Write M = N // block_size.
    structure : {"general", "symmetric", "hermitian"}, default: "general"
        Supply main-diagonal blocks D[0:M], subdiagonal blocks L[0:M-1], and,
        for general matrices, superdiagonal blocks U[0:M-1]. Block (i+1,i)
        is L[i] and block (i,i+1) is U[i]. Each block uses scalar row order.
        For symmetric or Hermitian matrices, supply only the lower triangle
        within each D block, and infer U[i] = L[i].T or L[i].H. L blocks remain
        full, including their internal upper triangles. General outputs use
        full scalar row-major order; structured outputs use scalar packed
        lower-triangular row order. The inverse is generally dense.
    leaf_method : {"analytical", "ldlt", "cholesky", "qr"}, default: "qr"
        Block Schur inverse method, as for block_toeplitz_matrix_inverse.
        Analytical supports block sizes 1 and 2; QR supports every structure.
        LDLT requires symmetric or Hermitian matrices; Cholesky requires
        real symmetric or Hermitian positive definite matrices.
    leaf_options : mapping, optional
        Block inverse options, as for schur_matrix_inverse. QR accepts method
        and mode, LDLT/Cholesky accept mode, and analytical accepts no options.
    pe : {"addsub", "mads", None}, optional
        Arithmetic selection, propagated to all block operations and inverses.
    mem : bool, default: False
        Use MemoryRead/MemoryWrite in the default unnamed memory. Input and
        output addresses start at zero in their respective interface orders.
    data_type : {"real", "complex", "split"}, default: "real"
        Scalar representation. Hermitian scalar diagonals are real. Split
        interfaces interleave real and imaginary components per scalar entry.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Split complex product implementation, including block inverses.

    Notes
    -----
    Block Thomas factorization computes S[0] = D[0] and
    S[i+1] = D[i+1] - L[i]*inv(S[i])*U[i]. Backward inverse recurrences
    generate all requested entries in O(M**2 * B**3) arithmetic. Each S block
    must be nonsingular; no dynamic block pivoting is performed. QR or
    analytical block inverses allow zero scalar pivots inside nonsingular
    blocks. Leaf methods impose their own numerical assumptions.
    """
    ops = _BlockInverse(
        N,
        block_size,
        structure,
        leaf_method,
        leaf_options,
        pe,
        mem,
        data_type,
        multiplication_method,
    )
    m = N // block_size
    diagonal = [ops.read(f"D[{i}]", diagonal=True) for i in range(m)]
    lower = [ops.read(f"L[{i}]") for i in range(m - 1)]
    upper = [
        ops.read(f"U[{i}]") if structure == "general" else ops.transpose(lower[i])
        for i in range(m - 1)
    ]
    pivots = [ops.inverse(diagonal[0])]
    below, above = [], []
    for i in range(m - 1):
        below.append(ops.product(lower[i], pivots[i]))
        above.append(
            ops.product(pivots[i], upper[i])
            if structure == "general"
            else ops.transpose(below[-1])
        )
        schur = ops.product(
            below[-1], upper[i], diagonal[i + 1], is_add=False, diagonal=True
        )
        pivots.append(ops.inverse(schur))
    result = [[None] * m for _ in range(m)]
    result[-1][-1] = pivots[-1]
    for i in range(m - 2, -1, -1):
        for j in range(i + 1, m):
            result[j][i] = ops.product(result[j][i + 1], below[i], is_add=False)
            result[i][j] = (
                ops.product(above[i], result[i + 1][j], is_add=False)
                if structure == "general"
                else ops.transpose(result[j][i])
            )
        result[i][i] = ops.product(
            above[i], result[i + 1][i], pivots[i], is_add=False, diagonal=True
        )
    return ops.graph(
        result, name if name is not None else "Block tridiagonal matrix-inversion"
    )


def _complete_inverse_matrix(matrix, arithmetic, structure):
    """Complete a principal block using scalar transpose or Hermitian symmetry."""
    if structure == "general":
        return matrix
    return [
        [
            arithmetic.real_part(matrix[i][j])
            if i == j and (arithmetic.data_type == "real" or structure == "hermitian")
            else matrix[i][j]
            if i >= j
            else arithmetic.conjugate(matrix[j][i])
            if structure == "hermitian"
            else matrix[j][i]
            for j in range(len(matrix))
        ]
        for i in range(len(matrix))
    ]


def _matrix_inverse_leaf(matrix, arithmetic, leaf, structure):
    """Apply a validated dense leaf algorithm without creating interfaces."""

    def complete(value):
        return _complete_inverse_matrix(value, arithmetic, structure)

    structured = structure != "general"
    real_diagonal = arithmetic.data_type == "real" or structure == "hermitian"
    if leaf.method == "analytical":

        def reciprocal(value):
            return (
                arithmetic.reciprocal(value, real_valued=True)
                if real_diagonal
                else _qr_reciprocal(arithmetic, value)
            )

        if len(matrix) == 1:
            return [[reciprocal(matrix[0][0])]]
        a, b = matrix[0]
        c, d = matrix[1]
        det = _qr_mac(
            arithmetic,
            _qr_mac(arithmetic, None, a, d),
            b,
            c,
            False,
            real_valued=real_diagonal and structured,
        )
        inv_det = reciprocal(det)
        result = [
            [_qr_mac(arithmetic, None, d, inv_det), None],
            [
                _qr_mac(arithmetic, None, c, inv_det, False),
                _qr_mac(arithmetic, None, a, inv_det),
            ],
        ]
        if not structured:
            result[0][1] = _qr_mac(arithmetic, None, b, inv_det, False)
        return complete(result)
    if leaf.method == "qr":
        return complete(
            _qr_inverse(
                matrix,
                arithmetic,
                leaf.options["method"],
                leaf.options["mode"],
                lower_only=structured,
            )
        )
    if leaf.method == "ldlt":
        return complete(
            _ldlt_inverse(
                matrix,
                arithmetic,
                leaf.options["mode"],
                hermitian=structure == "hermitian",
            )
        )
    return complete(_cholesky_inverse(matrix, arithmetic, leaf.options["mode"]))


class _BlockInverse:
    """Small dense-block arithmetic with one compact outer interface."""

    def __init__(
        self,
        N,
        block_size,
        structure,
        leaf_method,
        leaf_options,
        pe,
        mem,
        data_type,
        multiplication_method,
    ):
        _validate_qr_arguments(N, "householder", pe)
        if structure not in ("general", "symmetric", "hermitian"):
            raise ValueError('structure must be "general", "symmetric", or "hermitian"')
        if (
            isinstance(block_size, bool)
            or not isinstance(block_size, int)
            or block_size < 1
            or N % block_size
        ):
            raise ValueError("block_size must be a positive integer dividing N")
        self.a = _MatrixArithmetic(data_type, multiplication_method, pe)
        self.leaf = _schur_partition(
            block_size,
            block_size,
            block_size,
            leaf_method,
            leaf_options,
            structure,
            data_type,
        )
        self.N, self.b, self.structure, self.mem = N, block_size, structure, mem
        self.real_diagonal = data_type == "real" or structure == "hermitian"
        self.address = 0

    def complete(self, matrix):
        return _complete_inverse_matrix(matrix, self.a, self.structure)

    def transpose(self, matrix):
        return [
            [
                self.a.conjugate(matrix[j][i])
                if self.structure == "hermitian"
                else matrix[j][i]
                for j in range(self.b)
            ]
            for i in range(self.b)
        ]

    def read(self, name, *, diagonal=False):
        structured = diagonal and self.structure != "general"
        matrix = [[None] * self.b for _ in range(self.b)]
        for i in range(self.b):
            for j in range(i + 1 if structured else self.b):
                matrix[i][j] = self.a.input(
                    i,
                    j,
                    self.mem,
                    address=self.address,
                    name=f"{name}[{i},{j}]",
                    real_valued=diagonal and self.real_diagonal and i == j,
                )
                self.address += 1
        return self.complete(matrix) if structured else matrix

    def product(self, left, right, accumulator=None, *, is_add=True, diagonal=False):
        structured = diagonal and self.structure != "general"
        matrix = [[None] * self.b for _ in range(self.b)]
        for i in range(self.b):
            for j in range(i + 1 if structured else self.b):
                value = None if accumulator is None else accumulator[i][j]
                for k in range(self.b):
                    value = _qr_mac(
                        self.a,
                        value,
                        left[i][k],
                        right[k][j],
                        is_add,
                        real_valued=structured and self.real_diagonal and i == j,
                    )
                matrix[i][j] = value
        return self.complete(matrix) if structured else matrix

    def inverse(self, matrix):
        return _matrix_inverse_leaf(matrix, self.a, self.leaf, self.structure)

    def graph(self, blocks, name):
        outputs = []
        for i in range(self.N):
            for j in range(self.N if self.structure == "general" else i + 1):
                value = blocks[i // self.b][j // self.b][i % self.b][j % self.b]
                if self.real_diagonal and i == j:
                    value = self.a.real_part(value)
                outputs.append(
                    self.a.output(
                        i,
                        j,
                        value,
                        self.mem,
                        address=len(outputs),
                        real_valued=self.real_diagonal and i == j,
                    )
                )
        return self.a.graph(outputs, name)


def triangular_matrix_inverse(
    N: int,
    name: str | None = None,
    *,
    lower: bool = True,
    unit_diagonal: bool = False,
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Generate an SFG inverting a triangular matrix by substitution.

    Parameters
    ----------
    N : int
        Positive matrix dimension.
    name : str, optional
        Graph name, defaulting to "Triangular matrix-inversion".
    lower : bool, default: True
        Invert a lower triangular matrix; False selects upper triangular.
        Input and output entries are packed in row order within the selected
        triangle. The inverse has the same triangular orientation.
    unit_diagonal : bool, default: False
        Assume all diagonal entries are one and omit them from the inputs.
        Outputs still include the diagonal ones. No reciprocals are needed.
        For N=1 this gives a constant graph with no inputs.
    pe : {"addsub", "mads", None}, optional
        AddSub, multiply-add/subtract, or separate arithmetic operations.
    mem : bool, default: False
        Use MemoryRead/MemoryWrite with consecutive packed input and output
        addresses starting at zero in the default unnamed memory.
    data_type : {"real", "complex", "split"}, default: "real"
        Scalar representation. Diagonals may be complex. Split interfaces
        interleave real and imaginary components at each scalar address.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Complex multiplication implementation for split arithmetic.

    Notes
    -----
    All diagonal entries must be nonzero unless unit_diagonal is True.
    Substitution uses O(N**3) arithmetic and one scalar inverse per diagonal.
    """
    return _triangular_matrix_inverse(
        N,
        name,
        lower=lower,
        unit_diagonal=unit_diagonal,
        bidiagonal=False,
        pe=pe,
        mem=mem,
        data_type=data_type,
        multiplication_method=multiplication_method,
    )


def bidiagonal_matrix_inverse(
    N: int,
    name: str | None = None,
    *,
    lower: bool = True,
    unit_diagonal: bool = False,
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Generate an SFG inverting a bidiagonal matrix by product recurrences.

    Parameters
    ----------
    N : int
        Positive matrix dimension.
    name : str, optional
        Graph name, defaulting to "Bidiagonal matrix-inversion".
    lower : bool, default: True
        Select the lower bidiagonal form; False selects upper bidiagonal.
        Inputs are the main diagonal d[0:N] followed by the selected adjacent
        diagonal e[0:N-1], ordered by increasing row. Thus e[i] is A[i+1,i]
        for lower and A[i,i+1] for upper bidiagonal matrices. Outputs are the
        generally full selected triangle, packed in row order.
    unit_diagonal : bool, default: False
        Assume a unit main diagonal and omit its inputs. Outputs still include
        the diagonal ones. For N=1 this gives a constant graph with no inputs.
    pe : {"addsub", "mads", None}, optional
        AddSub, multiply-add/subtract, or separate arithmetic operations.
    mem : bool, default: False
        Use MemoryRead/MemoryWrite with consecutive input and packed output
        addresses starting at zero in the default unnamed memory.
    data_type : {"real", "complex", "split"}, default: "real"
        Scalar representation. Diagonals may be complex. Split interfaces
        interleave real and imaginary components at each scalar address.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Complex multiplication implementation for split arithmetic.

    Notes
    -----
    All main-diagonal entries must be nonzero unless unit_diagonal is True.
    Off-diagonal zeros are supported. Product recurrences use O(N**2)
    arithmetic and one scalar inverse per non-unit main-diagonal entry.
    """
    return _triangular_matrix_inverse(
        N,
        name,
        lower=lower,
        unit_diagonal=unit_diagonal,
        bidiagonal=True,
        pe=pe,
        mem=mem,
        data_type=data_type,
        multiplication_method=multiplication_method,
    )


def _triangular_matrix_inverse(
    N,
    name,
    *,
    lower,
    unit_diagonal,
    bidiagonal,
    pe,
    mem,
    data_type,
    multiplication_method,
):
    """Build lower-oriented recurrences, transposing upper interfaces."""
    _validate_qr_arguments(N, "householder", pe)
    if not isinstance(lower, bool):
        raise ValueError("lower must be a bool")
    if not isinstance(unit_diagonal, bool):
        raise ValueError("unit_diagonal must be a bool")
    a = _MatrixArithmetic(data_type, multiplication_method, pe)
    indices = [
        (i, j) for i in range(N) for j in (range(i + 1) if lower else range(i, N))
    ]
    inputs = (
        [(i, i) for i in range(N) if not unit_diagonal]
        + [(i + 1, i) if lower else (i, i + 1) for i in range(N - 1)]
        if bidiagonal
        else [(i, j) for i, j in indices if i != j or not unit_diagonal]
    )
    matrix = {}
    for address, (i, j) in enumerate(inputs):
        value = a.input(i, j, mem, address=address, real_valued=False)
        matrix[(i, j) if lower else (j, i)] = value
    one = a.constant(1)
    inverse = {}
    for i in range(N):
        inverse[i, i] = one if unit_diagonal else _qr_reciprocal(a, matrix[i, i])
        if bidiagonal and i:
            factor = (
                -matrix[i, i - 1]
                if unit_diagonal
                else _qr_mac(a, None, inverse[i, i], matrix[i, i - 1], False)
            )
        for j in range(i):
            if bidiagonal:
                inverse[i, j] = _qr_mac(a, None, factor, inverse[i - 1, j])
            else:
                accumulator = None
                for k in range(j, i):
                    accumulator = _qr_mac(
                        a, accumulator, matrix[i, k], inverse[k, j], False
                    )
                inverse[i, j] = (
                    accumulator
                    if unit_diagonal
                    else _qr_mac(a, None, accumulator, inverse[i, i])
                )
    outputs = [
        a.output(
            i,
            j,
            inverse[i, j] if lower else inverse[j, i],
            mem,
            address=address,
            real_valued=unit_diagonal and i == j,
        )
        for address, (i, j) in enumerate(indices)
    ]
    default_name = (
        "Bidiagonal matrix-inversion" if bidiagonal else "Triangular matrix-inversion"
    )
    return a.graph(outputs, name if name is not None else default_name)


def vandermonde_matrix_inverse(
    N: int,
    name: str | None = None,
    *,
    method: Literal["lagrange", "newton"] = "lagrange",
    increasing: bool = True,
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Generate an SFG inverting a Vandermonde matrix from its distinct nodes.

    Parameters
    ----------
    N : int
        Positive matrix dimension. Inputs are nodes x[0], ..., x[N-1].
    name : str, optional
        Graph name, defaulting to "Vandermonde matrix-inversion".
    method : {"lagrange", "newton"}, default: "lagrange"
        "lagrange" forms the node polynomial, uses synthetic division and
        evaluates each quotient at its node to normalize the Lagrange basis
        (O(N**2) operations). "newton" uses divided differences followed by
        conversion from Newton to monomial coefficients for each unit
        right-hand side (O(N**3) operations).
    increasing : bool, default: True
        Invert V[i,j] = x[i]**j. With False, invert
        V[i,j] = x[i]**(N-1-j), matching numpy.vander's default convention.
        Outputs are the full inverse in row-major order.
    pe : {"addsub", "mads", None}, optional
        AddSub, multiply-add/subtract, or separate arithmetic operations.
    mem : bool, default: False
        Use MemoryRead/MemoryWrite with consecutive node input and row-major
        output addresses, starting at zero in the default unnamed memory.
    data_type : {"real", "complex", "split"}, default: "real"
        Node representation. Split interfaces interleave real and imaginary
        components at twice each scalar address.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Complex multiplication implementation for split arithmetic.

    Notes
    -----
    Nodes must be pairwise distinct. No runtime checks or pivoting are used.
    Vandermonde matrices can be severely ill-conditioned; polynomial expansion
    and synthetic division can introduce cancellation.
    """
    _validate_qr_arguments(N, "householder", pe)
    if method not in ("lagrange", "newton"):
        raise ValueError('method must be "lagrange" or "newton"')
    if not isinstance(increasing, bool):
        raise ValueError("increasing must be a bool")
    a = _MatrixArithmetic(data_type, multiplication_method, pe)
    nodes = [
        a.input(i, 0, mem, name=f"x[{i}]", address=i, real_valued=False)
        for i in range(N)
    ]
    zero, one = a.constant(0), a.constant(1)
    result = [[None] * N for _ in range(N)]
    if method == "lagrange":
        # Ascending coefficients of the monic node polynomial.
        polynomial = [one]
        for node in nodes:
            polynomial = [
                _qr_mac(a, polynomial[k - 1] if k else zero, node, polynomial[k], False)
                for k in range(len(polynomial))
            ] + [one]
        for j, node in enumerate(nodes):
            quotient = [None] * N
            quotient[-1] = one
            for k in range(N - 2, -1, -1):
                quotient[k] = _qr_mac(a, polynomial[k + 1], node, quotient[k + 1])
            denominator = quotient[-1]
            for k in range(N - 2, -1, -1):
                denominator = _qr_mac(a, quotient[k], node, denominator)
            scale = _qr_reciprocal(a, denominator)
            for i in range(N):
                result[i][j] = _qr_mac(a, None, quotient[i], scale)
    else:
        differences = {
            (i, k): _qr_reciprocal(a, _qr_addsub(a, nodes[i], nodes[i - k], False))
            for k in range(1, N)
            for i in range(k, N)
        }
        for j in range(N):
            divided = [one if i == j else zero for i in range(N)]
            for k in range(1, N):
                for i in range(N - 1, k - 1, -1):
                    divided[i] = _qr_mac(
                        a,
                        None,
                        _qr_addsub(a, divided[i], divided[i - 1], False),
                        differences[i, k],
                    )
            coefficients = [divided[-1]]
            for k in range(N - 2, -1, -1):
                coefficients = [
                    _qr_mac(
                        a,
                        coefficients[i - 1] if i else divided[k],
                        nodes[k],
                        coefficients[i],
                        False,
                    )
                    for i in range(len(coefficients))
                ] + [coefficients[-1]]
            for i in range(N):
                result[i][j] = coefficients[i]
    if not increasing:
        result.reverse()
    outputs = [
        a.output(i, j, result[i][j], mem, address=i * N + j, real_valued=False)
        for i in range(N)
        for j in range(N)
    ]
    return a.graph(
        outputs, name if name is not None else "Vandermonde matrix-inversion"
    )


def qr_matrix_inverse(
    N: int,
    name: str | None = None,
    *,
    mode: Literal["eqs", "mult", "implicitq", "implicitq_eqs"] = "eqs",
    method: Literal["householder", "givens"] | None = None,
    pe: Literal["addsub", "mads", "givens"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Generate an SFG for symmetric or Hermitian inversion using QR decomposition.

    Factor the input as :math:`A=QR`, then compute :math:`A^{-1}=R^{-1}Q^H`
    using the selected mode. The matrix must be nonsingular; positive definiteness is
    unnecessary. Column norms use :class:`~b_asic.core_operations.Hypot` to
    avoid overflow and underflow from squaring the entries.
    Givens rotations use :class:`~b_asic.special_arithmetic_operations.SafeReciprocal`
    to guard intermediate zero norms. The final rotation in each
    column uses the nonzero diagonal pivot of :math:`R` and shares its reciprocal
    with the triangular solve or inversion.

    Parameters
    ----------
    N : int
        Positive dimension of the square input matrix.
    name : str, optional
        Graph name. Defaults to "Householder QR matrix-inversion" or
        "Givens QR matrix-inversion".
    mode : {"eqs", "mult", "implicitq", "implicitq_eqs"}, default: "eqs"
        "eqs" forms Q conjugate transpose and solves RX = Q conjugate transpose
        by back substitution. "mult" forms Q conjugate transpose, inverts R,
        and multiplies R inverse by Q conjugate transpose. "implicitq" inverts R and applies the stored
        Householder reflections or Givens rotations from the right in reverse
        factorization order, without forming Q conjugate transpose or a general matrix
        product. "implicitq_eqs" applies the stored transformations from the
        left to each unit right-hand side, then solves the triangular system
        for that inverse column. It forms neither Q conjugate transpose as a
        matrix nor R inverse. Only the lower triangle of the inverse is output;
        implicit updates can also require upper-triangular intermediate entries.
        Computing every right-hand side in an unrolled SFG can yield the same
        arithmetic as "eqs" despite the different construction order.
    method : {"householder", "givens"}, optional
        Default to Householder reflections unless ``pe="givens"`` is selected.
        Householder uses
        :class:`~b_asic.core_operations.CopySign` to avoid cancellation when
        constructing a reflector.
    pe : {"addsub", "mads", "givens", None}, optional
        Use AddSub, multiply-add/subtract, or separate arithmetic operations.
        With ``"givens"``, use :class:`~b_asic.core_operations.GivensRotation`
        for both factorization and implicit Q updates, and separate arithmetic
        elsewhere. This option requires the Givens method.
    mem : bool, default: False
        Use MemoryRead/MemoryWrite interfaces in the default unnamed memory.
        Inputs and inverse outputs use packed lower-triangular row order:
        entry :math:`(i,j)` has address :math:`i(i+1)/2+j`, for :math:`i\ge j`.
        Each matrix occupies :math:`N(N+1)/2` entries. Without memory,
        Input/Output interfaces use the same order.
    data_type : {"real", "complex", "split"}, default: "real"
        Symmetric real, Hermitian complex, or Hermitian split real arithmetic.
        Split interfaces interleave real/imaginary components
        of every packed entry. Diagonal imaginary inputs are ignored and
        outputs are zero. Split memory components use addresses ``2*p`` and
        ``2*p+1`` for packed entry address ``p``.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Split complex product implementation, matching the other inverses.

    Returns
    -------
    SFG
        Signal flow graph with packed lower-triangular input and inverse output.
    """
    method = _validate_qr_arguments(N, method, pe)
    if mode not in ("eqs", "mult", "implicitq", "implicitq_eqs"):
        raise ValueError('mode must be "eqs", "mult", "implicitq", or "implicitq_eqs"')
    arithmetic = _MatrixArithmetic(data_type, multiplication_method, pe)
    lower = [[arithmetic.input(i, j, mem) for j in range(i + 1)] for i in range(N)]
    matrix = [
        [arithmetic.matrix_entry(lower, i, j) for j in range(N)] for i in range(N)
    ]
    inverse = _qr_inverse(matrix, arithmetic, method, mode)

    return arithmetic.graph(
        [
            arithmetic.output(
                i,
                j,
                arithmetic.real_part(inverse[i][j]) if i == j else inverse[i][j],
                mem,
            )
            for i in range(N)
            for j in range(i + 1)
        ],
        name if name is not None else f"{method.capitalize()} QR matrix-inversion",
    )


def _qr_inverse(matrix, arithmetic, method, mode, *, lower_only=True):
    """Invert matrix sources, optionally retaining the full inverse."""
    N = len(matrix)
    R, QH, transformations, pivot_inverses = _qr_factorization(
        matrix, arithmetic, method, form_q=mode in ("eqs", "mult"), for_inverse=True
    )
    # Givens supplies all but the last pivot inverse; Householder supplies none.
    for i in range(len(pivot_inverses), N):
        pivot = R[i][i]
        if arithmetic.data_type == "real":
            inverse_pivot = arithmetic.reciprocal(pivot, real_valued=True)
        else:
            # Evaluate (conj(z) / |z|) / |z| without squaring either scale.
            length = arithmetic.from_components(_magnitude(pivot, arithmetic))
            inv = arithmetic.reciprocal(length, real_valued=True)
            phase = _qr_mac(arithmetic, None, arithmetic.conjugate(pivot), inv)
            inverse_pivot = _qr_mac(arithmetic, None, phase, inv)
        pivot_inverses.append(inverse_pivot)

    if mode == "eqs":
        inverse = [[None] * N for _ in range(N)]
        for i in range(N - 1, -1, -1):
            # Structured inverses need only the lower triangle of each solution.
            for j in range(i + 1 if lower_only else N):
                value = QH[i][j]
                for k in range(i + 1, N):
                    value = _qr_mac(arithmetic, value, R[i][k], inverse[k][j], False)
                inverse[i][j] = _qr_mac(arithmetic, None, value, pivot_inverses[i])
    elif mode == "implicitq_eqs":
        inverse = [[None] * N for _ in range(N)]
        for j in range(N):
            right_hand_side = [arithmetic.constant(int(i == j)) for i in range(N)]
            right_hand_side = _qr_apply_left(
                right_hand_side, transformations, arithmetic, method
            )
            # Structured output needs only the tail of column j.
            for i in range(N - 1, (j if lower_only else 0) - 1, -1):
                value = right_hand_side[i]
                for k in range(i + 1, N):
                    value = _qr_mac(arithmetic, value, R[i][k], inverse[k][j], False)
                inverse[i][j] = _qr_mac(arithmetic, None, value, pivot_inverses[i])
    else:
        triangular_inverse = _qr_upper_inverse(R, arithmetic, pivot_inverses)
        if mode == "mult":
            inverse = [[None] * N for _ in range(N)]
            for i in range(N):
                for j in range(i + 1 if lower_only else N):
                    value = None
                    for k in range(i, N):
                        value = _qr_mac(
                            arithmetic, value, triangular_inverse[i][k], QH[k][j]
                        )
                    inverse[i][j] = value
        else:
            inverse = _qr_apply_right(
                triangular_inverse, transformations, arithmetic, method
            )

    return inverse


def _qr_apply_left(vector, transformations, arithmetic, method):
    """Apply implicit Q conjugate transpose to one right-hand side."""
    result = vector.copy()
    # R = T_m ... T_1 A, so a right-hand side first encounters T_1.
    for transformation in transformations:
        if method == "householder":
            k, reflector, beta = transformation
            projection = None
            for offset, value in enumerate(reflector):
                projection = _qr_mac(
                    arithmetic,
                    projection,
                    arithmetic.conjugate(value),
                    result[k + offset],
                )
            scale = _qr_mac(arithmetic, None, beta, projection)
            for offset, value in enumerate(reflector):
                result[k + offset] = _qr_mac(
                    arithmetic, result[k + offset], value, scale, False
                )
        else:
            k, i, cosine, sine = transformation
            result[k], result[i] = _qr_rotate(
                arithmetic, result[k], result[i], cosine, sine
            )
    return result


def _qr_upper_inverse(R, arithmetic, pivot_inverses):
    """Invert an upper triangular matrix with one reciprocal per diagonal."""
    N = len(R)
    result = [[arithmetic.constant(0) for _ in range(N)] for _ in range(N)]
    for i in range(N - 1, -1, -1):
        result[i][i] = pivot_inverses[i]
        for j in range(i + 1, N):
            value = None
            for k in range(i + 1, j + 1):
                value = _qr_mac(arithmetic, value, R[i][k], result[k][j])
            result[i][j] = _qr_mac(arithmetic, None, result[i][i], value, False)
    return result


def _qr_apply_right(matrix, transformations, arithmetic, method):
    """Apply implicit Q conjugate transpose to a matrix from the right."""
    result = [row.copy() for row in matrix]
    for transformation in reversed(transformations):
        if method == "householder":
            k, vector, beta = transformation
            for row in result:
                projection = None
                for offset, value in enumerate(vector):
                    projection = _qr_mac(arithmetic, projection, row[k + offset], value)
                scale = _qr_mac(arithmetic, None, beta, projection)
                for offset, value in enumerate(vector):
                    row[k + offset] = _qr_mac(
                        arithmetic,
                        row[k + offset],
                        scale,
                        arithmetic.conjugate(value),
                        False,
                    )
        else:
            k, i, cosine, sine = transformation
            # Reversing the pair on both sides transposes the rotation
            # when the cosine is conjugated, without negating the sine.
            conjugate_cosine = arithmetic.conjugate(cosine)
            for row in result:
                row[i], row[k] = _qr_rotate(
                    arithmetic, row[i], row[k], conjugate_cosine, sine
                )
    return result


def ldlt_matrix_inverse(
    N: int,
    name: str | None = None,
    mode: Literal["eqs", "mult"] = "eqs",
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Generate an SFG for the LDLT matrix inverse algorithm.

    Parameters
    ----------
    N : int
        Dimension of the square input matrix.
    name : str, optional
        The name of the SFG. If None, "LDLT matrix-inversion".
    mode : {"eqs", "mult"}, default: "eqs"
        The mode of operation, either "mult" or "eqs".
    pe : {"addsub", "mads", None}, optional
        Processing element to use. None means separate Addition and Subtraction.
    mem : bool, default: False
        Use :class:`~b_asic.special_operations.MemoryRead` and
        :class:`~b_asic.special_operations.MemoryWrite` instead of
        :class:`~b_asic.special_operations.Input` and
        :class:`~b_asic.special_operations.Output`. Input and inverse entries
        use packed lower-triangular row order in the default unnamed memory:
        entry :math:`(i, j)` has address :math:`\frac{i(i+1)}{2} + j` for :math:`i \ge j`.
        Each matrix occupies :math:`\frac{N(N+1)}{2}` locations.
    data_type : {"real", "complex", "split"}, default: "real"
        Generate scalar real arithmetic for symmetric matrices, native complex
        arithmetic for Hermitian matrices, or real arithmetic with separate
        real and imaginary components for Hermitian matrices. Split interfaces
        are ordered ``real0, imag0, real1, imag1, ...``. Diagonal imaginary inputs
        are unused and diagonal imaginary outputs are zero. With ``mem=True``,
        components of packed entry address ``p`` use addresses ``2*p`` and
        ``2*p + 1`` in the same memory.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Complex product implementation for ``data_type="split"``, matching
        :meth:`~b_asic.sfg.SFG.complex_to_real` and :meth:`~b_asic.sfg.SFG.transform`.
        General complex products use four real multiplications or three with
        extra additions. Real-real and real-complex products use only one and
        two real multiplications, respectively, regardless of this setting.
        Conjugate self-products use two squares and produce a real result.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Signal Flow Graph
    """
    arithmetic = _MatrixArithmetic(data_type, multiplication_method, pe)
    if name is None:
        name = "LDLT matrix-inversion"

    A = [[None for _ in range(N)] for _ in range(N)]
    for i in range(N):
        for j in range(i + 1):
            A[i][j] = arithmetic.input(i, j, mem)
    res = _ldlt_inverse(A, arithmetic, mode)
    return arithmetic.graph(
        [
            arithmetic.output(i, j, res[i][j], mem)
            for i in range(N)
            for j in range(i + 1)
        ],
        name,
    )


def _ldlt_inverse(A, arithmetic, mode, *, hermitian=True):
    """Build inverse sources shared by scalar and Schur generators."""
    pe = arithmetic.pe
    real_diagonal = hermitian or arithmetic.data_type == "real"

    def transpose_value(value):
        return arithmetic.conjugate(value) if hermitian else value

    def entry(matrix, i, j):
        return matrix[i][j] if i >= j else transpose_value(matrix[j][i])

    def ldl_l_inv(L):
        N_local = len(L)
        L_inv = [[None for _ in range(N_local)] for _ in range(N_local)]
        for i in range(1, N_local):
            for j in range(i - 1, -1, -1):
                if pe == "mads":
                    acc = L[i][j]
                    for k in range(j + 1, i):
                        acc = arithmetic.mads(
                            is_add=True,
                            in0=acc,
                            in1=L[i][k],
                            in2=L_inv[k][j],
                            do_addsub=True,
                        )
                    L_inv[i][j] = -acc
                elif pe == "addsub":
                    acc = L[i][j]
                    for k in range(j + 1, i):
                        acc = arithmetic.addsub(
                            is_add=True,
                            in0=acc,
                            in1=L[i][k] * L_inv[k][j],
                        )
                    L_inv[i][j] = -acc
                else:
                    acc = L[i][j]
                    for k in range(j + 1, i):
                        acc = acc + L[i][k] * L_inv[k][j]
                    L_inv[i][j] = -acc

        return L_inv

    def ldl_matmul(L_inv, D_inv):
        n = len(L_inv)
        res = [[None for _ in range(n)] for _ in range(n)]
        for i in range(n - 1, -1, -1):
            for j in range(i, -1, -1):
                if i == j:
                    res[i][j] = D_inv[i]
                elif pe == "mads":
                    res[i][j] = arithmetic.mads(
                        is_add=True,
                        in0=None,
                        in1=D_inv[i],
                        in2=L_inv[i][j],
                        do_addsub=False,
                    )
                else:
                    res[i][j] = D_inv[i] * L_inv[i][j]

                for k in range(i + 1, n):
                    l_inv_conj = transpose_value(L_inv[k][i])
                    if pe == "mads":
                        t0 = arithmetic.mads(
                            is_add=True,
                            in0=None,
                            in1=l_inv_conj,
                            in2=D_inv[k],
                            do_addsub=False,
                        )
                        res[i][j] = arithmetic.mads(
                            is_add=True,
                            in0=res[i][j],
                            in1=t0,
                            in2=L_inv[k][j],
                            do_addsub=True,
                            real_valued=real_diagonal and i == j,
                        )
                    elif pe == "addsub":
                        t0 = l_inv_conj * D_inv[k]
                        res[i][j] = arithmetic.addsub(
                            is_add=True,
                            in0=res[i][j],
                            in1=arithmetic.multiplication(
                                t0, L_inv[k][j], real_valued=real_diagonal and i == j
                            ),
                        )
                    else:
                        t0 = l_inv_conj * D_inv[k]
                        res[i][j] = res[i][j] + arithmetic.multiplication(
                            t0, L_inv[k][j], real_valued=real_diagonal and i == j
                        )

        return res

    def ldl_eqs(L, D_inv):
        n = len(L)
        res = [[None for _ in range(n)] for _ in range(n)]

        for s in range(2 * (n - 1), -1, -1):
            i_min = (s + 1) // 2
            i_max = min(s, n - 1)
            for i in range(i_max, i_min - 1, -1):
                j = s - i
                if i == j:
                    val = D_inv[i]
                    for k in range(n - 1, i, -1):
                        l_conj = transpose_value(L[k][i])
                        if pe == "mads":
                            val = arithmetic.mads(
                                is_add=False,
                                in0=val,
                                in1=l_conj,
                                in2=res[k][i],
                                do_addsub=True,
                                real_valued=real_diagonal,
                            )
                        elif pe == "addsub":
                            val = arithmetic.addsub(
                                is_add=False,
                                in0=val,
                                in1=arithmetic.multiplication(
                                    l_conj, res[k][i], real_valued=real_diagonal
                                ),
                            )
                        else:
                            val = val - arithmetic.multiplication(
                                l_conj, res[k][i], real_valued=real_diagonal
                            )
                else:
                    for k in range(n - 1, j, -1):
                        res_ik = entry(res, i, k)
                        if pe == "mads":
                            if k == n - 1:
                                val = arithmetic.mads(
                                    is_add=False,
                                    in0=None,
                                    in1=L[k][j],
                                    in2=res_ik,
                                    do_addsub=False,
                                )
                            else:
                                val = arithmetic.mads(
                                    is_add=False,
                                    in0=val,
                                    in1=L[k][j],
                                    in2=res_ik,
                                    do_addsub=True,
                                )
                        elif pe == "addsub":
                            if k == n - 1:
                                val = -(L[k][j] * res_ik)
                            else:
                                val = arithmetic.addsub(
                                    is_add=False,
                                    in0=val,
                                    in1=L[k][j] * res_ik,
                                )
                        else:
                            if k == n - 1:
                                val = -L[k][j] * res_ik
                            else:
                                val = val - L[k][j] * res_ik
                res[i][j] = arithmetic.real(val) if real_diagonal and i == j else val

        return res

    L, _, D_inv = _ldlt_decomposition(A, arithmetic, hermitian=hermitian)

    if mode == "mult":
        L_inv = ldl_l_inv(L)
        res = ldl_matmul(L_inv, D_inv)
    else:
        res = ldl_eqs(L, D_inv)

    return res


def cholesky_matrix_inverse(
    N: int,
    name: str | None = None,
    mode: Literal["eqs", "mult"] = "eqs",
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Generate an SFG for the Cholesky matrix inverse algorithm.

    Parameters
    ----------
    N : int
        Dimension of the square input matrix.
    name : str, optional
        The name of the SFG. If None, "Cholesky matrix-inversion".
    mode : {"eqs", "mult"}, default: "eqs"
        The mode of operation, either "mult" or "eqs".
    pe : {"addsub", "mads", None}, optional
        Processing element to use. None means separate Addition and Subtraction.
    mem : bool, default: False
        Use :class:`~b_asic.special_operations.MemoryRead` and
        :class:`~b_asic.special_operations.MemoryWrite` instead of
        :class:`~b_asic.special_operations.Input` and
        :class:`~b_asic.special_operations.Output`. Input and inverse entries
        use packed lower-triangular row order in the default unnamed memory:
        entry :math:`(i, j)` has address :math:`\frac{i(i+1)}{2} + j` for :math:`i \ge j`.
        Each matrix occupies :math:`\frac{N(N+1)}{2}` locations.
    data_type : {"real", "complex", "split"}, default: "real"
        Generate scalar real arithmetic for symmetric matrices, native complex
        arithmetic for Hermitian matrices, or real arithmetic with separate
        real and imaginary components for Hermitian matrices. Split interfaces
        are ordered ``real0, imag0, real1, imag1, ...``. Diagonal imaginary inputs
        are unused and diagonal imaginary outputs are zero. With ``mem=True``,
        components of packed entry address ``p`` use addresses ``2*p`` and
        ``2*p + 1`` in the same memory.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Complex product implementation for ``data_type="split"``, matching
        :meth:`~b_asic.sfg.SFG.complex_to_real` and :meth:`~b_asic.sfg.SFG.transform`.
        General complex products use four real multiplications or three with
        extra additions. Real-real and real-complex products use only one and
        two real multiplications, respectively, regardless of this setting.
        Conjugate self-products use two squares and produce a real result.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Signal Flow Graph
    """
    arithmetic = _MatrixArithmetic(data_type, multiplication_method, pe)
    if name is None:
        name = "Cholesky matrix-inversion"

    A = [[None for _ in range(N)] for _ in range(N)]
    for i in range(N):
        for j in range(i + 1):
            A[i][j] = arithmetic.input(i, j, mem)
    res = _cholesky_inverse(A, arithmetic, mode)
    return arithmetic.graph(
        [
            arithmetic.output(i, j, res[i][j], mem)
            for i in range(N)
            for j in range(i + 1)
        ],
        name,
    )


def _cholesky_inverse(A, arithmetic, mode):
    """Build inverse sources shared by scalar and Schur generators."""
    pe = arithmetic.pe

    def chol_l_inv(L, L_inv_diag):
        N_local = len(L)
        L_inv = [[None for _ in range(N_local)] for _ in range(N_local)]
        for i in range(N_local):
            L_inv[i][i] = L_inv_diag[i][i]

        for i in range(1, N_local):
            for j in range(i):
                if pe == "mads":
                    acc = arithmetic.mads(
                        is_add=True,
                        in0=None,
                        in1=L[i][j],
                        in2=L_inv[j][j],
                        do_addsub=False,
                    )
                    for k in range(j + 1, i):
                        acc = arithmetic.mads(
                            is_add=True,
                            in0=acc,
                            in1=L[i][k],
                            in2=L_inv[k][j],
                            do_addsub=True,
                        )
                    L_inv[i][j] = arithmetic.mads(
                        is_add=False,
                        in0=None,
                        in1=acc,
                        in2=L_inv[i][i],
                        do_addsub=False,
                    )
                elif pe == "addsub":
                    acc = L[i][j] * L_inv[j][j]
                    for k in range(j + 1, i):
                        acc = arithmetic.addsub(
                            is_add=True, in0=acc, in1=L[i][k] * L_inv[k][j]
                        )
                    L_inv[i][j] = arithmetic.negation(
                        acc * L_inv[i][i],
                    )
                else:
                    acc = L[i][j] * L_inv[j][j]
                    for k in range(j + 1, i):
                        acc = acc + L[i][k] * L_inv[k][j]
                    L_inv[i][j] = -(acc * L_inv[i][i])

        return L_inv

    def chol_matmul(L_inv):
        n = len(L_inv)
        res = [[None for _ in range(n)] for _ in range(n)]

        for i in range(n - 1, -1, -1):
            for j in range(i, -1, -1):
                if pe == "mads":
                    if i + 1 == n:
                        res[i][j] = arithmetic.mads(
                            is_add=True,
                            in0=None,
                            in1=L_inv[i][i],
                            in2=L_inv[i][j],
                            do_addsub=False,
                        )
                    else:
                        acc = arithmetic.mads(
                            is_add=True,
                            in0=None,
                            in1=L_inv[i][i],
                            in2=L_inv[i][j],
                            do_addsub=False,
                        )
                        for k in range(i + 1, n):
                            acc = arithmetic.mads(
                                is_add=True,
                                in0=acc,
                                in1=arithmetic.conjugate(L_inv[k][i]),
                                in2=L_inv[k][j],
                                do_addsub=True,
                            )
                        res[i][j] = acc
                elif pe == "addsub":
                    if i + 1 == n:
                        res[i][j] = L_inv[i][i] * L_inv[i][j]
                    else:
                        acc = L_inv[i][i] * L_inv[i][j]
                        for k in range(i + 1, n):
                            acc = arithmetic.addsub(
                                is_add=True,
                                in0=acc,
                                in1=arithmetic.conjugate(L_inv[k][i]) * L_inv[k][j],
                            )
                        res[i][j] = acc
                else:
                    if i + 1 == n:
                        res[i][j] = L_inv[i][i] * L_inv[i][j]
                    else:
                        acc = L_inv[i][i] * L_inv[i][j]
                        for k in range(i + 1, n):
                            acc = acc + arithmetic.conjugate(L_inv[k][i]) * L_inv[k][j]
                        res[i][j] = acc
        return res

    def chol_eqs(L, L_inv):
        n = len(L)
        res = [[None for _ in range(n)] for _ in range(n)]

        for s in range(2 * (n - 1), -1, -1):
            i_min = (s + 1) // 2
            i_max = min(s, n - 1)
            for i in range(i_max, i_min - 1, -1):
                j = s - i
                if i == j:
                    acc = L_inv[i][i]
                    for k in range(n - 1, i, -1):
                        l_conj = arithmetic.conjugate(L[k][i])
                        if pe == "mads":
                            acc = arithmetic.mads(
                                is_add=False,
                                in0=acc,
                                in1=l_conj,
                                in2=res[k][i],
                                do_addsub=True,
                                real_valued=True,
                            )
                        elif pe == "addsub":
                            acc = arithmetic.addsub(
                                is_add=False,
                                in0=acc,
                                in1=arithmetic.multiplication(
                                    l_conj, res[k][i], real_valued=True
                                ),
                            )
                        else:
                            acc = acc - arithmetic.multiplication(
                                l_conj, res[k][i], real_valued=True
                            )
                    if pe == "mads":
                        acc = arithmetic.mads(
                            is_add=True,
                            in0=None,
                            in1=acc,
                            in2=L_inv[i][i],
                            do_addsub=False,
                            real_valued=True,
                        )
                    elif pe == "addsub":
                        acc = arithmetic.multiplication(
                            acc, L_inv[i][i], real_valued=True
                        )
                    else:
                        acc = arithmetic.multiplication(
                            acc, L_inv[i][i], real_valued=True
                        )
                else:
                    res_last = arithmetic.matrix_entry(res, i, n - 1)
                    if pe == "mads":
                        acc = arithmetic.mads(
                            is_add=False,
                            in0=None,
                            in1=L[n - 1][j],
                            in2=res_last,
                            do_addsub=False,
                        )
                        for k in range(n - 2, j, -1):
                            acc = arithmetic.mads(
                                is_add=False,
                                in0=acc,
                                in1=L[k][j],
                                in2=arithmetic.matrix_entry(res, i, k),
                                do_addsub=True,
                            )
                        acc = arithmetic.mads(
                            is_add=True,
                            in0=None,
                            in1=acc,
                            in2=L_inv[j][j],
                            do_addsub=False,
                        )
                    elif pe == "addsub":
                        acc = -(L[n - 1][j] * res_last)
                        for k in range(n - 2, j, -1):
                            acc = arithmetic.addsub(
                                is_add=False,
                                in0=acc,
                                in1=L[k][j] * arithmetic.matrix_entry(res, i, k),
                            )
                        acc = acc * L_inv[j][j]
                    else:
                        acc = -L[n - 1][j] * res_last
                        for k in range(n - 2, j, -1):
                            acc = acc - L[k][j] * arithmetic.matrix_entry(res, i, k)
                        acc = acc * L_inv[j][j]
                res[i][j] = arithmetic.real(acc) if i == j else acc

        return res

    L, L_inv_diag = _cholesky_decomposition(A, arithmetic)

    if mode == "mult":
        L_inv = chol_l_inv(L, L_inv_diag)
        res = chol_matmul(L_inv)
    else:
        res = chol_eqs(L, L_inv_diag)

    return res


def block_ldlt_matrix_inverse(
    N: int,
    name: str | None = None,
    mode: Literal["eqs", "mult"] = "eqs",
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Generate an SFG for the block LDLT matrix inverse algorithm.

    Parameters
    ----------
    N : int
        Dimension of the square input matrix.
    name : str, optional
        The name of the SFG. If None, "Block LDLT matrix-inversion".
    mode : {"eqs", "mult"}, default: "eqs"
        The mode of operation, either "mult" or "eqs".
    pe : {"addsub", "mads", None}, optional
        Processing element to use. None means separate Addition and Subtraction.
    mem : bool, default: False
        Use :class:`~b_asic.special_operations.MemoryRead` and
        :class:`~b_asic.special_operations.MemoryWrite` instead of
        :class:`~b_asic.special_operations.Input` and
        :class:`~b_asic.special_operations.Output`. Input and inverse entries
        use packed lower-triangular row order in the default unnamed memory:
        entry :math:`(i, j)` has address :math:`\frac{i(i+1)}{2} + j` for :math:`i \ge j`.
        Each matrix occupies :math:`\frac{N(N+1)}{2}` locations.
    data_type : {"real", "complex", "split"}, default: "real"
        Generate scalar real arithmetic for symmetric matrices, native complex
        arithmetic for Hermitian matrices, or real arithmetic with separate
        real and imaginary components for Hermitian matrices. Split interfaces
        are ordered ``real0, imag0, real1, imag1, ...``. Diagonal imaginary inputs
        are unused and diagonal imaginary outputs are zero. With ``mem=True``,
        components of packed entry address ``p`` use addresses ``2*p`` and
        ``2*p + 1`` in the same memory.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Complex product implementation for ``data_type="split"``, matching
        :meth:`~b_asic.sfg.SFG.complex_to_real` and :meth:`~b_asic.sfg.SFG.transform`.
        General complex products use four real multiplications or three with
        extra additions. Real-real and real-complex products use only one and
        two real multiplications, respectively, regardless of this setting.
        Conjugate self-products use two squares and produce a real result.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Signal Flow Graph
    """
    arithmetic = _MatrixArithmetic(data_type, multiplication_method, pe)
    BLOCK_SIZE = 2
    if N % BLOCK_SIZE != 0:
        raise ValueError("Block size needs to be a positive divisor of N.")

    if name is None:
        name = "Block LDLT matrix-inversion"

    if mode not in ("mult", "eqs"):
        raise NotImplementedError(f"mode={mode} is not yet implemented for block LDLT.")
    if pe not in (None, "addsub", "mads"):
        raise NotImplementedError(f"pe={pe} is not yet implemented for block LDLT.")

    N_blocks = N // BLOCK_SIZE

    def _mac_blocks(
        is_add: bool,
        acc_block,
        A_block,
        B_block,
        mult_mode="regular",
        lower_triangular=False,
    ):
        res = [[None for _ in range(BLOCK_SIZE)] for _ in range(BLOCK_SIZE)]
        for r in range(BLOCK_SIZE):
            for c in range(BLOCK_SIZE):
                if lower_triangular and r < c:
                    continue

                if mult_mode == "regular":
                    v1 = [A_block[r][x] for x in range(BLOCK_SIZE)]
                    v2 = [B_block[x][c] for x in range(BLOCK_SIZE)]
                elif mult_mode == "T":
                    v1 = [A_block[r][x] for x in range(BLOCK_SIZE)]
                    v2 = [
                        arithmetic.conjugate(B_block[c][x]) for x in range(BLOCK_SIZE)
                    ]
                elif mult_mode == "T_blocks":
                    v1 = [
                        arithmetic.conjugate(A_block[x][r]) for x in range(BLOCK_SIZE)
                    ]
                    v2 = [B_block[x][c] for x in range(BLOCK_SIZE)]
                elif mult_mode == "diag_block":
                    v1 = [
                        arithmetic.matrix_entry(A_block, r, x)
                        for x in range(BLOCK_SIZE)
                    ]
                    v2 = [B_block[x][c] for x in range(BLOCK_SIZE)]
                elif mult_mode == "block_diag":
                    v1 = A_block[r]
                    v2 = [
                        arithmetic.matrix_entry(B_block, x, c)
                        for x in range(BLOCK_SIZE)
                    ]
                elif mult_mode == "T_block_diag":
                    v1 = [
                        arithmetic.conjugate(A_block[x][r]) for x in range(BLOCK_SIZE)
                    ]
                    v2 = [
                        arithmetic.matrix_entry(B_block, x, c)
                        for x in range(BLOCK_SIZE)
                    ]

                if pe == "mads":
                    if acc_block is None:
                        if is_add:
                            acc = arithmetic.mads(
                                is_add=True,
                                in0=None,
                                in1=v1[0],
                                in2=v2[0],
                                do_addsub=False,
                                real_valued=lower_triangular and r == c,
                            )
                            for xv1, xv2 in zip(v1[1:], v2[1:], strict=True):
                                acc = arithmetic.mads(
                                    is_add=True,
                                    in0=acc,
                                    in1=xv1,
                                    in2=xv2,
                                    do_addsub=True,
                                    real_valued=lower_triangular and r == c,
                                )
                        else:
                            acc = arithmetic.mads(
                                is_add=False,
                                in0=None,
                                in1=v1[0],
                                in2=v2[0],
                                do_addsub=False,
                                real_valued=lower_triangular and r == c,
                            )
                            for xv1, xv2 in zip(v1[1:], v2[1:], strict=True):
                                acc = arithmetic.mads(
                                    is_add=False,
                                    in0=acc,
                                    in1=xv1,
                                    in2=xv2,
                                    do_addsub=True,
                                    real_valued=lower_triangular and r == c,
                                )
                    else:
                        if acc_block[r][c] is not None:
                            acc = arithmetic.mads(
                                is_add=is_add,
                                in0=acc_block[r][c],
                                in1=v1[0],
                                in2=v2[0],
                                do_addsub=True,
                                real_valued=lower_triangular and r == c,
                            )

                        for xv1, xv2 in zip(v1[1:], v2[1:], strict=True):
                            acc = arithmetic.mads(
                                is_add=is_add,
                                in0=acc,
                                in1=xv1,
                                in2=xv2,
                                do_addsub=True,
                                real_valued=lower_triangular and r == c,
                            )
                else:
                    acc = arithmetic.multiplication(
                        v1[0], v2[0], real_valued=lower_triangular and r == c
                    )
                    for xv1, xv2 in zip(v1[1:], v2[1:], strict=True):
                        acc = _add_nodes(
                            acc,
                            arithmetic.multiplication(
                                xv1, xv2, real_valued=lower_triangular and r == c
                            ),
                        )
                    if acc_block is not None:
                        if acc_block[r][c] is not None:
                            acc = (
                                _add_nodes(acc_block[r][c], acc)
                                if is_add
                                else _sub_nodes(acc_block[r][c], acc)
                            )
                    else:
                        acc = acc if is_add else -acc
                res[r][c] = arithmetic.real(acc) if lower_triangular and r == c else acc
        return res

    def _copy_block(A_block):
        return [[A_block[r][c] for c in range(BLOCK_SIZE)] for r in range(BLOCK_SIZE)]

    def _copy_lower_triangular(A_block):
        res = [[None for _ in range(BLOCK_SIZE)] for _ in range(BLOCK_SIZE)]
        for r in range(BLOCK_SIZE):
            for c in range(r + 1):
                res[r][c] = A_block[r][c]
        return res

    def _add_nodes(a, b):
        if pe == "addsub":
            return arithmetic.addsub(True, a, b)
        return a + b

    def _sub_nodes(a, b):
        if pe == "addsub":
            return arithmetic.addsub(False, a, b)
        return a - b

    def _neg_block(A_block):
        return [[-A_block[r][c] for c in range(BLOCK_SIZE)] for r in range(BLOCK_SIZE)]

    def _inv_2x2_symmetric(d_val):
        res = [[None for _ in range(BLOCK_SIZE)] for _ in range(BLOCK_SIZE)]
        offdiag_conj = arithmetic.conjugate(d_val[1][0])
        if pe == "mads":
            tmp = arithmetic.mads(
                is_add=True,
                in0=None,
                in1=d_val[0][0],
                in2=d_val[1][1],
                do_addsub=False,
            )
            det = arithmetic.mads(
                is_add=False,
                in0=tmp,
                in1=d_val[1][0],
                in2=offdiag_conj,
                do_addsub=True,
            )
            inv_det = arithmetic.reciprocal(det, real_valued=True)
            res[0][0] = arithmetic.mads(
                is_add=True,
                in0=None,
                in1=d_val[1][1],
                in2=inv_det,
                do_addsub=False,
            )
            res[1][0] = arithmetic.mads(
                is_add=False,
                in0=None,
                in1=d_val[1][0],
                in2=inv_det,
                do_addsub=False,
            )
            res[1][1] = arithmetic.mads(
                is_add=True,
                in0=None,
                in1=d_val[0][0],
                in2=inv_det,
                do_addsub=False,
            )
        else:
            det = _sub_nodes(d_val[0][0] * d_val[1][1], d_val[1][0] * offdiag_conj)
            inv_det = arithmetic.reciprocal(det, real_valued=True)
            res[0][0] = d_val[1][1] * inv_det
            res[1][0] = -d_val[1][0] * inv_det
            res[1][1] = d_val[0][0] * inv_det
        return res

    A = [[None for _ in range(N)] for _ in range(N)]
    for i in range(N):
        for j in range(i + 1):
            in_op = arithmetic.input(i, j, mem)
            A[i][j] = in_op

    L = [[None for _ in range(N_blocks)] for _ in range(N_blocks)]
    D_inv = [None for _ in range(N_blocks)]
    M = [[None for _ in range(N_blocks)] for _ in range(N_blocks)]

    A_blk = [[None for _ in range(N_blocks)] for _ in range(N_blocks)]
    for i in range(N_blocks):
        for j in range(i + 1):
            block = [[None for _ in range(BLOCK_SIZE)] for _ in range(BLOCK_SIZE)]
            for r in range(BLOCK_SIZE):
                for c in range(BLOCK_SIZE):
                    row = i * BLOCK_SIZE + r
                    col = j * BLOCK_SIZE + c
                    if row >= col:
                        block[r][c] = A[row][col]
                    else:
                        block[r][c] = arithmetic.conjugate(A[col][row])
            A_blk[i][j] = block

    for j in range(N_blocks):
        d_val = _copy_lower_triangular(A_blk[j][j])
        for k in range(j):
            d_val = _mac_blocks(False, d_val, M[j][k], L[j][k], "T", True)

        D_inv[j] = _inv_2x2_symmetric(d_val)

        for i in range(j + 1, N_blocks):
            m_blk = _copy_block(A_blk[i][j])
            for k in range(j):
                m_blk = _mac_blocks(False, m_blk, M[i][k], L[j][k], "T")
            M[i][j] = m_blk
            L[i][j] = _mac_blocks(True, None, M[i][j], D_inv[j], "block_diag")

    res_blk = [[None for _ in range(N_blocks)] for _ in range(N_blocks)]

    if mode == "mult":
        L_inv = [[None for _ in range(N_blocks)] for _ in range(N_blocks)]
        for i in range(1, N_blocks):
            for j in range(i - 1, -1, -1):
                acc = _copy_block(L[i][j])
                for k in range(j + 1, i):
                    acc = _mac_blocks(True, acc, L[i][k], L_inv[k][j])
                L_inv[i][j] = _neg_block(acc)

        for i in range(N_blocks - 1, -1, -1):
            for j in range(i, -1, -1):
                if i == j:
                    res_blk[i][j] = _copy_lower_triangular(D_inv[i])
                else:
                    res_blk[i][j] = _mac_blocks(
                        True, None, D_inv[i], L_inv[i][j], "diag_block"
                    )

                for k in range(i + 1, N_blocks):
                    t0 = _mac_blocks(True, None, L_inv[k][i], D_inv[k], "T_block_diag")
                    res_blk[i][j] = _mac_blocks(
                        True,
                        res_blk[i][j],
                        t0,
                        L_inv[k][j],
                        "regular",
                        lower_triangular=(i == j),
                    )
    else:  # mode == "eqs"
        for s in range(2 * (N_blocks - 1), -1, -1):
            i_min = (s + 1) // 2
            i_max = min(s, N_blocks - 1)
            for i in range(i_max, i_min - 1, -1):
                j = s - i
                if i == j:
                    res_blk[i][j] = _copy_lower_triangular(D_inv[i])
                    for k in range(N_blocks - 1, i, -1):
                        res_blk[i][j] = _mac_blocks(
                            False,
                            res_blk[i][j],
                            res_blk[k][i],
                            L[k][i],
                            "T_blocks",
                            True,
                        )
                else:
                    k = N_blocks - 1
                    if i == k:
                        val = _mac_blocks(
                            False, None, res_blk[i][k], L[k][j], "diag_block"
                        )
                    else:
                        val = _mac_blocks(
                            False, None, res_blk[k][i], L[k][j], "T_blocks"
                        )

                    for k in range(N_blocks - 2, j, -1):
                        if i == k:
                            val = _mac_blocks(
                                False, val, res_blk[i][k], L[k][j], "diag_block"
                            )
                        elif i > k:
                            val = _mac_blocks(
                                False, val, res_blk[i][k], L[k][j], "regular"
                            )
                        else:
                            val = _mac_blocks(
                                False, val, res_blk[k][i], L[k][j], "T_blocks"
                            )

                    res_blk[i][j] = val

    res = [[None for _ in range(N)] for _ in range(N)]
    for i in range(N_blocks):
        for j in range(i + 1):
            if i == j:
                for r in range(BLOCK_SIZE):
                    for c in range(r + 1):
                        val = res_blk[i][j][r][c]
                        row = i * BLOCK_SIZE + r
                        col = j * BLOCK_SIZE + c
                        res[row][col] = arithmetic.output(row, col, val, mem)
            else:
                for r in range(BLOCK_SIZE):
                    for c in range(BLOCK_SIZE):
                        val = res_blk[i][j][r][c]
                        row = i * BLOCK_SIZE + r
                        col = j * BLOCK_SIZE + c
                        res[row][col] = arithmetic.output(row, col, val, mem)

    outputs = [res[i][j] for i in range(N) for j in range(i + 1)]

    return arithmetic.graph(outputs, name)


def block_cholesky_matrix_inverse(
    N: int,
    name: str | None = None,
    mode: Literal["eqs", "mult"] = "eqs",
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Generate an SFG for the block Cholesky matrix inverse algorithm.

    Parameters
    ----------
    N : int
        Dimension of the square input matrix.
    name : str, optional
        The name of the SFG. If None, "Block Cholesky matrix-inversion".
    mode : {"eqs", "mult"}, default: "eqs"
        The mode of operation, either "mult" or "eqs".
    pe : {"addsub", "mads", None}, default: None
        Processing element to use.
    mem : bool, default: False
        Use :class:`~b_asic.special_operations.MemoryRead` and
        :class:`~b_asic.special_operations.MemoryWrite` instead of
        :class:`~b_asic.special_operations.Input` and
        :class:`~b_asic.special_operations.Output`. Input and inverse entries
        use packed lower-triangular row order in the default unnamed memory:
        entry :math:`(i, j)` has address :math:`\frac{i(i+1)}{2} + j` for :math:`i \ge j`.
        Each matrix occupies :math:`\frac{N(N+1)}{2}` locations.
    data_type : {"real", "complex", "split"}, default: "real"
        Generate scalar real arithmetic for symmetric matrices, native complex
        arithmetic for Hermitian matrices, or real arithmetic with separate
        real and imaginary components for Hermitian matrices. Split interfaces
        are ordered ``real0, imag0, real1, imag1, ...``. Diagonal imaginary inputs
        are unused and diagonal imaginary outputs are zero. With ``mem=True``,
        components of packed entry address ``p`` use addresses ``2*p`` and
        ``2*p + 1`` in the same memory.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Complex product implementation for ``data_type="split"``, matching
        :meth:`~b_asic.sfg.SFG.complex_to_real` and :meth:`~b_asic.sfg.SFG.transform`.
        General complex products use four real multiplications or three with
        extra additions. Real-real and real-complex products use only one and
        two real multiplications, respectively, regardless of this setting.
        Conjugate self-products use two squares and produce a real result.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Signal Flow Graph
    """
    arithmetic = _MatrixArithmetic(data_type, multiplication_method, pe)
    BLOCK_SIZE = 2
    if N % BLOCK_SIZE != 0:
        raise ValueError("Block size needs to be a positive divisor of N.")

    if name is None:
        name = "Block Cholesky matrix-inversion"

    if mode not in ("mult", "eqs"):
        raise NotImplementedError(
            f"mode={mode} is not yet implemented for block Cholesky."
        )
    if pe not in (None, "addsub", "mads"):
        raise NotImplementedError(f"pe={pe} is not yet implemented for block Cholesky.")

    N_blocks = N // BLOCK_SIZE

    def _add_nodes(a, b):
        if pe == "addsub":
            return arithmetic.addsub(True, a, b)
        return a + b

    def _sub_nodes(a, b):
        if pe == "addsub":
            return arithmetic.addsub(False, a, b)
        return a - b

    def _mac_blocks(
        is_add: bool,
        acc_block,
        A_block,
        B_block,
        mult_mode="regular",
        lower_triangular=False,
    ):
        res = [[None for _ in range(BLOCK_SIZE)] for _ in range(BLOCK_SIZE)]
        for r in range(BLOCK_SIZE):
            for c in range(BLOCK_SIZE):
                if lower_triangular and r < c:
                    continue

                if mult_mode == "regular":
                    v1 = [A_block[r][x] for x in range(BLOCK_SIZE)]
                    v2 = [B_block[x][c] for x in range(BLOCK_SIZE)]
                elif mult_mode == "T":
                    v1 = [A_block[r][x] for x in range(BLOCK_SIZE)]
                    v2 = [
                        arithmetic.conjugate(B_block[c][x]) for x in range(BLOCK_SIZE)
                    ]
                elif mult_mode == "T_blocks":
                    v1 = [
                        arithmetic.conjugate(A_block[x][r]) for x in range(BLOCK_SIZE)
                    ]
                    v2 = [B_block[x][c] for x in range(BLOCK_SIZE)]
                elif mult_mode == "block_tri":
                    v1 = [A_block[r][x] for x in range(c, BLOCK_SIZE)]
                    v2 = [B_block[x][c] for x in range(c, BLOCK_SIZE)]
                elif mult_mode == "block_tri_T":
                    v1 = [A_block[r][x] for x in range(c + 1)]
                    v2 = [arithmetic.conjugate(B_block[c][x]) for x in range(c + 1)]
                elif mult_mode == "tri_block":
                    v1 = [A_block[r][x] for x in range(r + 1)]
                    v2 = [B_block[x][c] for x in range(r + 1)]
                elif mult_mode == "tri_T_block":
                    v1 = [
                        arithmetic.conjugate(A_block[x][r])
                        for x in range(r, BLOCK_SIZE)
                    ]
                    v2 = [B_block[x][c] for x in range(r, BLOCK_SIZE)]
                elif mult_mode == "tri_T_tri":
                    start = max(r, c)
                    v1 = [
                        arithmetic.conjugate(A_block[x][r])
                        for x in range(start, BLOCK_SIZE)
                    ]
                    v2 = [B_block[x][c] for x in range(start, BLOCK_SIZE)]
                elif mult_mode == "diag_block":
                    v1 = [
                        arithmetic.matrix_entry(A_block, r, x)
                        for x in range(BLOCK_SIZE)
                    ]
                    v2 = [B_block[x][c] for x in range(BLOCK_SIZE)]

                if pe == "mads":
                    if acc_block is None:
                        if is_add:
                            acc = arithmetic.mads(
                                is_add=True,
                                in0=None,
                                in1=v1[0],
                                in2=v2[0],
                                do_addsub=False,
                                real_valued=lower_triangular and r == c,
                            )
                            for xv1, xv2 in zip(v1[1:], v2[1:], strict=True):
                                acc = arithmetic.mads(
                                    is_add=True,
                                    in0=acc,
                                    in1=xv1,
                                    in2=xv2,
                                    do_addsub=True,
                                    real_valued=lower_triangular and r == c,
                                )
                        else:
                            acc = arithmetic.mads(
                                is_add=False,
                                in0=None,
                                in1=v1[0],
                                in2=v2[0],
                                do_addsub=False,
                                real_valued=lower_triangular and r == c,
                            )
                            for xv1, xv2 in zip(v1[1:], v2[1:], strict=True):
                                acc = arithmetic.mads(
                                    is_add=False,
                                    in0=acc,
                                    in1=xv1,
                                    in2=xv2,
                                    do_addsub=True,
                                    real_valued=lower_triangular and r == c,
                                )
                    else:
                        if acc_block[r][c] is not None:
                            acc = arithmetic.mads(
                                is_add=is_add,
                                in0=acc_block[r][c],
                                in1=v1[0],
                                in2=v2[0],
                                do_addsub=True,
                                real_valued=lower_triangular and r == c,
                            )

                        for xv1, xv2 in zip(v1[1:], v2[1:], strict=True):
                            acc = arithmetic.mads(
                                is_add=is_add,
                                in0=acc,
                                in1=xv1,
                                in2=xv2,
                                do_addsub=True,
                                real_valued=lower_triangular and r == c,
                            )
                else:
                    acc = arithmetic.multiplication(
                        v1[0], v2[0], real_valued=lower_triangular and r == c
                    )
                    for xv1, xv2 in zip(v1[1:], v2[1:], strict=True):
                        acc = _add_nodes(
                            acc,
                            arithmetic.multiplication(
                                xv1, xv2, real_valued=lower_triangular and r == c
                            ),
                        )
                    if acc_block is not None:
                        if acc_block[r][c] is not None:
                            acc = (
                                _add_nodes(acc_block[r][c], acc)
                                if is_add
                                else _sub_nodes(acc_block[r][c], acc)
                            )
                    else:
                        acc = acc if is_add else -acc
                res[r][c] = arithmetic.real(acc) if lower_triangular and r == c else acc
        return res

    def _copy_block(A_block):
        return [[A_block[r][c] for c in range(BLOCK_SIZE)] for r in range(BLOCK_SIZE)]

    def _copy_lower_triangular(A_block):
        res = [[None for _ in range(BLOCK_SIZE)] for _ in range(BLOCK_SIZE)]
        for r in range(BLOCK_SIZE):
            for c in range(r + 1):
                res[r][c] = A_block[r][c]
        return res

    def _chol_inv_2x2(acc):
        res = [[None for _ in range(BLOCK_SIZE)] for _ in range(BLOCK_SIZE)]
        inv_L00 = arithmetic.reciprocal_square_root(acc[0][0], real_valued=True)
        if pe == "mads":
            L10 = arithmetic.mads(
                is_add=True,
                in0=None,
                in1=acc[1][0],
                in2=inv_L00,
                do_addsub=False,
            )
            tmp1 = arithmetic.mads(
                is_add=False,
                in0=acc[1][1],
                in1=L10,
                in2=arithmetic.conjugate(L10),
                do_addsub=True,
            )
            inv_L11 = arithmetic.reciprocal_square_root(tmp1, real_valued=True)
            tmp2 = arithmetic.mads(
                is_add=True,
                in0=None,
                in1=L10,
                in2=inv_L00,
                do_addsub=False,
            )
            res[0][0] = inv_L00
            res[1][0] = arithmetic.mads(
                is_add=False,
                in0=None,
                in1=tmp2,
                in2=inv_L11,
                do_addsub=False,
            )
            res[1][1] = inv_L11
        elif pe == "addsub":
            L10 = arithmetic.multiplication(acc[1][0], inv_L00)
            tmp1 = _sub_nodes(
                acc[1][1], arithmetic.multiplication(L10, arithmetic.conjugate(L10))
            )
            inv_L11 = arithmetic.reciprocal_square_root(tmp1, real_valued=True)
            res[0][0] = inv_L00
            res[1][0] = arithmetic.negation(
                arithmetic.multiplication(
                    arithmetic.multiplication(L10, inv_L00), inv_L11
                )
            )
            res[1][1] = inv_L11
        else:
            L10 = acc[1][0] * inv_L00
            inv_L11 = arithmetic.reciprocal_square_root(
                _sub_nodes(acc[1][1], L10 * arithmetic.conjugate(L10)), real_valued=True
            )
            res[0][0] = inv_L00
            res[1][0] = -(L10 * inv_L00 * inv_L11)
            res[1][1] = inv_L11
        return res

    A = [[None for _ in range(N)] for _ in range(N)]
    for i in range(N):
        for j in range(i + 1):
            in_op = arithmetic.input(i, j, mem)
            A[i][j] = in_op

    L = [[None for _ in range(N_blocks)] for _ in range(N_blocks)]
    L_inv = [[None for _ in range(N_blocks)] for _ in range(N_blocks)]

    A_blk = [[None for _ in range(N_blocks)] for _ in range(N_blocks)]
    for i in range(N_blocks):
        for j in range(i + 1):
            block = [[None for _ in range(BLOCK_SIZE)] for _ in range(BLOCK_SIZE)]
            for r in range(BLOCK_SIZE):
                for c in range(BLOCK_SIZE):
                    row = i * BLOCK_SIZE + r
                    col = j * BLOCK_SIZE + c
                    if row >= col:
                        block[r][c] = A[row][col]
                    else:
                        block[r][c] = arithmetic.conjugate(A[col][row])
            A_blk[i][j] = block

    for j in range(N_blocks):
        acc = _copy_lower_triangular(A_blk[j][j])
        for k in range(j):
            acc = _mac_blocks(False, acc, L[j][k], L[j][k], "T", lower_triangular=True)

        L_inv[j][j] = _chol_inv_2x2(acc)

        for i in range(j + 1, N_blocks):
            acc_ij = _copy_block(A_blk[i][j])
            for k in range(j):
                acc_ij = _mac_blocks(False, acc_ij, L[i][k], L[j][k], "T")

            L[i][j] = _mac_blocks(True, None, acc_ij, L_inv[j][j], "block_tri_T")

    res_blk = [[None for _ in range(N_blocks)] for _ in range(N_blocks)]

    if mode == "mult":
        for i in range(1, N_blocks):
            for j in range(i):
                acc = _mac_blocks(True, None, L[i][j], L_inv[j][j], "block_tri")
                for k in range(j + 1, i):
                    acc = _mac_blocks(True, acc, L[i][k], L_inv[k][j])

                L_inv[i][j] = _mac_blocks(False, None, L_inv[i][i], acc, "tri_block")

        for i in range(N_blocks - 1, -1, -1):
            for j in range(i, -1, -1):
                if i == j:
                    acc = _mac_blocks(
                        True,
                        None,
                        L_inv[i][i],
                        L_inv[i][j],
                        "tri_T_tri",
                        lower_triangular=True,
                    )
                else:
                    acc = _mac_blocks(
                        True, None, L_inv[i][i], L_inv[i][j], "tri_T_block"
                    )
                for k in range(i + 1, N_blocks):
                    if i == j:
                        acc = _mac_blocks(
                            True, acc, L_inv[k][i], L_inv[k][j], "T_blocks", True
                        )
                    else:
                        acc = _mac_blocks(
                            True, acc, L_inv[k][i], L_inv[k][j], "T_blocks"
                        )
                res_blk[i][j] = acc

    else:  # mode == "eqs"
        for s in range(2 * (N_blocks - 1), -1, -1):
            i_min = (s + 1) // 2
            i_max = min(s, N_blocks - 1)
            for i in range(i_max, i_min - 1, -1):
                j = s - i
                if i == j:
                    acc2 = _copy_lower_triangular(L_inv[i][i])
                    for k in range(N_blocks - 1, i, -1):
                        acc2 = _mac_blocks(
                            False, acc2, L[k][i], res_blk[k][i], "T_blocks", True
                        )
                    res_blk[i][i] = _mac_blocks(
                        True, None, L_inv[i][i], acc2, "tri_T_tri", True
                    )
                else:
                    k = N_blocks - 1
                    if i == k:
                        acc = _mac_blocks(
                            False, None, res_blk[i][k], L[k][j], "diag_block"
                        )
                    else:
                        acc = _mac_blocks(
                            False, None, res_blk[k][i], L[k][j], "T_blocks"
                        )

                    for k in range(N_blocks - 2, j, -1):
                        if k > i:
                            acc = _mac_blocks(
                                False, acc, res_blk[k][i], L[k][j], "T_blocks"
                            )
                        elif k == i:
                            acc = _mac_blocks(
                                False, acc, res_blk[i][i], L[k][j], "diag_block"
                            )
                        else:  # k < i
                            acc = _mac_blocks(
                                False, acc, res_blk[i][k], L[k][j], "regular"
                            )

                    res_blk[i][j] = _mac_blocks(
                        True, None, acc, L_inv[j][j], "block_tri"
                    )

    res = [[None for _ in range(N)] for _ in range(N)]
    for i in range(N_blocks):
        for j in range(i + 1):
            if i == j:
                for r in range(BLOCK_SIZE):
                    for c in range(r + 1):
                        val = res_blk[i][j][r][c]
                        row = i * BLOCK_SIZE + r
                        col = j * BLOCK_SIZE + c
                        res[row][col] = arithmetic.output(row, col, val, mem)
            else:
                for r in range(BLOCK_SIZE):
                    for c in range(BLOCK_SIZE):
                        val = res_blk[i][j][r][c]
                        row = i * BLOCK_SIZE + r
                        col = j * BLOCK_SIZE + c
                        res[row][col] = arithmetic.output(row, col, val, mem)

    outputs = [res[i][j] for i in range(N) for j in range(i + 1)]

    return arithmetic.graph(outputs, name)


def tile_ldlt_matrix_inverse(
    N: int,
    name: str | None = None,
    mode: Literal["eqs", "mult"] = "eqs",
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Generate an SFG for the tile LDLT matrix inverse algorithm.

    Parameters
    ----------
    N : int
        Dimension of the square input matrix.
    name : str, optional
        The name of the SFG. If None, "Tile LDLT matrix-inversion".
    mode : {"eqs", "mult"}, default: "eqs"
        The mode of operation, either "mult" or "eqs".
    pe : {"addsub", "mads", None}, default: None
        Processing element to use.
    mem : bool, default: False
        Use :class:`~b_asic.special_operations.MemoryRead` and
        :class:`~b_asic.special_operations.MemoryWrite` instead of
        :class:`~b_asic.special_operations.Input` and
        :class:`~b_asic.special_operations.Output`. Input and inverse entries
        use packed lower-triangular row order in the default unnamed memory:
        entry :math:`(i, j)` has address :math:`\frac{i(i+1)}{2} + j` for :math:`i \ge j`.
        Each matrix occupies :math:`\frac{N(N+1)}{2}` locations.
    data_type : {"real", "complex", "split"}, default: "real"
        Generate scalar real arithmetic for symmetric matrices, native complex
        arithmetic for Hermitian matrices, or real arithmetic with separate
        real and imaginary components for Hermitian matrices. Split interfaces
        are ordered ``real0, imag0, real1, imag1, ...``. Diagonal imaginary inputs
        are unused and diagonal imaginary outputs are zero. With ``mem=True``,
        components of packed entry address ``p`` use addresses ``2*p`` and
        ``2*p + 1`` in the same memory.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Complex product implementation for ``data_type="split"``, matching
        :meth:`~b_asic.sfg.SFG.complex_to_real` and :meth:`~b_asic.sfg.SFG.transform`.
        General complex products use four real multiplications or three with
        extra additions. Real-real and real-complex products use only one and
        two real multiplications, respectively, regardless of this setting.
        Conjugate self-products use two squares and produce a real result.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Signal Flow Graph
    """
    arithmetic = _MatrixArithmetic(data_type, multiplication_method, pe)
    TILE_SIZE = 2
    if N % TILE_SIZE != 0:
        raise ValueError("Tile size needs to be a positive divisor of N.")

    if name is None:
        name = "Tile LDLT matrix-inversion"

    if mode not in ("mult", "eqs"):
        raise NotImplementedError(f"mode={mode} is not yet implemented for tile LDLT.")
    if pe not in (None, "addsub", "mads"):
        raise NotImplementedError(f"pe={pe} is not yet implemented for tile LDLT.")

    N_tiles = N // TILE_SIZE

    def _add_nodes(a, b):
        if pe == "addsub":
            return arithmetic.addsub(True, a, b)
        return a + b

    def _sub_nodes(a, b):
        if pe == "addsub":
            return arithmetic.addsub(False, a, b)
        return a - b

    def _mul_nodes(a, b, *, real_valued=False):
        if pe == "mads":
            return arithmetic.mads(
                is_add=True,
                in0=None,
                in1=a,
                in2=b,
                do_addsub=False,
                real_valued=real_valued,
            )
        return arithmetic.multiplication(a, b, real_valued=real_valued)

    def _mac_tiles(
        is_add: bool,
        acc_tile,
        A_tile,
        B_tile,
        mult_mode="regular",
        lower_triangular=False,
    ):
        res = [[None for _ in range(TILE_SIZE)] for _ in range(TILE_SIZE)]
        for r in range(TILE_SIZE):
            for c in range(TILE_SIZE):
                if lower_triangular and r < c:
                    continue

                if mult_mode == "T":
                    v1 = [A_tile[r][x] for x in range(TILE_SIZE)]
                    v2 = [arithmetic.conjugate(B_tile[c][x]) for x in range(TILE_SIZE)]
                elif mult_mode == "tile_tri_T":
                    v1 = [A_tile[r][x] for x in range(c + 1)]
                    v2 = [arithmetic.conjugate(B_tile[c][x]) for x in range(c + 1)]
                elif mult_mode == "tile_diag":
                    v1 = [A_tile[r][c]]
                    v2 = [B_tile[c][c]]

                if pe == "mads":
                    # First build the dot product positively.
                    if acc_tile is None or acc_tile[r][c] is None:
                        acc = _mul_nodes(
                            v1[0], v2[0], real_valued=lower_triangular and r == c
                        )
                        for xv1, xv2 in zip(v1[1:], v2[1:], strict=True):
                            acc = arithmetic.mads(
                                is_add=True,
                                in0=acc,
                                in1=xv1,
                                in2=xv2,
                                do_addsub=True,
                                real_valued=lower_triangular and r == c,
                            )
                    else:
                        acc = arithmetic.mads(
                            is_add=is_add,
                            in0=acc_tile[r][c],
                            in1=v1[0],
                            in2=v2[0],
                            do_addsub=True,
                            real_valued=lower_triangular and r == c,
                        )
                        for xv1, xv2 in zip(v1[1:], v2[1:], strict=True):
                            acc = arithmetic.mads(
                                is_add=is_add,
                                in0=acc,
                                in1=xv1,
                                in2=xv2,
                                do_addsub=True,
                                real_valued=lower_triangular and r == c,
                            )

                elif pe == "addsub":
                    acc = arithmetic.multiplication(
                        v1[0], v2[0], real_valued=lower_triangular and r == c
                    )
                    for xv1, xv2 in zip(v1[1:], v2[1:], strict=True):
                        acc = _add_nodes(
                            acc,
                            arithmetic.multiplication(
                                xv1, xv2, real_valued=lower_triangular and r == c
                            ),
                        )

                    if acc_tile is not None and acc_tile[r][c] is not None:
                        acc = arithmetic.addsub(
                            is_add=is_add,
                            in0=acc_tile[r][c],
                            in1=acc,
                        )
                else:
                    acc = arithmetic.multiplication(
                        v1[0], v2[0], real_valued=lower_triangular and r == c
                    )
                    for xv1, xv2 in zip(v1[1:], v2[1:], strict=True):
                        acc = acc + arithmetic.multiplication(
                            xv1, xv2, real_valued=lower_triangular and r == c
                        )

                    if acc_tile is not None and acc_tile[r][c] is not None:
                        acc = acc_tile[r][c] + acc if is_add else acc_tile[r][c] - acc

                res[r][c] = arithmetic.real(acc) if lower_triangular and r == c else acc
        return res

    A = [[None for _ in range(N)] for _ in range(N)]
    for i in range(N):
        for j in range(i + 1):
            in_op = arithmetic.input(i, j, mem)
            A[i][j] = in_op

    L_tiles = [
        [
            [[None for _ in range(TILE_SIZE)] for _ in range(TILE_SIZE)]
            for _ in range(N_tiles)
        ]
        for _ in range(N_tiles)
    ]
    L_inv_tiles = [
        [
            [[None for _ in range(TILE_SIZE)] for _ in range(TILE_SIZE)]
            for _ in range(N_tiles)
        ]
        for _ in range(N_tiles)
    ]
    D_tiles = [
        [[None for _ in range(TILE_SIZE)] for _ in range(TILE_SIZE)]
        for _ in range(N_tiles)
    ]
    D_inv_tiles = [
        [[None for _ in range(TILE_SIZE)] for _ in range(TILE_SIZE)]
        for _ in range(N_tiles)
    ]

    A_tiles = [
        [
            [[None for _ in range(TILE_SIZE)] for _ in range(TILE_SIZE)]
            for _ in range(N_tiles)
        ]
        for _ in range(N_tiles)
    ]
    for i in range(N_tiles):
        for j in range(i + 1):
            for r in range(TILE_SIZE):
                for c in range(TILE_SIZE):
                    row = i * TILE_SIZE + r
                    col = j * TILE_SIZE + c
                    if row >= col:
                        A_tiles[i][j][r][c] = A[row][col]
                    else:
                        A_tiles[i][j][r][c] = arithmetic.conjugate(A[col][row])

    for k in range(N_tiles):
        # xSYTRF2
        A_kk = A_tiles[k][k]

        D00 = A_kk[0][0]

        D_inv00 = arithmetic.reciprocal(D00, real_valued=True)

        L10 = _mul_nodes(A_kk[1][0], D_inv00)
        L_inv10 = -L10
        offdiag_conj = arithmetic.conjugate(A_kk[1][0])

        if pe == "mads":
            D11 = arithmetic.mads(
                is_add=False,
                in0=A_kk[1][1],
                in1=L10,
                in2=offdiag_conj,
                do_addsub=True,
                real_valued=True,
            )
        elif pe == "addsub":
            D11 = arithmetic.addsub(
                is_add=False,
                in0=A_kk[1][1],
                in1=arithmetic.multiplication(L10, offdiag_conj, real_valued=True),
            )
        else:
            D11 = A_kk[1][1] - arithmetic.multiplication(
                L10, offdiag_conj, real_valued=True
            )

        D11 = arithmetic.real(D11)
        D_inv11 = arithmetic.reciprocal(D11, real_valued=True)

        L_tiles[k][k][1][0] = L10
        L_inv_tiles[k][k][1][0] = L_inv10

        D_tiles[k][0][0] = D00
        D_tiles[k][1][1] = D11

        D_inv_tiles[k][0][0] = D_inv00
        D_inv_tiles[k][1][1] = D_inv11

        if k < N_tiles - 1:
            inv_W_kk_T = [[None for _ in range(TILE_SIZE)] for _ in range(TILE_SIZE)]
            inv_W_kk_T[0][0] = D_inv00
            inv_W_kk_T[1][0] = _mul_nodes(L_inv10, D_inv11)
            inv_W_kk_T[1][1] = D_inv11

        for i in range(k + 1, N_tiles):
            # xTRSM
            L_tiles[i][k] = _mac_tiles(
                True, None, A_tiles[i][k], inv_W_kk_T, "tile_tri_T"
            )

        for i in range(k + 1, N_tiles):
            # xSYDRK
            tmp = _mac_tiles(True, None, L_tiles[i][k], D_tiles[k], "tile_diag")
            A_tiles[i][i] = _mac_tiles(
                False, A_tiles[i][i], tmp, L_tiles[i][k], "T", True
            )
            for j in range(k + 1, i):
                # xGEMDM
                A_tiles[i][j] = _mac_tiles(
                    False, A_tiles[i][j], tmp, L_tiles[j][k], "T"
                )

    L = [[None for _ in range(N)] for _ in range(N)]
    L_inv = [[None for _ in range(N)] for _ in range(N)]
    D = [None for _ in range(N)]
    D_inv = [None for _ in range(N)]

    # Copy tiles to L, L_inv, D, D_inv
    for bi in range(N_tiles):
        row_off = bi * TILE_SIZE
        for bj in range(bi + 1):
            col_off = bj * TILE_SIZE
            l_tile = L_tiles[bi][bj]
            l_inv_tile = L_inv_tiles[bi][bj]
            for r in range(TILE_SIZE):
                for c in range(TILE_SIZE):
                    l_val = l_tile[r][c]
                    if l_val is not None:
                        L[row_off + r][col_off + c] = l_val

                    l_inv_val = l_inv_tile[r][c]
                    if l_inv_val is not None:
                        L_inv[row_off + r][col_off + c] = l_inv_val

    for bi in range(N_tiles):
        off = bi * TILE_SIZE
        for d in range(TILE_SIZE):
            D[off + d] = D_tiles[bi][d][d]
            D_inv[off + d] = D_inv_tiles[bi][d][d]

    res = [[None for _ in range(N)] for _ in range(N)]
    if mode == "mult":
        # Complete strictly lower part of L_inv not produced by xSYTRF2.
        for i in range(1, N):
            for j in range(i - 1, -1, -1):
                if i % 2 == 1 and j == i - 1:
                    continue
                acc = L[i][j]
                for k in range(j + 1, i):
                    if pe == "mads":
                        acc = arithmetic.mads(
                            is_add=True,
                            in0=acc,
                            in1=L[i][k],
                            in2=L_inv[k][j],
                            do_addsub=True,
                        )
                    else:
                        acc = _add_nodes(acc, L[i][k] * L_inv[k][j])
                L_inv[i][j] = -acc

        for i in range(N - 1, -1, -1):
            for j in range(i, -1, -1):
                if i == j:
                    res[i][j] = D_inv[i]
                elif pe == "mads":
                    res[i][j] = _mul_nodes(D_inv[i], L_inv[i][j])
                else:
                    res[i][j] = D_inv[i] * L_inv[i][j]

                for k in range(i + 1, N):
                    l_inv_conj = arithmetic.conjugate(L_inv[k][i])
                    if pe == "mads":
                        t0 = _mul_nodes(l_inv_conj, D_inv[k])
                        res[i][j] = arithmetic.mads(
                            is_add=True,
                            in0=res[i][j],
                            in1=t0,
                            in2=L_inv[k][j],
                            do_addsub=True,
                            real_valued=i == j,
                        )
                    else:
                        t0 = l_inv_conj * D_inv[k]
                        res[i][j] = _add_nodes(
                            res[i][j],
                            arithmetic.multiplication(
                                t0, L_inv[k][j], real_valued=i == j
                            ),
                        )

    else:  # mode == "eqs"
        for s in range(2 * (N - 1), -1, -1):
            i_min = (s + 1) // 2
            i_max = min(s, N - 1)
            for i in range(i_max, i_min - 1, -1):
                j = s - i
                if i == j:
                    val = D_inv[i]
                    for k in range(N - 1, i, -1):
                        l_conj = arithmetic.conjugate(L[k][i])
                        if pe == "mads":
                            val = arithmetic.mads(
                                is_add=False,
                                in0=val,
                                in1=l_conj,
                                in2=res[k][i],
                                do_addsub=True,
                                real_valued=True,
                            )
                        else:
                            val = _sub_nodes(
                                val,
                                arithmetic.multiplication(
                                    l_conj, res[k][i], real_valued=True
                                ),
                            )
                elif j == i - 1 and i % 2 == 1:
                    if pe == "mads":
                        val = _mul_nodes(D_inv[i], L_inv[i][j])
                    else:
                        val = D_inv[i] * L_inv[i][j]

                    for k in range(N - 1, i, -1):
                        l_conj = arithmetic.conjugate(L[k][i])
                        if pe == "mads":
                            val = arithmetic.mads(
                                is_add=False,
                                in0=val,
                                in1=l_conj,
                                in2=res[k][j],
                                do_addsub=True,
                            )
                        else:
                            val = _sub_nodes(val, l_conj * res[k][j])
                else:
                    res_last = arithmetic.matrix_entry(res, i, N - 1)
                    if pe == "mads":
                        val = -_mul_nodes(
                            L[N - 1][j],
                            res_last,
                        )
                        for k in range(N - 2, j, -1):
                            val = arithmetic.mads(
                                is_add=False,
                                in0=val,
                                in1=L[k][j],
                                in2=arithmetic.matrix_entry(res, i, k),
                                do_addsub=True,
                            )
                    else:
                        val = -L[N - 1][j] * res_last
                        for k in range(N - 2, j, -1):
                            val = _sub_nodes(
                                val, L[k][j] * arithmetic.matrix_entry(res, i, k)
                            )
                res[i][j] = arithmetic.real(val) if i == j else val

    outputs = [
        arithmetic.output(i, j, res[i][j], mem) for i in range(N) for j in range(i + 1)
    ]

    return arithmetic.graph(outputs, name)


@dataclass(frozen=True)
class Leaf:
    """
    Specify a terminal block in a Schur inversion partition.

    Parameters
    ----------
    size : int
        Positive block dimension.
    method : {"analytical", "ldlt", "cholesky", "qr"}, optional
        Inversion method. None inherits the generator's ``leaf_method``.
        Selecting a method explicitly resets its options to that method's
        defaults, before applying ``options``.
    options : mapping, optional
        Algorithm-specific keyword arguments. With an inherited method, these
        override the generator's ``leaf_options``. QR accepts ``method``
        ("householder" or "givens") and ``mode`` ("eqs", "mult", "implicitq",
        or "implicitq_eqs"). LDLT and Cholesky accept ``mode`` ("eqs" or
        "mult"). Analytical leaves accept no options and have size at most 2.
    """

    size: int
    method: Literal["analytical", "ldlt", "cholesky", "qr"] | None = None
    options: Mapping[str, str] | None = None


type _SchurPartition = int | Leaf | tuple[_SchurPartition, _SchurPartition] | list[int]


def _schur_partition(
    N, partition, block_size, leaf_method, leaf_options, structure, data_type
):
    """Resolve every partition and leaf option before creating operations."""
    methods = ("analytical", "ldlt", "cholesky", "qr")
    if leaf_method not in methods:
        raise ValueError(f"leaf_method must be one of {methods}")
    if (
        isinstance(block_size, bool)
        or not isinstance(block_size, int)
        or block_size < 1
    ):
        raise ValueError("block_size must be a positive integer")

    def options_for(method, options):
        if options is not None and not isinstance(options, Mapping):
            raise ValueError("leaf options must be a mapping")
        options = dict(options or {})
        allowed = (
            {"mode", "method"}
            if method == "qr"
            else {"mode"}
            if method != "analytical"
            else set()
        )
        if options.keys() - allowed:
            raise ValueError(
                f"Unsupported {method} leaf options: {sorted(options.keys() - allowed)}"
            )
        if method != "analytical":
            options.setdefault("mode", "eqs")
            modes = (
                ("eqs", "mult", "implicitq", "implicitq_eqs")
                if method == "qr"
                else ("eqs", "mult")
            )
            if options["mode"] not in modes:
                raise ValueError(f"{method} leaf mode must be one of {modes}")
        if method == "qr":
            options.setdefault("method", "householder")
            if options["method"] not in ("householder", "givens"):
                raise ValueError('QR leaf method must be "householder" or "givens"')
        return options

    # Validate global options even when every explicit leaf overrides them.
    options_for(leaf_method, leaf_options)

    def resolve_leaf(leaf):
        if (
            isinstance(leaf.size, bool)
            or not isinstance(leaf.size, int)
            or leaf.size < 1
        ):
            raise ValueError("Leaf sizes must be positive integers")
        method = leaf_method if leaf.method is None else leaf.method
        if method not in methods:
            raise ValueError(f"Leaf method must be one of {methods}")
        if leaf.options is not None and not isinstance(leaf.options, Mapping):
            raise ValueError("leaf options must be a mapping")
        options = dict(leaf_options or {}) if leaf.method is None else {}
        options.update(leaf.options or {})
        options = options_for(method, options)
        if method == "analytical" and leaf.size > 2:
            raise ValueError("Analytical leaf size must be at most 2")
        if structure == "general" and method in ("ldlt", "cholesky"):
            raise ValueError(
                f"{method} leaves require symmetric or Hermitian structure"
            )
        if method == "cholesky" and structure == "symmetric" and data_type != "real":
            raise ValueError(
                "Cholesky leaves require real symmetric or Hermitian structure"
            )
        return Leaf(leaf.size, method, options), leaf.size

    def explicit(plan):
        if isinstance(plan, (int, Leaf)):
            return resolve_leaf(plan if isinstance(plan, Leaf) else Leaf(plan))
        if isinstance(plan, list):
            if not plan or any(
                isinstance(size, bool) or not isinstance(size, int) for size in plan
            ):
                raise ValueError(
                    "A partition list must contain positive integer block sizes"
                )
            tree = plan[-1]
            for size in reversed(plan[:-1]):
                tree = (size, tree)
            return explicit(tree)
        if isinstance(plan, tuple) and len(plan) == 2:
            left, n_left = explicit(plan[0])
            right, n_right = explicit(plan[1])
            return (left, right), n_left + n_right
        raise ValueError(
            "partition must be a preset, positive size, Leaf, size list, or pair of partitions"
        )

    def preset(n):
        if n <= block_size:
            return resolve_leaf(Leaf(n))[0]
        split = (
            block_size
            if partition == "top"
            else n - block_size
            if partition == "bot"
            else n // 2
        )
        return preset(split), preset(n - split)

    if isinstance(partition, str):
        if partition not in ("balanced", "top", "bot"):
            raise ValueError('partition preset must be "balanced", "top", or "bot"')
        return preset(N)
    tree, size = explicit(partition)
    if size != N:
        raise ValueError(f"Partition sizes must sum to N ({N}), got {size}")
    return tree


def schur_matrix_inverse(
    N: int,
    name: str | None = None,
    *,
    partition: Literal["balanced", "top", "bot"] | _SchurPartition = "balanced",
    block_size: int = 2,
    leaf_method: Literal["analytical", "ldlt", "cholesky", "qr"] = "analytical",
    leaf_options: Mapping[str, str] | None = None,
    structure: Literal["general", "symmetric", "hermitian"] = "hermitian",
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Generate a recursively partitioned Schur-complement matrix inverse.

    All partitions are fixed at graph generation. For a block matrix
    :math:`M=[A,B;C,D]`, invert A, form :math:`S=D-CA^{-1}B`, and invert S.
    Both selected pivot blocks must be nonsingular at every recursion level.
    There is no dynamic pivoting. Positive definite Hermitian matrices satisfy
    these conditions for every contiguous principal partition. Cholesky leaves
    additionally require positive definiteness; LDLT leaves require nonzero
    scalar pivots. Scalar inversion and normalization use Reciprocals and
    ReciprocalSquareRoots rather than divisions and square roots.

    Parameters
    ----------
    N : int
        Positive square matrix dimension.
    name : str, optional
        Graph name. Defaults to "Schur matrix-inversion".
    partition : {"balanced", "top", "bot"}, int, Leaf, list, or tuple
        "balanced" recursively halves blocks until their sizes are at most
        ``block_size``. "top" repeatedly splits off a leading block of that
        size; "bot" repeatedly leaves a trailing block of that size.
        A list gives exact leaf sizes, eliminated left to right, e.g.
        ``[2, 3, 3]`` means ``(2, (3, 3))``. Nested pairs specify the complete
        recursion tree. In each pair, the left child inverts A and the right
        child inverts S, not the original D. Integers denote terminal blocks;
        :class:`Leaf` additionally overrides their method and options.
        Explicit leaf sizes must sum to N. A single integer or Leaf selects
        an unpartitioned inverse. All blocks use contiguous indices.
    block_size : int, default: 2
        Maximum leaf size for presets only. Explicit partitions determine
        their own leaf sizes; a final remainder need not equal this size.
    leaf_method : {"analytical", "ldlt", "cholesky", "qr"}, default: "analytical"
        Default leaf algorithm. Analytical leaves have sizes 1 or 2. LDLT
        supports symmetric and Hermitian matrices. Cholesky supports real
        symmetric and Hermitian positive definite matrices. QR supports all
        structures, including general matrices.
    leaf_options : mapping, optional
        Default algorithm-specific options; see :class:`Leaf`. An explicit
        leaf method starts with its own defaults. Otherwise leaf options
        override these defaults. Arithmetic settings always come from the
        outer generator. Leaves have no separate input/output memory interface.
    structure : {"general", "symmetric", "hermitian"}, default: "hermitian"
        Mathematical assumption, independent of data_type. General matrices
        use full row-major interfaces. Symmetric and Hermitian matrices use
        packed lower-triangular row order. Symmetric matrices use transpose
        symmetry, including complex diagonals; Hermitian matrices use conjugate
        transpose symmetry and real diagonals. Values are not checked at runtime.
    pe : {"addsub", "mads", None}, optional
        AddSub, multiply-add/subtract, or separate arithmetic operations.
    mem : bool, default: False
        Use MemoryRead/MemoryWrite in the default unnamed memory. Addresses
        follow the interface order: ``i*N+j`` for general matrices and
        ``i*(i+1)//2+j`` for packed matrices. Both input and output use this layout.
    data_type : {"real", "complex", "split"}, default: "real"
        Native real, native complex, or split real arithmetic. Split interfaces
        interleave real/imaginary components, at addresses ``2*p`` and ``2*p+1``.
        Only Hermitian (and real) diagonals ignore imaginary inputs and output zero.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Split complex product implementation, matching the other generators.

    Returns
    -------
    SFG
        Signal flow graph for the inverse with the selected external layout.

    Examples
    --------
    >>> graph = schur_matrix_inverse(8)  # Balanced analytical 2x2 leaves.
    >>> graph = schur_matrix_inverse(
    ...     8, partition=[2, 3, 3], leaf_method="qr",
    ...     leaf_options={"method": "givens", "mode": "implicitq"},
    ... )
    >>> graph = schur_matrix_inverse(
    ...     8, partition=(Leaf(3, method="qr"), Leaf(5, method="cholesky")),
    ... )
    """
    _validate_qr_arguments(N, "householder", pe)
    if structure not in ("general", "symmetric", "hermitian"):
        raise ValueError('structure must be "general", "symmetric", or "hermitian"')
    arithmetic = _MatrixArithmetic(data_type, multiplication_method, pe)
    tree = _schur_partition(
        N, partition, block_size, leaf_method, leaf_options, structure, data_type
    )
    structured = structure != "general"
    real_diagonal = data_type == "real" or structure == "hermitian"

    def transpose_value(value):
        return arithmetic.conjugate(value) if structure == "hermitian" else value

    def complete(matrix):
        return _complete_inverse_matrix(matrix, arithmetic, structure)

    def product(left, right, accumulator=None, *, is_add=True, lower=False):
        result = [[None] * len(right[0]) for _ in left]
        for i in range(len(left)):
            for j in range(i + 1 if lower else len(right[0])):
                value = None if accumulator is None else accumulator[i][j]
                for k in range(len(right)):
                    value = _qr_mac(
                        arithmetic,
                        value,
                        left[i][k],
                        right[k][j],
                        is_add,
                        real_valued=lower and real_diagonal and i == j,
                    )
                result[i][j] = value
        return complete(result) if lower else result

    def invert_leaf(matrix, leaf):
        return _matrix_inverse_leaf(matrix, arithmetic, leaf, structure)

    def size(plan):
        return plan.size if isinstance(plan, Leaf) else size(plan[0]) + size(plan[1])

    def invert(matrix, plan):
        if isinstance(plan, Leaf):
            return invert_leaf(matrix, plan)
        n_a = size(plan[0])
        A = [row[:n_a] for row in matrix[:n_a]]
        B = [row[n_a:] for row in matrix[:n_a]]
        C = [row[:n_a] for row in matrix[n_a:]]
        D = [row[n_a:] for row in matrix[n_a:]]
        V = invert(A, plan[0])
        X = product(C, V)
        S = product(X, B, D, is_add=False, lower=structured)
        H = invert(S, plan[1])
        F = product(H, X, is_add=False)
        Y = (
            [[transpose_value(X[j][i]) for j in range(len(X))] for i in range(n_a)]
            if structured
            else product(V, B)
        )
        E = product(Y, F, V, is_add=False, lower=structured)
        G = (
            [[transpose_value(F[j][i]) for j in range(len(F))] for i in range(n_a)]
            if structured
            else product(Y, H, is_add=False)
        )
        return [E[i] + G[i] for i in range(n_a)] + [F[i] + H[i] for i in range(len(H))]

    indices = [(i, j) for i in range(N) for j in range(i + 1 if structured else N)]
    matrix = [[None] * N for _ in range(N)]
    for address, (i, j) in enumerate(indices):
        matrix[i][j] = arithmetic.input(
            i,
            j,
            mem,
            address=address,
            real_valued=data_type == "real" or (real_diagonal and i == j),
        )
    result = invert(complete(matrix), tree)
    return arithmetic.graph(
        [
            arithmetic.output(
                i,
                j,
                result[i][j],
                mem,
                address=address,
                real_valued=data_type == "real" or (real_diagonal and i == j),
            )
            for address, (i, j) in enumerate(indices)
        ],
        name if name is not None else "Schur matrix-inversion",
    )


def analytical_block_matrix_inverse(
    N: int,
    name: str | None = None,
    mode: Literal["top", "bot", "mid"] = "mid",
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Generate an SFG for the analytical block matrix inverse algorithm.

    Parameters
    ----------
    N : int
        Dimension of the square input matrix.
    name : str, optional
        The name of the SFG. If None, "Analytical block matrix-inversion".
    mode : {"top", "bot", "mid"}, default: "mid"
        The mode of operation, either "top", "bot", or "mid".
    pe : {"addsub", "mads", None}, default: None
        Processing element to use.
    mem : bool, default: False
        Use :class:`~b_asic.special_operations.MemoryRead` and
        :class:`~b_asic.special_operations.MemoryWrite` instead of
        :class:`~b_asic.special_operations.Input` and
        :class:`~b_asic.special_operations.Output`. Input and inverse entries
        use packed lower-triangular row order in the default unnamed memory:
        entry :math:`(i, j)` has address :math:`\frac{i(i+1)}{2} + j` for :math:`i \ge j`.
        Each matrix occupies :math:`\frac{N(N+1)}{2}` locations.
    data_type : {"real", "complex", "split"}, default: "real"
        Generate scalar real arithmetic for symmetric matrices, native complex
        arithmetic for Hermitian matrices, or real arithmetic with separate
        real and imaginary components for Hermitian matrices. Split interfaces
        are ordered ``real0, imag0, real1, imag1, ...``. Diagonal imaginary inputs
        are unused and diagonal imaginary outputs are zero. With ``mem=True``,
        components of packed entry address ``p`` use addresses ``2*p`` and
        ``2*p + 1`` in the same memory.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Complex product implementation for ``data_type="split"``, matching
        :meth:`~b_asic.sfg.SFG.complex_to_real` and :meth:`~b_asic.sfg.SFG.transform`.
        General complex products use four real multiplications or three with
        extra additions. Real-real and real-complex products use only one and
        two real multiplications, respectively, regardless of this setting.
        Conjugate self-products use two squares and produce a real result.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Signal Flow Graph
    """
    arithmetic = _MatrixArithmetic(data_type, multiplication_method, pe)
    if name is None:
        name = "Analytical block matrix-inversion"

    if mode not in {"top", "bot", "mid"}:
        raise ValueError(f"Unknown mode: {mode}")

    def _add_nodes(a, b):
        if pe == "addsub":
            return arithmetic.addsub(True, a, b)
        return a + b

    def _sub_nodes(a, b):
        if pe == "addsub":
            return arithmetic.addsub(False, a, b)
        return a - b

    def _mac_block(
        is_add: bool,
        acc_block,
        A_block,
        B_block,
        mult_mode: str = "regular",
        lower_triangular: bool = False,
    ):
        if mult_mode in {"regular", "diag_block", "block_diag"}:
            bs_a = len(A_block)
            bs_b = len(B_block[0])
            bs_inner = len(A_block[0])
        elif mult_mode == "T":
            bs_a = len(A_block)
            bs_b = len(B_block)
            bs_inner = len(A_block[0])
        elif mult_mode in {"T_blocks", "T_block_diag"}:
            bs_a = len(A_block[0])
            bs_b = len(B_block[0])
            bs_inner = len(A_block)

        res = [[None for _ in range(bs_b)] for _ in range(bs_a)]

        for r in range(bs_a):
            for c in range(bs_b):
                if lower_triangular and r < c:
                    continue

                if mult_mode == "T":
                    v1 = [A_block[r][x] for x in range(bs_inner)]
                    v2 = [arithmetic.conjugate(B_block[c][x]) for x in range(bs_inner)]
                elif mult_mode == "T_blocks":
                    v1 = [arithmetic.conjugate(A_block[x][r]) for x in range(bs_inner)]
                    v2 = [B_block[x][c] for x in range(bs_inner)]
                elif mult_mode == "diag_block":
                    v1 = [
                        arithmetic.matrix_entry(A_block, r, x) for x in range(bs_inner)
                    ]
                    v2 = [B_block[x][c] for x in range(bs_inner)]
                elif mult_mode == "block_diag":
                    v1 = [A_block[r][x] for x in range(bs_inner)]
                    v2 = [
                        arithmetic.matrix_entry(B_block, x, c) for x in range(bs_inner)
                    ]

                if pe == "mads":
                    if acc_block is None:
                        if is_add:
                            acc = arithmetic.mads(
                                is_add=True,
                                in0=None,
                                in1=v1[0],
                                in2=v2[0],
                                do_addsub=False,
                                real_valued=lower_triangular and r == c,
                            )
                            for xv1, xv2 in zip(v1[1:], v2[1:], strict=True):
                                acc = arithmetic.mads(
                                    is_add=True,
                                    in0=acc,
                                    in1=xv1,
                                    in2=xv2,
                                    do_addsub=True,
                                    real_valued=lower_triangular and r == c,
                                )
                        else:
                            acc = arithmetic.mads(
                                is_add=False,
                                in0=None,
                                in1=v1[0],
                                in2=v2[0],
                                do_addsub=False,
                                real_valued=lower_triangular and r == c,
                            )
                            for xv1, xv2 in zip(v1[1:], v2[1:], strict=True):
                                acc = arithmetic.mads(
                                    is_add=False,
                                    in0=acc,
                                    in1=xv1,
                                    in2=xv2,
                                    do_addsub=True,
                                    real_valued=lower_triangular and r == c,
                                )
                    else:
                        if acc_block[r][c] is not None:
                            acc = arithmetic.mads(
                                is_add=is_add,
                                in0=acc_block[r][c],
                                in1=v1[0],
                                in2=v2[0],
                                do_addsub=True,
                                real_valued=lower_triangular and r == c,
                            )

                        for xv1, xv2 in zip(v1[1:], v2[1:], strict=True):
                            acc = arithmetic.mads(
                                is_add=is_add,
                                in0=acc,
                                in1=xv1,
                                in2=xv2,
                                do_addsub=True,
                                real_valued=lower_triangular and r == c,
                            )
                else:
                    acc = arithmetic.multiplication(
                        v1[0], v2[0], real_valued=lower_triangular and r == c
                    )
                    for xv1, xv2 in zip(v1[1:], v2[1:], strict=True):
                        acc = _add_nodes(
                            acc,
                            arithmetic.multiplication(
                                xv1, xv2, real_valued=lower_triangular and r == c
                            ),
                        )
                    if acc_block is not None:
                        if acc_block[r][c] is not None:
                            acc = (
                                _add_nodes(acc_block[r][c], acc)
                                if is_add
                                else _sub_nodes(acc_block[r][c], acc)
                            )
                    else:
                        acc = acc if is_add else -acc
                res[r][c] = arithmetic.real(acc) if lower_triangular and r == c else acc

        return res

    def _copy_block_full(A_block):
        bs_r = len(A_block)
        bs_c = len(A_block[0])
        res = [[None for _ in range(bs_c)] for _ in range(bs_r)]
        for r in range(bs_r):
            for c in range(bs_c):
                res[r][c] = A_block[r][c]
        return res

    def _copy_block_lower_triangular(A_block):
        bs = len(A_block)
        res = [[None for _ in range(bs)] for _ in range(bs)]
        for r in range(bs):
            for c in range(r + 1):
                res[r][c] = A_block[r][c]
        return res

    def _inv_2x2_explicit(A_block):
        res = [[None for _ in range(2)] for _ in range(2)]
        offdiag_conj = arithmetic.conjugate(A_block[1][0])
        if pe == "mads":
            tmp = arithmetic.mads(
                is_add=True,
                in0=None,
                in1=A_block[0][0],
                in2=A_block[1][1],
                do_addsub=False,
            )
            det = arithmetic.mads(
                is_add=False,
                in0=tmp,
                in1=A_block[1][0],
                in2=offdiag_conj,
                do_addsub=True,
            )
            inv_det = arithmetic.reciprocal(det, real_valued=True)
            res[0][0] = arithmetic.mads(
                is_add=True,
                in0=None,
                in1=A_block[1][1],
                in2=inv_det,
                do_addsub=False,
            )
            res[1][0] = arithmetic.mads(
                is_add=False,
                in0=None,
                in1=A_block[1][0],
                in2=inv_det,
                do_addsub=False,
            )
            res[1][1] = arithmetic.mads(
                is_add=True,
                in0=None,
                in1=A_block[0][0],
                in2=inv_det,
                do_addsub=False,
            )
        else:
            det = _sub_nodes(
                A_block[0][0] * A_block[1][1], A_block[1][0] * offdiag_conj
            )
            inv_det = arithmetic.reciprocal(det, real_valued=True)
            res[0][0] = A_block[1][1] * inv_det
            res[1][0] = -A_block[1][0] * inv_det
            res[1][1] = A_block[0][0] * inv_det
        return res

    def _analytical_block_inv_inner(matrix):
        n = len(matrix)

        if n == 1:
            inv_val = arithmetic.reciprocal(matrix[0][0], real_valued=True)
            return [[inv_val]]

        if n == 2:
            return _inv_2x2_explicit(matrix)

        # Determine split
        if mode == "top":
            n_a = 2
            n_d = n - 2
        elif mode == "bot":
            n_a = n - 2
            n_d = 2
        else:
            n_a = n // 2
            n_d = n - n_a

        # Extract blocks
        if mode == "top":
            A_blk = _copy_block_lower_triangular([row[:2] for row in matrix[:2]])
            B_blk = _copy_block_full([row[:2] for row in matrix[2:]])
            D_blk = _copy_block_lower_triangular([row[2:] for row in matrix[2:]])
        elif mode == "bot":
            A_blk = _copy_block_lower_triangular([row[:-2] for row in matrix[:-2]])
            B_blk = _copy_block_full([row[:-2] for row in matrix[-2:]])
            D_blk = _copy_block_lower_triangular([row[-2:] for row in matrix[-2:]])
        else:
            A_blk = _copy_block_lower_triangular([row[:n_a] for row in matrix[:n_a]])
            B_blk = _copy_block_full([row[:n_a] for row in matrix[n_a:]])
            D_blk = _copy_block_lower_triangular([row[n_a:] for row in matrix[n_a:]])

        # V = inv(A)
        V = _analytical_block_inv_inner(A_blk)

        # X = B @ V
        X = _mac_block(True, None, B_blk, V, "block_diag")

        # schur = D - B @ X.T (X.conj().T for Hermitian matrices)
        schur = _mac_block(False, D_blk, B_blk, X, "T", lower_triangular=True)

        # H = inv(schur)
        H = _analytical_block_inv_inner(schur)

        # F = -H @ X (which is -Z)
        F = _mac_block(False, None, H, X, "diag_block")

        # E = V - X.T @ F (X.conj().T for Hermitian matrices)
        E = _mac_block(False, V, X, F, "T_blocks", lower_triangular=True)

        # Assemble result (only lower triangular for diagonal blocks)
        matrix_inv = [[None for _ in range(n)] for _ in range(n)]
        if mode == "top":
            # Top-left
            for r in range(2):
                for c in range(r + 1):
                    matrix_inv[r][c] = E[r][c]
            # Bottom-left
            for r in range(n_d):
                for c in range(2):
                    matrix_inv[2 + r][c] = F[r][c]
            # Bottom-right
            for r in range(n_d):
                for c in range(r + 1):
                    matrix_inv[2 + r][2 + c] = H[r][c]
        elif mode == "bot":
            # Top-left
            for r in range(n_a):
                for c in range(r + 1):
                    matrix_inv[r][c] = E[r][c]
            # Bottom-left
            for r in range(2):
                for c in range(n_a):
                    matrix_inv[n_a + r][c] = F[r][c]
            # Bottom-right
            for r in range(2):
                for c in range(r + 1):
                    matrix_inv[n_a + r][n_a + c] = H[r][c]
        else:
            # Top-left
            for r in range(n_a):
                for c in range(r + 1):
                    matrix_inv[r][c] = E[r][c]
            # Bottom-left
            for r in range(n_d):
                for c in range(n_a):
                    matrix_inv[n_a + r][c] = F[r][c]
            # Bottom-right
            for r in range(n_d):
                for c in range(r + 1):
                    matrix_inv[n_a + r][n_a + c] = H[r][c]

        return matrix_inv

    A = [[None for _ in range(N)] for _ in range(N)]
    for i in range(N):
        for j in range(i + 1):
            in_op = arithmetic.input(i, j, mem)
            A[i][j] = in_op

    result = _analytical_block_inv_inner(A)

    outputs = [
        arithmetic.output(i, j, result[i][j], mem)
        for i in range(N)
        for j in range(i + 1)
    ]

    return arithmetic.graph(outputs, name)
