r"""
Signal flow graph generators for matrix inversion.

Each graph computes :math:`X=A^{-1}` for an :math:`N \times N` matrix
:math:`A`. Indices start at zero. The superscripts :math:`T` and :math:`H`
denote transpose and conjugate transpose, respectively.

With ``data_type="complex"`` or ``data_type="split"``, the dense factorization
generators invert Hermitian input matrices by default. Their default
``data_type="real"`` uses symmetric matrices.
:func:`gauss_jordan_matrix_inverse` and :func:`lu_matrix_inverse` use general
matrices with optional partial pivoting. :func:`qr_matrix_inverse` and
:func:`schur_matrix_inverse` also support general and complex symmetric
matrices through their ``structure`` argument.
Cholesky algorithms require positive definite input matrices.
The QR generator supports Householder and several Givens variants with
optional column pivoting.
Scalar inverses use explicit :class:`~b_asic.core_operations.Reciprocal`
operations marked real-valued: Hermitian LDLT pivots and Hermitian block
determinants are real, while complex pivots use :math:`z^{-1}=\bar z/|z|^2`.
Real matrices have real-valued input and output interfaces; Hermitian
matrices have real-valued diagonal interfaces, including memory interfaces.
When only the real part of a product is needed, including diagonal inverse
updates, it is generated directly in split mode regardless of the selected
complex multiplication method.

When ``mem=True``, dense symmetric and Hermitian input matrices and their
inverses use the same packed lower-triangular layout in the default unnamed
memory. Entry :math:`(i,j)` with :math:`i \ge j` has packed address
:math:`p=i(i+1)/2+j`. The first six entries are :math:`(0,0), (1,0), (1,1),
(2,0), (2,1), (2,2)`. Each matrix occupies :math:`N(N+1)/2` scalar locations.
The upper triangle follows from :math:`A^T=A` for symmetric matrices or
:math:`A^H=A` for Hermitian matrices. Split graphs store the real and imaginary
parts at :math:`2p` and :math:`2p+1`, respectively, occupying :math:`N(N+1)`
real locations. Dense block and tile algorithms use this same external
layout regardless of their internal partitioning. LU and Gauss-Jordan use
full row-major interfaces, as do QR and Schur with ``structure="general"``.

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
from b_asic.sfg_generators._validation import _positive_int, _validate_choice
from b_asic.sfg_generators.matrix_decomposition import (
    _CHOLESKY_QR_METHODS,
    _GRAM_SCHMIDT_METHODS,
    _QR_METHODS,
    _cholesky_decomposition,
    _fast_rotate,
    _fast_scale,
    _general_matrix_input,
    _ldlt_decomposition,
    _lu_factorization,
    _magnitude,
    _partial_pivot,
    _pivot_reciprocal,
    _qr_addsub,
    _qr_apply_right,
    _qr_factorization,
    _qr_mac,
    _qr_reciprocal,
    _qr_rotate,
    _validate_decomposition_arguments,
    _validate_pivot_arguments,
    _validate_qr_arguments,
    _validate_qr_method,
)
from b_asic.special_operations import MemoryWrite, Output

_FactorMethod = Literal["substitution", "backward", "recursive", "hybrid"]


def lu_matrix_inverse(
    N: int,
    name: str | None = None,
    *,
    mode: Literal["eqs", "eqs_left", "mult"] = "eqs",
    lower_method: _FactorMethod | None = None,
    upper_method: _FactorMethod | None = None,
    lower_hybrid_split: int | None = None,
    upper_hybrid_split: int | None = None,
    lower_merge_method: str | None = None,
    upper_merge_method: str | None = None,
    pivoting: Literal["tournament", "index", "none"] = "tournament",
    singular_output: bool = False,
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Invert a general square matrix by LU factorization with partial pivoting.

    Factor :math:`PA=LU` and compute :math:`Y=U^{-1}L^{-1}` by a triangular
    solve or an explicit product. All modes reuse the pivot reciprocals. Replay
    the row exchanges in reverse as column exchanges to obtain
    :math:`A^{-1}=YP` without forming a permutation matrix.

    Parameters
    ----------
    N : int
        Positive matrix dimension.
    name : str, optional
        Graph name. Defaults to ``"LU matrix-inversion"``.
    mode : {"eqs", "eqs_left", "mult"}, default: "eqs"
        ``"eqs"`` inverts :math:`U` and solves :math:`YL=U^{-1}` from right
        to left. ``"eqs_left"`` inverts :math:`L` and solves :math:`UY=L^{-1}`
        from the bottom up. ``"mult"`` inverts both factors independently
        and multiplies them, skipping structural zeros and the unit diagonal.
    lower_method, upper_method : {"substitution", "backward", "recursive", "hybrid"}, optional
        Choose separately for each explicitly inverted factor. ``"substitution"``
        grows the leading inverse by rows of :math:`L` or columns of :math:`U`.
        ``"backward"`` grows the trailing inverse by columns of :math:`L` or
        rows of :math:`U`. The default is ``"substitution"`` except for
        :math:`U` in ``"eqs"``, which defaults to ``"backward"``.
        ``"recursive"`` and ``"hybrid"`` use :func:`triangular_matrix_inverse`
        recurrences on :math:`L` or :math:`U^T`. Options for a factor that
        is not explicitly inverted must be omitted.
    lower_hybrid_split, upper_hybrid_split : int, optional
        Leading block size for each hybrid inversion, from 1 to N inclusive.
        Defaults to ``max(1, N // 2)``; substitution completes the remainder.
    lower_merge_method, upper_merge_method : str, optional
        Recursive or hybrid merge choices as in :func:`triangular_matrix_inverse`.
        Supply A (default), B or D per level, root first, repeating the last.
    pivoting : {"tournament", "index", "none"}, default: "tournament"
        Use the largest magnitude in each active column, breaking ties by
        first current row. Tournament routing may reorder nonwinning rows;
        index routing swaps only the winner with the pivot. Without pivoting
        all leading principal submatrices must be nonsingular.
    singular_output : bool, default: False
        Append a real ``singular`` flag for any exactly zero computed pivot.
        Pivots are guarded in all modes. Discard the result on breakdown.
        This flag is not a condition estimate.
    pe : {"addsub", "mads", None}, optional
        Use AddSub, multiply-add/subtract, or separate arithmetic operations.
    mem : bool, default: False
        Use consecutive addresses from zero in the default unnamed memory.
        The optional status follows the last inverse entry.
    data_type : {"real", "complex", "split"}, default: "real"
        Use real, native complex or interleaved real and imaginary signals.
        Complex diagonal entries are allowed.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Complex product implementation for split arithmetic.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Full row-major ``A[i,j]`` inputs and ``res[i,j]`` outputs, with
        :math:`N^2` signals each or :math:`2N^2` in split mode, plus the
        optional single status output.
    """
    _validate_pivot_arguments(N, pe, pivoting, singular_output)
    _validate_choice(mode, "mode", ("eqs", "eqs_left", "mult"))
    lower_options = _factor_options(
        N,
        mode,
        "lower",
        lower_method,
        lower_hybrid_split,
        lower_merge_method,
        default=None if mode == "eqs" else "substitution",
    )
    upper_options = _factor_options(
        N,
        mode,
        "upper",
        upper_method,
        upper_hybrid_split,
        upper_merge_method,
        default={"eqs": "backward", "mult": "substitution"}.get(mode),
    )

    a = _MatrixArithmetic(data_type, multiplication_method, pe)
    matrix = _general_matrix_input(N, a, mem)
    lu, reciprocals, routes, singular = _lu_factorization(
        matrix, a, pivoting, singular_output, for_inverse=True
    )
    if mode == "eqs":
        # L has unit diagonal. Start below U^-1 with an implicit zero.
        inverse = _factor_inverse(lu, a, upper_options, reciprocals=reciprocals)
        for i, row in enumerate(inverse):
            for j in range(N - 2, -1, -1):
                value = row[j] if j >= i else None
                for k in range(N - 1, j, -1):
                    value = _qr_mac(a, value, row[k], lu[k][j], False)
                row[j] = value
    elif mode == "eqs_left":
        inverse = _factor_inverse(lu, a, lower_options)
        for i in range(N - 1, -1, -1):
            for j in range(N):
                value = inverse[i][j] if j <= i else None
                for k in range(i + 1, N):
                    value = _qr_mac(a, value, lu[i][k], inverse[k][j], False)
                inverse[i][j] = _qr_mac(a, None, value, reciprocals[i])
    else:
        lower = _factor_inverse(lu, a, lower_options)
        upper = _factor_inverse(lu, a, upper_options, reciprocals=reciprocals)
        inverse = [[None] * N for _ in range(N)]
        for i in range(N):
            for j in range(N):
                # The k=j term, when present, multiplies by a literal one.
                value = upper[i][j] if i <= j else None
                for k in range(max(i, j + 1), N):
                    value = _qr_mac(a, value, upper[i][k], lower[k][j])
                inverse[i][j] = value

    columns = list(zip(*inverse, strict=True))
    for k in reversed(range(len(routes))):
        columns[k:] = routes[k].apply(columns[k:], a, reverse=True)
    rows = list(zip(*columns, strict=True))
    return _general_inverse_graph(
        rows, a, mem, singular, "LU matrix-inversion" if name is None else name
    )


def _factor_options(n, mode, side, method, hybrid_split, merge_method, *, default):
    """Resolve inversion options; no default means the factor is solved instead."""
    if default is None:
        if method is not None or hybrid_split is not None or merge_method is not None:
            raise ValueError(
                f"{side}_method, {side}_hybrid_split and {side}_merge_method "
                f'are not used in mode="{mode}"'
            )
        return None
    if method is None:
        method = default
    _validate_choice(
        method,
        f"{side}_method",
        ("substitution", "backward", "recursive", "hybrid"),
    )
    split = _resolve_hybrid_split(n, method, hybrid_split)
    merge = _resolve_merge_method(method, merge_method)
    return method, split, merge


def _factor_inverse(factor, a, options, *, reciprocals=None):
    """Invert unit lower L or upper U/R using the factorization's reciprocals."""
    method, split, merge = options
    n = len(factor)
    lower = reciprocals is None
    diagonal = [a.constant(1)] * n if lower else reciprocals
    # Back substitution expects an upper triangle; all other methods use lower.
    expects_lower = method != "backward"
    transpose = lower != expects_lower
    matrix = list(zip(*factor, strict=True)) if transpose else factor
    if method == "backward":
        inverse = _qr_upper_inverse(matrix, a, diagonal)
    else:
        # Implicit Q updates read the entire inverse, including structural zeros.
        zero = a.constant(0)
        inverse = [[zero] * n for _ in range(n)]
        for i in range(n):
            inverse[i][i] = diagonal[i]
        # A one-entry leading block leaves all off-diagonals to substitution.
        _recursive_triangular_inverse(
            matrix,
            inverse,
            a,
            unit_diagonal=lower,
            hybrid_split=1 if method == "substitution" else split,
            merge_method=merge,
        )
    if transpose:
        return [list(row) for row in zip(*inverse, strict=True)]
    return inverse


def gauss_jordan_matrix_inverse(
    N: int,
    name: str | None = None,
    *,
    pivoting: Literal["tournament", "index", "none"] = "tournament",
    singular_output: bool = False,
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Invert a general square matrix by Gauss-Jordan elimination with fixed routing.

    Reduce :math:`[A \mid I]` to :math:`[I \mid A^{-1}]` in N unrolled stages.
    Partial pivoting selects the largest magnitude in the active column,
    preferring the first current row on ties. Comparisons drive multiplexers,
    not branches or indirect memory accesses.

    Parameters
    ----------
    N : int
        Positive matrix dimension.
    name : str, optional
        Graph name. Defaults to ``"Gauss-Jordan matrix-inversion"``.
    pivoting : {"tournament", "index", "none"}, default: "tournament"
        Tournament compare-exchanges route whole rows and may also reorder
        nonwinning rows. Index reduction uses Boolean comparison results to
        swap only the winner with the pivot position. Without pivoting, every
        leading principal submatrix must be nonsingular.
    singular_output : bool, default: False
        Append one real output named ``singular``: 1 if any computed pivot
        was exactly zero, otherwise 0. This detects breakdown, not poor
        conditioning. Without pivoting a nonsingular matrix can also break
        down. Zero pivots are guarded in all modes; discard the matrix
        result on breakdown.
    pe : {"addsub", "mads", None}, optional
        Use AddSub, multiply-add/subtract, or separate arithmetic operations.
    mem : bool, default: False
        Use MemoryRead and MemoryWrite at consecutive addresses starting
        at zero in the default unnamed memory. The optional flag follows
        the last matrix output.
    data_type : {"real", "complex", "split"}, default: "real"
        Use real, native complex or interleaved real and imaginary signals.
        Complex diagonal entries are allowed.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Complex product implementation for split arithmetic.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Full row-major inputs ``A[i,j]`` and outputs ``res[i,j]`` with
        :math:`N^2` signals each, or :math:`2N^2` in split mode, plus
        the optional single status output.
    """
    _validate_pivot_arguments(N, pe, pivoting, singular_output)
    a = _MatrixArithmetic(data_type, multiplication_method, pe)
    zero, one = a.constant(0), a.constant(1)
    rows = _general_matrix_input(N, a, mem)
    for i, row in enumerate(rows):
        row.extend(one if i == j else zero for j in range(N))
    singular = None
    for k in range(N):
        # Completed columns are known identity columns. Drop them, so the
        # current pivot column is always at offset zero in every row.
        rows[k:], divisor, _ = _partial_pivot(rows[k:], pivoting, a)
        inv, singular = _pivot_reciprocal(
            rows[k][0], divisor, a, singular_output, singular
        )

        # Skip the identity entries that are still known at graph construction.
        pivot = []
        for value in rows[k][1:]:
            if value is one:
                value = inv
            elif value is not zero:
                value = _qr_mac(a, None, value, inv)
            pivot.append(value)
        for i, row in enumerate(rows):
            if i == k:
                rows[i] = pivot
            else:
                rows[i] = [
                    value if entry is zero else _qr_mac(a, value, row[0], entry, False)
                    for value, entry in zip(row[1:], pivot, strict=True)
                ]

    return _general_inverse_graph(
        rows,
        a,
        mem,
        singular,
        "Gauss-Jordan matrix-inversion" if name is None else name,
    )


def _general_inverse_graph(rows, a, mem, singular, name):
    """Emit full row-major outputs followed by an optional real flag."""
    N = len(rows)
    outputs = [
        a.output(i, j, value, mem, address=i * N + j, real_valued=False)
        for i, row in enumerate(rows)
        for j, value in enumerate(row)
    ]
    if singular is not None:
        address = N * N * (2 if a.data_type == "split" else 1)
        flag = (
            MemoryWrite(
                address=address, in0=singular, name="singular", real_valued=True
            )
            if mem
            else Output(singular, name="singular", real_valued=True)
        )
        outputs.append((flag,))
    return a.graph(outputs, name)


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

    A Toeplitz matrix has constant diagonals. Its first column :math:`c`
    and first row :math:`r` determine every entry:

    .. math::

        T_{ij} = \begin{cases}
            c_{i-j}, & i \ge j, \\
            r_{j-i}, & i < j.
        \end{cases}

    The inverse :math:`X=T^{-1}` need not be Toeplitz. Levinson recurrences
    compute its first and last columns, :math:`f` and :math:`b`. The first
    row is :math:`X_{0j}=b_{N-1-j}`. The remaining entries follow along
    diagonals from the Gohberg--Semencul identity, for :math:`i,j \ge 1`:

    .. math::

        X_{ij} = X_{i-1,j-1}
            + \frac{f_i b_{N-1-j} - b_{i-1} f_{N-j}}{f_0}.

    Parameters
    ----------
    N : int
        Positive matrix dimension.
    name : str, optional
        Graph name. Defaults to ``"Toeplitz matrix-inversion"``.
    method : {"levinson", "qr"}, default: "levinson"
        ``"levinson"`` uses :math:`O(N^2)` operations and requires every
        leading principal submatrix of :math:`T` to be nonsingular.
        ``"qr"`` expands :math:`T` and uses Householder QR in :math:`O(N^3)`
        operations. Only :math:`T` itself must be nonsingular in this case.
    structure : {"general", "symmetric", "hermitian"}, default: "general"
        Use :math:`r_0=c_0`. For symmetric inputs :math:`r_k=c_k`; for Hermitian
        inputs :math:`r_k=\overline{c_k}` and :math:`c_0` must be real.
    pe : {"addsub", "mads", None}, optional
        AddSub, multiply-add/subtract, or separate arithmetic operations.
    mem : bool, default: False
        Use MemoryRead/MemoryWrite interfaces, with consecutive addresses in
        port order, starting at zero in the default unnamed memory.
    data_type : {"real", "complex", "split"}, default: "real"
        Scalar representation. Split interfaces interleave real and imaginary
        components, including zero imaginary components of real diagonals.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Complex multiplication implementation for split arithmetic.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs are the :math:`N` entries ``c[i]`` of the first column,
        then, for general matrices only, the :math:`N-1` remaining entries
        ``r[j]`` of the first row, starting at :math:`j=1`.
        Outputs ``res[i,j]`` give the :math:`N^2` entries of the inverse
        in row-major order for general matrices or its :math:`N(N+1)/2`
        packed lower-triangular entries in row order otherwise.

    Notes
    -----
    No dynamic pivoting is performed. Levinson inversion can be unstable for
    indefinite or poorly conditioned matrices. Structure is an input assumption.
    """
    _validate_decomposition_arguments(N, pe)
    _validate_choice(method, "method", ("levinson", "qr"))
    _validate_choice(structure, "structure", ("general", "symmetric", "hermitian"))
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

    A Hankel matrix has constant anti-diagonals: :math:`H_{ij}=h_{i+j}`.
    Let :math:`J` reverse the order of the columns when applied on the
    right. Since :math:`J^2=I`, reversing the rows of the Toeplitz inverse
    recovers the Hankel inverse:

    .. math::

        T = HJ, \qquad T_{ij}=h_{N-1+i-j}, \qquad H^{-1}=JT^{-1}.

    Parameters
    ----------
    N : int
        Positive matrix dimension.
    name : str, optional
        Graph name. Defaults to ``"Hankel matrix-inversion"``.
    method : {"levinson", "qr"}, default: "levinson"
        Select the method for :func:`toeplitz_matrix_inverse`. Levinson
        inversion takes :math:`O(N^2)` operations and requires nonsingular
        leading principal submatrices of :math:`T`, not :math:`H`.
        Householder QR takes :math:`O(N^3)` operations and requires only
        that :math:`H` be nonsingular.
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

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        The :math:`2N-1` inputs ``h[k]`` give the first column followed by
        the remaining last-row entries. The :math:`N(N+1)/2` outputs
        ``res[i,j]`` give the symmetric inverse in packed lower-triangular
        row order, even for complex inputs.

    Notes
    -----
    No dynamic pivoting is generated. Levinson inversion can be unstable for
    indefinite or poorly conditioned matrices.
    """
    _validate_decomposition_arguments(N, pe)
    _validate_choice(method, "method", ("levinson", "qr"))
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

    A tridiagonal matrix has :math:`A_{ij}=0` for :math:`|i-j|>1`. Its
    three diagonals are

    .. math::

        A_{ii}=d_i, \qquad A_{i+1,i}=\ell_i, \qquad A_{i,i+1}=u_i.

    Let :math:`p_i` be the determinant of the first :math:`i` rows and
    columns and :math:`q_i` that of the last :math:`N-i` rows and columns,
    with :math:`p_0=q_N=1`. For :math:`i \le j`, the lower triangle is

    .. math::

        (A^{-1})_{ji} = \frac{p_i q_{j+1}}{p_N}
            \prod_{k=i}^{j-1}(-\ell_k).

    The empty product is one. Replacing :math:`\ell_k` by :math:`u_k`
    gives :math:`(A^{-1})_{ij}`.

    Parameters
    ----------
    N : int
        Positive matrix dimension.
    name : str, optional
        Graph name. Defaults to ``"Tridiagonal matrix-inversion"``.
    structure : {"general", "symmetric", "hermitian"}, default: "general"
        Infer :math:`u_i=\ell_i` for symmetric matrices and
        :math:`u_i=\overline{\ell_i}` for Hermitian matrices. Only the
        Hermitian case requires real diagonal entries.
    pe : {"addsub", "mads", None}, optional
        AddSub, multiply-add/subtract, or separate arithmetic operations.
    mem : bool, default: False
        Use MemoryRead/MemoryWrite with consecutive input and output addresses
        in port order, starting at zero in the default unnamed memory.
    data_type : {"real", "complex", "split"}, default: "real"
        Scalar representation. Split interfaces interleave real and imaginary
        components, including zero imaginary parts of Hermitian diagonals.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Complex multiplication implementation for split arithmetic.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs are the :math:`N` diagonal entries ``d[i]``, the :math:`N-1`
        subdiagonal entries ``l[i]`` and, for general matrices only, the
        :math:`N-1` superdiagonal entries ``u[i]``, in index order.
        Outputs ``res[i,j]`` give the :math:`N^2` entries of the inverse
        in row-major order for general matrices or its :math:`N(N+1)/2`
        packed lower-triangular entries in row order otherwise.

    Notes
    -----
    The leading determinants (continuants) start at :math:`p_1=d_0` and
    satisfy :math:`p_{i+1}=d_i p_i-\ell_{i-1}u_{i-1}p_{i-1}` for
    :math:`1 \le i < N`. The trailing determinants follow in reverse order.
    The :math:`O(N^2)` algorithm inverts only :math:`p_N=\det A`, so zero
    intermediate principal minors and zero off-diagonal entries are allowed.
    The matrix itself must be nonsingular.
    Determinant recurrences are unscaled and can overflow or underflow.
    """
    _validate_decomposition_arguments(N, pe)
    _validate_choice(structure, "structure", ("general", "symmetric", "hermitian"))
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
    leaf_options: Mapping[str, str | int] | None = None,
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Generate a block Toeplitz inverse using block Levinson recurrences.

    With :math:`M=N/B` blocks of size :math:`B \times B` per row, each
    block diagonal is constant:

    .. math::

        T_{ij} = \begin{cases}
            C_{i-j}, & i \ge j, \\
            R_{j-i}, & i < j.
        \end{cases}

    Block Levinson recurrences compute the first and last block rows and
    columns of :math:`X=T^{-1}`. With :math:`m=M-1`, the remaining blocks
    follow from the displacement identity for :math:`1 \le i,j \le m`:

    .. math::

        X_{ij} - X_{i-1,j-1}
        = X_{i0} X_{00}^{-1} X_{0j}
        - X_{i-1,m} X_{mm}^{-1} X_{m,j-1}.

    The order of the factors matters because the blocks need not commute.

    Parameters
    ----------
    N : int
        Total scalar matrix dimension, a positive multiple of :math:`B`.
    name : str, optional
        Graph name. Defaults to ``"Block Toeplitz matrix-inversion"``.
    block_size : int, default: 2
        Positive dimension :math:`B` of each square block.
    structure : {"general", "symmetric", "hermitian"}, default: "general"
        Infer :math:`R_k=C_k^T` for symmetric matrices or :math:`R_k=C_k^H`
        for Hermitian matrices.
    leaf_method : {"analytical", "ldlt", "cholesky", "qr"}, default: "qr"
        Method for block Schur inverses. Analytical supports block sizes 1
        and 2. QR supports every structure. LDLT requires symmetric or
        Hermitian structure; Cholesky requires real symmetric or Hermitian
        positive definite matrices.
    leaf_options : mapping, optional
        Block inverse options as in :class:`Leaf`, relative to the block size.
    pe : {"addsub", "mads", None}, optional
        Arithmetic selection, propagated to all block operations and inverses.
    mem : bool, default: False
        Use MemoryRead/MemoryWrite in the default unnamed memory. Addresses
        start at zero independently for the input and output orders below.
    data_type : {"real", "complex", "split"}, default: "real"
        Scalar representation. Only Hermitian scalar diagonals are forced
        real for complex data. Split components are interleaved per entry.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Split complex multiplication implementation, including block inverses.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs are :math:`M` blocks ``C[k][i,j]`` followed, for general
        matrices only, by :math:`M-1` blocks ``R[k][i,j]`` starting at :math:`k=1`.
        Each :math:`B\times B` block is row-major. Symmetric and Hermitian
        inputs pack only the lower triangle of :math:`C_0`.
        Outputs ``res[i,j]`` give the :math:`N^2` entries of the inverse
        in row-major order for general matrices or its :math:`N(N+1)/2`
        packed lower-triangular entries in row order otherwise.

    Notes
    -----
    The algorithm uses :math:`O(M^2 B^3)` arithmetic operations.
    Every leading block principal submatrix must be nonsingular;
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
    leaf_options: Mapping[str, str | int] | None = None,
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Generate a block tridiagonal inverse by block Thomas elimination.

    Each block row contains :math:`M=N/B` blocks of size :math:`B \times B`.
    Only the main and adjacent block diagonals can be nonzero:

    .. math::

        A_{ii}=D_i, \qquad A_{i+1,i}=L_i, \qquad A_{i,i+1}=U_i.

    The forward sweep eliminates each lower block and forms the next
    Schur complement:

    .. math::

        S_0=D_0, \qquad S_{i+1}=D_{i+1}-L_i S_i^{-1} U_i.

    The backward sweep starts with :math:`X_{M-1,M-1}=S_{M-1}^{-1}` for
    :math:`X=A^{-1}`. For decreasing :math:`i`, it computes the blocks
    below and to the right of the diagonal before updating :math:`X_{ii}`:

    .. math::

        \begin{aligned}
        X_{ji} &= -X_{j,i+1} L_i S_i^{-1}, && j>i, \\
        X_{ij} &= -S_i^{-1} U_i X_{i+1,j}, && j>i, \\
        X_{ii} &= S_i^{-1} - S_i^{-1} U_i X_{i+1,i}.
        \end{aligned}

    Parameters
    ----------
    N : int
        Total scalar matrix dimension, a positive multiple of :math:`B`.
    name : str, optional
        Graph name. Defaults to ``"Block tridiagonal matrix-inversion"``.
    block_size : int, default: 2
        Positive dimension :math:`B` of each square block.
    structure : {"general", "symmetric", "hermitian"}, default: "general"
        Infer :math:`U_k=L_k^T` for symmetric matrices or :math:`U_k=L_k^H`
        for Hermitian matrices.
    leaf_method : {"analytical", "ldlt", "cholesky", "qr"}, default: "qr"
        Method for inverting :math:`S_i`, as in
        :func:`block_toeplitz_matrix_inverse`.
        Analytical supports block sizes 1 and 2; QR supports every structure.
        LDLT requires symmetric or Hermitian matrices; Cholesky requires
        real symmetric or Hermitian positive definite matrices.
    leaf_options : mapping, optional
        Block inverse options as in :class:`Leaf`, relative to the block size.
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

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs are :math:`M` blocks ``D[k][i,j]``, :math:`M-1` blocks
        ``L[k][i,j]`` and, for general matrices only, :math:`M-1` blocks
        ``U[k][i,j]``. Each :math:`B\times B` block is row-major. Symmetric
        and Hermitian inputs pack the lower triangle of each :math:`D_k`.
        Outputs ``res[i,j]`` give the :math:`N^2` entries of the inverse
        in row-major order for general matrices or its :math:`N(N+1)/2`
        packed lower-triangular entries in row order otherwise.

    Notes
    -----
    The algorithm uses :math:`O(M^2 B^3)` arithmetic operations. Each
    :math:`S_i` must be nonsingular; there is no dynamic block pivoting. QR or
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
                pivoting=leaf.options["pivoting"],
                upper_options=_qr_leaf_options(leaf.size, leaf.options),
            )
        )
    if leaf.method == "ldlt":
        return complete(
            _ldlt_inverse(
                matrix,
                arithmetic,
                hermitian=structure == "hermitian",
                **leaf.options,
            )
        )
    return complete(_cholesky_inverse(matrix, arithmetic, **leaf.options))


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
        _validate_decomposition_arguments(N, pe)
        _validate_choice(structure, "structure", ("general", "symmetric", "hermitian"))
        _positive_int(block_size, "block_size")
        if N % block_size:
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


def _resolve_hybrid_split(size, mode, hybrid_split):
    """Resolve the recursive leading block at graph generation, per leaf."""
    if hybrid_split is None:
        return max(1, size // 2) if mode == "hybrid" else None
    _positive_int(hybrid_split, "hybrid_split")
    if mode != "hybrid":
        raise ValueError("hybrid_split is only valid for hybrid inversion")
    if hybrid_split > size:
        raise ValueError("hybrid_split must not exceed the matrix or leaf size")
    return hybrid_split


def _resolve_merge_method(mode, merge_method):
    """Read Higham merge choices from the root down, repeating the last."""
    if merge_method is None:
        return "A"
    if not isinstance(merge_method, str):
        raise TypeError("merge_method must be a string")
    if mode not in ("recursive", "hybrid"):
        raise ValueError("merge_method is only valid for recursive or hybrid inversion")
    if not merge_method or any(c not in "ABDabd" for c in merge_method):
        raise ValueError("merge_method must be a nonempty string of A, B or D")
    return merge_method.upper()


def triangular_matrix_inverse(
    N: int,
    name: str | None = None,
    *,
    lower: bool = True,
    unit_diagonal: bool = False,
    method: Literal["substitution", "recursive", "hybrid"] = "substitution",
    hybrid_split: int | None = None,
    merge_method: str | None = None,
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Generate an SFG inverting a triangular matrix by substitution, recursion or both.

    For a lower triangular matrix :math:`A`, entries above the diagonal
    vanish: :math:`A_{ij}=0` for :math:`i<j`. Solving :math:`AX=I` one
    row at a time gives

    .. math::

        X_{ii}=\frac{1}{A_{ii}}, \qquad
        X_{ij}=-\frac{1}{A_{ii}}\sum_{k=j}^{i-1} A_{ik}X_{kj},
        \quad j<i.

    Alternatively, split the diagonal into two nearly equal blocks. The
    recursive method inverts them independently and combines them using

    .. math::

        \begin{bmatrix} B & 0 \\ C & D \end{bmatrix}^{-1}
        = \begin{bmatrix}
            B^{-1} & 0 \\ -D^{-1}(CB^{-1}) & D^{-1}
          \end{bmatrix}.

    For upper triangular input, the graph applies the selected method to
    :math:`A^T` and transposes the result, since :math:`(A^T)^{-1}=X^T`.

    Parameters
    ----------
    N : int
        Positive matrix dimension.
    name : str, optional
        Graph name. Defaults to ``"Triangular matrix-inversion"``.
    lower : bool, default: True
        Invert a lower triangular matrix; ``False`` selects upper triangular.
    unit_diagonal : bool, default: False
        Assume all diagonal entries are one and omit them from the inputs.
        Outputs still include the diagonal ones. No reciprocals are needed.
        For :math:`N=1` this gives a constant graph with no inputs.
    method : {"substitution", "recursive", "hybrid"}, default: "substitution"
        Solve in row order or recursively merge independent diagonal inverses
        using the selected merge method. ``"hybrid"`` inverts
        a leading block recursively, then solves the remaining rows by substitution.
    hybrid_split : int, optional
        Leading block size for ``"hybrid"`` only, from 1 to N inclusive.
        Defaults to ``max(1, N // 2)``. For upper input the split is applied
        to the transposed matrix.
    merge_method : str, optional
        Higham's merge for the lower-left inverse block :math:`Z` in
        ``"recursive"`` or the recursive part of ``"hybrid"``. Method A (default)
        multiplies :math:`-D^{-1}(CB^{-1})` with balanced sums. B solves
        :math:`DZ=-CB^{-1}` by rows; D solves :math:`ZB=-D^{-1}C` by columns.
        Supply one letter per level, root first, repeating the last letter
        for deeper levels. For example, ``"BA"`` uses B at the root and A
        below. Letters are case insensitive.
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

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs ``A[i,j]`` and outputs ``res[i,j]`` use packed row order
        in the selected triangle. There are :math:`N(N+1)/2` entries on
        each side, except that ``unit_diagonal=True`` omits the :math:`N`
        diagonal inputs.

    Notes
    -----
    All methods use :math:`O(N^3)` operations. Full recursion with A gives
    :math:`O(\log^2 N)` arithmetic depth with unrestricted parallelism.
    B and D trade parallelism for triangular solves that need only one
    diagonal block inverse. See N. J. Higham, *Stability of Parallel
    Triangular System Solvers* (1995), section 6.
    Unless ``unit_diagonal=True``, each :math:`A_{ii}` must be nonzero
    and is inverted once.
    """
    _validate_choice(method, "method", ("substitution", "recursive", "hybrid"))
    return _triangular_matrix_inverse(
        N,
        name,
        lower=lower,
        unit_diagonal=unit_diagonal,
        method=method,
        hybrid_split=hybrid_split,
        merge_method=merge_method,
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

    A lower bidiagonal matrix has :math:`A_{ii}=d_i` and
    :math:`A_{i+1,i}=e_i`, with all other entries zero. Only one term
    remains in the substitution sum for :math:`X=A^{-1}`:

    .. math::

        X_{ii}=\frac{1}{d_i}, \qquad
        X_{ij}=-\frac{e_{i-1}}{d_i}X_{i-1,j}, \quad j<i.

    The graph reuses the factor :math:`-e_{i-1}/d_i` across row :math:`i`.
    For upper bidiagonal input, :math:`A_{i,i+1}=e_i` and the recurrence
    applies to the transpose.

    Parameters
    ----------
    N : int
        Positive matrix dimension.
    name : str, optional
        Graph name. Defaults to ``"Bidiagonal matrix-inversion"``.
    lower : bool, default: True
        Select the lower bidiagonal form; ``False`` selects upper bidiagonal.
    unit_diagonal : bool, default: False
        Assume a unit main diagonal and omit its inputs. Outputs still include
        the diagonal ones. For :math:`N=1` the graph has no inputs.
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

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs ``A[i,j]`` give the :math:`N` diagonal entries unless
        ``unit_diagonal=True``, then the :math:`N-1` entries of the selected
        off-diagonal, in row order. The :math:`N(N+1)/2` inverse outputs
        ``res[i,j]`` fill the selected triangle in packed row order.

    Notes
    -----
    The recurrence uses :math:`O(N^2)` operations and permits :math:`e_i=0`.
    Unless ``unit_diagonal=True``, each :math:`d_i` must be nonzero and is
    inverted once.
    """
    return _triangular_matrix_inverse(
        N,
        name,
        lower=lower,
        unit_diagonal=unit_diagonal,
        method="bidiagonal",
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
    method,
    hybrid_split=None,
    merge_method=None,
    pe,
    mem,
    data_type,
    multiplication_method,
):
    """Build lower-oriented recurrences, transposing upper interfaces."""
    _validate_decomposition_arguments(N, pe)
    hybrid_split = _resolve_hybrid_split(N, method, hybrid_split)
    merge_method = _resolve_merge_method(method, merge_method)
    if not isinstance(lower, bool):
        raise TypeError("lower must be a bool")
    if not isinstance(unit_diagonal, bool):
        raise TypeError("unit_diagonal must be a bool")
    bidiagonal = method == "bidiagonal"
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
    matrix = [{} for _ in range(N)]
    for address, (i, j) in enumerate(inputs):
        value = a.input(i, j, mem, address=address, real_valued=False)
        row, col = (i, j) if lower else (j, i)
        matrix[row][col] = value
    one = a.constant(1)
    inverse = [[None] * (i + 1) for i in range(N)]
    for i in range(N):
        inverse[i][i] = one if unit_diagonal else _qr_reciprocal(a, matrix[i][i])
    if method in ("recursive", "hybrid"):
        _recursive_triangular_inverse(
            matrix,
            inverse,
            a,
            unit_diagonal=unit_diagonal,
            hybrid_split=hybrid_split,
            merge_method=merge_method,
        )
    elif bidiagonal:
        for i in range(1, N):
            factor = (
                -matrix[i][i - 1]
                if unit_diagonal
                else _qr_mac(a, None, inverse[i][i], matrix[i][i - 1], False)
            )
            for j in range(i):
                inverse[i][j] = _qr_mac(a, None, factor, inverse[i - 1][j])
    else:
        for i in range(1, N):
            for j in range(i):
                accumulator = None
                for k in range(j, i):
                    accumulator = _qr_mac(
                        a, accumulator, matrix[i][k], inverse[k][j], False
                    )
                inverse[i][j] = (
                    accumulator
                    if unit_diagonal
                    else _qr_mac(a, None, accumulator, inverse[i][i])
                )
    outputs = [
        a.output(
            i,
            j,
            inverse[i][j] if lower else inverse[j][i],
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


def _recursive_triangular_inverse(
    matrix, inverse, a, *, unit_diagonal, hybrid_split, merge_method
):
    """Invert the leading block recursively, then append any remaining rows."""

    def dot(left, right, i, j, indices):
        # Split long sums into a tree, retaining fused multiply-add pairs.
        if len(indices) > 2:
            mid = len(indices) // 2
            return _qr_addsub(
                a,
                dot(left, right, i, j, indices[:mid]),
                dot(left, right, i, j, indices[mid:]),
            )
        value = None
        for k in indices:
            # The diagonal term, if present, comes first in both products.
            if unit_diagonal and k == i:
                value = right[k][j]
            elif unit_diagonal and k == j:
                value = left[i][k]
            else:
                value = _qr_mac(a, value, left[i][k], right[k][j])
        return value

    def scale(value, index):
        # Reuse the reciprocal diagonal, including Cholesky's reciprocal roots.
        return (
            value if unit_diagonal else _qr_mac(a, None, value, inverse[index][index])
        )

    def invert(start, stop, depth):
        if stop - start == 1:
            return
        mid = (start + stop) // 2
        invert(start, mid, depth + 1)
        invert(mid, stop, depth + 1)
        method = merge_method[min(depth, len(merge_method) - 1)]
        if method == "D":
            # Z B = -D⁻¹ C. Each row is a right solve, from right to left.
            for i in range(mid, stop):
                for j in range(mid - 1, start - 1, -1):
                    acc = -dot(inverse, matrix, i, j, range(i, mid - 1, -1))
                    for k in range(mid - 1, j, -1):
                        acc = _qr_mac(a, acc, inverse[i][k], matrix[k][j], False)
                    inverse[i][j] = scale(acc, j)
            return

        # A and B share Y = C B⁻¹, independent of the trailing inverse.
        y = {
            i: {j: dot(matrix, inverse, i, j, range(j, mid)) for j in range(start, mid)}
            for i in range(mid, stop)
        }
        for i in range(mid, stop):
            for j in range(start, mid):
                if method == "A":
                    inverse[i][j] = -dot(inverse, y, i, j, range(i, mid - 1, -1))
                else:
                    # B: D Z = -Y. Each column is a forward solve.
                    acc = -y[i][j]
                    for k in range(mid, i):
                        acc = _qr_mac(a, acc, matrix[i][k], inverse[k][j], False)
                    inverse[i][j] = scale(acc, i)

    split = len(matrix) if hybrid_split is None else hybrid_split
    invert(0, split, 0)

    # Accumulate with negative signs from the start. Only the final scaling
    # needs the late-arriving reciprocal diagonal from Cholesky.
    for i in range(split, len(matrix)):
        for j in range(i):
            acc = (
                -matrix[i][j]
                if unit_diagonal
                else _qr_mac(a, None, matrix[i][j], inverse[j][j], False)
            )
            for k in range(j + 1, i):
                acc = _qr_mac(a, acc, matrix[i][k], inverse[k][j], False)
            inverse[i][j] = scale(acc, i)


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

    By default, :math:`V_{ij}=x_i^j`, so multiplying by :math:`V` evaluates
    a polynomial at the nodes :math:`x_i`. Column :math:`j` of :math:`V^{-1}`
    therefore contains the coefficients of the polynomial that is one at
    :math:`x_j` and zero at every other node:

    .. math::

        \sum_{i=0}^{N-1} (V^{-1})_{ij} t^i
        = \prod_{\substack{0 \le k < N \\ k \ne j}}
          \frac{t-x_k}{x_j-x_k}.

    Parameters
    ----------
    N : int
        Positive matrix dimension.
    name : str, optional
        Graph name. Defaults to ``"Vandermonde matrix-inversion"``.
    method : {"lagrange", "newton"}, default: "lagrange"
        ``"lagrange"`` forms :math:`p(t)=\prod_k(t-x_k)`, divides by
        :math:`t-x_j` using synthetic division and normalizes each quotient
        by its value at :math:`x_j`. This takes :math:`O(N^2)` operations.
        ``"newton"`` computes divided differences for each unit vector
        :math:`e_j` and converts the Newton basis to monomial coefficients
        in :math:`O(N^3)` operations overall.
    increasing : bool, default: True
        Use increasing powers. With ``False``, :math:`V_{ij}=x_i^{N-1-j}`,
        matching the default of ``numpy.vander``. This reverses the rows
        of :math:`V^{-1}` relative to the increasing-power convention.
    pe : {"addsub", "mads", None}, optional
        AddSub, multiply-add/subtract, or separate arithmetic operations.
    mem : bool, default: False
        Use MemoryRead/MemoryWrite with consecutive node input and row-major
        output addresses, starting at zero in the default unnamed memory.
    data_type : {"real", "complex", "split"}, default: "real"
        Node representation. Split interfaces store the real and imaginary
        parts of entry :math:`p` at :math:`2p` and :math:`2p+1`, respectively.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Complex multiplication implementation for split arithmetic.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        The :math:`N` inputs ``x[i]`` are the nodes in index order. The
        :math:`N^2` outputs ``res[i,j]`` give :math:`V^{-1}` in row-major order.

    Notes
    -----
    Nodes must be pairwise distinct. No runtime checks or pivoting are used.
    Vandermonde matrices can be severely ill-conditioned; polynomial expansion
    and synthetic division can introduce cancellation.
    """
    _validate_decomposition_arguments(N, pe)
    _validate_choice(method, "method", ("lagrange", "newton"))
    if not isinstance(increasing, bool):
        raise TypeError("increasing must be a bool")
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


def _qr_inverse_options(
    n, method, mode, upper_method=None, upper_hybrid_split=None, upper_merge_method=None
):
    """Validate QR recovery and resolve the explicit R inverse, if needed."""
    if mode not in ("eqs", "mult") and (
        method in _CHOLESKY_QR_METHODS or method in _GRAM_SCHMIDT_METHODS
    ):
        raise ValueError(f'{_QR_METHODS[method]} QR requires mode="eqs" or "mult"')
    return _factor_options(
        n,
        mode,
        "upper",
        upper_method,
        upper_hybrid_split,
        upper_merge_method,
        default="backward" if mode in ("mult", "implicitq") else None,
    )


def qr_matrix_inverse(
    N: int,
    name: str | None = None,
    *,
    structure: Literal["general", "symmetric", "hermitian"] = "hermitian",
    mode: Literal["eqs", "mult", "implicitq", "implicitq_eqs"] = "eqs",
    method: Literal[
        "householder",
        "givens",
        "tree_givens",
        "fast_givens",
        "cholesky",
        "cholesky2",
        "cgs",
        "cgs2",
        "mgs",
        "mgs2",
    ]
    | None = None,
    upper_method: _FactorMethod | None = None,
    upper_hybrid_split: int | None = None,
    upper_merge_method: str | None = None,
    pivoting: Literal["none", "index", "tournament"] = "none",
    pe: Literal["addsub", "mads", "givens"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Invert a nonsingular square matrix using QR decomposition.

    Factor :math:`AP=QR` with :math:`Q^H Q=I`, upper triangular :math:`R`
    and :math:`P=I` without pivoting. The modes below compute
    :math:`X=R^{-1}Q^H` before restoring the original order as
    :math:`A^{-1}=PX`. The matrix need not be positive definite.

    Parameters
    ----------
    N : int
        Positive dimension of the square input matrix.
    name : str, optional
        Graph name. Defaults to the method name followed by ``"QR matrix-inversion"``.
    structure : {"general", "symmetric", "hermitian"}, default: "hermitian"
        Use ``"general"`` for full row-major input and output without
        symmetry assumptions. The packed modes supply only the lower
        triangle. ``"hermitian"`` assumes :math:`A=A^H` with real diagonal;
        ``"symmetric"`` assumes :math:`A=A^T` and allows complex diagonals.
        For real matrices both packed modes are equivalent.
    mode : {"eqs", "mult", "implicitq", "implicitq_eqs"}, default: "eqs"
        ``"eqs"`` forms :math:`Q^H` and solves :math:`RX=Q^H` by back
        substitution. ``"mult"`` forms both factors of :math:`X=R^{-1}Q^H`
        explicitly and multiplies them.

        ``"implicitq"`` applies the stored reflections or rotations to
        :math:`R^{-1}` from the right in reverse factorization order.
        ``"implicitq_eqs"`` instead applies them from the left to each unit
        vector :math:`e_j` and solves :math:`R x_j=Q^H e_j` for column
        :math:`j` of :math:`X`. Neither implicit mode forms :math:`Q^H`.
        Unrolling all columns can give the same arithmetic as ``"eqs"``.
        With packed output, implicit updates can still require
        upper-triangular intermediate entries.
    method : {"householder", "givens", "tree_givens", "fast_givens", "cholesky", "cholesky2", "cgs", "cgs2", "mgs", "mgs2"}, optional
        Default to Householder reflections unless ``pe="givens"`` is selected.
        Sequential and tree Givens reuse the reciprocal of each final
        rotation norm. Fast Givens uses modified rotations; the diagonal
        scaling cancels between the two factors, so no square roots are needed.
        ``"cholesky"`` and ``"cholesky2"`` use one or two Cholesky QR passes
        and reuse the reciprocal diagonals. They require ``"eqs"`` or
        ``"mult"``, no pivoting and a positive-definite computed Gram matrix.
        Gram-Schmidt (``"cgs"``, ``"cgs2"``, ``"mgs"``, ``"mgs2"``) also
        requires ``"eqs"`` or ``"mult"`` but supports column pivoting.
        The two-pass variants reorthogonalize before normalization.
    upper_method : {"backward", "substitution", "recursive", "hybrid"}, optional
        Choose how to form :math:`R^{-1}` in ``"mult"`` and ``"implicitq"`` only.
        ``"backward"`` (default) grows the trailing inverse by rows.
        ``"substitution"`` grows the leading inverse by columns. ``"recursive"``
        and ``"hybrid"`` use the recurrences of :func:`triangular_matrix_inverse`
        on :math:`R^T`. All methods reuse the same diagonal reciprocals.
    upper_hybrid_split : int, optional
        Leading block size for hybrid inversion, from 1 to N inclusive.
        Defaults to ``max(1, N // 2)``; substitution completes the remaining columns.
    upper_merge_method : str, optional
        Recursive or hybrid merges on :math:`R^T`: A (default), B or D per
        level, starting at the root and repeating the last choice.
    pivoting : {"none", "index", "tournament"}, default: "none"
        Optional largest-norm column pivoting as in :func:`qr_decomposition`.
        Both pivoted modes restore the inverse row order before packing.
        No permutation outputs are added to the inverse.
    pe : {"addsub", "mads", "givens", None}, optional
        Use AddSub, multiply-add/subtract, or separate arithmetic operations.
        With ``"givens"``, use :class:`~b_asic.core_operations.GivensRotation`
        for factorization and implicit :math:`Q` updates, and separate arithmetic
        elsewhere. This option requires ``"givens"`` or ``"tree_givens"``.
    mem : bool, default: False
        Use MemoryRead/MemoryWrite interfaces in the default unnamed memory.
        Entry :math:`(i,j)` has address :math:`p=iN+j` for general matrices
        or :math:`p=i(i+1)/2+j` for packed matrices with :math:`i\ge j`.
        Without memory, Input/Output interfaces use the same order.
    data_type : {"real", "complex", "split"}, default: "real"
        Real, native complex or split real arithmetic. Split interfaces
        interleave real and imaginary parts at :math:`2p` and :math:`2p+1`.
        Only Hermitian matrices ignore diagonal imaginary inputs and
        return zero imaginary parts on the diagonal.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Split complex product implementation, matching the other inverses.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs ``A[i,j]`` and inverse outputs ``res[i,j]`` each contain
        :math:`N^2` row-major entries for ``structure="general"`` or
        :math:`N(N+1)/2` entries in packed lower-triangular row order otherwise.
    """
    method = _validate_qr_arguments(N, method, pe, pivoting)
    _validate_choice(structure, "structure", ("general", "symmetric", "hermitian"))
    _validate_choice(mode, "mode", ("eqs", "mult", "implicitq", "implicitq_eqs"))
    upper_options = _qr_inverse_options(
        N, method, mode, upper_method, upper_hybrid_split, upper_merge_method
    )
    arithmetic = _MatrixArithmetic(data_type, multiplication_method, pe)
    if name is None:
        name = f"{_QR_METHODS[method]} QR matrix-inversion"
    if structure == "general":
        matrix = _general_matrix_input(N, arithmetic, mem)
        inverse = _qr_inverse(
            matrix,
            arithmetic,
            method,
            mode,
            lower_only=False,
            pivoting=pivoting,
            upper_options=upper_options,
        )
        return _general_inverse_graph(inverse, arithmetic, mem, None, name)

    hermitian = structure == "hermitian"
    lower = [
        [
            arithmetic.input(i, j, mem, real_valued=hermitian and i == j)
            for j in range(i + 1)
        ]
        for i in range(N)
    ]
    if hermitian:
        matrix = [
            [arithmetic.matrix_entry(lower, i, j) for j in range(N)] for i in range(N)
        ]
    else:
        matrix = _complete_inverse_matrix(lower, arithmetic, structure)
    inverse = _qr_inverse(
        matrix, arithmetic, method, mode, pivoting=pivoting, upper_options=upper_options
    )

    return arithmetic.graph(
        [
            arithmetic.output(
                i,
                j,
                arithmetic.real_part(inverse[i][j])
                if hermitian and i == j
                else inverse[i][j],
                mem,
                real_valued=hermitian and i == j,
            )
            for i in range(N)
            for j in range(i + 1)
        ],
        name,
    )


def _qr_inverse(
    matrix,
    arithmetic,
    method,
    mode,
    *,
    lower_only=True,
    pivoting="none",
    upper_options=None,
):
    """Invert matrix sources, optionally retaining the full inverse."""
    N = len(matrix)
    R, QH, transformations, pivot_inverses, routes = _qr_factorization(
        matrix,
        arithmetic,
        method,
        form_q=mode in ("eqs", "mult"),
        for_inverse=True,
        pivoting=pivoting,
    )
    # Before applying P, even a packed inverse can need any row of R^-1 Q^H.
    lower_only = lower_only and not routes
    # Ordinary and tree Givens supply all but the last pivot inverse.
    for i in range(len(pivot_inverses), N):
        pivot = R[i][i]
        if arithmetic.data_type == "real":
            inverse_pivot = arithmetic.reciprocal(pivot, real_valued=True)
        elif method == "fast_givens":
            # Scale by the largest component to keep complex inversion root-free.
            scale = _fast_scale([pivot], arithmetic)
            scaled = _qr_mac(arithmetic, None, pivot, scale)
            inverse_pivot = _qr_mac(
                arithmetic, None, _qr_reciprocal(arithmetic, scaled), scale
            )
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
        triangular_inverse = _factor_inverse(
            R, arithmetic, upper_options, reciprocals=pivot_inverses
        )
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

    # AP = QR implies A^-1 = P R^-1 Q^H. Undo all column permutations
    # as row permutations, including exchanges between tournament losers.
    for k in reversed(range(len(routes))):
        inverse[k:] = routes[k].apply(inverse[k:], arithmetic, reverse=True)
    return inverse


def _qr_apply_left(vector, transformations, arithmetic, method):
    """Apply :math:`Q^H` to one right-hand side without forming :math:`Q`."""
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
                    arithmetic.conjugate(value, lazy=True),
                    result[k + offset],
                )
            scale = _qr_mac(arithmetic, None, beta, projection)
            for offset, value in enumerate(reflector):
                result[k + offset] = _qr_mac(
                    arithmetic, result[k + offset], value, scale, False
                )
        else:
            k, i, *coefficients = transformation
            rotate = _fast_rotate if method == "fast_givens" else _qr_rotate
            result[k], result[i] = rotate(
                arithmetic, result[k], result[i], *coefficients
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


_SCALAR_INVERSE_MODES = ("eqs", "mult", "recursive", "hybrid")


def _validate_factorization_inverse(N, mode, pe, *, modes=("eqs", "mult")):
    _validate_decomposition_arguments(N, pe)
    _validate_choice(mode, "mode", modes)


def ldlt_matrix_inverse(
    N: int,
    name: str | None = None,
    *,
    mode: Literal["eqs", "mult", "recursive", "hybrid"] = "eqs",
    hybrid_split: int | None = None,
    merge_method: str | None = None,
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Generate an SFG for inversion by unpivoted LDLT factorization.

    Factor :math:`A=LDL^H` with unit lower triangular :math:`L` and real
    diagonal :math:`D`. Each pivot :math:`D_{ii}` must be nonzero but may
    be negative. The inverse is :math:`X=(L^{-1})^H D^{-1} L^{-1}`.

    Parameters
    ----------
    N : int
        Dimension of the square input matrix.
    name : str, optional
        Graph name. Defaults to ``"LDLT matrix-inversion"``.
    mode : {"eqs", "mult", "recursive", "hybrid"}, default: "eqs"
        ``"eqs"`` computes the lower triangle of :math:`X` by working
        backwards from :math:`XL=(L^{-1})^H D^{-1}`. The right-hand side
        is upper triangular with diagonal :math:`D_{ii}^{-1}`, so no
        explicit :math:`L^{-1}` is needed. ``"mult"`` forms :math:`L^{-1}`
        by substitution and evaluates the inverse product directly.
        ``"recursive"`` uses the same product but inverts the unit triangular
        factor by recursively merging independent diagonal blocks. Only
        the pivots of :math:`D` require reciprocals. ``"hybrid"`` inverts
        a leading block of :math:`L` recursively and uses substitution
        for the remaining rows before forming the same product.
    hybrid_split : int, optional
        Leading block size for ``"hybrid"`` only, from 1 to N inclusive.
        Defaults to ``max(1, N // 2)``.
    merge_method : str, optional
        Recursive merges for ``"recursive"`` and ``"hybrid"``, as in
        :func:`triangular_matrix_inverse`: A (default) uses two products,
        B a product and a left solve, D a product and a right solve.
        For example, ``"BA"`` selects B at the root and A at all deeper levels.
    pe : {"addsub", "mads", None}, optional
        Processing element to use. None means separate Addition and Subtraction.
    mem : bool, default: False
        Use :class:`~b_asic.special_operations.MemoryRead` and
        :class:`~b_asic.special_operations.MemoryWrite` instead of
        :class:`~b_asic.special_operations.Input` and
        :class:`~b_asic.special_operations.Output`. Input and inverse entries
        use packed lower-triangular row order in the default unnamed memory:
        entry :math:`(i,j)` has address :math:`i(i+1)/2+j` for :math:`i\ge j`.
        Each matrix occupies :math:`\frac{N(N+1)}{2}` locations.
    data_type : {"real", "complex", "split"}, default: "real"
        Generate scalar real arithmetic for symmetric matrices, native complex
        arithmetic for Hermitian matrices, or real arithmetic with separate
        real and imaginary components for Hermitian matrices. Split interfaces
        are ordered ``real0, imag0, real1, imag1, ...``. Diagonal imaginary inputs
        are unused and diagonal imaginary outputs are zero. With ``mem=True``,
        the real and imaginary parts of packed entry :math:`p` use addresses
        :math:`2p` and :math:`2p+1` in the same memory.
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
        Inputs ``A[i,j]`` and inverse outputs ``res[i,j]`` each contain
        :math:`N(N+1)/2` entries in packed lower-triangular row order,
        including the diagonal.
    """
    _validate_factorization_inverse(N, mode, pe, modes=_SCALAR_INVERSE_MODES)
    hybrid_split = _resolve_hybrid_split(N, mode, hybrid_split)
    merge_method = _resolve_merge_method(mode, merge_method)
    arithmetic = _MatrixArithmetic(data_type, multiplication_method, pe)
    if name is None:
        name = "LDLT matrix-inversion"

    A = [[None for _ in range(N)] for _ in range(N)]
    for i in range(N):
        for j in range(i + 1):
            A[i][j] = arithmetic.input(i, j, mem)
    res = _ldlt_inverse(
        A, arithmetic, mode, hybrid_split=hybrid_split, merge_method=merge_method
    )
    return arithmetic.graph(
        [
            arithmetic.output(i, j, res[i][j], mem)
            for i in range(N)
            for j in range(i + 1)
        ],
        name,
    )


def _ldlt_inverse(
    A, arithmetic, mode, *, hermitian=True, hybrid_split=None, merge_method="A"
):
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
        if mode in ("recursive", "hybrid"):
            _recursive_triangular_inverse(
                L,
                L_inv,
                arithmetic,
                unit_diagonal=True,
                hybrid_split=hybrid_split,
                merge_method=merge_method,
            )
            return L_inv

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

    if mode == "eqs":
        return ldl_eqs(L, D_inv)
    return ldl_matmul(ldl_l_inv(L), D_inv)


def cholesky_matrix_inverse(
    N: int,
    name: str | None = None,
    *,
    mode: Literal["eqs", "mult", "recursive", "hybrid"] = "eqs",
    hybrid_split: int | None = None,
    merge_method: str | None = None,
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Generate an SFG for inversion by Cholesky factorization.

    For a positive definite symmetric or Hermitian matrix :math:`A`,
    factor :math:`A=LL^H` with lower triangular :math:`L` and positive
    real diagonal. The inverse is :math:`X=(L^{-1})^H L^{-1}`.

    Parameters
    ----------
    N : int
        Dimension of the square input matrix.
    name : str, optional
        Graph name. Defaults to ``"Cholesky matrix-inversion"``.
    mode : {"eqs", "mult", "recursive", "hybrid"}, default: "eqs"
        ``"eqs"`` uses the lower triangle of :math:`XL=(L^{-1})^H` to
        compute :math:`X` by backward substitution. Only the diagonal of
        :math:`L^{-1}` is needed. ``"mult"`` forms :math:`L^{-1}` and
        multiplies it on the left by its conjugate transpose.
        ``"recursive"`` uses the same product but forms :math:`L^{-1}` by
        recursively merging independent diagonal blocks, reusing the
        reciprocal square roots from the factorization. ``"hybrid"`` inverts
        a leading block of :math:`L` recursively and uses substitution
        for the remaining rows before forming the same product.
    hybrid_split : int, optional
        Leading block size for ``"hybrid"`` only, from 1 to N inclusive.
        Defaults to ``max(1, N // 2)``.
    merge_method : str, optional
        Recursive merges for ``"recursive"`` and ``"hybrid"``, as in
        :func:`triangular_matrix_inverse`: A (default) uses two products,
        B a product and a left solve, D a product and a right solve.
        For example, ``"BA"`` selects B at the root and A at all deeper levels.
    pe : {"addsub", "mads", None}, optional
        Processing element to use. None means separate Addition and Subtraction.
    mem : bool, default: False
        Use :class:`~b_asic.special_operations.MemoryRead` and
        :class:`~b_asic.special_operations.MemoryWrite` instead of
        :class:`~b_asic.special_operations.Input` and
        :class:`~b_asic.special_operations.Output`. Input and inverse entries
        use packed lower-triangular row order in the default unnamed memory:
        entry :math:`(i,j)` has address :math:`i(i+1)/2+j` for :math:`i\ge j`.
        Each matrix occupies :math:`\frac{N(N+1)}{2}` locations.
    data_type : {"real", "complex", "split"}, default: "real"
        Generate scalar real arithmetic for symmetric matrices, native complex
        arithmetic for Hermitian matrices, or real arithmetic with separate
        real and imaginary components for Hermitian matrices. Split interfaces
        are ordered ``real0, imag0, real1, imag1, ...``. Diagonal imaginary inputs
        are unused and diagonal imaginary outputs are zero. With ``mem=True``,
        the real and imaginary parts of packed entry :math:`p` use addresses
        :math:`2p` and :math:`2p+1` in the same memory.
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
        Inputs ``A[i,j]`` and inverse outputs ``res[i,j]`` each contain
        :math:`N(N+1)/2` entries in packed lower-triangular row order,
        including the diagonal.
    """
    _validate_factorization_inverse(N, mode, pe, modes=_SCALAR_INVERSE_MODES)
    hybrid_split = _resolve_hybrid_split(N, mode, hybrid_split)
    merge_method = _resolve_merge_method(mode, merge_method)
    arithmetic = _MatrixArithmetic(data_type, multiplication_method, pe)
    if name is None:
        name = "Cholesky matrix-inversion"

    A = [[None for _ in range(N)] for _ in range(N)]
    for i in range(N):
        for j in range(i + 1):
            A[i][j] = arithmetic.input(i, j, mem)
    res = _cholesky_inverse(
        A, arithmetic, mode, hybrid_split=hybrid_split, merge_method=merge_method
    )
    return arithmetic.graph(
        [
            arithmetic.output(i, j, res[i][j], mem)
            for i in range(N)
            for j in range(i + 1)
        ],
        name,
    )


def _cholesky_inverse(A, arithmetic, mode, *, hybrid_split=None, merge_method="A"):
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

    if mode == "eqs":
        return chol_eqs(L, L_inv_diag)
    if mode in ("recursive", "hybrid"):
        L_inv = L_inv_diag
        _recursive_triangular_inverse(
            L,
            L_inv,
            arithmetic,
            unit_diagonal=False,
            hybrid_split=hybrid_split,
            merge_method=merge_method,
        )
    else:
        L_inv = chol_l_inv(L, L_inv_diag)
    return chol_matmul(L_inv)


def block_ldlt_matrix_inverse(
    N: int,
    name: str | None = None,
    *,
    mode: Literal["eqs", "mult"] = "eqs",
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Generate an SFG for inversion by block LDLT factorization.

    Factor :math:`A=LDL^H` with unit block lower triangular :math:`L` and
    block diagonal :math:`D`. Each :math:`2 \times 2` pivot block
    :math:`D_{jj}` is inverted analytically. It must be nonsingular, but
    its first diagonal entry may be zero, unlike a scalar LDLT pivot.

    Parameters
    ----------
    N : int
        Even dimension of the square input matrix.
    name : str, optional
        Graph name. Defaults to ``"Block LDLT matrix-inversion"``.
    mode : {"eqs", "mult"}, default: "eqs"
        ``"eqs"`` computes the lower blocks of :math:`X=A^{-1}` from
        :math:`XL=(L^{-1})^H D^{-1}` by backward block substitution.
        ``"mult"`` forms the block inverse of :math:`L` and evaluates
        :math:`X=(L^{-1})^H D^{-1} L^{-1}`.
    pe : {"addsub", "mads", None}, optional
        Processing element to use. None means separate Addition and Subtraction.
    mem : bool, default: False
        Use :class:`~b_asic.special_operations.MemoryRead` and
        :class:`~b_asic.special_operations.MemoryWrite` instead of
        :class:`~b_asic.special_operations.Input` and
        :class:`~b_asic.special_operations.Output`. Input and inverse entries
        use packed lower-triangular row order in the default unnamed memory:
        entry :math:`(i,j)` has address :math:`i(i+1)/2+j` for :math:`i\ge j`.
        Each matrix occupies :math:`\frac{N(N+1)}{2}` locations.
    data_type : {"real", "complex", "split"}, default: "real"
        Generate scalar real arithmetic for symmetric matrices, native complex
        arithmetic for Hermitian matrices, or real arithmetic with separate
        real and imaginary components for Hermitian matrices. Split interfaces
        are ordered ``real0, imag0, real1, imag1, ...``. Diagonal imaginary inputs
        are unused and diagonal imaginary outputs are zero. With ``mem=True``,
        the real and imaginary parts of packed entry :math:`p` use addresses
        :math:`2p` and :math:`2p+1` in the same memory.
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
        Inputs ``A[i,j]`` and inverse outputs ``res[i,j]`` each contain
        :math:`N(N+1)/2` entries in packed lower-triangular row order,
        including the diagonal.
    """
    _validate_factorization_inverse(N, mode, pe)
    arithmetic = _MatrixArithmetic(data_type, multiplication_method, pe)
    BLOCK_SIZE = 2
    if N % BLOCK_SIZE != 0:
        raise ValueError("Block size needs to be a positive divisor of N.")

    if name is None:
        name = "Block LDLT matrix-inversion"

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
    *,
    mode: Literal["eqs", "mult"] = "eqs",
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Generate an SFG for inversion by block Cholesky factorization.

    Factor the positive definite matrix :math:`A=LL^H` in :math:`2 \times 2`
    blocks. At step :math:`j`, the graph computes the inverse of the
    triangular factor :math:`L_{jj}` satisfying

    .. math::

        L_{jj} L_{jj}^H = A_{jj} - \sum_{k<j} L_{jk} L_{jk}^H.

    It reuses :math:`L_{jj}^{-1}` to compute the blocks below it.

    Parameters
    ----------
    N : int
        Even dimension of the square input matrix.
    name : str, optional
        Graph name. Defaults to ``"Block Cholesky matrix-inversion"``.
    mode : {"eqs", "mult"}, default: "eqs"
        ``"eqs"`` computes the lower blocks of :math:`X=A^{-1}` from
        :math:`XL=(L^{-1})^H` by backward block substitution. ``"mult"``
        forms :math:`L^{-1}` block by block and computes
        :math:`X=(L^{-1})^H L^{-1}`.
    pe : {"addsub", "mads", None}, default: None
        Processing element to use.
    mem : bool, default: False
        Use :class:`~b_asic.special_operations.MemoryRead` and
        :class:`~b_asic.special_operations.MemoryWrite` instead of
        :class:`~b_asic.special_operations.Input` and
        :class:`~b_asic.special_operations.Output`. Input and inverse entries
        use packed lower-triangular row order in the default unnamed memory:
        entry :math:`(i,j)` has address :math:`i(i+1)/2+j` for :math:`i\ge j`.
        Each matrix occupies :math:`\frac{N(N+1)}{2}` locations.
    data_type : {"real", "complex", "split"}, default: "real"
        Generate scalar real arithmetic for symmetric matrices, native complex
        arithmetic for Hermitian matrices, or real arithmetic with separate
        real and imaginary components for Hermitian matrices. Split interfaces
        are ordered ``real0, imag0, real1, imag1, ...``. Diagonal imaginary inputs
        are unused and diagonal imaginary outputs are zero. With ``mem=True``,
        the real and imaginary parts of packed entry :math:`p` use addresses
        :math:`2p` and :math:`2p+1` in the same memory.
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
        Inputs ``A[i,j]`` and inverse outputs ``res[i,j]`` each contain
        :math:`N(N+1)/2` entries in packed lower-triangular row order,
        including the diagonal.
    """
    _validate_factorization_inverse(N, mode, pe)
    arithmetic = _MatrixArithmetic(data_type, multiplication_method, pe)
    BLOCK_SIZE = 2
    if N % BLOCK_SIZE != 0:
        raise ValueError("Block size needs to be a positive divisor of N.")

    if name is None:
        name = "Block Cholesky matrix-inversion"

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
    *,
    mode: Literal["eqs", "mult"] = "eqs",
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Generate an SFG for inversion by tiled LDLT factorization.

    The graph factors :math:`A=LDL^H` in :math:`2 \times 2` tiles.
    Unlike :func:`block_ldlt_matrix_inverse`, it factors each diagonal
    tile using two nonzero scalar pivots. Thus :math:`D` is diagonal,
    not just block diagonal. After factoring tile :math:`k`, the graph
    updates each remaining lower-triangular tile by

    .. math::

        A_{ij} \gets A_{ij} - L_{ik} D_{kk} L_{jk}^H, \qquad i \ge j > k.

    Parameters
    ----------
    N : int
        Even dimension of the square input matrix.
    name : str, optional
        Graph name. Defaults to ``"Tile LDLT matrix-inversion"``.
    mode : {"eqs", "mult"}, default: "eqs"
        ``"eqs"`` computes :math:`X=A^{-1}` by backward substitution,
        reusing the inverses of the diagonal tiles of :math:`L`.
        ``"mult"`` completes :math:`L^{-1}` and evaluates
        :math:`X=(L^{-1})^H D^{-1} L^{-1}`.
    pe : {"addsub", "mads", None}, default: None
        Processing element to use.
    mem : bool, default: False
        Use :class:`~b_asic.special_operations.MemoryRead` and
        :class:`~b_asic.special_operations.MemoryWrite` instead of
        :class:`~b_asic.special_operations.Input` and
        :class:`~b_asic.special_operations.Output`. Input and inverse entries
        use packed lower-triangular row order in the default unnamed memory:
        entry :math:`(i,j)` has address :math:`i(i+1)/2+j` for :math:`i\ge j`.
        Each matrix occupies :math:`\frac{N(N+1)}{2}` locations.
    data_type : {"real", "complex", "split"}, default: "real"
        Generate scalar real arithmetic for symmetric matrices, native complex
        arithmetic for Hermitian matrices, or real arithmetic with separate
        real and imaginary components for Hermitian matrices. Split interfaces
        are ordered ``real0, imag0, real1, imag1, ...``. Diagonal imaginary inputs
        are unused and diagonal imaginary outputs are zero. With ``mem=True``,
        the real and imaginary parts of packed entry :math:`p` use addresses
        :math:`2p` and :math:`2p+1` in the same memory.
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
        Inputs ``A[i,j]`` and inverse outputs ``res[i,j]`` each contain
        :math:`N(N+1)/2` entries in packed lower-triangular row order,
        including the diagonal.
    """
    _validate_factorization_inverse(N, mode, pe)
    arithmetic = _MatrixArithmetic(data_type, multiplication_method, pe)
    TILE_SIZE = 2
    if N % TILE_SIZE != 0:
        raise ValueError("Tile size needs to be a positive divisor of N.")

    if name is None:
        name = "Tile LDLT matrix-inversion"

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
        override the generator's ``leaf_options``. QR accepts ``method``,
        ``pivoting``, ``mode`` and the three ``upper_*`` options as in
        :func:`qr_matrix_inverse`, with the hybrid split relative to the leaf.
        LDLT and Cholesky accept ``mode`` ("eqs", "mult",
        "recursive" or "hybrid"), ``merge_method`` for recursive or hybrid
        inversion and, in hybrid mode, ``hybrid_split`` relative to the leaf
        size. Analytical leaves accept no options and have size at most 2.
    """

    size: int
    method: Literal["analytical", "ldlt", "cholesky", "qr"] | None = None
    options: Mapping[str, str | int] | None = None


type _SchurPartition = int | Leaf | tuple[_SchurPartition, _SchurPartition] | list[int]


def _qr_leaf_options(size, options):
    """Resolve the triangular inversion relative to this QR leaf."""
    return _qr_inverse_options(
        size,
        options["method"],
        options["mode"],
        options.get("upper_method"),
        options.get("upper_hybrid_split"),
        options.get("upper_merge_method"),
    )


def _schur_partition(
    N, partition, block_size, leaf_method, leaf_options, structure, data_type
):
    """Resolve every partition and leaf option before creating operations."""
    methods = ("analytical", "ldlt", "cholesky", "qr")
    _validate_choice(leaf_method, "leaf_method", methods)
    _positive_int(block_size, "block_size")

    def options_for(method, options, size):
        if options is not None and not isinstance(options, Mapping):
            raise TypeError("leaf options must be a mapping")
        options = dict(options or {})
        allowed = (
            {
                "mode",
                "method",
                "pivoting",
                "upper_method",
                "upper_hybrid_split",
                "upper_merge_method",
            }
            if method == "qr"
            else {"mode", "hybrid_split", "merge_method"}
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
                else _SCALAR_INVERSE_MODES
            )
            _validate_choice(options["mode"], f"{method} leaf mode", modes)
        if method == "qr":
            options.setdefault("method", "householder")
            options.setdefault("pivoting", "none")
            _validate_qr_method(
                options["method"], options["pivoting"], prefix="QR leaf "
            )
            _qr_leaf_options(size, options)
        elif method in ("ldlt", "cholesky"):
            if "merge_method" in options:
                options["merge_method"] = _resolve_merge_method(
                    options["mode"], options["merge_method"]
                )
            split = _resolve_hybrid_split(
                size, options["mode"], options.get("hybrid_split")
            )
            if split is not None:
                options["hybrid_split"] = split
        return options

    # Validate global options even when every explicit leaf overrides them.
    options_for(leaf_method, leaf_options, N)

    def resolve_leaf(leaf):
        _positive_int(leaf.size, "Leaf size")
        method = leaf_method if leaf.method is None else leaf.method
        _validate_choice(method, "method", methods)
        if leaf.options is not None and not isinstance(leaf.options, Mapping):
            raise TypeError("leaf options must be a mapping")
        options = dict(leaf_options or {}) if leaf.method is None else {}
        options.update(leaf.options or {})
        options = options_for(method, options, leaf.size)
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
            if not plan:
                raise ValueError("A partition list must not be empty")
            for size in plan:
                _positive_int(size, "Partition size")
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
    leaf_options: Mapping[str, str | int] | None = None,
    structure: Literal["general", "symmetric", "hermitian"] = "hermitian",
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Generate a recursively partitioned Schur-complement matrix inverse.

    At each partition, invert the leading block :math:`A` and then its
    Schur complement :math:`S=D-CA^{-1}B`. With :math:`X=CA^{-1}` and
    :math:`Y=A^{-1}B`, the inverse is

    .. math::

        \begin{bmatrix} A & B \\ C & D \end{bmatrix}^{-1}
        = \begin{bmatrix}
            A^{-1}+YS^{-1}X & -YS^{-1} \\
            -S^{-1}X & S^{-1}
          \end{bmatrix}.

    For symmetric or Hermitian inputs, :math:`Y=X^T` or :math:`Y=X^H`,
    respectively, so the graph can reuse :math:`X`. Partitions are fixed
    at graph generation. Both :math:`A` and :math:`S` must be nonsingular
    at every recursion level.
    Pivoting inside QR leaves does not change the block partition.
    Positive definite Hermitian matrices satisfy
    these conditions for every contiguous principal partition. Cholesky leaves
    additionally require positive definiteness; LDLT leaves require nonzero
    scalar pivots. Scalar inversion and normalization use Reciprocals and
    ReciprocalSquareRoots rather than divisions and square roots.

    Parameters
    ----------
    N : int
        Positive square matrix dimension.
    name : str, optional
        Graph name. Defaults to ``"Schur matrix-inversion"``.
    partition : {"balanced", "top", "bot"}, int, Leaf, list, or tuple
        "balanced" recursively halves blocks until their sizes are at most
        ``block_size``. "top" repeatedly splits off a leading block of that
        size; "bot" repeatedly leaves a trailing block of that size.
        A list gives exact leaf sizes, eliminated left to right, e.g.
        ``[2, 3, 3]`` means ``(2, (3, 3))``. Nested pairs specify the complete
        recursion tree. In each pair, the left child inverts :math:`A` and
        the right child inverts :math:`S`, not the original :math:`D`.
        Integers denote terminal blocks; :class:`Leaf` also lets you
        override their method and options. Explicit leaf sizes must sum to
        :math:`N`. A single integer or :class:`Leaf` selects an unpartitioned
        inverse. All blocks use contiguous indices.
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
        Mathematical assumption, independent of ``data_type``. General matrices
        use full row-major interfaces. Symmetric and Hermitian matrices use
        packed lower-triangular row order. Symmetric matrices use transpose
        symmetry, including complex diagonals; Hermitian matrices use conjugate
        transpose symmetry and real diagonals. Values are not checked at runtime.
    pe : {"addsub", "mads", None}, optional
        AddSub, multiply-add/subtract, or separate arithmetic operations.
    mem : bool, default: False
        Use MemoryRead/MemoryWrite in the default unnamed memory. Addresses
        follow the interface order: :math:`p=iN+j` for general matrices and
        :math:`p=i(i+1)/2+j` for packed matrices. Input and output use the
        same layout.
    data_type : {"real", "complex", "split"}, default: "real"
        Native real, native complex, or split real arithmetic. Split interfaces
        interleave real and imaginary parts at :math:`2p` and :math:`2p+1`.
        Only Hermitian (and real) diagonals ignore imaginary inputs and output zero.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Split complex product implementation, matching the other generators.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs ``A[i,j]`` and inverse outputs ``res[i,j]`` each contain
        :math:`N^2` row-major entries for ``structure="general"`` or
        :math:`N(N+1)/2` entries in packed lower-triangular row order otherwise.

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
    _validate_decomposition_arguments(N, pe)
    _validate_choice(structure, "structure", ("general", "symmetric", "hermitian"))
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
    *,
    mode: Literal["top", "bot", "mid"] = "mid",
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Generate an SFG for recursive block inversion with analytical leaves.

    As in :func:`schur_matrix_inverse`, each step inverts the leading
    block and its Schur complement. Recursion stops at a scalar reciprocal
    or the following :math:`2 \times 2` inverse for real :math:`a,d`:

    .. math::

        \begin{bmatrix} a & \bar b \\ b & d \end{bmatrix}^{-1}
        = \frac{1}{ad-|b|^2}
          \begin{bmatrix} d & -\bar b \\ -b & a \end{bmatrix}.

    Every selected pivot must be nonsingular. No pivoting is performed.

    Parameters
    ----------
    N : int
        Dimension of the square input matrix.
    name : str, optional
        Graph name. Defaults to ``"Analytical block matrix-inversion"``.
    mode : {"top", "bot", "mid"}, default: "mid"
        For a current block of order :math:`K>2`, ``"top"`` selects a
        leading block of order :math:`2`, ``"bot"`` one of order :math:`K-2`,
        and ``"mid"`` one of order :math:`\lfloor K/2 \rfloor`.
    pe : {"addsub", "mads", None}, default: None
        Processing element to use.
    mem : bool, default: False
        Use :class:`~b_asic.special_operations.MemoryRead` and
        :class:`~b_asic.special_operations.MemoryWrite` instead of
        :class:`~b_asic.special_operations.Input` and
        :class:`~b_asic.special_operations.Output`. Input and inverse entries
        use packed lower-triangular row order in the default unnamed memory:
        entry :math:`(i,j)` has address :math:`i(i+1)/2+j` for :math:`i\ge j`.
        Each matrix occupies :math:`\frac{N(N+1)}{2}` locations.
    data_type : {"real", "complex", "split"}, default: "real"
        Generate scalar real arithmetic for symmetric matrices, native complex
        arithmetic for Hermitian matrices, or real arithmetic with separate
        real and imaginary components for Hermitian matrices. Split interfaces
        are ordered ``real0, imag0, real1, imag1, ...``. Diagonal imaginary inputs
        are unused and diagonal imaginary outputs are zero. With ``mem=True``,
        the real and imaginary parts of packed entry :math:`p` use addresses
        :math:`2p` and :math:`2p+1` in the same memory.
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
        Inputs ``A[i,j]`` and inverse outputs ``res[i,j]`` each contain
        :math:`N(N+1)/2` entries in packed lower-triangular row order,
        including the diagonal.
    """
    _validate_decomposition_arguments(N, pe)
    arithmetic = _MatrixArithmetic(data_type, multiplication_method, pe)
    if name is None:
        name = "Analytical block matrix-inversion"

    _validate_choice(mode, "mode", ("top", "bot", "mid"))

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
