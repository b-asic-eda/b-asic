r"""
Signal flow graph generators for matrix decompositions.

Cholesky, LDLT and Jacobi accept packed lower-triangular inputs for symmetric (real)
or Hermitian (complex/split) matrices, like the matrix inverse generators.
QR accepts every entry of a general real or complex square matrix in row-major order.
Jacobi uses real arithmetic for both real and split Hermitian matrices.

With memory interfaces, each output factor uses its own named memory, starting
at address zero. Split components occupy consecutive real/imaginary addresses.
"""

import math
from numbers import Real
from typing import Literal

from b_asic.comparison_operations import GreaterThanOrEqual, Select
from b_asic.core_operations import Absolute, Constant, CopySign, Hypot, Reciprocal
from b_asic.sfg import SFG
from b_asic.sfg_generators._matrix_arithmetic import _MatrixArithmetic


def cholesky_decomposition(
    N: int,
    name: str | None = None,
    *,
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Generate a Cholesky factorization :math:`A=LL^H`.

    Parameters
    ----------
    N : int
        Positive matrix dimension. Input must be positive definite.
    name : str, optional
        Graph name. Defaults to "Cholesky decomposition".
    pe : {"addsub", "mads", None}, optional
        Select AddSub, multiply-add/subtract, or separate arithmetic operations.
    mem : bool, default: False
        Use MemoryRead/MemoryWrite rather than Input/Output interfaces. Input
        uses the default unnamed memory; output uses memory "L". Both use
        packed lower-triangular row order, with address ``i*(i+1)//2+j``.
    data_type : {"real", "complex", "split"}, default: "real"
        Symmetric real, Hermitian complex, or Hermitian split real arithmetic.
        Split interfaces interleave real/imaginary components for every entry,
        including diagonals. Diagonal imaginary inputs are ignored and outputs
        are zero. Split memory addresses are twice the packed address for the
        real part and the next address for the imaginary part.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Split complex product implementation, matching the inverse generators.

    Returns
    -------
    SFG
        Outputs the lower triangle of L in packed row order, including its
        positive real diagonal. Output names are ``L[i,j]`` (with ``_real`` and
        ``_imag`` suffixes for split arithmetic).
    """
    _validate_decomposition_arguments(N, pe)
    arithmetic = _MatrixArithmetic(data_type, multiplication_method, pe)
    matrix = [[arithmetic.input(i, j, mem) for j in range(i + 1)] for i in range(N)]
    L, _ = _cholesky_decomposition(matrix, arithmetic, diagonal=True)
    return arithmetic.graph(
        [
            arithmetic.output(i, j, L[i][j], mem, name=f"L[{i},{j}]", memory_name="L")
            for i in range(N)
            for j in range(i + 1)
        ],
        "Cholesky decomposition" if name is None else name,
    )


def ldlt_decomposition(
    N: int,
    name: str | None = None,
    *,
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Generate an unpivoted LDLT factorization :math:`A=LDL^H`.

    Parameters
    ----------
    N : int
        Positive matrix dimension. All leading principal minors must be
        nonzero; no pivoting is performed. Positive definite inputs satisfy
        this condition, but indefinite matrices can also be factorized.
    name : str, optional
        Graph name. Defaults to "LDLT decomposition".
    pe : {"addsub", "mads", None}, optional
        Select AddSub, multiply-add/subtract, or separate arithmetic operations.
    mem : bool, default: False
        Use MemoryRead/MemoryWrite interfaces. Input uses the default unnamed
        memory in packed lower-triangular row order, address ``i*(i+1)//2+j``.
        Factors use separate memories "L" (same packed layout) and "D"
        (diagonal entries at addresses ``0, ..., N-1``).
    data_type : {"real", "complex", "split"}, default: "real"
        Symmetric real, Hermitian complex, or Hermitian split real arithmetic.
        Split interfaces interleave real/imaginary components for every entry,
        including diagonals of L and D. Diagonal imaginary inputs are ignored
        and outputs are zero. Real/imaginary memory addresses are twice the
        entry address and twice the entry address plus one, respectively.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Split complex product implementation, matching the inverse generators.

    Returns
    -------
    SFG
        Outputs all of L's lower triangle in packed row order (including unit
        diagonal), followed by D's real diagonal. Names are ``L[i,j]`` and
        ``D[i]``, with ``_real``/``_imag`` suffixes for split arithmetic.
    """
    _validate_decomposition_arguments(N, pe)
    arithmetic = _MatrixArithmetic(data_type, multiplication_method, pe)
    matrix = [[arithmetic.input(i, j, mem) for j in range(i + 1)] for i in range(N)]
    L, D, _ = _ldlt_decomposition(matrix, arithmetic)
    outputs = [
        arithmetic.output(
            i,
            j,
            arithmetic.constant(1) if i == j else L[i][j],
            mem,
            name=f"L[{i},{j}]",
            memory_name="L",
        )
        for i in range(N)
        for j in range(i + 1)
    ]
    outputs.extend(
        arithmetic.output(i, i, D[i], mem, name=f"D[{i}]", address=i, memory_name="D")
        for i in range(N)
    )
    return arithmetic.graph(outputs, "LDLT decomposition" if name is None else name)


def qr_decomposition(
    N: int,
    name: str | None = None,
    *,
    method: Literal["householder", "givens"] = "householder",
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Generate a QR factorization :math:`A=QR` of a general square matrix.

    Parameters
    ----------
    N : int
        Positive matrix dimension. Rank-deficient inputs are supported.
    name : str, optional
        Graph name. Defaults to "Householder QR decomposition" or
        "Givens QR decomposition".
    method : {"householder", "givens"}, default: "householder"
        Use Householder reflections or Givens rotations, as in QR inversion.
    pe : {"addsub", "mads", None}, optional
        Select AddSub, multiply-add/subtract, or separate arithmetic operations.
    mem : bool, default: False
        Use MemoryRead/MemoryWrite interfaces. Matrices use named memories
        "A", "Q", and "R", each starting at zero. A and Q occupy N*N entries
        in row-major order, address ``i*N+j``. R occupies N*(N+1)//2 entries
        in packed upper-triangular row order, address
        ``i*(2*N-i+1)//2+j-i`` for ``i <= j``.
    data_type : {"real", "complex", "split"}, default: "real"
        Real arithmetic, native complex arithmetic, or separate real/imaginary
        arithmetic. Complex Q is unitary. Split interfaces interleave real and
        imaginary parts of every entry, including diagonals of A, Q, and R.
        Split memory addresses are twice the entry address and the next address.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Split complex product implementation, matching the inverse generators.

    Returns
    -------
    SFG
        N*N row-major inputs ``A[i,j]``; outputs are all N*N entries of Q in
        row-major order followed by R's packed upper triangle. Outputs are
        named ``Q[i,j]`` and ``R[i,j]``, with ``_real``/``_imag`` suffixes for
        split arithmetic. Complex diagonal components are preserved.
    """
    _validate_qr_arguments(N, method, pe)
    arithmetic = _MatrixArithmetic(data_type, multiplication_method, pe)
    matrix = [
        [
            arithmetic.input(
                i, j, mem, address=i * N + j, memory_name="A", real_valued=False
            )
            for j in range(N)
        ]
        for i in range(N)
    ]
    R, QH = _qr_decomposition(matrix, arithmetic, method)
    entries = [
        ("Q", i, j, i * N + j, arithmetic.conjugate(QH[j][i]))
        for i in range(N)
        for j in range(N)
    ] + [
        ("R", i, j, i * (2 * N - i + 1) // 2 + j - i, R[i][j])
        for i in range(N)
        for j in range(i, N)
    ]
    outputs = [
        arithmetic.output(
            i,
            j,
            value,
            mem,
            address=address,
            memory_name=factor,
            name=f"{factor}[{i},{j}]",
            real_valued=False,
        )
        for factor, i, j, address, value in entries
    ]
    return arithmetic.graph(
        outputs,
        f"{method.capitalize()} QR decomposition" if name is None else name,
    )


def eigenvalue_decomposition(
    N: int,
    name: str | None = None,
    *,
    sweeps: int = 6,
    eps_safe: float = 1e-30,
    eigenvalues_only: bool = False,
    double_with_addition: bool = False,
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Generate a fixed-sweep cyclic Jacobi decomposition :math:`A \approx V D V^H`.

    Parameters
    ----------
    N : int
        Positive dimension of the real symmetric or complex Hermitian matrix.
    name : str, optional
        Graph name. Defaults to "Jacobi eigenvalue decomposition".
    sweeps : int, default: 6
        Positive number of unrolled sweeps. Each visits all pairs (p, q)
        with p < q in lexicographic order, without early termination.
    eps_safe : float, default: 1e-30
        Positive finite absolute threshold. Pivots with magnitude strictly
        below this value use the identity rotation. Choose a threshold
        representable in the target arithmetic.
    eigenvalues_only : bool, default: False
        If True, omit eigenvector accumulation and output only the N real
        eigenvalues. No "V" memory is used in this mode. For N=2, only
        the first sweep is needed.
    double_with_addition : bool, default: False
        Double the guarded pivot magnitude using ``r + r`` instead of
        constant multiplication by two. With ``pe="addsub"``, use AddSub.
    pe : {"addsub", "mads", None}, optional
        Select AddSub, multiply-add/subtract, or separate arithmetic operations.
    mem : bool, default: False
        Use the unnamed input memory and separate "D" and "V" output
        memories. Addresses start at zero in each memory.
    data_type : {"real", "split"}, default: "real"
        Read the lower triangle in packed row order. Split mode interleaves
        real and imaginary parts of each entry, ignoring imaginary diagonal
        inputs. All operations and interface signals are real.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Split complex product implementation for the sine terms in matrix
        and eigenvector updates. Scaling by the real cosine is unaffected.

    Returns
    -------
    SFG
        N real eigenvalues ``D[i]`` in unsorted diagonal order, followed by
        the optional eigenvector matrix ``V[i,j]`` in row-major order. Column j
        corresponds to ``D[j]``. Only V is interleaved into ``_real`` and
        ``_imag`` outputs in split mode, including its diagonal.
    """
    _validate_decomposition_arguments(N, pe)
    if data_type not in ("real", "split"):
        raise ValueError('data_type must be "real" or "split"')
    if isinstance(sweeps, bool) or not isinstance(sweeps, int) or sweeps < 1:
        raise ValueError("sweeps must be a positive integer")
    if (
        isinstance(eps_safe, bool)
        or not isinstance(eps_safe, Real)
        or not math.isfinite(eps_safe)
        or eps_safe <= 0
    ):
        raise ValueError("eps_safe must be a positive finite real number")

    a = _MatrixArithmetic(data_type, multiplication_method, pe)
    real = _MatrixArithmetic("real", multiplication_method, pe)
    matrix = [[a.input(i, j, mem) for j in range(i + 1)] for i in range(N)]
    diagonal = [a.components(matrix[i][i])[0] for i in range(N)]
    # Leave the identity implicit until each row's first rotation.
    vectors = [] if eigenvalues_only else [[None] * N for _ in range(N)]
    if N == 1 and not eigenvalues_only:
        vectors[0][0] = a.constant(1)
    # With no other pair to rotate, the pivot stays zero or below threshold.
    if N == 2 and eigenvalues_only:
        sweeps = 1
    threshold = Constant(eps_safe)
    for sweep in range(sweeps):
        for p in range(N - 1):
            for q in range(p + 1, N):
                _jacobi_step(
                    matrix,
                    diagonal,
                    vectors,
                    p,
                    q,
                    threshold,
                    a,
                    real,
                    last_sweep=sweep == sweeps - 1,
                    double_with_addition=double_with_addition,
                )
        # Split expressions are lazy. Bound their construction depth to one
        # sweep instead of recursively building the entire eigenvector history.
        if data_type == "split":
            for row in vectors:
                for value in row:
                    a.components(value)

    outputs = [
        real.output(i, i, value, mem, name=f"D[{i}]", address=i, memory_name="D")
        for i, value in enumerate(diagonal)
    ]
    outputs.extend(
        a.output(
            i,
            j,
            value,
            mem,
            name=f"V[{i},{j}]",
            address=i * N + j,
            memory_name="V",
            real_valued=False,
        )
        for i, row in enumerate(vectors)
        for j, value in enumerate(row)
    )
    return a.graph(outputs, "Jacobi eigenvalue decomposition" if name is None else name)


def _jacobi_step(
    matrix,
    diagonal,
    vectors,
    p,
    q,
    threshold,
    a,
    real,
    *,
    last_sweep,
    double_with_addition,
):
    """Apply one plane rotation, storing only the lower triangle of A."""
    # The stored pivot is A[q,p], so its phase gives the lower sine.
    pivot = matrix[q][p]
    re, im = a.components(pivot)
    r = Absolute(re, real_valued=True) if im is None else Hypot(re, im)
    active = GreaterThanOrEqual(r, threshold)
    # Both Select branches execute. Keep the two denominators nonzero even
    # for equal diagonals and a zero pivot, then set t=0 for skipped pairs.
    safe_r = Select(active, r, Constant(1))
    twice_r = _qr_addsub(real, safe_r, safe_r) if double_with_addition else 2 * safe_r
    delta = _qr_addsub(real, diagonal[q], diagonal[p], False)
    denominator = _qr_addsub(
        real, Absolute(delta, real_valued=True), Hypot(delta, twice_r)
    )
    numerator = CopySign(twice_r, delta)
    inv_denominator = Reciprocal(denominator, real_valued=True)
    t = Select(active, _qr_mac(real, None, numerator, inv_denominator), Constant(0))
    shift = _qr_mac(real, None, t, r)
    diagonal[p] = _qr_addsub(real, diagonal[p], shift, False)
    diagonal[q] = _qr_addsub(real, diagonal[q], shift)
    # Later rotations in this row still read the cleared (or skipped) pivot.
    # Only the last q of the final sweep retires column p completely.
    retire_p = last_sweep and q == len(matrix) - 1
    if not retire_p:
        matrix[q][p] = a.from_components(
            Select(active, Constant(0), re),
            None if im is None else Select(active, Constant(0), im),
        )

    # The last pair only needs the tangent for the diagonal update.
    if not vectors and last_sweep and p == len(matrix) - 2:
        return

    c = Reciprocal(Hypot(Constant(1), t), real_valued=True)
    s_mag = _qr_mac(real, None, t, c)
    # Keep the sign of a real pivot in the phase, not in the diagonal shift.
    if im is None:
        lower = upper = _qr_mac(real, None, s_mag, CopySign(Constant(1), re))
    else:
        inv_r = a.from_components(Reciprocal(safe_r, real_valued=True))
        phase = _qr_mac(a, None, pivot, inv_r)
        lower = _qr_mac(a, None, a.from_components(s_mag), phase)
        upper = lower.negate_imaginary()
    cosine = a.from_components(c)

    def rotate_p(g, h, sine=lower):
        return _qr_mac(a, _qr_mac(a, None, cosine, g), sine, h, False)

    def rotate_q(g, h, sine=upper):
        return _qr_mac(a, _qr_mac(a, None, cosine, h), sine, g)

    # An untouched identity row contributes the rotation coefficients
    # directly. Elsewhere None denotes a known zero, not a graph node.
    for k, row in enumerate(vectors):
        g, h = row[p], row[q]
        if g is None and h is None:
            if k == p:
                row[p], row[q] = cosine, upper
            elif k == q:
                row[p], row[q] = -lower, cosine
        elif g is None:
            row[p] = _qr_mac(a, None, lower, h, False)
            row[q] = _qr_mac(a, None, cosine, h)
        elif h is None:
            row[p] = _qr_mac(a, None, cosine, g)
            row[q] = _qr_mac(a, None, upper, g)
        else:
            row[p], row[q] = rotate_p(g, h), rotate_q(g, h)

    for row in matrix[q + 1 :]:
        g, h = row[p], row[q]
        row[p], row[q] = rotate_p(g, h), rotate_q(g, h)

    # Above p both entries are reflected, so the two sine signs swap.
    # These columns are already finished on the final sweep.
    if not last_sweep:
        for k in range(p):
            g, h = matrix[p][k], matrix[q][k]
            matrix[p][k] = rotate_p(g, h, upper)
            matrix[q][k] = rotate_q(g, h, lower)

    # Between p and q only the cross terms need the opposite imaginary sign.
    for k in range(p + 1, q):
        g, h = matrix[k][p], matrix[q][k]
        cross_g, cross_h = g, h
        if a.data_type == "split":
            cross_g, cross_h = g.negate_imaginary(), h.negate_imaginary()
        if not retire_p:
            matrix[k][p] = rotate_p(g, cross_h)
        matrix[q][k] = rotate_q(cross_g, h, lower)


def _ldlt_decomposition(A, arithmetic, *, hermitian=True):
    """Build factor sources shared by decomposition and inversion graphs."""
    pe = arithmetic.pe
    real_diagonal = hermitian or arithmetic.data_type == "real"
    N_local = len(A)
    L = [[None for _ in range(N_local)] for _ in range(N_local)]
    D = [None for _ in range(N_local)]
    D_inv = [None for _ in range(N_local)]
    M = [[None for _ in range(N_local)] for _ in range(N_local)]

    for j in range(N_local):
        D[j] = A[j][j]
        for k in range(j):
            l_conj = arithmetic.conjugate(L[j][k]) if hermitian else L[j][k]
            if pe == "mads":
                D[j] = arithmetic.mads(
                    is_add=False,
                    in0=D[j],
                    in1=M[j][k],
                    in2=l_conj,
                    do_addsub=True,
                    real_valued=real_diagonal,
                )
            elif pe == "addsub":
                D[j] = arithmetic.addsub(
                    is_add=False,
                    in0=D[j],
                    in1=arithmetic.multiplication(
                        M[j][k], l_conj, real_valued=real_diagonal
                    ),
                )
            else:
                D[j] = D[j] - arithmetic.multiplication(
                    M[j][k], l_conj, real_valued=real_diagonal
                )

        D_inv[j] = (
            arithmetic.reciprocal(D[j], name=f"D_inv[{j}]", real_valued=True)
            if real_diagonal
            else _qr_reciprocal(arithmetic, D[j])
        )

        for i in range(j + 1, N_local):
            M[i][j] = A[i][j]
            for k in range(j):
                l_conj = arithmetic.conjugate(L[j][k]) if hermitian else L[j][k]
                if pe == "mads":
                    M[i][j] = arithmetic.mads(
                        is_add=False,
                        in0=M[i][j],
                        in1=M[i][k],
                        in2=l_conj,
                        do_addsub=True,
                    )
                elif pe == "addsub":
                    M[i][j] = arithmetic.addsub(
                        is_add=False,
                        in0=M[i][j],
                        in1=M[i][k] * l_conj,
                    )
                else:
                    M[i][j] = M[i][j] - M[i][k] * l_conj

            if pe == "mads":
                L[i][j] = arithmetic.mads(
                    is_add=True,
                    in0=None,
                    in1=M[i][j],
                    in2=D_inv[j],
                    do_addsub=False,
                )
            else:
                L[i][j] = M[i][j] * D_inv[j]

    return L, D, D_inv


def _cholesky_decomposition(A, arithmetic, *, diagonal=False):
    """Build factor sources shared by decomposition and inversion graphs."""
    pe = arithmetic.pe
    N_local = len(A)
    L = [[None for _ in range(N_local)] for _ in range(N_local)]
    L_inv = [[None for _ in range(N_local)] for _ in range(N_local)]

    for j in range(N_local):
        acc = A[j][j]
        for k in range(j):
            l_conj = arithmetic.conjugate(L[j][k])
            if pe == "mads":
                acc = arithmetic.mads(
                    is_add=False,
                    in0=acc,
                    in1=L[j][k],
                    in2=l_conj,
                    do_addsub=True,
                    real_valued=True,
                )
            elif pe == "addsub":
                acc = arithmetic.addsub(
                    is_add=False,
                    in0=acc,
                    in1=arithmetic.multiplication(L[j][k], l_conj, real_valued=True),
                )
            else:
                acc = acc - arithmetic.multiplication(L[j][k], l_conj, real_valued=True)

        L_inv[j][j] = arithmetic.reciprocal_square_root(acc, real_valued=True)
        if diagonal:
            L[j][j] = _qr_mac(arithmetic, None, arithmetic.real(acc), L_inv[j][j])

        for i in range(j + 1, N_local):
            acc2 = A[i][j]
            for k in range(j):
                l_conj = arithmetic.conjugate(L[j][k])
                if pe == "mads":
                    acc2 = arithmetic.mads(
                        is_add=False,
                        in0=acc2,
                        in1=L[i][k],
                        in2=l_conj,
                        do_addsub=True,
                    )
                elif pe == "addsub":
                    acc2 = arithmetic.addsub(
                        is_add=False, in0=acc2, in1=L[i][k] * l_conj
                    )
                else:
                    acc2 = acc2 - L[i][k] * l_conj

            if pe == "mads":
                L[i][j] = arithmetic.mads(
                    is_add=True,
                    in0=None,
                    in1=acc2,
                    in2=L_inv[j][j],
                    do_addsub=False,
                )
            elif pe == "addsub":
                L[i][j] = arithmetic.multiplication(
                    acc2,
                    L_inv[j][j],
                )
            else:
                L[i][j] = acc2 * L_inv[j][j]

    return L, L_inv


def _validate_decomposition_arguments(N, pe):
    if isinstance(N, bool) or not isinstance(N, int) or N < 1:
        raise ValueError("N must be a positive integer")
    if pe not in (None, "addsub", "mads"):
        raise ValueError('pe must be "addsub", "mads", or None')


def _validate_qr_arguments(N, method, pe):
    _validate_decomposition_arguments(N, pe)
    if method not in ("householder", "givens"):
        raise ValueError('method must be "householder" or "givens"')


def _qr_mac(arithmetic, accumulator, left, right, is_add=True, *, real_valued=False):
    """Emit a product or accumulated product using the selected PE."""
    if arithmetic.pe == "mads":
        return arithmetic.mads(
            is_add,
            accumulator,
            left,
            right,
            accumulator is not None,
            real_valued=real_valued,
        )
    product = arithmetic.multiplication(left, right, real_valued=real_valued)
    if accumulator is None:
        return product if is_add else -product
    return _qr_addsub(arithmetic, accumulator, product, is_add)


def _qr_addsub(arithmetic, left, right, is_add=True):
    if arithmetic.pe == "addsub":
        return arithmetic.addsub(is_add, left, right)
    return left + right if is_add else left - right


def _qr_safe_norm(arithmetic, norm):
    """Replace a zero squared norm with one, returning its zero indicator."""
    safe_norm = arithmetic.replace_zero(norm, 1)
    is_zero = _qr_addsub(arithmetic, safe_norm, norm, False)
    return safe_norm, is_zero


def _qr_squared_norm(arithmetic, values):
    """Accumulate squared magnitudes as an explicitly real expression."""
    norm = None
    for value in values:
        norm = _qr_mac(
            arithmetic, norm, value, arithmetic.conjugate(value), real_valued=True
        )
    return arithmetic.real_part(norm)


def _qr_reciprocal(arithmetic, value):
    """Invert a QR pivot, whose phase need not be real."""
    if arithmetic.data_type == "real":
        return arithmetic.reciprocal(value, real_valued=True)
    norm = _qr_squared_norm(arithmetic, [value])
    return _qr_mac(
        arithmetic,
        None,
        arithmetic.conjugate(value),
        arithmetic.reciprocal(norm, real_valued=True),
    )


def _qr_decomposition(matrix, arithmetic, method):
    """Return R and Q conjugate transpose, applying every unitary update to both."""
    R, QH, _ = _qr_factorization(matrix, arithmetic, method)
    return R, QH


def _qr_factorization(matrix, arithmetic, method, *, form_q=True):
    """Return R, optional Q conjugate transpose, and implicit Q parameters."""
    N = len(matrix)
    R = [row.copy() for row in matrix]
    QH = (
        [[arithmetic.constant(int(i == j)) for j in range(N)] for i in range(N)]
        if form_q
        else None
    )
    transformations = []

    if method == "householder":
        for k in range(N - 1):
            norm = _qr_squared_norm(arithmetic, [R[i][k] for i in range(k, N)])
            safe_norm, _ = _qr_safe_norm(arithmetic, norm)
            norm_inverse = arithmetic.reciprocal_square_root(
                safe_norm, real_valued=True
            )
            magnitude = _qr_mac(arithmetic, None, norm, norm_inverse)
            if arithmetic.data_type == "real":
                alpha = -arithmetic.copy_sign(magnitude, R[k][k])
            else:
                # phase(a) = a / |a|, with phase(0) = 1. Choosing the
                # opposite phase avoids cancellation in the leading entry.
                leading_norm = _qr_squared_norm(arithmetic, [R[k][k]])
                safe_leading_norm, is_zero = _qr_safe_norm(arithmetic, leading_norm)
                leading_inverse = arithmetic.reciprocal_square_root(
                    safe_leading_norm, real_valued=True
                )
                phase = _qr_mac(arithmetic, is_zero, R[k][k], leading_inverse)
                alpha = -_qr_mac(arithmetic, None, phase, magnitude)
            vector = [_qr_addsub(arithmetic, R[k][k], alpha, False)] + [
                R[i][k] for i in range(k + 1, N)
            ]
            vector_norm = _qr_squared_norm(arithmetic, vector)
            safe_vector_norm, _ = _qr_safe_norm(arithmetic, vector_norm)
            beta = _qr_mac(
                arithmetic,
                None,
                arithmetic.constant(2),
                arithmetic.reciprocal(safe_vector_norm, real_valued=True),
            )
            if not form_q:
                transformations.append((k, vector, beta))
            targets = [(R, range(k + 1, N))]
            if form_q:
                targets.append((QH, range(N)))
            for target, columns in targets:
                for j in columns:
                    projection = None
                    for offset, value in enumerate(vector):
                        projection = _qr_mac(
                            arithmetic,
                            projection,
                            arithmetic.conjugate(value),
                            target[k + offset][j],
                        )
                    scale = _qr_mac(arithmetic, None, beta, projection)
                    for offset, value in enumerate(vector):
                        target[k + offset][j] = _qr_mac(
                            arithmetic, target[k + offset][j], value, scale, False
                        )
            R[k][k] = alpha
            for i in range(k + 1, N):
                R[i][k] = arithmetic.constant(0)
    else:
        for k in range(N - 1):
            for i in range(N - 1, k, -1):
                a, b = R[k][k], R[i][k]
                norm = _qr_squared_norm(arithmetic, [a, b])
                safe_norm, is_zero = _qr_safe_norm(arithmetic, norm)
                norm_inverse = arithmetic.reciprocal_square_root(
                    safe_norm, real_valued=True
                )
                # A zero pair selects the identity rotation.
                cosine = _qr_mac(
                    arithmetic, is_zero, arithmetic.conjugate(a), norm_inverse
                )
                sine = _qr_mac(arithmetic, None, arithmetic.conjugate(b), norm_inverse)
                if not form_q:
                    transformations.append((k, i, cosine, sine))
                targets = [(R, range(k + 1, N))]
                if form_q:
                    targets.append((QH, range(N)))
                for target, columns in targets:
                    for j in columns:
                        top, bottom = target[k][j], target[i][j]
                        target[k][j] = _qr_mac(
                            arithmetic,
                            _qr_mac(arithmetic, None, cosine, top),
                            sine,
                            bottom,
                        )
                        target[i][j] = _qr_mac(
                            arithmetic,
                            _qr_mac(
                                arithmetic, None, arithmetic.conjugate(cosine), bottom
                            ),
                            arithmetic.conjugate(sine),
                            top,
                            False,
                        )
                R[k][k] = _qr_mac(arithmetic, None, norm, norm_inverse)
                R[i][k] = arithmetic.constant(0)
    return R, QH, transformations
