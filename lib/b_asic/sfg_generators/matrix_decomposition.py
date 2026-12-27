r"""
Signal flow graph generators for matrix decompositions.

Cholesky, LDLT, tridiagonalization and dense eigenvalue decomposition read
the packed lower triangle of a real symmetric (:math:`A^T=A`) or complex
Hermitian (:math:`A^H=A`) matrix. The superscript :math:`H` denotes the
conjugate transpose. LU, QR and SVD accept general matrices in row-major order.

Indices start at zero. Entry :math:`(i,j)` has address :math:`p=i(i+1)/2+j`
in the packed lower triangle (:math:`i\ge j`) or :math:`p=iN+j` in a full
matrix with :math:`N` columns. Each output factor uses its own named memory
starting at zero. Split complex entries store their real and imaginary parts
at :math:`2p` and :math:`2p+1`, respectively.
"""

import math
from dataclasses import dataclass
from typing import Literal

from b_asic.boolean_operations import And, AndNot, Or
from b_asic.comparison_operations import (
    ConditionalSwap,
    ConstantSelect,
    ConstantSemiSelect,
    Equal,
    GreaterThan,
    GreaterThanOrEqual,
    Select,
    _select_data,
)
from b_asic.core_operations import (
    Absolute,
    Constant,
    CopySign,
    Division,
    GivensRotation,
    Hypot,
    ImaginaryMultiplication,
    Max,
    Min,
    Reciprocal,
    SquareRoot,
)
from b_asic.port import SignalSourceProvider
from b_asic.sfg import SFG
from b_asic.sfg_generators._matrix_arithmetic import _MatrixArithmetic
from b_asic.sfg_generators._validation import (
    _finite_real,
    _positive_int,
    _validate_choice,
    _validate_data_type,
    _validate_pe,
)
from b_asic.special_arithmetic_operations import (
    ConditionalNegation,
    JacobiParameters,
    JacobiPivot,
    JacobiPivotParams,
    SafeReciprocal,
    SafeReciprocalWithIndicator,
)
from b_asic.utility_operations import Sink

_JACOBI_METHODS = ("jacobi_two_sided", "jacobi_one_sided", "jacobi_one_sided_tracked")


@dataclass(frozen=True)
class _JacobiKernel:
    """Graph-generation choices shared by the Jacobi pivot kernels."""

    fused: bool
    double_with_addition: bool = False
    use_jacobi_pivot: bool = False
    use_jacobi_pivot_params: bool = False
    retain_small_pivots: bool = True
    check_pivot_threshold: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.retain_small_pivots, bool):
            raise TypeError("retain_small_pivots must be a bool")
        if not isinstance(self.check_pivot_threshold, bool):
            raise TypeError("check_pivot_threshold must be a bool")

    @property
    def keep_skipped(self) -> bool:
        """Only a positive cutoff can leave a nonzero skipped pivot."""
        return self.check_pivot_threshold and self.retain_small_pivots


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

    The lower triangular factor :math:`L` has a positive real diagonal.
    For each column :math:`j`, the graph computes

    .. math::

        L_{jj} = \sqrt{A_{jj}-\sum_{k<j}|L_{jk}|^2}, \qquad
        L_{ij} = \frac{A_{ij}-\sum_{k<j}L_{ik}\overline{L_{jk}}}{L_{jj}},
        \quad i>j.

    Parameters
    ----------
    N : int
        Positive matrix dimension. Input must be positive definite.
    name : str, optional
        Graph name. Defaults to ``"Cholesky decomposition"``.
    pe : {"addsub", "mads", None}, optional
        Select AddSub, multiply-add/subtract, or separate arithmetic operations.
    mem : bool, default: False
        Use MemoryRead/MemoryWrite rather than Input/Output interfaces. Input
        uses the default unnamed memory; output uses memory ``"L"``. Both use
        packed lower-triangular row order, with address :math:`p=i(i+1)/2+j`.
    data_type : {"real", "complex", "split"}, default: "real"
        Symmetric real, Hermitian complex, or Hermitian split real arithmetic.
        Split interfaces interleave real/imaginary components for every entry,
        including diagonals. Diagonal imaginary inputs are ignored and outputs
        are zero. Split memory addresses are :math:`2p` for the real part
        and :math:`2p+1` for the imaginary part.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Split complex product implementation, matching the inverse generators.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs ``A[i,j]`` give the :math:`N(N+1)/2` lower-triangular entries
        in packed row order, including the diagonal.
        Outputs the :math:`N(N+1)/2` lower-triangular entries of :math:`L`
        in packed row order, including the diagonal. Output names are
        ``L[i,j]`` (with ``_real`` and ``_imag`` suffixes for split arithmetic).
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

    The lower triangular factor :math:`L` has :math:`L_{jj}=1`. The real
    diagonal factor :math:`D` holds the pivots :math:`d_j=D_{jj}`, which
    may be negative. Each column uses the recurrences

    .. math::

        d_j = A_{jj}-\sum_{k<j}d_k |L_{jk}|^2, \qquad
        L_{ij} = \frac{A_{ij}-\sum_{k<j}L_{ik}d_k\overline{L_{jk}}}{d_j},
        \quad i>j.

    Parameters
    ----------
    N : int
        Positive matrix dimension. All leading principal minors must be
        nonzero; no pivoting is performed. Positive definite inputs satisfy
        this condition, but indefinite matrices can also be factorized.
    name : str, optional
        Graph name. Defaults to ``"LDLT decomposition"``.
    pe : {"addsub", "mads", None}, optional
        Select AddSub, multiply-add/subtract, or separate arithmetic operations.
    mem : bool, default: False
        Use MemoryRead/MemoryWrite interfaces. Input uses the default unnamed
        memory in packed lower-triangular row order, with address
        :math:`p=i(i+1)/2+j`. Memory ``"L"`` uses the same layout;
        memory ``"D"`` stores :math:`d_j` at address :math:`p=j`.
    data_type : {"real", "complex", "split"}, default: "real"
        Symmetric real, Hermitian complex, or Hermitian split real arithmetic.
        Split interfaces interleave real/imaginary components for every entry,
        including the diagonals of :math:`L` and :math:`D`. Diagonal imaginary
        inputs are ignored and outputs are zero. Split memory addresses are
        :math:`2p` for the real part and :math:`2p+1` for the imaginary part.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Split complex product implementation, matching the inverse generators.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs ``A[i,j]`` give the :math:`N(N+1)/2` lower-triangular entries
        in packed row order, including the diagonal.
        Outputs the lower triangle of :math:`L` in packed row order, including
        the unit diagonal, followed by :math:`d_0,\ldots,d_{N-1}`. Names are
        ``L[i,j]`` and ``D[i]``, with ``_real``/``_imag`` suffixes for split
        arithmetic.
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


def lu_decomposition(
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
    Factor a general square matrix as :math:`PA=LU` with partial pivoting.

    The permutation vector ``p`` gives the original row indices in their
    final order: ``A[p, :] = L @ U``. The diagonal of L is one. Each pivot
    moves whole rows, including multipliers computed in previous columns.

    Parameters
    ----------
    N : int
        Positive matrix dimension.
    name : str, optional
        Graph name. Defaults to ``"LU decomposition"``.
    pivoting : {"tournament", "index", "none"}, default: "tournament"
        Choose the largest magnitude in each active column, preferring
        the first current row on ties. Tournament routing may reorder
        other rows; index routing swaps only the winner and pivot row.
        Without pivoting, nonzero pivots are required.
    singular_output : bool, default: False
        Append a real ``singular`` flag for any exactly zero computed
        pivot. Reciprocals are guarded. Discard factors on breakdown.
    pe : {"addsub", "mads", None}, optional
        Use AddSub, multiply-add/subtract, or separate arithmetic operations.
    mem : bool, default: False
        Use named memories ``"A"``, ``"L"``, ``"U"``, ``"p"`` and optionally
        ``"singular"``, each starting at address zero.
    data_type : {"real", "complex", "split"}, default: "real"
        Split arithmetic interleaves real and imaginary components of A,
        L and U, including diagonals. Permutation and flag remain real.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Complex product implementation for split arithmetic.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Full row-major input A. Outputs are the packed lower triangle of L
        and upper triangle of U in row order, both including the diagonal,
        followed by N zero-based row indices and the optional flag.
    """
    _validate_pivot_arguments(N, pe, pivoting, singular_output)
    a = _MatrixArithmetic(data_type, multiplication_method, pe)
    matrix = _general_matrix_input(N, a, mem, memory_name="A")
    lu, _, routes, singular = _lu_factorization(
        matrix, a, pivoting, singular_output, for_inverse=False
    )
    outputs = [
        a.output(
            i,
            j,
            a.constant(1) if i == j else lu[i][j],
            mem,
            name=f"L[{i},{j}]",
            memory_name="L",
        )
        for i in range(N)
        for j in range(i + 1)
    ]
    outputs.extend(
        a.output(
            i,
            j,
            lu[i][j],
            mem,
            name=f"U[{i},{j}]",
            memory_name="U",
            address=i * (2 * N - i + 1) // 2 + j - i,
            real_valued=False,
        )
        for i in range(N)
        for j in range(i, N)
    )
    real = _MatrixArithmetic("real", multiplication_method, pe)
    outputs.extend(_permutation_outputs(N, routes, real, mem))
    if singular_output:
        outputs.append(
            real.output(0, 0, singular, mem, name="singular", memory_name="singular")
        )
    return a.graph(outputs, "LU decomposition" if name is None else name)


def _permutation_outputs(N, routes, real, mem):
    """Route zero-based indices through the same tree as the matrix."""
    permutation = [[real.constant(i)] for i in range(N)]
    for k, route in enumerate(routes):
        permutation[k:] = route.apply(permutation[k:], real)
    return [
        real.output(i, 0, row[0], mem, name=f"p[{i}]", memory_name="p", address=i)
        for i, row in enumerate(permutation)
    ]


def _validate_pivot_arguments(N, pe, pivoting, singular_output):
    _validate_decomposition_arguments(N, pe)
    _validate_choice(pivoting, "pivoting", ("tournament", "index", "none"))
    if not isinstance(singular_output, bool):
        raise TypeError("singular_output must be a bool")


def _general_matrix_input(M, a, mem, *, columns=None, memory_name=""):
    """Read a full matrix without assuming real diagonal entries."""
    N = M if columns is None else columns
    return [
        [
            a.input(
                i, j, mem, address=i * N + j, memory_name=memory_name, real_valued=False
            )
            for j in range(N)
        ]
        for i in range(M)
    ]


@dataclass
class _PivotRoute:
    """Comparison tree and optional one-hot controls for a winner-only swap."""

    decisions: list[tuple[int, int, SignalSourceProvider]]
    won: dict[int, SignalSourceProvider] | None

    def apply(
        self,
        rows,
        a,
        *,
        reverse=False,
        keep: Literal["all", "winner", "others"] = "all",
    ):
        """Route rows, optionally keeping just the winner or the remaining rows."""

        def select_row(condition, yes, no):
            return [
                x if x is y else _select_scalar(condition, x, y, a)
                for x, y in zip(yes, no, strict=True)
            ]

        routed = rows.copy()
        if keep == "winner" or self.won is not None:
            # Only the winner needs the forward tree. With index routing
            # all other rows just choose between their input and row zero.
            if keep != "others":
                for i, j, swap in self.decisions:
                    routed[i] = select_row(swap, routed[j], routed[i])
            if keep == "winner":
                return routed[:1]
            for i in range(1, len(rows)):
                routed[i] = select_row(self.won[i], rows[0], rows[i])
        else:
            for i, j, swap in reversed(self.decisions) if reverse else self.decisions:
                if keep == "others" and swap is self.decisions[-1][2]:
                    routed[j] = select_row(swap, routed[i], routed[j])
                    continue
                pairs = [
                    _swap_scalar(swap, x, y, a)
                    for x, y in zip(routed[i], routed[j], strict=True)
                ]
                routed[i], routed[j] = map(list, zip(*pairs, strict=True))
        return routed[1:] if keep == "others" else routed


def _partial_pivot(rows, pivoting, a, column=0):
    """Route active rows and retain the controls for permutation recovery."""
    n = len(rows)
    if n == 1 or pivoting == "none":
        pivot = rows[0][column]
        divisor = pivot if a.data_type == "real" else _magnitude(pivot, a)
        return rows, divisor, _PivotRoute([], None)

    scores = [_magnitude(row[column], a) for row in rows]
    route, score = _pivot_tree(scores, pivoting, keep_score=a.data_type != "real")
    routed = route.apply(rows, a)
    return routed, routed[0][column] if a.data_type == "real" else score, route


def _pivot_tree(scores, pivoting, *, keep_score=False):
    """Reduce real scores to reusable routing controls and optionally the maximum."""
    n = len(scores)
    decisions = []
    # Each subtree keeps its winner in the leftmost slot. Unpaired rows
    # advance without padding. A strict comparison preserves ties on the left.
    stride = 1
    while stride < n:
        for i in range(0, n - stride, 2 * stride):
            j = i + stride
            swap = GreaterThan(scores[j], scores[i])
            decisions.append((i, j, swap))
            if 2 * stride < n or keep_score:
                scores[i] = Select(swap, scores[j], scores[i])
        stride *= 2

    won = None
    if pivoting == "index":
        # Walk the tree backwards to enable only the winning leaf. Track
        # the leftmost subtree's loss; row zero needs no enable.
        _, j, final_swap = decisions[-1]
        won = {j: final_swap}
        left_lost = final_swap
        for i, j, swap in reversed(decisions[:-1]):
            if i == 0:
                won[j] = AndNot(swap, left_lost)
                if j > 1:
                    left_lost = Or(left_lost, swap)
            else:
                won[j] = And(won[i], swap)
                won[i] = AndNot(won[i], swap)
    return _PivotRoute(decisions, won), scores[0] if keep_score else None


def _pivot_reciprocal(pivot, divisor, a, singular_output, singular):
    """Guard a signed real pivot or a complex pivot with known magnitude."""
    if singular_output:
        reciprocal, failed = SafeReciprocalWithIndicator(
            divisor, real_valued=True
        ).outputs
        singular = failed if singular is None else Max(singular, failed)
    else:
        reciprocal = SafeReciprocal(divisor, real_valued=True)
    inv = a.from_components(reciprocal)
    if a.data_type != "real":
        # Scale twice rather than squaring the magnitude, which may overflow.
        phase = _qr_mac(a, None, a.conjugate(pivot), inv)
        inv = _qr_mac(a, None, phase, inv)
    return inv, singular


def _lu_factorization(matrix, a, pivoting, singular_output, *, for_inverse):
    """Store multipliers below U and route them with the active rows."""
    n = len(matrix)
    lu = [row.copy() for row in matrix]
    routes = []
    reciprocals = []
    singular = None
    for k in range(n - 1):
        lu[k:], divisor, route = _partial_pivot(lu[k:], pivoting, a, k)
        routes.append(route)
        inv, singular = _pivot_reciprocal(
            lu[k][k], divisor, a, singular_output, singular
        )
        reciprocals.append(inv)
        for i in range(k + 1, n):
            lu[i][k] = _qr_mac(a, None, lu[i][k], inv)
            for j in range(k + 1, n):
                lu[i][j] = _qr_mac(a, lu[i][j], lu[i][k], lu[k][j], False)

    # The final pivot has no rows below it. Only inversion needs its reciprocal.
    if for_inverse or singular_output:
        pivot = lu[-1][-1]
        divisor = pivot if a.data_type == "real" else _magnitude(pivot, a)
        if for_inverse:
            inv, singular = _pivot_reciprocal(
                pivot, divisor, a, singular_output, singular
            )
            reciprocals.append(inv)
        else:
            failed = ConstantSelect(condition=Equal(divisor, Constant(0)))
            singular = failed if singular is None else Max(singular, failed)
    return lu, reciprocals, routes, singular


def qr_decomposition(
    M: int | None = None,
    N: int | str | None = None,
    name: str | None = None,
    *,
    mode: Literal["reduced", "complete", "r"] = "reduced",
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
    pivoting: Literal["none", "index", "tournament"] = "none",
    pe: Literal["addsub", "mads", "givens"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Factor a general :math:`M\times N` matrix as :math:`A=QR` or :math:`AP=QR`.

    The columns of :math:`Q` satisfy :math:`Q^H Q=I`. The upper trapezoidal
    factor is :math:`R=Q^H AP`, where :math:`P=I` without pivoting.
    Let :math:`K=\min(M,N)`. A Householder reflector
    :math:`H=I-\beta vv^H` eliminates the entries below a diagonal element
    in one step. A Givens rotation eliminates one entry at a time:

    .. math::

        \begin{bmatrix} c & s \\ -\bar{s} & \bar{c} \end{bmatrix}
        \begin{bmatrix} a \\ b \end{bmatrix}
        = \begin{bmatrix} \sqrt{|a|^2+|b|^2} \\ 0 \end{bmatrix}.

    Parameters
    ----------
    M : int
        Positive number of rows. Householder and Givens support rank-deficient
        inputs.
    N : int, optional
        Positive number of columns. One dimension alone specifies a square
        matrix. The previous ``qr_decomposition(N, name)`` form is also accepted.
    name : str, optional
        Graph name. Defaults to the method name followed by ``"QR decomposition"``.
    mode : {"reduced", "complete", "r"}, default: "reduced"
        Reduced QR returns :math:`M\times K` Q and :math:`K\times N` R.
        Complete QR returns :math:`M\times M` Q and :math:`M\times N` R.
        ``"r"`` omits Q outputs, computing only the basis vectors needed
        for R. All three modes omit structural zeros below the diagonal.
    method : {"householder", "givens", "tree_givens", "fast_givens", "cholesky", "cholesky2", "cgs", "cgs2", "mgs", "mgs2"}, optional
        Default to Householder reflections unless ``pe="givens"`` is selected.
        ``"givens"`` eliminates entries sequentially against the pivot row.
        ``"tree_givens"`` rotates disjoint pairs in a balanced reduction.
        Both use identity rotations for zero pairs. ``"fast_givens"`` uses
        modified rotations and normalizes the rows of :math:`R` and
        :math:`Q^H` only after elimination.

        ``"cholesky"`` factors :math:`A^H A=R^H R` and solves :math:`QR=A`.
        ``"cholesky2"`` repeats this on the first Q to improve orthogonality.
        Both require :math:`M\ge N`, full column rank, no pivoting and a
        positive-definite computed Gram matrix. Tall inputs support only
        ``"reduced"`` and ``"r"``. Use Householder for ill-conditioned inputs.

        Classical Gram-Schmidt (``"cgs"``) projects the original column onto
        each basis vector. Modified Gram-Schmidt (``"mgs"``) projects the
        updated residual instead. ``"cgs2"`` and ``"mgs2"`` repeat the pass
        before normalization and add the corrections to R. The first
        :math:`K` columns after any pivoting must be independent. Complete
        tall QR extends Q with orthogonalized coordinate vectors.
    pivoting : {"none", "index", "tournament"}, default: "none"
        With pivoting, select the largest trailing column norm at each
        step, preferring the first current column on ties. ``"index"``
        swaps only the winner with the pivot column; ``"tournament"``
        can reorder other columns. Both append the final permutation.
    pe : {"addsub", "mads", "givens", None}, optional
        Select AddSub, multiply-add/subtract, or separate arithmetic operations.
        With ``"givens"``, use :class:`~b_asic.core_operations.GivensRotation`
        for ordinary or tree Givens rotations and separate arithmetic elsewhere.
    mem : bool, default: False
        Use MemoryRead/MemoryWrite interfaces. Matrices use named memories
        ``"A"``, ``"Q"`` and ``"R"``, each starting at zero. A and Q use
        row-major order with the respective number of columns as stride.
        The :math:`KN-K(K-1)/2` entries of :math:`R` use packed
        upper-triangular row order, with address :math:`p=i(2N-i+1)/2+j-i`
        for :math:`i \le j`.
    data_type : {"real", "complex", "split"}, default: "real"
        Real arithmetic, native complex arithmetic, or separate real/imaginary
        arithmetic. Split interfaces interleave real and imaginary parts of
        every entry, including the diagonals of :math:`A`, :math:`Q` and
        :math:`R`. Split memory addresses are :math:`2p` and :math:`2p+1`.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Split complex product implementation, matching the inverse generators.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        :math:`MN` row-major inputs ``A[i,j]``. Outputs are the entries of
        Q in row-major order (unless omitted), followed by packed R.
        Output names are ``Q[i,j]`` and ``R[i,j]``,
        with ``_real``/``_imag`` suffixes for split arithmetic. Complex diagonal
        components are preserved. Pivoting appends N real, zero-based
        column indices ``p[j]`` such that ``A[:, p] = Q @ R``. These use
        memory ``"p"`` at addresses 0 through N-1 even in split mode.
    """
    # Preserve both qr_decomposition(N=...) and the old positional name.
    if isinstance(N, str):
        if M is None:
            raise TypeError("N must be an integer")
        if name is not None:
            raise TypeError("name specified twice")
        name, N = N, None
    if M is None:
        if N is None:
            raise TypeError("qr_decomposition requires a matrix dimension")
        M = N
    _positive_int(M, "M")
    N = M if N is None else N
    method = _validate_qr_arguments(N, method, pe, pivoting)
    _validate_choice(mode, "mode", ("reduced", "complete", "r"))
    if method in _CHOLESKY_QR_METHODS:
        if M < N:
            raise ValueError("Cholesky QR requires M >= N")
        if M > N and mode == "complete":
            raise ValueError("Complete Cholesky QR requires a square matrix")
    arithmetic = _MatrixArithmetic(data_type, multiplication_method, pe)
    matrix = _general_matrix_input(M, arithmetic, mem, columns=N, memory_name="A")
    R, QH, _, _, routes = _qr_factorization(
        matrix,
        arithmetic,
        method,
        pivoting=pivoting,
        form_q=mode != "r",
        reduced=mode == "reduced",
    )
    q_cols = len(QH) if QH is not None else 0
    entries = [
        ("Q", i, j, i * q_cols + j, arithmetic.conjugate(QH[j][i]))
        for i in range(M)
        for j in range(q_cols)
    ] + [
        ("R", i, j, i * (2 * N - i + 1) // 2 + j - i, R[i][j])
        for i in range(min(M, N))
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
    if pivoting != "none":
        real = _MatrixArithmetic("real", multiplication_method, pe)
        outputs.extend(_permutation_outputs(N, routes, real, mem))
    return arithmetic.graph(
        outputs,
        f"{_QR_METHODS[method]} QR decomposition" if name is None else name,
    )


def eigenvalue_decomposition(
    N: int,
    name: str | None = None,
    *,
    method: Literal[
        "jacobi_two_sided",
        "jacobi_one_sided",
        "jacobi_one_sided_tracked",
        "block_power",
        "divide_and_conquer",
    ] = "jacobi_two_sided",
    ordering: Literal["lexicographic", "round_robin", "systolic"] = "lexicographic",
    sweeps: int = 6,
    eps_safe: float = 1e-30,
    iterations: int = 20,
    shift: float = 0.0,
    values_only: bool = False,
    double_with_addition: bool = False,
    use_jacobi_parameters: bool = False,
    use_jacobi_pivot: bool = False,
    use_jacobi_pivot_params: bool = False,
    retain_small_pivots: bool = True,
    check_pivot_threshold: bool = True,
    pe: Literal["addsub", "mads", "givens"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Generate a fixed-iteration eigendecomposition :math:`A \approx V D V^H`.

    Each column :math:`v_j` of :math:`V` approximates an eigenvector of
    :math:`A` with real eigenvalue :math:`\lambda_j=D_{jj}`:

    .. math::

        A v_j \approx \lambda_j v_j, \qquad
        D = \operatorname{diag}(\lambda_0,\ldots,\lambda_{N-1}).

    The graph unrolls a fixed number of sweeps or iterations rather than
    testing for convergence.

    Parameters
    ----------
    N : int
        Positive dimension of the real symmetric or complex Hermitian matrix.
    name : str, optional
        Graph name. Defaults to the method family and "eigenvalue decomposition".
    method : str, default: "jacobi_two_sided"
        ``"jacobi_two_sided"`` applies rotations :math:`A \gets J^H A J` to
        symmetric or Hermitian inputs, preserving eigenvalue signs.

        For positive definite inputs, ``"jacobi_one_sided"`` recomputes
        column norms and ``"jacobi_one_sided_tracked"`` updates their squares
        incrementally (Hestenes). Both use the final column norms as
        :math:`\lambda_j` and the normalized columns as :math:`v_j`. Norms
        cannot recover eigenvalue signs for indefinite matrices.

        ``"block_power"`` uses Cholesky QR to orthonormalize the columns of
        :math:`BV` at each iteration, where :math:`B` is the shifted
        positive definite input. See ``shift`` below.

        ``"divide_and_conquer"`` reduces :math:`A` to :math:`T=Q^H A Q`
        using Givens rotations, applies
        :func:`tridiagonal_eigenvalue_decomposition` and optionally transforms
        the eigenvectors back with :math:`Q`. See :ref:`svd-evd-methods`.
    ordering : {"lexicographic", "round_robin", "systolic"}, default: "lexicographic"
        Jacobi pivot order. Round-robin uses a fixed index and a rotating
        ring. Systolic uses alternating odd/even nearest-neighbor exchanges.
        Disjoint pairs in a round have independent rotation parameters.
        Non-Jacobi methods accept only the default.
    sweeps : int, default: 6
        Positive number of unrolled sweeps over all pairs
        :math:`0 \le p < q < N` (Jacobi only).
    eps_safe : float, default: 1e-30
        Positive finite absolute threshold :math:`\varepsilon`. By default,
        Jacobi uses the identity rotation for pivot magnitudes
        :math:`r<\varepsilon`. Choose a threshold representable in the target
        arithmetic. Divide and conquer uses :math:`\varepsilon` as a floor
        on the deflation tolerance. Block power does not use it.
    iterations : int, default: 20
        Positive number of unrolled block-power iterations or rational
        corrections per secular root for divide and conquer.
    shift : float, default: 0.0
        For block power, supply :math:`B=A+sI` and set ``shift`` to
        :math:`s`. The graph subtracts the shift from each final Rayleigh
        quotient: :math:`\lambda_j=v_j^H B v_j-s` for unit :math:`v_j`.
    values_only : bool, default: False
        If ``True``, output only the :math:`N` real eigenvalues and omit
        memory ``"V"``. With the default method and :math:`N=2`, only the
        first sweep is needed. Block power still needs its internal basis.
    double_with_addition : bool, default: False
        Compute :math:`2r` as :math:`r+r` instead of multiplying the guarded
        pivot magnitude :math:`r` by two. With ``pe="addsub"``, use AddSub.
    use_jacobi_parameters : bool, default: False
        Use :class:`~b_asic.special_arithmetic_operations.JacobiParameters`
        for Jacobi pivots and :math:`2 \times 2` divide-and-conquer leaves.
        The fused operation handles doubling internally. The surrounding
        arithmetic still uses ``pe``.
    use_jacobi_pivot : bool, default: False
        Use :class:`~b_asic.special_arithmetic_operations.JacobiPivot` with
        ``eps_safe`` for Jacobi pivots or zero for divide-and-conquer leaves.
        Independent of ``use_jacobi_parameters``.
    use_jacobi_pivot_params : bool, default: False
        Combine the pivot test, rotation parameters and real sign correction
        in :class:`~b_asic.special_arithmetic_operations.JacobiPivotParams`
        instead of separate pivot and parameter operations. Unused outputs
        go to sinks. Complex phase correction remains external.
    retain_small_pivots : bool, default: True
        If ``False``, clear even skipped two-sided pivots, with or without
        ``use_jacobi_pivot``. This can introduce a truncation error.
        One-sided methods do not store Gram pivots.
    check_pivot_threshold : bool, default: True
        If ``False``, rotate every nonzero Jacobi pivot regardless of ``eps_safe``.
        Exact zeros are still safe. No skipped nonzero entries need retaining.
    pe : {"addsub", "mads", "givens", None}, optional
        Select AddSub, multiply-add/subtract, or separate arithmetic operations.
        For Jacobi methods, ``"givens"`` uses
        :class:`~b_asic.core_operations.GivensRotation` for paired updates,
        including constant inputs and updates with only one required output.
    mem : bool, default: False
        Use the unnamed input memory and separate ``"D"`` and ``"V"`` output
        memories. Store :math:`\lambda_j` at address :math:`j` and
        :math:`V_{ij}` at row-major address :math:`iN+j` before splitting.
    data_type : {"real", "complex", "split"}, default: "real"
        Read the lower triangle in packed row order. Complex mode uses
        one signal per entry, split mode interleaves real and imaginary
        parts. Both ignore imaginary diagonal inputs.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Split complex product implementation for the sine terms in matrix
        and eigenvector updates. Scaling by the real cosine is unaffected.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs ``A[i,j]`` give the :math:`N(N+1)/2` lower-triangular entries
        in packed row order, including the diagonal.
        Outputs are :math:`N` real eigenvalues ``D[i]`` in unsorted diagonal order,
        followed by the optional eigenvector matrix ``V[i,j]`` in row-major
        order. Column :math:`j` corresponds to ``D[j]``. Only :math:`V` is
        interleaved into ``_real`` and ``_imag`` outputs in split mode,
        including its diagonal.
    """
    _validate_decomposition_arguments(N, pe, allow_givens=method in _JACOBI_METHODS)
    _validate_choice(
        method, "method", (*_JACOBI_METHODS, "block_power", "divide_and_conquer")
    )
    if method in ("block_power", "divide_and_conquer"):
        _positive_int(iterations, "iterations")
    if method == "block_power":
        if use_jacobi_pivot_params:
            raise ValueError("use_jacobi_pivot_params is not supported for block_power")
        if use_jacobi_pivot:
            raise ValueError("use_jacobi_pivot is not supported for block_power")
        if use_jacobi_parameters:
            raise ValueError("use_jacobi_parameters is not supported for block_power")
        _finite_real(shift, "shift")
    elif shift != 0:
        raise ValueError("shift is only supported for block_power")
    _validate_jacobi_arguments(data_type, sweeps, eps_safe, ordering)
    if method in ("block_power", "divide_and_conquer") and ordering != "lexicographic":
        raise ValueError("ordering is only supported for Jacobi methods")

    a = _MatrixArithmetic(data_type, multiplication_method, pe)
    real = _MatrixArithmetic("real", multiplication_method, pe)
    matrix = _hermitian_input(N, mem, a)
    kernel = _JacobiKernel(
        fused=use_jacobi_parameters,
        double_with_addition=double_with_addition,
        use_jacobi_pivot=use_jacobi_pivot,
        use_jacobi_pivot_params=use_jacobi_pivot_params,
        retain_small_pivots=retain_small_pivots,
        check_pivot_threshold=check_pivot_threshold,
    )
    threshold = Constant(eps_safe)
    if method == "block_power":
        diagonal, vectors = _block_power(matrix, iterations, shift, a, real)
        if values_only:
            vectors = []
    elif method == "divide_and_conquer":
        rotations = _givens_tridiagonalize(matrix, a)
        d = [matrix[i][i] for i in range(N)]
        lower = [matrix[i + 1][i] for i in range(N - 1)]
        diagonal, vectors = _solve_tridiagonal(
            d, lower, iterations, threshold, values_only, a, real, kernel
        )
        if vectors:
            _undo_givens(vectors, rotations, a)
    elif method in ("jacobi_one_sided", "jacobi_one_sided_tracked"):
        # Expand the packed Hermitian input as signal references, not extra reads.
        columns = [[a.matrix_entry(matrix, i, j) for j in range(N)] for i in range(N)]
        diagonal = _one_sided_jacobi(
            columns,
            [],
            sweeps,
            threshold,
            a,
            real,
            kernel,
            ordering=ordering,
            track_norms=method == "jacobi_one_sided_tracked",
            values_only=values_only,
        )
        vectors = [] if values_only else columns
    else:
        diagonal = [a.real_signal(matrix[i][i]) for i in range(N)]
        vectors = [] if values_only else _jacobi_identity(N, a)
        # With no other pair to rotate, the pivot stays zero or below threshold.
        if N == 2 and (values_only or not kernel.keep_skipped):
            sweeps = 1
        for sweep in range(sweeps):
            for p, q, keep_p, keep_q in _two_sided_sweep(
                N, ordering, last=sweep == sweeps - 1
            ):
                _jacobi_step(
                    matrix,
                    diagonal,
                    vectors,
                    p,
                    q,
                    threshold,
                    a,
                    real,
                    keep_p,
                    keep_q,
                    kernel,
                )
            _materialize_split(a, vectors)

    if name is None:
        prefix = {
            "block_power": "Block power",
            "divide_and_conquer": "Divide and conquer",
        }.get(method, "Jacobi")
        name = f"{prefix} eigenvalue decomposition"
    return _eigenvalue_graph(diagonal, vectors, name, mem, a, real)


def _hermitian_input(n, mem, a):
    """Read the packed triangle, projecting the diagonal onto the real axis."""
    matrix = [[a.input(i, j, mem) for j in range(i + 1)] for i in range(n)]
    if a.data_type == "complex":
        for i, row in enumerate(matrix):
            row[i] = a.real_part(row[i])
    return matrix


def _eigenvalue_graph(diagonal, vectors, name, mem, a, real):
    N = len(diagonal)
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
    return a.graph(outputs, name)


def tridiagonal_eigenvalue_decomposition(
    N: int,
    name: str | None = None,
    *,
    iterations: int = 20,
    eps_safe: float = 1e-30,
    values_only: bool = False,
    use_jacobi_parameters: bool = False,
    use_jacobi_pivot: bool = False,
    use_jacobi_pivot_params: bool = False,
    retain_small_pivots: bool = True,
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Generate a divide-and-conquer eigensolver for a tridiagonal matrix.

    The real symmetric or complex Hermitian input :math:`T` has
    :math:`T_{ij}=0` for :math:`|i-j|>1`. Its remaining entries are

    .. math::

        T_{ii}=d_i, \qquad T_{i+1,i}=\ell_i, \qquad
        T_{i,i+1}=\overline{\ell_i}.

    After removing any subdiagonal phases, the graph solves a real
    symmetric problem. Each merge combines two smaller eigensystems
    through a rank-one update :math:`\operatorname{diag}(\mu)+\rho zz^T`.
    Here :math:`\mu_k` are the child eigenvalues, :math:`\rho` is the
    magnitude of the coupling at the split, and :math:`z` is formed from
    the boundary rows of the child eigenvector matrices. After deflation,
    the remaining eigenvalues solve the secular equation over the set
    :math:`\mathcal{I}` of active indices:

    .. math::

        1 + \rho \sum_{k \in \mathcal{I}}
            \frac{z_k^2}{\mu_k-\lambda} = 0.

    Parameters
    ----------
    N : int
        Positive matrix dimension. Supply the :math:`N` diagonal entries
        ``d[i]`` followed by the :math:`N-1` subdiagonal entries ``l[i]``
        in increasing order of :math:`i`. No dense reduction is performed.
    name : str, optional
        Graph name. Defaults to ``"Tridiagonal eigenvalue decomposition"``.
    iterations : int, default: 20
        Positive number of rational corrections per secular root at each merge.
        Blocks of size one or two are solved directly.
    eps_safe : float, default: 1e-30
        Positive absolute floor on the scale-dependent deflation tolerance.
    values_only : bool, default: False
        Omit the final eigenvectors. Child boundary rows are still needed.
    use_jacobi_parameters : bool, default: False
        Use :class:`~b_asic.special_arithmetic_operations.JacobiParameters`
        to solve the :math:`2 \times 2` leaves of the divide-and-conquer tree.
    use_jacobi_pivot : bool, default: False
        Use :class:`~b_asic.special_arithmetic_operations.JacobiPivot` with
        zero threshold in :math:`2 \times 2` leaves. The merge tolerance
        is unchanged.
    use_jacobi_pivot_params : bool, default: False
        Use :class:`~b_asic.special_arithmetic_operations.JacobiPivotParams`
        in :math:`2 \times 2` leaves instead of separate pivot and parameter
        operations.
    retain_small_pivots : bool, default: True
        Set the retention parameter of the optional pivot operations.
        The leaves only consume the magnitude, so results are unchanged.
    pe : {"addsub", "mads", None}, optional
        Select AddSub, multiply-add/subtract, or separate arithmetic operations.
    mem : bool, default: False
        Read consecutive addresses in unnamed memory; write :math:`D` and
        :math:`V` in separate memories starting at address zero.
    data_type : {"real", "complex", "split"}, default: "real"
        Hermitian tridiagonals use native complex entries or interleaved
        real and imaginary parts in split mode. Imaginary diagonals are ignored.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Complex product implementation for split arithmetic.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs are the :math:`N` diagonal entries ``d[i]`` followed by the
        :math:`N-1` subdiagonal entries ``l[i]``. Outputs are the :math:`N`
        unsorted real eigenvalues ``D[j]`` (:math:`\lambda_j=D_{jj}`) followed,
        unless ``values_only=True``, by ``V[i,j]`` in row-major order. Column
        :math:`v_j` of :math:`V` satisfies :math:`Tv_j\approx\lambda_j v_j`.

    Notes
    -----
    Follows J. J. Dongarra and D. C. Sorensen, "A Fully Parallel Algorithm
    for the Symmetric Eigenvalue Problem", SIAM J. Sci. Stat. Comput. 8
    (1987), https://doi.org/10.1137/0908018. Independent subtrees
    and secular roots are parallel graph branches. Iteration counts are
    fixed and deflated lanes are masked, not removed at run time.
    """
    _validate_decomposition_arguments(N, pe)
    _positive_int(iterations, "iterations")
    _validate_spectral_arguments(data_type, eps_safe)
    a = _MatrixArithmetic(data_type, multiplication_method, pe)
    real = _MatrixArithmetic("real", multiplication_method, pe)
    d = [a.input(i, i, mem, name=f"d[{i}]", address=i) for i in range(N)]
    if data_type == "complex":
        d = [a.real_part(value) for value in d]
    lower = [
        a.input(i + 1, i, mem, name=f"l[{i}]", address=N + i) for i in range(N - 1)
    ]
    diagonal, vectors = _solve_tridiagonal(
        d,
        lower,
        iterations,
        Constant(eps_safe),
        values_only,
        a,
        real,
        _JacobiKernel(
            use_jacobi_parameters,
            use_jacobi_pivot=use_jacobi_pivot,
            use_jacobi_pivot_params=use_jacobi_pivot_params,
            retain_small_pivots=retain_small_pivots,
        ),
    )
    if name is None:
        name = "Tridiagonal eigenvalue decomposition"
    return _eigenvalue_graph(diagonal, vectors, name, mem, a, real)


def tridiagonalization(
    N: int,
    name: str | None = None,
    *,
    method: Literal["householder", "givens"] = "householder",
    form_q: bool = True,
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Reduce a symmetric or Hermitian matrix to tridiagonal form :math:`A=QTQ^H`.

    The transformation satisfies :math:`Q^H Q=I` and preserves the
    eigenvalues of :math:`A`. Only the diagonal and subdiagonal of
    :math:`T=Q^H A Q` need to be stored:

    .. math::

        T_{ij}=\begin{cases}
            d_i, & i=j, \\
            \ell_j, & i=j+1, \\
            \overline{\ell_i}, & j=i+1, \\
            0, & |i-j|>1.
        \end{cases}

    Parameters
    ----------
    N : int
        Positive matrix dimension. Read the packed lower triangle in row order.
    name : str, optional
        Graph name. Defaults to the method followed by "tridiagonalization".
    method : {"householder", "givens"}, default: "householder"
        Use rank-two Householder updates or adjacent Givens rotations.
    form_q : bool, default: True
        Append the orthogonal or unitary factor :math:`Q`. If ``False``,
        omit the arithmetic for forming :math:`Q`.
    pe : {"addsub", "mads", None}, optional
        Select AddSub, multiply-add/subtract, or separate arithmetic operations.
    mem : bool, default: False
        Read unnamed memory and write :math:`T` and :math:`Q` separately,
        starting at zero.
    data_type : {"real", "complex", "split"}, default: "real"
        Complex mode uses native complex entries. Split mode interleaves
        real and imaginary components. The diagonals of :math:`A` and :math:`T`
        are real; :math:`\ell_i` and the entries of :math:`Q` may be complex.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Complex product implementation for split arithmetic.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs ``A[i,j]`` give the :math:`N(N+1)/2` lower-triangular entries
        in packed row order, including the diagonal.
        Outputs are the :math:`N` entries ``d[i]`` followed by the :math:`N-1` entries
        ``l[i]``, in the input order of
        :func:`tridiagonal_eigenvalue_decomposition`. Optional ``Q[i,j]``
        follows in row-major order. If :math:`Ty=\lambda y`, then
        :math:`Qy` is an eigenvector of :math:`A` with eigenvalue :math:`\lambda`.
    """
    _validate_decomposition_arguments(N, pe)
    _validate_choice(method, "method", ("householder", "givens"))
    a = _MatrixArithmetic(data_type, multiplication_method, pe)
    matrix = _hermitian_input(N, mem, a)
    Q = (
        [[a.constant(int(i == j)) for j in range(N)] for i in range(N)]
        if form_q
        else []
    )
    if method == "householder":
        _householder_tridiagonalize(matrix, Q, a)
    else:
        rotations = _givens_tridiagonalize(matrix, a)
        if form_q:
            _undo_givens(Q, rotations, a)

    outputs = [
        a.output(i, i, matrix[i][i], mem, name=f"d[{i}]", address=i, memory_name="T")
        for i in range(N)
    ]
    outputs.extend(
        a.output(
            i + 1,
            i,
            matrix[i + 1][i],
            mem,
            name=f"l[{i}]",
            address=N + i,
            memory_name="T",
        )
        for i in range(N - 1)
    )
    outputs.extend(
        a.output(
            i,
            j,
            value,
            mem,
            name=f"Q[{i},{j}]",
            address=i * N + j,
            memory_name="Q",
            real_valued=False,
        )
        for i, row in enumerate(Q)
        for j, value in enumerate(row)
    )
    return a.graph(
        outputs, f"{method.capitalize()} tridiagonalization" if name is None else name
    )


def _householder_tridiagonalize(matrix, Q, a):
    r"""Apply :math:`B \gets H B H` to the trailing block via a rank-two update."""
    n = len(matrix)
    reflectors = []
    for k in range(1, n - 1):
        alpha, v, beta = _householder_reflector(
            [matrix[i][k - 1] for i in range(k, n)], a
        )
        matrix[k][k - 1] = alpha
        if Q:
            reflectors.append((k, v, beta))

        # w = beta B v - (beta^2 / 2) (v^H B v) v.
        w = []
        inner = None
        for i, vi in enumerate(v, k):
            product = None
            for j, vj in enumerate(v, k):
                product = _qr_mac(a, product, a.matrix_entry(matrix, i, j), vj)
            w.append(_qr_mac(a, None, beta, product))
            inner = _qr_mac(a, inner, a.conjugate(vi), w[-1], real_valued=True)
        scale = _qr_mac(
            a, None, a.constant(0.5), _qr_mac(a, None, beta, a.real_part(inner))
        )
        w = [_qr_mac(a, wi, scale, vi, False) for wi, vi in zip(w, v, strict=True)]

        # B <- B - v w^H - w v^H. Store only the lower triangle.
        for i, vi in enumerate(v):
            row = matrix[k + i]
            for j in range(i + 1):
                entry = _qr_mac(
                    a, row[k + j], vi, a.conjugate(w[j]), False, real_valued=i == j
                )
                row[k + j] = _qr_mac(
                    a, entry, w[i], a.conjugate(v[j]), False, real_valued=i == j
                )
            row[k + i] = a.real_part(row[k + i])

    for k, v, beta in reversed(reflectors):
        _apply_reflector(Q, k, range(k, n), v, beta, a)


def _undo_givens(vectors, rotations, a):
    """Apply the inverse of the tridiagonalizing rotations to each column."""
    for p, q, c, s in reversed(rotations):
        ch, neg_s = a.conjugate(c), -s
        for j in range(len(vectors)):
            vectors[p][j], vectors[q][j] = _qr_rotate(
                a, vectors[p][j], vectors[q][j], ch, neg_s
            )


def _givens_tridiagonalize(matrix, a):
    r"""Apply :math:`A \gets G A G^H` and record :math:`G` for recovery."""
    n = len(matrix)
    rotations = []
    for k in range(n - 2):
        for q in range(n - 1, k + 1, -1):
            p = q - 1
            norm, c, s, _ = _givens_coefficients(a, matrix[p][k], matrix[q][k])
            matrix[p][k] = norm
            rotations.append((p, q, c, s))
            for j in range(k + 1, p):
                matrix[p][j], matrix[q][j] = _qr_rotate(
                    a, matrix[p][j], matrix[q][j], c, s
                )
            ch, sh = a.conjugate(c), a.conjugate(s)
            for i in range(q + 1, n):
                matrix[i][p], matrix[i][q] = _qr_rotate(
                    a, matrix[i][p], matrix[i][q], ch, sh
                )
            x, y = _qr_rotate(a, matrix[p][p], matrix[q][p], c, s)
            u, v = _qr_rotate(a, a.conjugate(matrix[q][p]), matrix[q][q], c, s)
            matrix[p][p] = a.real_part(_qr_mac(a, _qr_mac(a, None, ch, x), sh, u))
            matrix[q][p], diagonal = _qr_rotate(a, y, v, ch, sh)
            matrix[q][q] = a.real_part(diagonal)
    return rotations


def _solve_tridiagonal(d, lower, iterations, threshold, values_only, a, real, kernel):
    """Remove subdiagonal phases, solve in real arithmetic, then restore phases."""
    phases = [a.constant(1)] if a.data_type != "real" and not values_only else []
    edges = []
    for entry in lower:
        edges.append(_real_or_magnitude(entry, a))
        if not phases:
            continue
        if a.has_imaginary(entry):
            inverse, zero = _safe_norm_reciprocal(a, edges[-1])
            unit = _qr_mac(a, zero, entry, inverse)
            phases.append(_qr_mac(a, None, phases[-1], unit))
        else:
            phases.append(phases[-1])
    diagonal, basis = _divide_tridiagonal(
        [a.real_signal(value) for value in d],
        edges,
        iterations,
        threshold,
        real,
        kernel,
        rows=range(0 if values_only else len(d)),
    )
    vectors = list(basis.values())
    for i, phase in enumerate(phases):
        vectors[i] = [_qr_mac(a, None, phase, a.from_components(v)) for v in vectors[i]]
    return diagonal, vectors


def _divide_tridiagonal(d, edges, iterations, threshold, real, kernel, *, rows):
    """Solve both children independently; retain only requested and boundary rows."""
    n = len(d)
    if n == 1:
        return d, {i: [Constant(1)] for i in rows}
    if n == 2:
        delta = _qr_addsub(real, d[1], d[0], False)
        c, s, shift, _, _ = _jacobi_parameters(
            edges[0], real, delta, None, real, kernel, need_rotation=bool(rows)
        )
        _jacobi_shift(d, 0, 1, shift, real)
        if not rows:
            return d, {}
        return d, {i: [c, s] if i == 0 else [-s, c] for i in rows}

    # T = diag(T1, T2) + rho * u u^T, u = [e_last; sign(beta) e_first].
    k = n // 2
    beta = edges[k - 1]
    rho = Absolute(beta, real_valued=True)
    for i in (k - 1, k):
        d[i] = _qr_addsub(real, d[i], rho, False)
    left, q1 = _divide_tridiagonal(
        d[:k],
        edges[: k - 1],
        iterations,
        threshold,
        real,
        kernel,
        rows=sorted({i for i in rows if i < k} | {k - 1}),
    )
    right, q2 = _divide_tridiagonal(
        d[k:],
        edges[k:],
        iterations,
        threshold,
        real,
        kernel,
        rows=sorted({i - k for i in rows if i >= k} | {0}),
    )
    z = q1[k - 1] + [ConditionalNegation(v, beta, zero_at_zero=False) for v in q2[0]]
    basis = {
        i: q1[i] + [Constant(0)] * (n - k) if i < k else [Constant(0)] * k + q2[i - k]
        for i in rows
    }
    poles = left + right
    _deflate_poles(poles, z, basis, rho, threshold, real)
    weights = [_qr_mac(real, None, rho, _qr_mac(real, None, v, v)) for v in z]
    active = [GreaterThan(w, Constant(0)) for w in weights]
    values = []
    vectors = {i: [] for i in rows}
    for i in range(n):
        value, distances = _secular_root(
            poles, weights, active, rho, i, iterations, real, form_vector=bool(rows)
        )
        values.append(Select(active[i], value, poles[i]))
        if not rows:
            continue
        # Eq. (3.3): use the updated differences, not rounded d[j] - value.
        column = [
            _qr_mac(real, None, v, SafeReciprocal(gap, real_valued=True))
            for v, gap in zip(z, distances, strict=True)
        ]
        length = _column_norm(real, column[0], column[1:])
        inv = SafeReciprocal(length, real_valued=True)
        for j, row in basis.items():
            entry = None
            for x, y in zip(row, column, strict=True):
                entry = _qr_mac(real, entry, x, y)
            vectors[j].append(
                Select(active[i], _qr_mac(real, None, entry, inv), row[i])
            )
    return values, vectors


def _deflate_poles(d, z, basis, rho, threshold, real):
    """Sort eigenpairs, then rotate negligible adjacent couplings away (section 4)."""
    n = len(d)
    # Parallel odd/even compare-exchange layers permute the basis with the poles.
    for layer in range(n):
        for i in range(layer % 2, n - 1, 2):
            swap = GreaterThan(d[i], d[i + 1])
            for row in (d, z, *basis.values()):
                x, y = row[i : i + 2]
                row[i], row[i + 1] = _swap_data(swap, x, y)

    # Our z has norm sqrt(2), not one. Bound ||T|| by ||D|| + 2 rho.
    scale = Max(Absolute(d[0], real_valued=True), Absolute(d[-1], real_valued=True))
    scale = _qr_addsub(real, scale, 2 * rho)
    tol = Max(threshold, (8 * math.ulp(1.0)) * scale)
    for i, v in enumerate(z):
        coupling = _qr_mac(real, None, rho, Absolute(v, real_valued=True))
        z[i] = ConstantSemiSelect(
            0, GreaterThan(math.sqrt(2) * coupling, tol), v, constant_on_true=False
        )

    # Carry the surviving component to the right, also across zero weights.
    for i in range(n - 1):
        j = i + 1
        norm, c, s, _ = _givens_coefficients(real, z[j], -z[i])
        gap = _qr_addsub(real, d[j], d[i], False)
        gs = _qr_mac(real, None, gap, s)
        error = Absolute(_qr_mac(real, None, gs, c), real_valued=True)
        merge = GreaterThanOrEqual(tol, error)
        shift = ConstantSemiSelect(
            0, merge, _qr_mac(real, None, gs, s), constant_on_true=False
        )
        d[i] = _qr_addsub(real, d[i], shift)
        d[j] = _qr_addsub(real, d[j], shift, False)
        z[i], z[j] = ConstantSemiSelect(0, merge, z[i]), Select(merge, norm, z[j])
        for row in basis.values():
            x, y = _qr_rotate(real, row[i], row[j], c, s)
            row[i], row[j] = Select(merge, x, row[i]), Select(merge, y, row[j])


def _secular_root(d, weights, active, rho, i, iterations, real, *, form_vector):
    """Emit one independent rational iteration lane, equations (3.4)-(3.5)."""
    # Distances to deflated poles do not bound this root. Beyond the last
    # active pole a fictitious right endpoint at 4 rho exceeds the update norm.
    gap = 4 * rho
    for j in range(len(d) - 1, i, -1):
        gap = Select(active[j], _qr_addsub(real, d[j], d[i], False), gap)
    # A lower bound: retain only the i-th term on the left and put all
    # remaining mass at the nearest pole on the right.
    fraction = _qr_mac(
        real,
        None,
        weights[i],
        SafeReciprocal(_qr_addsub(real, gap, 2 * rho), real_valued=True),
    )
    offset = _qr_mac(real, None, fraction, gap)
    distances = [
        _qr_addsub(real, _qr_addsub(real, pole, d[i], False), offset, False)
        if j != i
        else -offset
        for j, pole in enumerate(d)
    ]
    g = _qr_addsub(real, gap, offset, False) if i < len(d) - 1 else None
    for step in range(iterations):
        # L = -psi, R = 1 + phi. Both sums have nonnegative terms.
        left = left_deriv = right_deriv = None
        right = Constant(1)
        for j, w in enumerate(weights):
            inv = SafeReciprocal(
                -distances[j] if j <= i else distances[j], real_valued=True
            )
            term = _qr_mac(real, None, w, inv)
            if j <= i:
                left = term if left is None else _qr_addsub(real, left, term)
                left_deriv = _qr_mac(real, left_deriv, term, inv)
            else:
                right = _qr_addsub(real, right, term)
                right_deriv = _qr_mac(real, right_deriv, term, inv)

        # Match L/(1 + tau/h) to R + R' tau/(1 - tau/g).
        # The smaller quadratic root is evaluated without subtraction.
        h = _qr_mac(real, None, left, SafeReciprocal(left_deriv, real_valued=True))
        residual = ConstantSemiSelect(
            0,
            active[i],
            Max(Constant(0), _qr_addsub(real, left, right, False)),
            constant_on_true=False,
        )
        x = _qr_mac(real, None, residual, h)
        if g is None:
            tau = x  # R = 1
        else:
            cg = _qr_mac(real, None, right_deriv, g)
            y = _qr_mac(real, _qr_mac(real, None, right, g), cg, h)
            cross = _qr_mac(real, None, cg, _qr_addsub(real, g, h))
            radical = SquareRoot(_qr_mac(real, None, x, cross), real_valued=True)
            disc = Hypot(_qr_addsub(real, x, y, False), 2 * radical)
            denom = _qr_addsub(real, _qr_addsub(real, x, y), disc)
            ratio = _qr_mac(real, None, 2 * x, SafeReciprocal(denom, real_valued=True))
            # Leave a gap even if the step rounds to one. The predecessor
            # of one in BF16 is also representable in FP16, FP32 and FP64.
            tau = _qr_mac(real, None, Min(ratio, Constant(1 - 2**-8)), g)
            if step + 1 < iterations:
                g = _qr_addsub(real, g, tau, False)
        for j in range(len(d)):
            if form_vector or step + 1 < iterations or j == i:
                distances[j] = _qr_addsub(real, distances[j], tau, False)
    return _qr_addsub(real, d[i], distances[i], False), distances


def _gram_matrix(matrix, a):
    """Build the lower triangle of A^H A, sharing conjugates across products."""
    gram = [[None] * (i + 1) for i in range(len(matrix[0]))]
    for row in matrix:
        for i, value in enumerate(row):
            left = a.conjugate(value)
            for j in range(i + 1):
                gram[i][j] = _qr_mac(a, gram[i][j], left, row[j], real_valued=i == j)
    return gram


def _cholesky_qr_pass(matrix, a, *, form_q=True, diagonal=True):
    """Factor the Gram matrix and optionally solve Q R = A along each row."""
    gram = _gram_matrix(matrix, a)
    L, inv_diag = _cholesky_decomposition(gram, a, diagonal=diagonal)
    n = len(gram)
    # R = L^H. Share each conjugated entry across all right-hand sides.
    R = [[None] * n for _ in range(n)]
    pivots = [inv_diag[j][j] for j in range(n)]
    for j in range(n):
        R[j][j] = L[j][j]
        for i in range(j):
            R[i][j] = a.conjugate(L[j][i])
    if not form_q:
        return R, None, pivots

    Q = []
    for row in matrix:
        q_row = []
        for j, value in enumerate(row):
            for k in range(j):
                value = _qr_mac(a, value, q_row[k], R[k][j], False)
            q_row.append(_qr_mac(a, None, value, pivots[j]))
        Q.append(q_row)
    _materialize_split(a, Q)
    return R, Q, pivots


def _cholesky_qr(matrix, a, method, *, form_q, for_inverse):
    """Combine the upper factors in reverse pass order, R = R2 R1."""
    twice = method == "cholesky2"
    R, Q, pivots = _cholesky_qr_pass(
        matrix, a, form_q=form_q or twice, diagonal=twice or not for_inverse
    )
    if twice:
        R2, Q, pivots2 = _cholesky_qr_pass(Q, a, form_q=form_q)
        # Ascending rows allow overwriting R1 without losing later operands.
        for i in range(len(R)):
            if for_inverse:
                # The inverse kernels read only the reciprocal diagonal.
                pivots[i] = _qr_mac(a, None, pivots[i], pivots2[i])
                R[i][i] = None
            else:
                R[i][i] = _qr_mac(a, None, R2[i][i], R[i][i])
            for j in range(i + 1, len(R)):
                entry = None
                for k in range(i, j + 1):
                    entry = _qr_mac(a, entry, R2[i][k], R[k][j])
                R[i][j] = entry
    QH = (
        [[a.conjugate(x, lazy=True) for x in col] for col in zip(*Q, strict=True)]
        if form_q
        else None
    )
    return R, QH, [], pivots if for_inverse else [], []


def _block_power(packed, iterations, shift, a, real):
    """Orthogonal iteration with Cholesky QR on a shifted Hermitian matrix."""
    n = len(packed)
    matrix = [[a.matrix_entry(packed, i, j) for j in range(n)] for i in range(n)]
    # The first product A @ I is just the expanded input.
    Z = matrix
    for _ in range(iterations):
        _, V, _ = _cholesky_qr_pass(Z, a, diagonal=False)

        # The last product is reused by the Rayleigh quotients.
        Z = []
        for row in matrix:
            z_row = []
            for j in range(n):
                entry = None
                for k, value in enumerate(row):
                    entry = _qr_mac(a, entry, value, V[k][j])
                z_row.append(entry)
            Z.append(z_row)

    diagonal = []
    for j in range(n):
        quotient = None
        for i in range(n):
            quotient = _qr_mac(
                a, quotient, a.conjugate(V[i][j]), Z[i][j], real_valued=True
            )
        value = a.real_signal(a.real_part(quotient))
        if shift:
            value = _qr_addsub(real, value, Constant(shift), False)
        diagonal.append(value)
    return diagonal, V


def singular_value_decomposition(
    M: int,
    N: int | None = None,
    name: str | None = None,
    *,
    method: Literal[
        "jacobi_one_sided", "jacobi_one_sided_tracked", "jacobi_two_sided"
    ] = "jacobi_one_sided",
    ordering: Literal["lexicographic", "round_robin", "systolic"] = "lexicographic",
    sweeps: int = 6,
    eps_safe: float = 1e-30,
    values_only: bool = False,
    double_with_addition: bool = False,
    use_jacobi_parameters: bool = False,
    use_jacobi_pivot: bool = False,
    use_jacobi_pivot_params: bool = False,
    retain_small_pivots: bool = True,
    check_pivot_threshold: bool = True,
    pe: Literal["addsub", "mads", "givens"] | None = None,
    mem: bool = False,
    data_type: Literal["real", "complex", "split"] = "real",
    multiplication_method: Literal["four", "three", "threealt"] = "four",
) -> SFG:
    r"""
    Generate a fixed-sweep cyclic Jacobi SVD :math:`A \approx U \Sigma V^H`.

    For an :math:`M \times N` matrix :math:`A`, the diagonal entries
    :math:`\sigma_j=\Sigma_{jj}\ge 0` are the estimated singular values.
    The corresponding columns :math:`u_j` and :math:`v_j` of :math:`U`
    and :math:`V` satisfy

    .. math::

        A v_j \approx \sigma_j u_j, \qquad
        A \approx \sum_{j=0}^{N-1} \sigma_j u_j v_j^H.

    Parameters
    ----------
    M : int
        Positive number of rows of :math:`A`.
    N : int, optional
        Positive number of columns of :math:`A`. Defaults to :math:`M`.
        The default one-sided method also supports wide matrices (:math:`M<N`).
        The tracked one-sided method requires :math:`M \ge N`, and two-sided
        Jacobi requires :math:`M=N`.
    name : str, optional
        Graph name. Defaults to ``"Jacobi singular value decomposition"``.
    method : str, default: "jacobi_one_sided"
        One-sided Jacobi rotates pairs of columns of :math:`B=AV` to make
        them orthogonal. For column :math:`b_j` of :math:`B`, the graph
        estimates :math:`\sigma_j=\lVert b_j\rVert_2` and normalizes
        :math:`u_j=b_j/\sigma_j` subject to ``eps_safe``.
        ``"jacobi_one_sided"`` recomputes norms for each pair of columns;
        ``"jacobi_one_sided_tracked"`` updates their squares incrementally
        (Hestenes).

        ``"jacobi_two_sided"`` applies left and right rotations to diagonalize
        each :math:`2 \times 2` pivot block of :math:`B=U^H A V`.
        See :ref:`svd-evd-methods`.
    ordering : {"lexicographic", "round_robin", "systolic"}, default: "lexicographic"
        Jacobi pivot order. Round-robin uses a fixed index and a rotating
        ring. Systolic uses alternating odd/even nearest-neighbor exchanges.
        Disjoint pairs in a round have independent rotation parameters.
    sweeps : int, default: 6
        Positive number of unrolled sweeps over all pairs
        :math:`0 \le p < q < N`. For two-sided Jacobi with :math:`N=2`,
        only the first sweep is needed.
    eps_safe : float, default: 1e-30
        Positive finite absolute threshold :math:`\varepsilon`. By default,
        the graph skips a rotation if :math:`|b_q^H b_p|<\varepsilon`
        (one-sided) or :math:`\max(|B_{pq}|,|B_{qp}|)<\varepsilon`
        (two-sided). One-sided methods return :math:`u_j=0` when
        :math:`\sigma_j<\varepsilon`.
    values_only : bool, default: False
        Output only the :math:`N` real singular values. Omit singular vector
        accumulation, normalization, phase correction and memories ``"U"``
        and ``"V"``.
    double_with_addition : bool, default: False
        Compute :math:`2r` as :math:`r+r` for Gram pivot magnitude :math:`r`.
    use_jacobi_parameters : bool, default: False
        Use :class:`~b_asic.special_arithmetic_operations.JacobiParameters`
        for Jacobi pivots, including both half angles in real two-sided SVD.
        The fused operation handles doubling internally. The surrounding
        arithmetic still uses ``pe``.
    use_jacobi_pivot : bool, default: False
        Use :class:`~b_asic.special_arithmetic_operations.JacobiPivot` with
        ``eps_safe`` for one-sided Gram pivots or for both off-diagonal
        entries of a two-sided block. Either entry can activate the block.
    use_jacobi_pivot_params : bool, default: False
        Use :class:`~b_asic.special_arithmetic_operations.JacobiPivotParams`
        for Gram pivots or both real half angles. The two-sided block test
        and complex phase correction remain external.
    retain_small_pivots : bool, default: True
        If ``False``, clear both off-diagonal entries even for skipped two-sided
        blocks. This approximation is independent of ``use_jacobi_pivot``.
        One-sided Gram pivots are not stored.
    check_pivot_threshold : bool, default: True
        If ``False``, rotate every nonzero Gram pivot or off-diagonal block,
        without applying ``eps_safe`` to the pivot. Column normalization
        still uses ``eps_safe``.
    pe : {"addsub", "mads", "givens", None}, optional
        Select AddSub, multiply-add/subtract, or separate arithmetic operations.
        With ``"givens"``, use :class:`~b_asic.core_operations.GivensRotation`
        for paired updates, including constant inputs and updates with only
        one required output.
    mem : bool, default: False
        Use separate memories ``"A"``, ``"sigma"``, ``"U"`` and ``"V"`` starting
        at zero. Store :math:`\sigma_j` at address :math:`j` and matrix entries
        at row-major address :math:`iN+j` before splitting.
    data_type : {"real", "complex", "split"}, default: "real"
        Use real signals, native complex signals, or interleaved real and
        imaginary signals for :math:`A`, :math:`U` and :math:`V`. Singular
        values are always real. Split entries occupy consecutive addresses,
        including on the diagonal.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Split complex product implementation.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Row-major inputs ``A[i,j]`` for :math:`A` of size :math:`M \times N`. Outputs
        are :math:`N` real unsorted values ``sigma[j]``, optionally followed
        by ``U[i,j]`` of size :math:`M \times N` and ``V[i,j]`` of size
        :math:`N \times N`, both in row-major order. Column :math:`j` of
        each factor corresponds to ``sigma[j]``. The graph returns :math:`V`,
        not :math:`V^H`.

    Notes
    -----
    Tracked norms can lose relative accuracy near rank deficiency. Use
    ``"jacobi_one_sided"`` to compute the final norms directly with
    :class:`~b_asic.core_operations.Hypot`.
    """
    _positive_int(M, "M")
    N = M if N is None else N
    _validate_decomposition_arguments(N, pe, allow_givens=True)
    _validate_jacobi_arguments(data_type, sweeps, eps_safe, ordering)
    _validate_choice(method, "method", _JACOBI_METHODS)
    if method == "jacobi_one_sided_tracked" and M < N:
        raise ValueError("Hestenes requires M >= N")
    if method == "jacobi_two_sided" and M != N:
        raise ValueError("Two-sided Jacobi requires a square matrix")

    a = _MatrixArithmetic(data_type, multiplication_method, pe)
    real = _MatrixArithmetic("real", multiplication_method, pe)
    matrix = [
        [
            a.input(i, j, mem, address=i * N + j, memory_name="A", real_valued=False)
            for j in range(N)
        ]
        for i in range(M)
    ]
    kernel = _JacobiKernel(
        fused=use_jacobi_parameters,
        double_with_addition=double_with_addition,
        use_jacobi_pivot=use_jacobi_pivot,
        use_jacobi_pivot_params=use_jacobi_pivot_params,
        retain_small_pivots=retain_small_pivots,
        check_pivot_threshold=check_pivot_threshold,
    )
    threshold = Constant(eps_safe)
    V = [] if values_only else _jacobi_identity(N, a)
    if method == "jacobi_two_sided":
        U = [] if values_only else _jacobi_identity(N, a)
        # A single pair stays diagonal (or below threshold) after its first visit.
        if N == 2:
            sweeps = 1
        for sweep in range(sweeps):
            for p, q, keep_p, keep_q in _two_sided_sweep(
                N, ordering, last=sweep == sweeps - 1
            ):
                _two_sided_step(
                    matrix,
                    U,
                    V,
                    p,
                    q,
                    threshold,
                    a,
                    real,
                    keep_p,
                    keep_q,
                    kernel,
                )
            _materialize_split(a, matrix, U, V)
        sigma = _svd_diagonal(matrix, U, a)
    else:
        U = [] if values_only else matrix
        sigma = _one_sided_jacobi(
            matrix,
            V,
            sweeps,
            threshold,
            a,
            real,
            kernel,
            ordering=ordering,
            track_norms=method == "jacobi_one_sided_tracked",
            values_only=values_only,
        )

    outputs = [
        real.output(
            j, j, value, mem, name=f"sigma[{j}]", address=j, memory_name="sigma"
        )
        for j, value in enumerate(sigma)
    ]
    outputs.extend(
        a.output(
            i,
            j,
            value,
            mem,
            name=f"{factor}[{i},{j}]",
            address=i * N + j,
            memory_name=factor,
            real_valued=False,
        )
        for factor, rows in (("U", U), ("V", V))
        for i, row in enumerate(rows)
        for j, value in enumerate(row)
    )
    return a.graph(
        outputs, "Jacobi singular value decomposition" if name is None else name
    )


def _jacobi_rounds(n, ordering):
    """Yield disjoint pivot pairs in logical column indices with :math:`p < q`."""
    if ordering == "lexicographic":
        for p in range(n - 1):
            for q in range(p + 1, n):
                yield ((p, q),)
    elif ordering == "round_robin":
        # Fix slot zero; an extra slot gives each odd-size column one bye.
        slots = list(range(n + n % 2))
        for _ in range(len(slots) - 1):
            pairs = []
            for j in range(len(slots) // 2):
                p, q = sorted((slots[j], slots[-1 - j]))
                if q < n:
                    pairs.append((p, q))
            if pairs:
                yield tuple(pairs)
            slots.insert(1, slots.pop())
    else:
        # Odd-even transposition: labels cross once as the line reverses.
        slots = list(range(n))
        for stage in range(n):
            pairs = []
            for j in range(stage % 2, n - 1, 2):
                p, q = slots[j], slots[j + 1]
                pairs.append((p, q))
                slots[j], slots[j + 1] = q, p
            if pairs:
                yield tuple(pairs)


def _two_sided_sweep(n, ordering, *, last):
    """Find which off-diagonal entries each rotation must leave for later pivots."""
    pairs = [pair for stage in _jacobi_rounds(n, ordering) for pair in stage]
    if not last:
        for p, q in pairs:
            yield p, q, range(n), range(n)
        return

    # Work backwards from the diagonal outputs. Either side of a rotated
    # pair needs both inputs. For SVD the same pattern applies to both
    # triangles, since a pivot reads its entire 2-by-2 block.
    needed = [set() for _ in range(n)]
    steps = []
    for p, q in reversed(pairs):
        steps.append((p, q, needed[p].copy(), needed[q].copy()))
        for k in (needed[p] | needed[q]) - {p, q}:
            needed[k].update((p, q))
            needed[p].add(k)
            needed[q].add(k)
        needed[p].add(q)
        needed[q].add(p)
    yield from reversed(steps)


def _jacobi_identity(n, a):
    """Keep the identity explicit for Givens PEs and implicit otherwise."""
    if a.pe == "givens":
        return [[a.constant(int(i == j)) for j in range(n)] for i in range(n)]
    return [[a.constant(1)]] if n == 1 else [[None] * n for _ in range(n)]


def _materialize_split(a, *matrices):
    """Bound the depth of lazy split expressions to one sweep."""
    if a.data_type == "split":
        for matrix in matrices:
            for row in matrix:
                for value in row:
                    if value is not None:
                        a.components(value)


def _one_sided_jacobi(
    matrix,
    vectors,
    sweeps,
    threshold,
    a,
    real,
    kernel,
    *,
    ordering,
    track_norms,
    values_only,
):
    """Rotate columns in place; only SVD needs a separate right factor."""
    n = len(matrix[0])
    norms = [_svd_squared_norm(matrix, j, a) for j in range(n)] if track_norms else None
    for sweep in range(sweeps):
        # Tracked values do not need a column after its last dot product.
        prune = track_norms and values_only and sweep == sweeps - 1
        remaining = [n - 1] * n
        for stage in _jacobi_rounds(n, ordering):
            for p, q in stage:
                remaining[p] -= 1
                remaining[q] -= 1
                keep_p = not prune or remaining[p] > 0
                keep_q = not prune or remaining[q] > 0
                rotation = _svd_gram_rotation(
                    matrix,
                    p,
                    q,
                    norms,
                    threshold,
                    a,
                    real,
                    kernel,
                    tangent_only=not (keep_p or keep_q),
                )
                if rotation is not None:
                    _jacobi_rotate_columns(
                        matrix, p, q, rotation, a, keep_p=keep_p, keep_q=keep_q
                    )
                    _jacobi_rotate_columns(vectors, p, q, rotation, a)
        _materialize_split(a, vectors)
    return _svd_normalize(matrix, norms, threshold, a, values_only=values_only)


def _svd_squared_norm(rows, j, a):
    return a.real_signal(_qr_squared_norm(a, (row[j] for row in rows)))


def _svd_gram_rotation(
    rows,
    p,
    q,
    norms,
    threshold,
    a,
    real,
    kernel,
    *,
    active=None,
    tangent_only=False,
):
    """Diagonalize the Gram block of two columns, optionally tracking its diagonal."""
    if norms is None:
        alpha = _svd_squared_norm(rows, p, a)
        beta = _svd_squared_norm(rows, q, a)
    else:
        alpha, beta = norms[p], norms[q]
    # The shared kernel takes the lower Gram entry, i.e. conjugate(gamma).
    pivot = None
    for row in rows:
        pivot = _qr_mac(a, pivot, a.conjugate(row[q]), row[p])
    delta = _qr_addsub(real, beta, alpha, False)
    c, s, shift, safe_r, _ = _jacobi_parameters(
        pivot,
        a,
        delta,
        threshold,
        real,
        kernel,
        gate=active,
        need_rotation=not tangent_only,
        need_shift=norms is not None,
    )
    if norms is not None:
        _jacobi_shift(norms, p, q, shift, real)
        if tangent_only:
            return None
    return _jacobi_rotation(pivot, c, s, safe_r, a, kernel)


def _magnitude(value, a):
    """Keep native complex magnitudes intact until conversion to real arithmetic."""
    if a.data_type == "complex":
        return Absolute(value)
    if a.has_imaginary(value):
        return Hypot(*a.components(value))
    return Absolute(a.real_signal(value), real_valued=True)


def _real_or_magnitude(value, a):
    """Preserve signed real inputs to real kernels, removing only complex phases."""
    return _magnitude(value, a) if a.has_imaginary(value) else a.real_signal(value)


def _column_norm(arithmetic, leading, tail):
    """Accumulate a real column length without forming any unscaled squares."""
    length = leading
    for value in tail:
        length = Hypot(length, _real_or_magnitude(value, arithmetic))
    return length


def _svd_normalize(U, norms, threshold, a, *, values_only):
    """Extract final column lengths and scale :math:`U` in place."""
    sigma = []
    for j in range(len(U[0])):
        if norms is None:
            length = _column_norm(a, _magnitude(U[0][j], a), (row[j] for row in U[1:]))
        else:
            length = SquareRoot(Max(norms[j], Constant(0)), real_valued=True)
        sigma.append(length)
        if values_only:
            continue
        active = GreaterThanOrEqual(length, threshold)
        safe = ConstantSemiSelect(1, active, length, constant_on_true=False)
        inv = a.from_components(
            ConstantSemiSelect(
                0, active, Reciprocal(safe, real_valued=True), constant_on_true=False
            )
        )
        for row in U:
            row[j] = _qr_mac(a, None, row[j], inv)
    return sigma


def _jacobi_ratio(numerator, denominator, real, kernel):
    """Without a cutoff, even a bounded ratio can overflow via a reciprocal."""
    if not kernel.check_pivot_threshold:
        return Division(numerator, denominator, real_valued=True)
    inv = Reciprocal(denominator, real_valued=True)
    return _qr_mac(real, None, numerator, inv)


def _svd_half_angle(num, den, active, real, kernel):
    r"""
    Return the cosine and sine of the half angle :math:`\tfrac12\arctan(x/y)`.

    Here :math:`x` and :math:`y` are ``num`` and ``den``. A zero pair
    gives the identity rotation.
    """
    if kernel.use_jacobi_pivot_params:
        # The block test already gated both angles. Pass the signed half
        # numerator so the operation can apply its sign to the sine.
        pivot = ConstantSemiSelect(0, active, 0.5 * num, constant_on_true=False)
        c, s, shift, residual = JacobiPivotParams(den, pivot).outputs
        Sink(shift)
        Sink(residual)
        return c, s
    if kernel.fused:
        # Use 2r = |num| and restore the numerator sign on the sine.
        r = ConstantSemiSelect(
            0, active, 0.5 * Absolute(num, real_valued=True), constant_on_true=False
        )
        c, s, shift = JacobiParameters(den, r).outputs
        Sink(shift)
        return c, ConditionalNegation(s, num, zero_at_zero=False)
    divisor = _qr_addsub(real, Absolute(den, real_valued=True), Hypot(den, num))
    # Copy the denominator sign without multiplying two potentially tiny values.
    signed = ConditionalNegation(num, den, zero_at_zero=False)
    ratio = _jacobi_ratio(signed, real.replace_zero(divisor), real, kernel)
    t = ConstantSemiSelect(0, active, ratio, constant_on_true=False)
    return _jacobi_cos_sin(t, real)


def _svd_real_rotations(x, y, z, w, active, real, kernel):
    r"""
    Find rotations :math:`L,R` that diagonalize a real pivot block.

    The transformed block is :math:`L^T B R`, with
    :math:`B=\begin{bmatrix} x & y \\ z & w \end{bmatrix}`.
    """
    cm, sm = _svd_half_angle(
        _qr_addsub(real, z, y, False), _qr_addsub(real, x, w), active, real, kernel
    )
    cp, sp = _svd_half_angle(
        _qr_addsub(real, z, y), _qr_addsub(real, w, x, False), active, real, kernel
    )
    if real.pe == "givens":
        cl, sl = _qr_rotate(real, cp, sp, cm, sm)
        sr, cr = _qr_rotate(real, sp, cp, cm, sm)
        return (cl, cl, sl, sl), (cr, cr, sr, sr)
    cc = _qr_mac(real, None, cm, cp)
    ss = _qr_mac(real, None, sm, sp)
    cs = _qr_mac(real, None, cm, sp)
    sc = _qr_mac(real, None, sm, cp)
    cl, sl = _qr_addsub(real, cc, ss), _qr_addsub(real, cs, sc, False)
    cr, sr = _qr_addsub(real, cc, ss, False), _qr_addsub(real, cs, sc)
    return (cl, cl, sl, sl), (cr, cr, sr, sr)


def _swap_data(active, left, right):
    """Use one exchange for variable data, retaining literal specialization."""
    if left is right:
        return left, right
    if isinstance(left, Constant) or isinstance(right, Constant):
        return _select_data(active, right, left), _select_data(active, left, right)
    return ConditionalSwap(active, left, right).outputs


def _swap_scalar(active, left, right, a):
    """Exchange two matrix entries, sharing control across split components."""
    if left is right or a.data_type != "split":
        return _swap_data(active, left, right)
    lr, li = a.components(left)
    rr, ri = a.components(right)
    lr, rr = _swap_data(active, lr, rr)
    if li is not None or ri is not None:
        li, ri = _swap_data(
            active,
            li if li is not None else Constant(0),
            ri if ri is not None else Constant(0),
        )
    return a.from_components(lr, li), a.from_components(rr, ri)


def _select_scalar(active, yes, no, a):
    """Select a scalar, operating componentwise only in split mode."""
    if yes is no:
        return yes
    if a.data_type != "split":
        return _select_data(active, yes, no)
    yr, yi = a.components(yes)
    nr, ni = a.components(no)
    re = _select_data(active, yr, nr)
    if yi is None and ni is None:
        return a.from_components(re)
    return a.from_components(
        re,
        _select_data(
            active,
            yi if yi is not None else Constant(0),
            ni if ni is not None else Constant(0),
        ),
    )


def _svd_complex_left(x, y, z, w, active, a):
    """Complete an orthogonalized complex block to a unitary left rotation."""
    # Normalize the longer column so a rank-one block never needs its null vector.
    first = Hypot(_magnitude(x, a), _magnitude(z, a))
    second = Hypot(_magnitude(y, a), _magnitude(w, a))
    use_first = GreaterThanOrEqual(first, second)
    length = Select(use_first, first, second)
    inv = a.from_components(SafeReciprocal(length, real_valued=True))
    c = _select_scalar(use_first, x, a.conjugate(w), a)
    s = _select_scalar(use_first, -a.conjugate(z), y, a)
    c = _select_scalar(active, _qr_mac(a, None, c, inv), a.constant(1), a)
    s = _select_scalar(active, _qr_mac(a, None, s, inv), a.constant(0), a)
    return c, a.conjugate(c, lazy=True), a.conjugate(s), s


def _two_sided_step(matrix, U, V, p, q, threshold, a, real, keep_p, keep_q, kernel):
    """Diagonalize a block and update :math:`U` and :math:`V` accordingly."""
    x, y = matrix[p][p], matrix[p][q]
    z, w = matrix[q][p], matrix[q][q]
    if kernel.use_jacobi_pivot:
        # Test both entries but keep the block decision shared: even a
        # subthreshold entry participates if the opposite entry is active.
        ry, _, _ = _jacobi_pivot(y, a, threshold, kernel, False)
        rz, _, _ = _jacobi_pivot(z, a, threshold, kernel, False)
        active = GreaterThan(Max(ry, rz), Constant(0))
    else:
        size = Max(_magnitude(y, a), _magnitude(z, a))
        active = (
            GreaterThanOrEqual(size, threshold)
            if kernel.check_pivot_threshold
            else GreaterThan(size, Constant(0))
        )
    if a.data_type == "real":
        left, right = _svd_real_rotations(x, y, z, w, active, real, kernel)
    else:
        # The threshold here is on the block entries, not the Gram product.
        right = _svd_gram_rotation(
            (matrix[p], matrix[q]),
            p,
            q,
            None,
            None,
            a,
            real,
            kernel,
            active=active,
        )

    # Apply R first so the complex left rotation can use the orthogonal columns.
    _jacobi_rotate_columns((matrix[p], matrix[q]), p, q, right, a)
    for k, row in enumerate(matrix):
        if k not in (p, q) and (k in keep_p or k in keep_q):
            _jacobi_rotate_columns(
                (row,), p, q, right, a, keep_p=k in keep_p, keep_q=k in keep_q
            )
    if a.data_type != "real":
        left = _svd_complex_left(
            matrix[p][p], matrix[p][q], matrix[q][p], matrix[q][q], active, a
        )
    c, c_conj, lower, upper = left
    for k in range(len(matrix)):
        matrix[p][k], matrix[q][k] = _jacobi_rotate_pair(
            a,
            matrix[p][k],
            matrix[q][k],
            c_conj,
            c,
            upper,
            lower,
            keep_p=k == p or (k != q and k in keep_p),
            keep_q=k == q or (k != p and k in keep_q),
        )

    # None denotes a structural zero, not a signal that happens to be zero.
    if q in keep_p:
        if kernel.keep_skipped:
            matrix[p][q] = _select_scalar(active, a.constant(0), y, a)
            matrix[q][p] = _select_scalar(active, a.constant(0), z, a)
        else:
            matrix[p][q] = matrix[q][p] = None
    _jacobi_rotate_columns(U, p, q, left, a)
    _jacobi_rotate_columns(V, p, q, right, a)


def _svd_diagonal(matrix, U, a):
    """Move diagonal phases into :math:`U`, preserving zero columns."""
    sigma = []
    for j, row in enumerate(matrix):
        value = row[j]
        length = _magnitude(value, a)
        sigma.append(length)
        if not U:
            continue
        if a.data_type == "real":
            for u_row in U:
                u_row[j] = ConditionalNegation(u_row[j], value, zero_at_zero=False)
            continue
        inv, is_zero = _safe_norm_reciprocal(a, length)
        phase = _qr_mac(a, is_zero, value, inv)
        for u_row in U:
            u_row[j] = _qr_mac(a, None, u_row[j], phase)
    return sigma


def _validate_jacobi_arguments(data_type, sweeps, eps_safe, ordering):
    _validate_choice(ordering, "ordering", ("lexicographic", "round_robin", "systolic"))
    _validate_spectral_arguments(data_type, eps_safe)
    _positive_int(sweeps, "sweeps")


def _validate_spectral_arguments(data_type, eps_safe):
    _validate_data_type(data_type)
    if _finite_real(eps_safe, "eps_safe") <= 0:
        raise ValueError("eps_safe must be a positive finite real number")


def _jacobi_pivot(pivot, a, threshold, kernel, keep_pivot):
    """Return magnitude, optional enable and retained pivot."""
    if not kernel.check_pivot_threshold:
        threshold = None
    retained = None
    if kernel.use_jacobi_pivot:
        # A complex pivot has one threshold decision, not one per component.
        residual, r = JacobiPivot(
            _real_or_magnitude(pivot, a),
            threshold=threshold.value if threshold is not None else 0,
            retain_small_pivots=kernel.retain_small_pivots,
        ).outputs
        if not keep_pivot:
            Sink(residual)
        elif a.has_imaginary(pivot):
            # Retain the original phase, not just the masked magnitude.
            Sink(residual)
            active = GreaterThan(r, Constant(0))
            retained = _select_scalar(active, a.constant(0), pivot, a)
        else:
            retained = a.from_components(residual)
        return r, None, retained

    r = _magnitude(pivot, a)
    active = GreaterThanOrEqual(r, threshold) if threshold is not None else None
    if keep_pivot:
        retained = _select_scalar(active, a.constant(0), pivot, a)
    return r, active, retained


def _jacobi_parameters(
    pivot,
    a,
    delta,
    threshold,
    real,
    kernel,
    *,
    gate=None,
    need_rotation=True,
    need_shift=True,
    keep_pivot=False,
):
    """Return :math:`c`, signed sine, shift, phase divisor and retained pivot."""
    complex_pivot = a.has_imaginary(pivot)
    need_phase = complex_pivot and need_rotation
    if kernel.use_jacobi_pivot_params:
        # The real kernel consumes the signed pivot. A complex pivot instead
        # supplies its magnitude and keeps its complex phase outside the PE.
        value = _real_or_magnitude(pivot, a)
        if gate is not None:
            value = ConstantSemiSelect(0, gate, value, constant_on_true=False)
        cutoff = threshold if kernel.check_pivot_threshold else None
        params = JacobiPivotParams(
            delta, value, threshold=cutoff.value if cutoff is not None else 0
        )
        c, s, shift, residual = params.outputs
        retained = None
        if not keep_pivot:
            Sink(residual)
        elif complex_pivot:
            skipped = GreaterThan(residual, Constant(0))
            retained = _select_scalar(skipped, pivot, a.constant(0), a)
        else:
            retained = a.from_components(residual)
        safe_r = None
        if need_phase:
            # The sine is zero on skipped pivots. Avoid dividing by their
            # potentially tiny magnitudes during phase normalization.
            safe_r = (
                Max(value, cutoff) if cutoff is not None else real.replace_zero(value)
            )
    else:
        r, active, retained = _jacobi_pivot(pivot, a, threshold, kernel, keep_pivot)
        if kernel.fused:
            # Two-sided complex SVD gates on the block, not the Gram pivot.
            enabled = active if active is not None else gate
            magnitude = (
                ConstantSemiSelect(0, enabled, r, constant_on_true=False)
                if enabled is not None
                else r
            )
            c, s, shift = JacobiParameters(delta, magnitude).outputs
            safe_r = real.replace_zero(magnitude) if need_phase else None
        else:
            t, safe_r = _jacobi_tangent(
                delta,
                r,
                active,
                gate,
                real,
                kernel,
                need_phase=need_phase,
            )
            shift = _qr_mac(real, None, t, r) if need_shift else None
            c, s = _jacobi_cos_sin(t, real) if need_rotation else (None, None)
        if not complex_pivot and need_rotation:
            s = ConditionalNegation(s, a.real_signal(pivot), zero_at_zero=False)
    if kernel.use_jacobi_pivot_params or kernel.fused:
        if not need_rotation:
            Sink(c)
            Sink(s)
        if not need_shift:
            Sink(shift)
    return c, s, shift, safe_r, retained


def _jacobi_tangent(delta, r, active, gate, real, kernel, *, need_phase):
    """Build the unfused tangent and optional divisor for the complex phase."""
    if kernel.use_jacobi_pivot or not kernel.check_pivot_threshold:
        # A skipped pivot already has a zero numerator. Guard only the
        # divisors, without repeating the comparison and tangent selection.
        radius = r
        safe_r = real.replace_zero(r) if need_phase else None
    else:
        if active is None:
            active = GreaterThan(r, Constant(0))
        safe_r = radius = ConstantSemiSelect(1, active, r, constant_on_true=False)
    twice_r = (
        _qr_addsub(real, radius, radius) if kernel.double_with_addition else 2 * radius
    )
    safe_twice_r = real.replace_zero(twice_r) if active is None else twice_r
    denominator = _qr_addsub(
        real, Absolute(delta, real_valued=True), Hypot(delta, safe_twice_r)
    )
    numerator = CopySign(twice_r, delta)
    t = _jacobi_ratio(numerator, denominator, real, kernel)
    # Combine the block and pivot tests before gating the full-width tangent.
    if gate is not None:
        active = gate if active is None else And(active, gate)
    if active is not None:
        t = ConstantSemiSelect(0, active, t, constant_on_true=False)
    return t, safe_r


def _jacobi_shift(diagonal, p, q, shift, real):
    """Update the two diagonal entries of a Hermitian Jacobi problem."""
    diagonal[p] = _qr_addsub(real, diagonal[p], shift, False)
    diagonal[q] = _qr_addsub(real, diagonal[q], shift)


def _jacobi_cos_sin(t, real):
    c = Reciprocal(Hypot(Constant(1), t), real_valued=True)
    return c, _qr_mac(real, None, t, c)


def _jacobi_rotation(pivot, c, s_mag, safe_r, a, kernel):
    """Return both diagonal and sine coefficients of the Jacobi rotation."""
    if not a.has_imaginary(pivot):
        lower = upper = s_mag
    else:
        if kernel.check_pivot_threshold:
            inv_r = a.from_components(Reciprocal(safe_r, real_valued=True))
            phase = _qr_mac(a, None, pivot, inv_r)
        else:
            re, im = a.components(pivot)
            phase = a.from_components(
                Division(re, safe_r, real_valued=True),
                Division(im, safe_r, real_valued=True),
            )
        lower = _qr_mac(a, None, a.from_components(s_mag), phase)
        upper = a.conjugate(lower, lazy=True)
    # Only the left factor of a complex two-sided SVD has a complex cosine.
    cosine = a.from_components(c)
    return cosine, cosine, lower, upper


def _jacobi_update(a, cosine, x, sine, y, add=True, *, conjugate=False):
    r"""Form :math:`cx \pm sy` or :math:`cx \pm s\bar y`, skipping zeros."""
    result = None if x is None else _qr_mac(a, None, cosine, x)
    if y is None:
        return result
    return _qr_mac(a, result, sine, a.conjugate(y) if conjugate else y, add)


def _jacobi_rotate_pair(
    a, g, h, c, c_conj, lower, upper, *, keep_p, keep_q, conjugate=False
):
    """Rotate a pair, optionally reflecting one entry in packed Hermitian storage."""
    if a.pe != "givens":
        return (
            _jacobi_update(a, c, g, lower, h, False, conjugate=conjugate)
            if keep_p
            else g,
            _jacobi_update(a, c_conj, h, upper, g, conjugate=conjugate)
            if keep_q
            else h,
        )
    if not (keep_p or keep_q):
        return g, h
    if g is None:
        g = a.constant(0)
    if h is None:
        h = a.constant(0)
    # Reverse both pairs to place the minus sign on the first Jacobi output.
    # For p < k < q, reflect g before and after to conjugate both cross terms.
    h, g = _qr_rotate(a, h, a.conjugate(g) if conjugate else g, c_conj, upper)
    if conjugate and keep_p:
        g = a.conjugate(g)
    if not (keep_p and keep_q):
        unused = h if keep_p else g
        if a.data_type == "split":
            for component in a.components(unused):
                if component is not None:
                    Sink(component)
        else:
            Sink(unused)
    return g if keep_p else None, h if keep_q else None


def _jacobi_rotate_columns(rows, p, q, rotation, a, *, keep_p=True, keep_q=True):
    r"""
    Right-multiply the selected columns by a Jacobi rotation.

    For upper and lower sine coefficients :math:`u` and :math:`\ell`, the
    rotation is :math:`\begin{bmatrix} c & u \\ -\ell & \bar c \end{bmatrix}`.
    """
    cosine, cosine_conj, lower, upper = rotation
    # With an implicit identity, an untouched row contributes the rotation
    # coefficients directly. Givens PEs always receive explicit signals.
    for k, row in enumerate(rows):
        g, h = row[p], row[q]
        if g is None and h is None and a.pe != "givens":
            if k == p:
                row[p], row[q] = cosine, upper
            elif k == q:
                row[p], row[q] = -lower, cosine_conj
        else:
            row[p], row[q] = _jacobi_rotate_pair(
                a,
                g,
                h,
                *rotation,
                keep_p=keep_p,
                keep_q=keep_q,
            )


def _jacobi_step(
    matrix,
    diagonal,
    vectors,
    p,
    q,
    threshold,
    a,
    real,
    keep_p,
    keep_q,
    kernel,
):
    """Apply a plane rotation, storing only the lower triangle of :math:`A`."""
    # The stored pivot is A[q,p], so its phase gives the lower sine.
    pivot = matrix[q][p]
    delta = _qr_addsub(real, diagonal[q], diagonal[p], False)
    need_rotation = bool(vectors or keep_p or keep_q)
    c, s, shift, safe_r, retained = _jacobi_parameters(
        pivot,
        a,
        delta,
        threshold,
        real,
        kernel,
        need_rotation=need_rotation,
        keep_pivot=kernel.keep_skipped and q in keep_p,
    )
    _jacobi_shift(diagonal, p, q, shift, real)
    # Retain skipped pivots whenever another rotation may still read them.
    if q in keep_p:
        matrix[q][p] = retained

    # Every pair in the final round may need only the diagonal shift.
    if not need_rotation:
        return

    rotation = _jacobi_rotation(pivot, c, s, safe_r, a, kernel)
    _jacobi_rotate_columns(vectors, p, q, rotation, a)
    cosine, _, lower, upper = rotation
    for k in range(len(matrix)):
        if k in (p, q) or (k not in keep_p and k not in keep_q):
            continue
        # Work directly in packed storage. Reflecting both entries swaps
        # the sine phases; reflecting just one conjugates the cross terms.
        i, j = max(k, p), min(k, p)
        u, v = max(k, q), min(k, q)
        g, h = matrix[i][j], matrix[u][v]
        sp = upper if k < p else lower
        sq = lower if k < q else upper
        matrix[i][j], matrix[u][v] = _jacobi_rotate_pair(
            a,
            g,
            h,
            cosine,
            cosine,
            sp,
            sq,
            keep_p=k in keep_p,
            keep_q=k in keep_q,
            conjugate=p < k < q,
        )
    # A cleared pivot can leave only a cosine product in a values-only sweep.
    if a.data_type == "complex" and not lower.source.signals:
        Sink(lower)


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


def _validate_decomposition_arguments(N, pe, *, allow_givens=False):
    _positive_int(N, "N")
    _validate_pe(pe, allow_givens=allow_givens)


_CHOLESKY_QR_METHODS = {"cholesky": "Cholesky", "cholesky2": "Two-pass Cholesky"}
_GRAM_SCHMIDT_METHODS = {
    "cgs": "Classical Gram-Schmidt",
    "cgs2": "Two-pass classical Gram-Schmidt",
    "mgs": "Modified Gram-Schmidt",
    "mgs2": "Two-pass modified Gram-Schmidt",
}
_QR_METHODS = {
    "householder": "Householder",
    "givens": "Givens",
    "tree_givens": "Tree Givens",
    "fast_givens": "Fast Givens",
    **_CHOLESKY_QR_METHODS,
    **_GRAM_SCHMIDT_METHODS,
}


def _validate_qr_method(method, pivoting, *, prefix=""):
    """Check method and pivoting for standalone QR and Schur leaves."""
    _validate_choice(method, f"{prefix}method", tuple(_QR_METHODS))
    _validate_choice(pivoting, f"{prefix}pivoting", ("none", "index", "tournament"))
    if method in _CHOLESKY_QR_METHODS and pivoting != "none":
        raise ValueError("Cholesky QR does not support column pivoting")


def _validate_qr_arguments(N, method, pe, pivoting):
    """Resolve the default factorization before validating the selected PE."""
    if method is None:
        method = "givens" if pe == "givens" else "householder"
    _validate_qr_method(method, pivoting)
    if pe == "givens" and method not in ("givens", "tree_givens"):
        raise ValueError(
            f'pe must be "addsub", "mads", or None for {_QR_METHODS[method]} QR'
        )
    _validate_decomposition_arguments(N, pe, allow_givens=True)
    return method


def _qr_mac(arithmetic, accumulator, left, right, is_add=True, *, real_valued=False):
    """Emit a product or accumulated product using the selected PE."""
    # Fold identity and triangular entries before choosing a multiplier or
    # fused PE. Only literal values are known here, never run-time inputs.
    x, y = arithmetic.literal(left), arithmetic.literal(right)
    if x == 0 or y == 0:
        if accumulator is not None:
            return accumulator
        return left if x == 0 else right
    if arithmetic.is_zero(accumulator):
        accumulator = None
    if x == 1 or y == 1:
        product = right if x == 1 else left
        if real_valued:
            product = arithmetic.real(product)
    elif arithmetic.pe == "mads":
        return arithmetic.mads(
            is_add,
            accumulator,
            left,
            right,
            accumulator is not None,
            real_valued=real_valued,
        )
    else:
        product = arithmetic.multiplication(left, right, real_valued=real_valued)
    if accumulator is None:
        return product if is_add else -product
    return _qr_addsub(arithmetic, accumulator, product, is_add)


def _qr_addsub(arithmetic, left, right, is_add=True):
    if arithmetic.pe == "addsub":
        return arithmetic.addsub(is_add, left, right)
    return left + right if is_add else left - right


def _safe_norm_reciprocal(arithmetic, norm):
    """Lift both real outputs of a guarded norm reciprocal into matrix arithmetic."""
    inverse, is_zero = SafeReciprocalWithIndicator(norm, real_valued=True).outputs
    return arithmetic.from_components(inverse), arithmetic.from_components(is_zero)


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


def _qr_rotate(arithmetic, x, y, c, s):
    r"""
    Apply a Givens rotation to two rows.

    The rotation matrix is
    :math:`\begin{bmatrix} c & s \\ -\bar s & \bar c \end{bmatrix}`.
    """
    # Preserve structural zeros before lowering to any PE, so later rotations
    # can skip the same pair without first propagating constants through it.
    if arithmetic.is_zero(x) and arithmetic.is_zero(y):
        return x, y
    if arithmetic.pe != "givens":
        return (
            _qr_mac(arithmetic, _qr_mac(arithmetic, None, c, x), s, y),
            _qr_mac(
                arithmetic,
                _qr_mac(arithmetic, None, arithmetic.conjugate(c, lazy=True), y),
                arithmetic.conjugate(s, lazy=True),
                x,
                False,
            ),
        )
    if arithmetic.data_type == "real":
        return GivensRotation(x, y, c, s).outputs

    # The imaginary coefficient matrix has the opposite sign in its second
    # row. Apply two real-coefficient rotations to each data component.
    cr, ci = arithmetic.components(c)
    sr, si = arithmetic.components(s)
    if arithmetic.data_type == "complex":
        u, v = GivensRotation(x, y, cr, sr).outputs
        p, q = GivensRotation(x, y, ci, si).outputs
        return u + ImaginaryMultiplication(p), v - ImaginaryMultiplication(q)

    xr, xi = arithmetic.components(x)
    yr, yi = arithmetic.components(y)
    # A component pair can be zero even when the complex pair is not.
    real_inputs = (xi is None or arithmetic.is_zero(xi)) and (
        yi is None or arithmetic.is_zero(yi)
    )
    zero_real = arithmetic.is_zero(xr) and arithmetic.is_zero(yr)
    ur, vr = (xr, yr) if zero_real else GivensRotation(xr, yr, cr, sr).outputs
    if real_inputs:
        ui = vi = None
    else:
        xi = Constant(0) if xi is None else xi
        yi = Constant(0) if yi is None else yi
        ui, vi = GivensRotation(xi, yi, cr, sr).outputs
    if ci is None and si is None:
        return arithmetic.from_components(ur, ui), arithmetic.from_components(vr, vi)
    ci = Constant(0) if ci is None else ci
    si = Constant(0) if si is None else si
    if zero_real:
        # With purely imaginary data, j times the imaginary rotation is real.
        pi, qi = GivensRotation(xi, yi, ci, si).outputs
        return arithmetic.from_components(-pi, ui), arithmetic.from_components(qi, vi)
    pr, qr = GivensRotation(xr, yr, ci, si).outputs
    if real_inputs:
        # Only the imaginary coefficients contribute to the imaginary outputs.
        return arithmetic.from_components(ur, pr), arithmetic.from_components(vr, -qr)
    pi, qi = GivensRotation(xi, yi, ci, si).outputs
    return (
        arithmetic.from_components(ur - pi, ui + pr),
        arithmetic.from_components(vr + qi, vi - qr),
    )


def _givens_coefficients(arithmetic, a, b, *, nonzero=False):
    """Return the norm, rotation coefficients and normalization reciprocal."""
    leading = _real_or_magnitude(a, arithmetic)
    norm = _column_norm(arithmetic, leading, [b])
    if nonzero:
        norm_inverse = arithmetic.from_components(Reciprocal(norm, real_valued=True))
        is_zero = None
    else:
        # A zero pair needs the identity rotation, not a division by zero.
        norm_inverse, is_zero = _safe_norm_reciprocal(arithmetic, norm)
    cosine = _qr_mac(arithmetic, is_zero, arithmetic.conjugate(a), norm_inverse)
    sine = _qr_mac(arithmetic, None, arithmetic.conjugate(b), norm_inverse)
    return arithmetic.from_components(norm), cosine, sine, norm_inverse


def _qr_decomposition(matrix, arithmetic, method):
    """Return :math:`R` and :math:`Q^H` after applying the same unitary updates."""
    R, QH, _, _, _ = _qr_factorization(matrix, arithmetic, method)
    return R, QH


def _householder_reflector(column, arithmetic, norm=None, *, pivot_only=False):
    r"""
    Return :math:`\alpha,v,\beta` for the reflector :math:`H=I-\beta vv^H`.

    For the input column :math:`x`, :math:`Hx=\alpha e_0`, where
    :math:`e_0` is the first coordinate vector.
    """
    leading = _magnitude(column[0], arithmetic)
    if norm is None:
        norm = _column_norm(arithmetic, leading, column[1:])
    magnitude = arithmetic.from_components(norm)
    if arithmetic.data_type == "real":
        alpha = -arithmetic.copy_sign(magnitude, column[0])
    else:
        # phase(a) = a / |a|, with phase(0) = 1. Choosing the
        # opposite phase avoids cancellation in the leading entry.
        leading_inverse, is_zero = _safe_norm_reciprocal(arithmetic, leading)
        phase = _qr_mac(arithmetic, is_zero, column[0], leading_inverse)
        alpha = -_qr_mac(arithmetic, None, phase, magnitude)
    if pivot_only:
        return alpha, None, None
    # Scale before subtracting so neither the reflector nor its
    # projection squares the input scale. A zero column gives v = 0.
    norm_inverse = arithmetic.from_components(SafeReciprocal(norm, real_valued=True))
    vector = [_qr_mac(arithmetic, None, value, norm_inverse) for value in column]
    vector[0] = _qr_mac(arithmetic, vector[0], alpha, norm_inverse, False)
    # For v = (x - alpha e_1) / ||x||, v^H v / 2 = 1 + |x_0|/||x||.
    leading = arithmetic.from_components(leading)
    beta = arithmetic.reciprocal(
        _qr_mac(arithmetic, arithmetic.constant(1), leading, norm_inverse),
        real_valued=True,
    )
    return alpha, vector, beta


def _apply_reflector(target, k, columns, vector, beta, arithmetic):
    """Left multiply a trailing group of rows by a Householder reflector."""
    adjoint = [arithmetic.conjugate(value, lazy=True) for value in vector]
    for j in columns:
        projection = None
        for offset, value in enumerate(adjoint):
            projection = _qr_mac(
                arithmetic,
                projection,
                value,
                target[k + offset][j],
            )
        scale = _qr_mac(arithmetic, None, beta, projection)
        for offset, value in enumerate(vector):
            target[k + offset][j] = _qr_mac(
                arithmetic, target[k + offset][j], value, scale, False
            )


def _givens_pairs(start, stop, *, tree):
    """Yield the surviving and eliminated rows, marking the final pair."""
    if not tree:
        for i in range(stop - 1, start, -1):
            yield start, i, i == start + 1
        return
    stride = 1
    while start + stride < stop:
        for i in range(start, stop - stride, 2 * stride):
            yield i, i + stride, start + 2 * stride >= stop
        stride *= 2


def _balanced_reduce(values, operation):
    """Combine independent pairs, carrying unpaired entries to the next level."""
    while len(values) > 1:
        values = [
            operation(values[i], values[i + 1]) if i + 1 < len(values) else values[i]
            for i in range(0, len(values), 2)
        ]
    return values[0]


def _fast_scale(values, a):
    """Scale before squaring without computing a complex modulus or square root."""
    magnitudes = [
        Absolute(part, real_valued=True)
        for value in values
        for part in a.components(value)
        if part is not None
    ]
    return a.from_components(
        SafeReciprocal(_balanced_reduce(magnitudes, Max), real_valued=True)
    )


def _qr_column_norm(a, column):
    """Reduce magnitudes in a balanced tree, including single-row pivots."""
    if len(column) == 1:
        return _magnitude(column[0], a)
    return _balanced_reduce([_real_or_magnitude(x, a) for x in column], Hypot)


def _qr_column_pivot(R, k, a, pivoting, scales, *, keep_norm):
    """Choose a trailing norm, but exchange whole columns including earlier rows."""
    columns = list(zip(*(row[k:] for row in R), strict=True))
    if scales is None:
        scores = [_qr_column_norm(a, col[k:]) for col in columns]
    else:
        # Fast Givens stores rows with squared lengths d_i. Score the
        # corresponding normalized columns without normalizing the rows.
        scale = _fast_scale((x for col in columns for x in col[k:]), a)
        # All weights are one before the first rotation.
        weights = (
            scales
            if k == 0
            else [a.reciprocal(d, real_valued=True) for d in scales[k:]]
        )
        scores = []
        for col in columns:
            score = None
            for value, weight in zip(col[k:], weights, strict=True):
                x = _qr_mac(a, None, value, scale)
                score = _qr_mac(a, score, _qr_squared_norm(a, [x]), weight)
            scores.append(a.real_signal(score))
    route, norm = _pivot_tree(scores, pivoting, keep_score=keep_norm)
    routed = route.apply(columns, a)
    for row, entries in zip(R, zip(*routed, strict=True), strict=True):
        row[k:] = entries
    return route, norm


def _fast_givens_coefficients(a, x, y, dx, dy, *, pivot_only=False):
    """
    Build a modified rotation for rows of squared lengths dx and dy.

    After a possible swap, t = y/x and u = conj(t) dx/dy. The two
    new rows X + uY and Y - tX remain orthogonal. Their squared lengths
    grow by the same factor 1 + u*t, at most two by pivot selection.
    """
    scale = _fast_scale((x, y), a)
    xs = _qr_mac(a, None, x, scale)
    ys = _qr_mac(a, None, y, scale)
    p = _qr_mac(a, None, _qr_squared_norm(a, [xs]), dy)
    q = _qr_mac(a, None, _qr_squared_norm(a, [ys]), dx)
    swap = GreaterThan(a.real_signal(q), a.real_signal(p))
    p, q = _swap_scalar(swap, p, q, a)
    # A zero pair gives t = u = 0 and growth = 1.
    inv = a.from_components(SafeReciprocal(a.real_signal(p), real_valued=True))
    growth = _qr_mac(a, a.constant(1), q, inv)
    pivot = _qr_mac(a, None, _select_scalar(swap, y, x, a), growth)
    if pivot_only:
        return pivot, None, _select_scalar(swap, dy, dx, a), None, growth
    dx, dy = _swap_scalar(swap, dx, dy, a)
    cross = _qr_mac(a, None, ys, a.conjugate(xs))
    if a.data_type != "real":
        cross = _select_scalar(swap, a.conjugate(cross), cross, a)
    ratio = _qr_mac(a, None, cross, inv)
    t = _qr_mac(a, None, ratio, dy)
    u = _qr_mac(a, None, a.conjugate(ratio), dx)
    return pivot, (swap, t, u), dx, dy, growth


def _fast_rotate(a, x, y, swap, t, u, *, right=False):
    """Apply the modified rotation to a column, or from the right to a row."""
    if a.is_zero(x) and a.is_zero(y):
        return x, y
    if right:
        # [x y] [[1,u],[-t,1]] S: exchange the outputs, not the inputs.
        return _swap_scalar(swap, _qr_mac(a, x, y, t, False), _qr_mac(a, y, x, u), a)
    x, y = _swap_scalar(swap, x, y, a)
    return _qr_mac(a, x, u, y), _qr_mac(a, y, t, x, False)


def _qr_apply_right(matrix, transformations, arithmetic, method):
    """Apply :math:`Q^H` from the right without forming :math:`Q`."""
    result = [row.copy() for row in matrix]
    for transformation in reversed(transformations):
        if method == "householder":
            k, vector, beta = transformation
            for row in result:
                if all(arithmetic.is_zero(x) for x in row[k:]):
                    continue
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
        elif method == "fast_givens":
            k, i, *coefficients = transformation
            for row in result:
                row[k], row[i] = _fast_rotate(
                    arithmetic, row[k], row[i], *coefficients, right=True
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


def _gram_schmidt_projection(a, q, qh, source, residual, *, update=True):
    """Project source onto q and subtract that component from the residual."""
    coefficient = None
    for left, right in zip(qh, source, strict=True):
        coefficient = _qr_mac(a, coefficient, left, right)
    if update:
        residual = [
            _qr_mac(a, x, qi, coefficient, False)
            for x, qi in zip(residual, q, strict=True)
        ]
    return coefficient, residual


def _complete_gram_schmidt(a, basis, adjoint, modified, twice):
    """Extend a thin basis using the least represented coordinate at each step."""
    m = len(basis[0])
    # ||(I - QQ^H)e_i||^2 = 1 - ||Q[i,:]||^2. Select the longest
    # projection without forming an M x M projector or trying zero columns.
    energies = [_qr_squared_norm(a, row) for row in zip(*basis, strict=True)]
    while len(basis) < m:
        route, _ = _pivot_tree([-a.real_signal(x) for x in energies], "tournament")
        indices = [Constant(i) for i in range(m)]
        for i, j, swap in route.decisions:
            indices[i] = _select_data(swap, indices[j], indices[i])
        column = [
            a.from_components(ConstantSelect(condition=Equal(indices[0], Constant(i))))
            for i in range(m)
        ]
        for _ in range(2 if twice else 1):
            source = column
            for q, qh in zip(basis, adjoint, strict=True):
                _, column = _gram_schmidt_projection(
                    a, q, qh, column if modified else source, column
                )
        inv = a.from_components(
            SafeReciprocal(_qr_column_norm(a, column), real_valued=True)
        )
        q = [_qr_mac(a, None, x, inv) for x in column]
        basis.append(q)
        adjoint.append([a.conjugate(x, lazy=True) for x in q])
        if len(basis) < m:
            energies = [
                _qr_addsub(a, energy, _qr_squared_norm(a, [x]))
                for energy, x in zip(energies, q, strict=True)
            ]


def _gram_schmidt_qr(matrix, a, method, *, form_q, reduced, for_inverse, pivoting):
    """Build Q by columns, sharing each normalized column across trailing updates."""
    m, n = len(matrix), len(matrix[0])
    k = min(m, n)
    modified = method in ("mgs", "mgs2")
    twice = method in ("cgs2", "mgs2")
    original = list(zip(*matrix, strict=True))
    residuals = original.copy()
    # Keep R by columns so all previously computed entries follow a pivot.
    coefficients = [[] for _ in range(n)]
    basis, adjoint, inverses, routes = [], [], [], []
    for j in range(n):
        norm = None
        if pivoting != "none" and j < k and j + 1 < n:
            scores = [_qr_column_norm(a, col) for col in residuals[j:]]
            route, norm = _pivot_tree(scores, pivoting, keep_score=not twice or j == 0)
            routes.append(route)
            # At the last wide CGS pivot only the winning residual is
            # normalized. Remaining projections read original columns.
            if j and j + 1 == k and method == "cgs":
                residuals[j] = route.apply(residuals[j:], a, keep="winner")[0]
            else:
                residuals[j:] = route.apply(residuals[j:], a)
            if j:
                coefficients[j:] = route.apply(coefficients[j:], a)
            if not modified:
                # CGS needs the original columns for future dot products, but
                # never again needs the original of the selected column.
                original[j + 1 :] = (
                    route.apply(original[j:], a, keep="others") if j else residuals[1:]
                )

        column = residuals[j]
        if twice and j:
            # Reorthogonalize against the entire existing basis, not twice
            # against each vector in succession. R records both projections.
            source = column
            for i, (q, qh) in enumerate(zip(basis, adjoint, strict=True)):
                correction, column = _gram_schmidt_projection(
                    a,
                    q,
                    qh,
                    column if modified else source,
                    column,
                    update=j < k or (modified and i + 1 < k),
                )
                coefficients[j][i] = _qr_addsub(a, coefficients[j][i], correction)
        if j >= k:
            continue
        if norm is None:
            norm = _qr_column_norm(a, column)
        coefficients[j].append(a.from_components(norm))
        if not form_q and j + 1 == n:
            break
        reciprocal = Reciprocal if for_inverse else SafeReciprocal
        inv = a.from_components(reciprocal(norm, real_valued=True))
        if for_inverse:
            inverses.append(inv)
        q = [_qr_mac(a, None, x, inv) for x in column]
        _materialize_split(a, [q])
        qh = [a.conjugate(x, lazy=True) for x in q]
        basis.append(q)
        adjoint.append(qh)
        for t in range(j + 1, n):
            # CGS projections read the same input independently. MGS feeds
            # each updated residual into the next projection.
            need_residual = modified or t < k or pivoting != "none"
            coefficient, residuals[t] = _gram_schmidt_projection(
                a,
                q,
                qh,
                residuals[t] if modified else original[t],
                residuals[t],
                update=twice or (j + 1 < k and need_residual),
            )
            coefficients[t].append(coefficient)

    if form_q and not reduced and m > n:
        _complete_gram_schmidt(a, basis, adjoint, modified, twice)
    R = [[None if i > j else coefficients[j][i] for j in range(n)] for i in range(k)]
    return R, adjoint if form_q else None, [], inverses, routes


def _qr_factorization(
    matrix,
    arithmetic,
    method,
    *,
    form_q=True,
    reduced=False,
    for_inverse=False,
    pivoting="none",
):
    """Return R, optional Q^H, implicit updates, reciprocal pivots and column routes."""
    if method in _GRAM_SCHMIDT_METHODS:
        return _gram_schmidt_qr(
            matrix,
            arithmetic,
            method,
            form_q=form_q,
            reduced=reduced,
            for_inverse=for_inverse,
            pivoting=pivoting,
        )
    if method in _CHOLESKY_QR_METHODS:
        return _cholesky_qr(
            matrix, arithmetic, method, form_q=form_q, for_inverse=for_inverse
        )
    M, N = len(matrix), len(matrix[0])
    K = min(M, N)
    R = [row.copy() for row in matrix]
    # For thin Q, replay the transformations on just K rows of the identity.
    # R-only decomposition needs neither the identity nor the update history.
    thin = form_q and reduced and M > N
    store = thin or (for_inverse and not form_q)
    QH = (
        [[arithmetic.constant(int(i == j)) for j in range(M)] for i in range(M)]
        if form_q and not thin
        else None
    )
    transformations = []
    pivot_inverses = []
    routes = []
    # Share the initial unit scale so swapping two untouched rows is a no-op.
    scales = [arithmetic.constant(1)] * M if method == "fast_givens" else None
    for k in range(K):
        norm = None
        if pivoting != "none" and k + 1 < N:
            route, norm = _qr_column_pivot(
                R,
                k,
                arithmetic,
                pivoting,
                scales,
                keep_norm=method == "householder" and k + 1 < M,
            )
            routes.append(route)
        if k + 1 == M:
            break
        # With no Q or trailing columns, only the diagonal entry is needed.
        pivot_only = not form_q and not for_inverse and k + 1 == N
        if method == "householder":
            alpha, vector, beta = _householder_reflector(
                [R[i][k] for i in range(k, M)], arithmetic, norm, pivot_only=pivot_only
            )
            if store:
                transformations.append((k, vector, beta))
            if k + 1 < N:
                _apply_reflector(R, k, range(k + 1, N), vector, beta, arithmetic)
            if QH is not None:
                _apply_reflector(QH, k, range(M), vector, beta, arithmetic)
            R[k][k] = alpha
            for i in range(k + 1, M):
                R[i][k] = arithmetic.constant(0)
            continue

        targets = [(R, range(k + 1, N))]
        if QH is not None:
            targets.append((QH, range(M)))
        for top, bottom, final in _givens_pairs(k, M, tree=method == "tree_givens"):
            if scales is not None:
                pivot, coefficients, dx, dy, growth = _fast_givens_coefficients(
                    arithmetic,
                    R[top][k],
                    R[bottom][k],
                    scales[top],
                    scales[bottom],
                    pivot_only=pivot_only,
                )
                # Inverse recovery never consumes a finished row's scale.
                if not for_inverse or not final:
                    scales[top] = _qr_mac(arithmetic, None, dx, growth)
                # Thin and R-only QR discard rows below the last pivot.
                need_bottom = QH is not None or k + 1 < N
                if for_inverse:
                    need_bottom = k < N - 2
                if need_bottom:
                    scales[bottom] = _qr_mac(arithmetic, None, dy, growth)
                rotate = _fast_rotate
            elif pivot_only:
                leading = _real_or_magnitude(R[top][k], arithmetic)
                pivot = arithmetic.from_components(
                    _column_norm(arithmetic, leading, [R[bottom][k]])
                )
            else:
                pivot, cosine, sine, norm_inverse = _givens_coefficients(
                    arithmetic, R[top][k], R[bottom][k], nonzero=for_inverse and final
                )
                if for_inverse and final:
                    pivot_inverses.append(norm_inverse)
                coefficients = (cosine, sine)
                rotate = _qr_rotate
            R[top][k] = pivot
            R[bottom][k] = arithmetic.constant(0)
            if pivot_only:
                continue
            if store:
                transformations.append((top, bottom, *coefficients))
            for target, columns in targets:
                for j in columns:
                    target[top][j], target[bottom][j] = rotate(
                        arithmetic, target[top][j], target[bottom][j], *coefficients
                    )

    if thin:
        basis = [[arithmetic.constant(int(i == j)) for j in range(M)] for i in range(K)]
        QH = _qr_apply_right(basis, transformations, arithmetic, method)

    # Fast rotations give B = H A P, H H^H = D. Normalize both factors
    # only for decomposition: B^-1 H already cancels the diagonal scaling.
    if scales is not None and not for_inverse and M > 1:
        rows = len(QH) if QH is not None else K
        for i, d in enumerate(scales[:rows]):
            factor = arithmetic.reciprocal_square_root(d, real_valued=True)
            for j in range(i, N):
                R[i][j] = _qr_mac(arithmetic, None, factor, R[i][j])
            if QH is not None:
                for j in range(M):
                    QH[i][j] = _qr_mac(arithmetic, None, factor, QH[i][j])
    return R, QH, transformations, pivot_inverses, routes
