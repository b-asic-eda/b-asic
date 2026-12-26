r"""
Signal flow graph generators for matrix decompositions.

Cholesky, LDLT and dense eigenvalue decomposition accept packed lower-triangular
inputs for symmetric (real) or Hermitian (complex/split) matrices. QR and SVD
accept general matrices in row-major order. Complex matrices can use native
complex signals or pairs of real signals.

With memory interfaces, each output factor uses its own named memory, starting
at address zero. Split components occupy consecutive real/imaginary addresses.
"""

import math
from dataclasses import dataclass
from numbers import Real
from typing import Literal

from b_asic.comparison_operations import GreaterThan, GreaterThanOrEqual, Select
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
from b_asic.sfg import SFG
from b_asic.sfg_generators._matrix_arithmetic import _MatrixArithmetic
from b_asic.special_arithmetic_operations import (
    ConditionalNegation,
    JacobiParameters,
    JacobiPivot,
    JacobiPivotParams,
    SafeReciprocal,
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
    method: Literal["householder", "givens"] | None = None,
    pe: Literal["addsub", "mads", "givens"] | None = None,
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
    method : {"householder", "givens"}, optional
        Default to Householder reflections unless ``pe="givens"`` is selected.
        Both methods use :class:`~b_asic.core_operations.Hypot` for column norms.
        Givens rotations use :class:`~b_asic.special_arithmetic_operations.SafeReciprocal`
        to select the identity rotation when both entries are zero.
    pe : {"addsub", "mads", "givens", None}, optional
        Select AddSub, multiply-add/subtract, or separate arithmetic operations.
        With ``"givens"``, use :class:`~b_asic.core_operations.GivensRotation`
        for the rotations and separate arithmetic elsewhere.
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
    method = _validate_qr_arguments(N, method, pe)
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

    Parameters
    ----------
    N : int
        Positive dimension of the real symmetric or complex Hermitian matrix.
    name : str, optional
        Graph name. Defaults to the method family and "eigenvalue decomposition".
    method : str, default: "jacobi_two_sided"
        Use ``"jacobi_two_sided"`` for general symmetric/Hermitian inputs.
        For positive-definite inputs, ``"jacobi_one_sided"`` recomputes
        column norms and ``"jacobi_one_sided_tracked"`` updates their squares
        incrementally (Hestenes). Both return normalized final columns as V
        and cannot recover eigenvalue signs for indefinite matrices.
        ``"block_power"`` uses Cholesky QR and final Rayleigh quotients on
        an already shifted positive-definite input.
        ``"divide_and_conquer"`` uses Givens similarity transformations
        followed by :func:`tridiagonal_eigenvalue_decomposition` and an
        optional eigenvector back-transform. See :ref:`svd-evd-methods`.
    ordering : {"lexicographic", "round_robin", "systolic"}, default: "lexicographic"
        Jacobi pivot order. Round-robin uses a fixed index and a rotating
        ring. Systolic uses alternating odd/even nearest-neighbor exchanges.
        Disjoint pairs in a round have independent rotation parameters.
        Non-Jacobi methods accept only the default.
    sweeps : int, default: 6
        Positive number of unrolled sweeps over all p < q (Jacobi only).
    eps_safe : float, default: 1e-30
        Positive finite absolute threshold. Pivots with magnitude strictly
        below this value use the identity rotation. Choose a threshold
        representable in the target arithmetic. For divide and conquer this
        is the absolute deflation tolerance floor. Not used by block power.
    iterations : int, default: 20
        Positive number of unrolled block-power iterations or rational
        corrections per secular root for divide and conquer.
    shift : float, default: 0.0
        For block power, supply :math:`A + \mathrm{shift}\,I` and specify
        the same shift here. It is subtracted from the Rayleigh quotients.
    values_only : bool, default: False
        If True, output only the N real eigenvalues. No "V" memory is used
        in this mode. With the default method and N=2, only the first
        sweep is needed. Block power still needs its internal basis.
    double_with_addition : bool, default: False
        Double the guarded pivot magnitude using ``r + r`` instead of
        constant multiplication by two. With ``pe="addsub"``, use AddSub.
    use_jacobi_parameters : bool, default: False
        Use :class:`~b_asic.special_arithmetic_operations.JacobiParameters`
        for Jacobi pivots and 2-by-2 divide-and-conquer leaves.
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
        If False, clear even skipped two-sided pivots, with or without
        ``use_jacobi_pivot``. This can introduce a truncation error.
        One-sided methods do not store Gram pivots.
    check_pivot_threshold : bool, default: True
        If False, rotate every nonzero Jacobi pivot regardless of ``eps_safe``.
        Exact zeros are still safe. No skipped nonzero entries need retaining.
    pe : {"addsub", "mads", "givens", None}, optional
        Select AddSub, multiply-add/subtract, or separate arithmetic operations.
        For Jacobi methods, ``"givens"`` uses
        :class:`~b_asic.core_operations.GivensRotation` for paired updates,
        including constant inputs and updates with only one required output.
    mem : bool, default: False
        Use the unnamed input memory and separate "D" and "V" output
        memories. Addresses start at zero in each memory.
    data_type : {"real", "complex", "split"}, default: "real"
        Read the lower triangle in packed row order. Complex mode uses
        one signal per entry, split mode interleaves real and imaginary
        parts. Both ignore imaginary diagonal inputs.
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
    _validate_decomposition_arguments(N, pe, allow_givens=method in _JACOBI_METHODS)
    if method not in (*_JACOBI_METHODS, "block_power", "divide_and_conquer"):
        raise ValueError(f"Unknown eigenvalue decomposition method: {method!r}")
    if method in ("block_power", "divide_and_conquer"):
        _validate_iterations(iterations)
    if method == "block_power":
        if use_jacobi_pivot_params:
            raise ValueError("use_jacobi_pivot_params is not supported for block_power")
        if use_jacobi_pivot:
            raise ValueError("use_jacobi_pivot is not supported for block_power")
        if use_jacobi_parameters:
            raise ValueError("use_jacobi_parameters is not supported for block_power")
        if (
            isinstance(shift, bool)
            or not isinstance(shift, Real)
            or not math.isfinite(shift)
        ):
            raise ValueError("shift must be a finite real number")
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


def _validate_iterations(iterations):
    if (
        isinstance(iterations, bool)
        or not isinstance(iterations, int)
        or iterations < 1
    ):
        raise ValueError("iterations must be a positive integer")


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
    Generate a divide-and-conquer eigensolver for a symmetric tridiagonal matrix.

    Parameters
    ----------
    N : int
        Positive matrix dimension. Inputs are the N diagonal entries
        ``d[i]`` followed by the N-1 lower off-diagonal entries ``l[i]``
        at positions (i+1, i). No dense reduction is performed.
    name : str, optional
        Graph name, defaulting to "Tridiagonal eigenvalue decomposition".
    iterations : int, default: 20
        Positive number of rational corrections per secular root at each merge.
        Blocks of size one or two are solved directly.
    eps_safe : float, default: 1e-30
        Positive absolute floor on the scale-dependent deflation tolerance.
    values_only : bool, default: False
        Omit the final eigenvectors. Child boundary rows are still needed.
    use_jacobi_parameters : bool, default: False
        Use :class:`~b_asic.special_arithmetic_operations.JacobiParameters`
        to solve the 2-by-2 leaves of the divide-and-conquer tree.
    use_jacobi_pivot : bool, default: False
        Use :class:`~b_asic.special_arithmetic_operations.JacobiPivot` with
        zero threshold in 2-by-2 leaves. The merge tolerance is unchanged.
    use_jacobi_pivot_params : bool, default: False
        Use :class:`~b_asic.special_arithmetic_operations.JacobiPivotParams`
        in 2-by-2 leaves instead of separate pivot and parameter operations.
    retain_small_pivots : bool, default: True
        Set the retention parameter of the optional pivot operations.
        The leaves only consume the magnitude, so results are unchanged.
    pe : {"addsub", "mads", None}, optional
        Select AddSub, multiply-add/subtract, or separate arithmetic operations.
    mem : bool, default: False
        Read consecutive addresses in unnamed memory; write D and V in
        separate memories starting at address zero.
    data_type : {"real", "complex", "split"}, default: "real"
        Hermitian tridiagonals use native complex entries or interleaved
        real and imaginary parts in split mode. Imaginary diagonals are ignored.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Complex product implementation for split arithmetic.

    Returns
    -------
    SFG
        N unsorted real eigenvalues followed, unless ``values_only``, by
        the row-major eigenvector matrix with corresponding vectors as columns.

    Notes
    -----
    Follows J. J. Dongarra and D. C. Sorensen, "A Fully Parallel Algorithm
    for the Symmetric Eigenvalue Problem", SIAM J. Sci. Stat. Comput. 8
    (1987), https://doi.org/10.1137/0908018. Independent subtrees
    and secular roots are parallel graph branches. Iteration counts are
    fixed and deflated lanes are masked, not removed at run time.
    """
    _validate_decomposition_arguments(N, pe)
    _validate_iterations(iterations)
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
    Reduce a symmetric or Hermitian matrix to tridiagonal form :math:`A = Q T Q^H`.

    Parameters
    ----------
    N : int
        Positive matrix dimension. Read the packed lower triangle in row order.
    name : str, optional
        Graph name. Defaults to the method followed by "tridiagonalization".
    method : {"householder", "givens"}, default: "householder"
        Use rank-two Householder updates or adjacent Givens rotations.
    form_q : bool, default: True
        Append the orthogonal or unitary Q. If False, omit its arithmetic.
    pe : {"addsub", "mads", None}, optional
        Select AddSub, multiply-add/subtract, or separate arithmetic operations.
    mem : bool, default: False
        Read unnamed memory and write T and Q separately, starting at zero.
    data_type : {"real", "complex", "split"}, default: "real"
        Complex mode uses native complex entries. Split mode interleaves
        real and imaginary components. Both modes use real diagonals.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Complex product implementation for split arithmetic.

    Returns
    -------
    SFG
        Diagonal ``d[i]`` followed by lower off-diagonal ``l[i]``, in the input
        order of :func:`tridiagonal_eigenvalue_decomposition`. The subdiagonal
        may be complex for Hermitian inputs. Optional Q follows in row-major
        order. Multiply eigenvectors of T by Q to recover those of A.
    """
    _validate_decomposition_arguments(N, pe)
    if method not in ("householder", "givens"):
        raise ValueError('method must be "householder" or "givens"')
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
    """Apply H B H to the trailing Hermitian block B using a rank-two update."""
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
    """Apply G A G^H to the packed trailing block and record G for recovery."""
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
            _qr_mac(real, None, v, _safe_inverse(real, gap))
            for v, gap in zip(z, distances, strict=True)
        ]
        length = _column_norm(real, column[0], column[1:])
        inv = _safe_inverse(real, length)
        for j, row in basis.items():
            entry = None
            for x, y in zip(row, column, strict=True):
                entry = _qr_mac(real, entry, x, y)
            vectors[j].append(
                Select(active[i], _qr_mac(real, None, entry, inv), row[i])
            )
    return values, vectors


def _safe_inverse(real, value):
    """Keep reciprocals finite at zero, including on masked graph branches."""
    return Reciprocal(real.replace_zero(value), real_valued=True)


def _deflate_poles(d, z, basis, rho, threshold, real):
    """Sort eigenpairs, then rotate negligible adjacent couplings away (section 4)."""
    n = len(d)
    # Parallel odd/even compare-exchange layers permute the basis with the poles.
    for layer in range(n):
        for i in range(layer % 2, n - 1, 2):
            swap = GreaterThan(d[i], d[i + 1])
            for row in (d, z, *basis.values()):
                x, y = row[i : i + 2]
                row[i], row[i + 1] = Select(swap, y, x), Select(swap, x, y)

    # Our z has norm sqrt(2), not one. Bound ||T|| by ||D|| + 2 rho.
    scale = Max(Absolute(d[0], real_valued=True), Absolute(d[-1], real_valued=True))
    scale = _qr_addsub(real, scale, 2 * rho)
    tol = Max(threshold, (8 * math.ulp(1.0)) * scale)
    for i, v in enumerate(z):
        coupling = _qr_mac(real, None, rho, Absolute(v, real_valued=True))
        z[i] = Select(GreaterThan(math.sqrt(2) * coupling, tol), v, Constant(0))

    # Carry the surviving component to the right, also across zero weights.
    for i in range(n - 1):
        j = i + 1
        norm, c, s, _ = _givens_coefficients(real, z[j], -z[i])
        gap = _qr_addsub(real, d[j], d[i], False)
        gs = _qr_mac(real, None, gap, s)
        error = Absolute(_qr_mac(real, None, gs, c), real_valued=True)
        merge = GreaterThanOrEqual(tol, error)
        shift = Select(merge, _qr_mac(real, None, gs, s), Constant(0))
        d[i] = _qr_addsub(real, d[i], shift)
        d[j] = _qr_addsub(real, d[j], shift, False)
        z[i], z[j] = Select(merge, Constant(0), z[i]), Select(merge, norm, z[j])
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
        real, None, weights[i], _safe_inverse(real, _qr_addsub(real, gap, 2 * rho))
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
            inv = _safe_inverse(real, -distances[j] if j <= i else distances[j])
            term = _qr_mac(real, None, w, inv)
            if j <= i:
                left = term if left is None else _qr_addsub(real, left, term)
                left_deriv = _qr_mac(real, left_deriv, term, inv)
            else:
                right = _qr_addsub(real, right, term)
                right_deriv = _qr_mac(real, right_deriv, term, inv)

        # Match L/(1 + tau/h) to R + R' tau/(1 - tau/g).
        # The smaller quadratic root is evaluated without subtraction.
        h = _qr_mac(real, None, left, _safe_inverse(real, left_deriv))
        residual = Select(
            active[i],
            Max(Constant(0), _qr_addsub(real, left, right, False)),
            Constant(0),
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
            ratio = _qr_mac(real, None, 2 * x, _safe_inverse(real, denom))
            # Leave a gap even if the step rounds to one. The predecessor
            # of one in BF16 is also representable in FP16, FP32 and FP64.
            tau = _qr_mac(real, None, Min(ratio, Constant(1 - 2**-8)), g)
            if step + 1 < iterations:
                g = _qr_addsub(real, g, tau, False)
        for j in range(len(d)):
            if form_vector or step + 1 < iterations or j == i:
                distances[j] = _qr_addsub(real, distances[j], tau, False)
    return _qr_addsub(real, d[i], distances[i], False), distances


def _block_power(packed, iterations, shift, a, real):
    """Orthogonal iteration with Cholesky QR on a shifted Hermitian matrix."""
    n = len(packed)
    matrix = [[a.matrix_entry(packed, i, j) for j in range(n)] for i in range(n)]
    # The first product A @ I is just the expanded input.
    Z = matrix
    for _ in range(iterations):
        gram = []
        for i in range(n):
            gram_row = []
            for j in range(i + 1):
                entry = None
                for row in Z:
                    entry = _qr_mac(
                        a, entry, a.conjugate(row[i]), row[j], real_valued=i == j
                    )
                gram_row.append(entry)
            gram.append(gram_row)

        # G = L L^H. Solve V L^H = Z by forward substitution along each row.
        L, inv_diag = _cholesky_decomposition(gram, a)
        V = []
        for row in Z:
            v_row = []
            for j, value in enumerate(row):
                for k in range(j):
                    value = _qr_mac(a, value, v_row[k], a.conjugate(L[j][k]), False)
                v_row.append(_qr_mac(a, None, value, inv_diag[j][j]))
            V.append(v_row)
        _materialize_split(a, V)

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
    m: int,
    n: int | None = None,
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

    Parameters
    ----------
    m, n : int
        Positive row and column counts. Omit n for a square matrix.
        Hestenes requires m >= n; two-sided Jacobi requires m == n.
    name : str, optional
        Graph name. Defaults to "Jacobi singular value decomposition".
    method : str, default: "jacobi_one_sided"
        ``"jacobi_one_sided"`` recomputes norms for each pair of columns.
        ``"jacobi_one_sided_tracked"`` updates their squares incrementally
        (Hestenes). ``"jacobi_two_sided"`` diagonalizes each 2-by-2 block
        from both sides. See :ref:`svd-evd-methods`.
    ordering : {"lexicographic", "round_robin", "systolic"}, default: "lexicographic"
        Jacobi pivot order. Round-robin uses a fixed index and a rotating
        ring. Systolic uses alternating odd/even nearest-neighbor exchanges.
        Disjoint pairs in a round have independent rotation parameters.
    sweeps : int, default: 6
        Positive number of unrolled sweeps over all p < q.
        For a two-sided 2-by-2 block, only the first sweep is needed.
    eps_safe : float, default: 1e-30
        Positive finite absolute threshold for column inner products (one-sided
        methods) or off-diagonal magnitudes (two-sided). One-sided methods
        return zero U columns for singular values strictly below this guard.
    values_only : bool, default: False
        Output only the n real singular values. Omit singular vector
        accumulation, normalization, phase correction and memories U and V.
    double_with_addition : bool, default: False
        Double Gram pivot magnitudes by addition rather than multiplication.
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
        If False, clear both off-diagonal entries even for skipped two-sided
        blocks. This approximation is independent of ``use_jacobi_pivot``.
        One-sided Gram pivots are not stored.
    check_pivot_threshold : bool, default: True
        If False, rotate every nonzero Gram pivot or off-diagonal block,
        without applying ``eps_safe`` to the pivot. Column normalization
        still uses ``eps_safe``.
    pe : {"addsub", "mads", "givens", None}, optional
        Select AddSub, multiply-add/subtract, or separate arithmetic operations.
        With ``"givens"``, use :class:`~b_asic.core_operations.GivensRotation`
        for paired updates, including constant inputs and updates with only
        one required output.
    mem : bool, default: False
        Use separate memories "A", "sigma", "U" and "V" starting at zero.
    data_type : {"real", "complex", "split"}, default: "real"
        Use real signals, native complex signals, or interleaved real and
        imaginary signals for A, U and V. Singular values are always real.
        Split entries occupy consecutive addresses, including on the diagonal.
    multiplication_method : {"four", "three", "threealt"}, default: "four"
        Split complex product implementation.

    Returns
    -------
    SFG
        Row-major inputs A (m by n). Outputs are n real unsorted ``sigma[j]``,
        optionally followed by U (m by n) and V (n by n) in row-major order.
        Column j corresponds to ``sigma[j]``. V is not conjugate-transposed.

    Notes
    -----
    Tracked norms can lose relative accuracy near rank deficiency. Use
    "jacobi_one_sided" to compute the final norms directly with hypot.
    """
    if isinstance(m, bool) or not isinstance(m, int) or m < 1:
        raise ValueError("m must be a positive integer")
    n = m if n is None else n
    _validate_decomposition_arguments(n, pe, allow_givens=True)
    _validate_jacobi_arguments(data_type, sweeps, eps_safe, ordering)
    if method not in _JACOBI_METHODS:
        raise ValueError(
            'method must be "jacobi_one_sided", "jacobi_one_sided_tracked", or "jacobi_two_sided"'
        )
    if method == "jacobi_one_sided_tracked" and m < n:
        raise ValueError("Hestenes requires m >= n")
    if method == "jacobi_two_sided" and m != n:
        raise ValueError("Two-sided Jacobi requires a square matrix")

    a = _MatrixArithmetic(data_type, multiplication_method, pe)
    real = _MatrixArithmetic("real", multiplication_method, pe)
    matrix = [
        [
            a.input(i, j, mem, address=i * n + j, memory_name="A", real_valued=False)
            for j in range(n)
        ]
        for i in range(m)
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
    V = [] if values_only else _jacobi_identity(n, a)
    if method == "jacobi_two_sided":
        U = [] if values_only else _jacobi_identity(n, a)
        # A single pair stays diagonal (or below threshold) after its first visit.
        if n == 2:
            sweeps = 1
        for sweep in range(sweeps):
            for p, q, keep_p, keep_q in _two_sided_sweep(
                n, ordering, last=sweep == sweeps - 1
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
            address=i * n + j,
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
    """Yield disjoint pivot pairs in logical column indices, always p < q."""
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
    """Extract column lengths only after the last sweep and scale U in place."""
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
        safe = Select(active, length, Constant(1))
        inv = a.from_components(
            Select(active, Reciprocal(safe, real_valued=True), Constant(0))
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
    """Return cosine and sine of half atan(num / den), including the 0/0 case."""
    if kernel.use_jacobi_pivot_params:
        # The block test already gated both angles. Pass the signed half
        # numerator so the operation can apply its sign to the sine.
        pivot = Select(active, 0.5 * num, Constant(0))
        c, s, shift, residual = JacobiPivotParams(den, pivot).outputs
        Sink(shift)
        Sink(residual)
        return c, s
    if kernel.fused:
        # Use 2r = |num| and restore the numerator sign on the sine.
        r = Select(active, 0.5 * Absolute(num, real_valued=True), Constant(0))
        c, s, shift = JacobiParameters(den, r).outputs
        Sink(shift)
        return c, ConditionalNegation(s, num, zero_at_zero=False)
    divisor = _qr_addsub(real, Absolute(den, real_valued=True), Hypot(den, num))
    # Copy the denominator sign without multiplying two potentially tiny values.
    signed = ConditionalNegation(num, den, zero_at_zero=False)
    ratio = _jacobi_ratio(signed, real.replace_zero(divisor), real, kernel)
    t = Select(active, ratio, Constant(0))
    return _jacobi_cos_sin(t, real)


def _svd_real_rotations(x, y, z, w, active, real, kernel):
    """Find L and R for L.T @ [[x, y], [z, w]] @ R with identical J conventions."""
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


def _select_scalar(active, yes, no, a):
    """Select a scalar, operating componentwise only in split mode."""
    if a.data_type != "split":
        return Select(active, yes, no)
    yr, yi = a.components(yes)
    nr, ni = a.components(no)
    re = Select(active, yr, nr)
    if yi is None and ni is None:
        return a.from_components(re)
    return a.from_components(
        re,
        Select(
            active,
            yi if yi is not None else Constant(0),
            ni if ni is not None else Constant(0),
        ),
    )


def _svd_complex_left(x, y, z, w, active, a, real):
    """Complete an orthogonalized complex block to a unitary left rotation."""
    # Normalize the longer column so a rank-one block never needs its null vector.
    first = Hypot(_magnitude(x, a), _magnitude(z, a))
    second = Hypot(_magnitude(y, a), _magnitude(w, a))
    use_first = GreaterThanOrEqual(first, second)
    length = Select(use_first, first, second)
    inv = a.from_components(Reciprocal(real.replace_zero(length), real_valued=True))
    c = _select_scalar(use_first, x, a.conjugate(w), a)
    s = _select_scalar(use_first, -a.conjugate(z), y, a)
    c = _select_scalar(active, _qr_mac(a, None, c, inv), a.constant(1), a)
    s = _select_scalar(active, _qr_mac(a, None, s, inv), a.constant(0), a)
    return c, a.conjugate(c, lazy=True), a.conjugate(s), s


def _two_sided_step(matrix, U, V, p, q, threshold, a, real, keep_p, keep_q, kernel):
    """Diagonalize a local block, applying the same left/right factors to U/V."""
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
            matrix[p][p], matrix[p][q], matrix[q][p], matrix[q][q], active, a, real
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
    """Move the phase of each diagonal entry into U, preserving zero columns."""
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
    if ordering not in ("lexicographic", "round_robin", "systolic"):
        raise ValueError(
            'ordering must be "lexicographic", "round_robin", or "systolic"'
        )
    _validate_spectral_arguments(data_type, eps_safe)
    if isinstance(sweeps, bool) or not isinstance(sweeps, int) or sweeps < 1:
        raise ValueError("sweeps must be a positive integer")


def _validate_spectral_arguments(data_type, eps_safe):
    if data_type not in ("real", "complex", "split"):
        raise ValueError('data_type must be "real", "complex", or "split"')
    if (
        isinstance(eps_safe, bool)
        or not isinstance(eps_safe, Real)
        or not math.isfinite(eps_safe)
        or eps_safe <= 0
    ):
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
    """Return c, signed sine, shift, phase divisor and retained pivot."""
    complex_pivot = a.has_imaginary(pivot)
    need_phase = complex_pivot and need_rotation
    if kernel.use_jacobi_pivot_params:
        # The real kernel consumes the signed pivot. A complex pivot instead
        # supplies its magnitude and keeps its complex phase outside the PE.
        value = _real_or_magnitude(pivot, a)
        if gate is not None:
            value = Select(gate, value, Constant(0))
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
            magnitude = Select(enabled, r, Constant(0)) if enabled is not None else r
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
        safe_r = radius = Select(active, r, Constant(1))
    twice_r = (
        _qr_addsub(real, radius, radius) if kernel.double_with_addition else 2 * radius
    )
    safe_twice_r = real.replace_zero(twice_r) if active is None else twice_r
    denominator = _qr_addsub(
        real, Absolute(delta, real_valued=True), Hypot(delta, safe_twice_r)
    )
    numerator = CopySign(twice_r, delta)
    t = _jacobi_ratio(numerator, denominator, real, kernel)
    if active is not None:
        t = Select(active, t, Constant(0))
    if gate is not None:
        t = Select(gate, t, Constant(0))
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
    """Build c*x +/- s*y, omitting products with structural zeros."""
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
    """Right multiply by [[c, upper], [-lower, conj(c)]]."""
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
    """Apply one plane rotation, storing only the lower triangle of A."""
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
    if isinstance(N, bool) or not isinstance(N, int) or N < 1:
        raise ValueError("N must be a positive integer")
    if allow_givens:
        if pe not in (None, "addsub", "mads", "givens"):
            raise ValueError('pe must be "addsub", "mads", "givens", or None')
    elif pe not in (None, "addsub", "mads"):
        raise ValueError('pe must be "addsub", "mads", or None')


def _validate_qr_arguments(N, method, pe):
    """Resolve the default factorization before validating the selected PE."""
    if method is None:
        method = "givens" if pe == "givens" else "householder"
    if method not in ("householder", "givens"):
        raise ValueError('method must be "householder" or "givens"')
    if pe == "givens" and method == "householder":
        raise ValueError('pe must be "addsub", "mads", or None for Householder QR')
    _validate_decomposition_arguments(N, pe, allow_givens=True)
    return method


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


def _safe_norm_reciprocal(arithmetic, norm):
    """Lift both real outputs of a guarded norm reciprocal into matrix arithmetic."""
    inverse, is_zero = SafeReciprocal(norm, real_valued=True).outputs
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
    """Apply [[c, s], [-conj(s), conj(c)]] to a pair of rows."""
    # Preserve structural zeros before lowering to any PE, so later rotations
    # can skip the same pair without first propagating constants through it.
    if arithmetic.is_zero(x) and arithmetic.is_zero(y):
        return x, y
    if arithmetic.pe != "givens":
        return (
            _qr_mac(arithmetic, _qr_mac(arithmetic, None, c, x), s, y),
            _qr_mac(
                arithmetic,
                _qr_mac(arithmetic, None, arithmetic.conjugate(c), y),
                arithmetic.conjugate(s),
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
    """Return R and Q conjugate transpose, applying every unitary update to both."""
    R, QH, _, _ = _qr_factorization(matrix, arithmetic, method)
    return R, QH


def _householder_reflector(column, arithmetic):
    """Return alpha, v, beta for H = I - beta v v^H with H x = alpha e_1."""
    leading = _magnitude(column[0], arithmetic)
    magnitude = arithmetic.from_components(
        _column_norm(arithmetic, leading, column[1:])
    )
    norm_inverse = arithmetic.reciprocal(
        arithmetic.replace_zero(magnitude), real_valued=True
    )
    if arithmetic.data_type == "real":
        alpha = -arithmetic.copy_sign(magnitude, column[0])
    else:
        # phase(a) = a / |a|, with phase(0) = 1. Choosing the
        # opposite phase avoids cancellation in the leading entry.
        leading_inverse, is_zero = _safe_norm_reciprocal(arithmetic, leading)
        phase = _qr_mac(arithmetic, is_zero, column[0], leading_inverse)
        alpha = -_qr_mac(arithmetic, None, phase, magnitude)
    # Scale before subtracting so neither the reflector nor its
    # projection squares the input scale. A zero column gives v = 0.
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


def _qr_factorization(matrix, arithmetic, method, *, form_q=True, for_inverse=False):
    """Return R, optional Q conjugate transpose, implicit Q parameters and pivot inverses."""
    N = len(matrix)
    R = [row.copy() for row in matrix]
    QH = (
        [[arithmetic.constant(int(i == j)) for j in range(N)] for i in range(N)]
        if form_q
        else None
    )
    transformations = []
    pivot_inverses = []

    if method == "householder":
        for k in range(N - 1):
            alpha, vector, beta = _householder_reflector(
                [R[i][k] for i in range(k, N)], arithmetic
            )
            if not form_q:
                transformations.append((k, vector, beta))
            _apply_reflector(R, k, range(k + 1, N), vector, beta, arithmetic)
            if form_q:
                _apply_reflector(QH, k, range(N), vector, beta, arithmetic)
            R[k][k] = alpha
            for i in range(k + 1, N):
                R[i][k] = arithmetic.constant(0)
    else:
        for k in range(N - 1):
            for i in range(N - 1, k, -1):
                # Only the last elimination in a column gives R[k][k], which
                # is nonzero for the nonsingular matrices required by inversion.
                final_pivot = for_inverse and i == k + 1
                norm, cosine, sine, norm_inverse = _givens_coefficients(
                    arithmetic, R[k][k], R[i][k], nonzero=final_pivot
                )
                if final_pivot:
                    pivot_inverses.append(norm_inverse)
                if not form_q:
                    transformations.append((k, i, cosine, sine))
                targets = [(R, range(k + 1, N))]
                if form_q:
                    targets.append((QH, range(N)))
                for target, columns in targets:
                    for j in columns:
                        target[k][j], target[i][j] = _qr_rotate(
                            arithmetic, target[k][j], target[i][j], cosine, sine
                        )
                R[k][k] = norm
                R[i][k] = arithmetic.constant(0)
    return R, QH, transformations, pivot_inverses
