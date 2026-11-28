"""
Real-valued Kalman filtering and Rauch-Tung-Striebel smoothing kernels.

Each graph evaluates one time step. State and covariance are explicit ports;
there are no hidden delays or initial conditions. Vectors are in index order,
general matrices in row-major order, and symmetric matrices in packed lower
row order (00, 10, 11, 20, 21, 22, ...). All indices are zero-based.

With ``mem=True``, each input/output group has its own named memory, starting
at address zero in the same order as its ports. Matrix coefficients and noise
covariances are runtime inputs, so time-varying models are supported. Q may be
positive semidefinite; innovation covariances must be positive definite.
LDLT solves are unpivoted. No regularization or covariance clipping is added.
"""

from typing import Literal

from b_asic.port import SignalSourceProvider
from b_asic.sfg import SFG
from b_asic.sfg_generators._matrix_arithmetic import _MatrixArithmetic
from b_asic.sfg_generators.matrix_decomposition import (
    _ldlt_decomposition,
    _qr_addsub,
    _qr_mac,
)

_Matrix = list[list[SignalSourceProvider]]


def kalman_filter(
    N: int,
    M: int | None = None,
    *,
    covariance_update: Literal["joseph", "simple"] = "joseph",
    smoother: bool = False,
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    name: str | None = None,
) -> SFG:
    r"""
    Generate one linear Kalman prediction and measurement correction.

    Predict ``xp = F x`` and ``Pp = F P F.T + Q``, then compute
    ``S = H Pp H.T + R``, ``K = Pp H.T inv(S)``, and
    ``x_new = xp + K (z - H xp)``. The gain uses an LDLT solve rather than
    an explicit innovation inverse.

    Parameters
    ----------
    N : int
        Positive state dimension.
    M : int, optional
        Positive measurement dimension. Defaults to N.
    covariance_update : {"joseph", "simple"}, default: "joseph"
        Joseph uses ``A Pp A.T + K R K.T`` with ``A = I - K H``.
        Simple uses ``Pp - K H Pp`` and requires fewer operations.
    smoother : bool, default: False
        Append forward-pass quantities needed by :func:`rts_smoother`.
    pe : {"addsub", "mads", None}, optional
        Arithmetic implementation, matching the matrix generators.
    mem : bool, default: False
        Use named MemoryRead/MemoryWrite groups instead of Input/Output.
    name : str, optional
        Graph name. Defaults to "Kalman filter".

    Returns
    -------
    SFG
        Input groups, in order: ``x`` (N), ``P`` (packed NxN), ``F`` (NxN),
        ``H`` (MxN), ``Q`` (packed NxN), ``R`` (packed MxM), ``z`` (M).
        Outputs: ``x_new`` (N), ``P_new`` (packed NxN). With smoother=True,
        append ``x_pred`` (N), ``P_pred`` (packed NxN), ``C`` (NxN), where
        ``C = P F.T`` relates the *input* posterior to the predicted state.

    Notes
    -----
    Feed x_new and P_new into the next invocation. For smoothing, retain
    these filtered outputs and each following step's x_pred, P_pred, C;
    run the RTS kernel backward, starting with the final filtered posterior.
    """
    builder, M = _builder(N, M, pe, mem)
    _validate_covariance_update(covariance_update)
    x, P, F, H, Q, R, z = _linear_inputs(builder, N, M)
    xp, Pp, cross = _predict(builder, x, P, F, Q)
    result, covariance = _correct(builder, xp, Pp, H, R, z, covariance_update)
    return _filter_graph(
        builder,
        result,
        covariance,
        xp,
        Pp,
        cross,
        smoother,
        "Kalman filter" if name is None else name,
    )


def sequential_kalman_filter(
    N: int,
    M: int | None = None,
    *,
    covariance_update: Literal["joseph", "simple"] = "joseph",
    smoother: bool = False,
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    name: str | None = None,
) -> SFG:
    """
    Generate a Kalman filter with sequential scalar measurement updates.

    Measurements must have independent noise: R is diagonal. Each row of H
    updates the mean and covariance before the next measurement is processed.
    Only scalar innovation reciprocals are needed, with no matrix factorization.

    Parameters
    ----------
    N : int
        Positive state dimension.
    M : int, optional
        Positive measurement dimension. Defaults to N.
    covariance_update : {"joseph", "simple"}, default: "joseph"
        Covariance update for each scalar correction; see kalman_filter.
    smoother : bool, default: False
        Append x_pred, P_pred, C for the RTS backward pass.
    pe : {"addsub", "mads", None}, optional
        Arithmetic implementation.
    mem : bool, default: False
        Use named memory interfaces.
    name : str, optional
        Graph name. Defaults to "Sequential Kalman filter".

    Returns
    -------
    SFG
        Inputs and outputs match kalman_filter, except input R is a vector
        of M diagonal noise variances, named ``R[i]``.
    """
    builder, M = _builder(N, M, pe, mem)
    _validate_covariance_update(covariance_update)
    x, P, F, H, Q, R, z = _linear_inputs(builder, N, M, diagonal_noise=True)
    xp, Pp, cross = _predict(builder, x, P, F, Q)
    result, covariance = xp, Pp
    for i in range(M):
        result, covariance = _correct(
            builder,
            result,
            covariance,
            [H[i]],
            [[R[i][0]]],
            [z[i]],
            covariance_update,
        )
    return _filter_graph(
        builder,
        result,
        covariance,
        xp,
        Pp,
        cross,
        smoother,
        "Sequential Kalman filter" if name is None else name,
    )


def extended_kalman_filter(
    N: int,
    M: int | None = None,
    *,
    covariance_update: Literal["joseph", "simple"] = "joseph",
    smoother: bool = False,
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    name: str | None = None,
) -> SFG:
    """
    Generate an additive-noise extended Kalman filter arithmetic kernel.

    Nonlinear model evaluations and their Jacobians are explicit inputs.
    Supply f = f(x_previous), F = df/dx at x_previous, h = h(f), and
    H = dh/dx at f. The graph computes P_pred = F P F.T + Q and corrects
    using innovation z - h. Connect model/Jacobian SFGs to these ports to
    compose a complete nonlinear estimator. No numerical differentiation or
    nonlinear model evaluation is performed inside this kernel.

    Parameters
    ----------
    N : int
        Positive state dimension.
    M : int, optional
        Positive measurement dimension. Defaults to N.
    covariance_update : {"joseph", "simple"}, default: "joseph"
        Covariance update; see kalman_filter.
    smoother : bool, default: False
        Append f as x_pred, P_pred, and C = P F.T for extended RTS smoothing.
    pe : {"addsub", "mads", None}, optional
        Arithmetic implementation.
    mem : bool, default: False
        Use named memory interfaces.
    name : str, optional
        Graph name. Defaults to "Extended Kalman filter".

    Returns
    -------
    SFG
        Input groups: ``f`` (N), ``P`` (packed NxN), ``F`` (NxN), ``H``
        (MxN), ``Q`` (packed NxN), ``R`` (packed MxM), ``z`` (M), ``h`` (M).
        Output groups match kalman_filter.
    """
    builder, M = _builder(N, M, pe, mem)
    _validate_covariance_update(covariance_update)
    xp, P, F, H, Q, R, z = _linear_inputs(builder, N, M, state_name="f")
    h = builder.input("h", M)
    cross = builder.matmul(P, builder.transpose(F))
    Pp = builder.add(builder.matmul(F, cross), Q)
    result, covariance = _correct(
        builder, xp, Pp, H, R, z, covariance_update, predicted_measurement=h
    )
    return _filter_graph(
        builder,
        result,
        covariance,
        xp,
        Pp,
        cross,
        smoother,
        "Extended Kalman filter" if name is None else name,
    )


def information_filter(
    N: int,
    M: int | None = None,
    *,
    smoother: bool = False,
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    name: str | None = None,
) -> SFG:
    """
    Generate a linear information-form Kalman filter step.

    State is represented by precision Y = inv(P) and information y = Y x.
    Prediction converts to moments, applies F and Q, and returns to precision.
    Correction adds H.T inv(R) H to predicted precision and
    H.T inv(R) z to predicted information. Solves reuse LDLT factorizations.

    Parameters
    ----------
    N : int
        Positive state dimension.
    M : int, optional
        Positive measurement dimension. Defaults to N.
    smoother : bool, default: False
        Also return filtered moments and forward quantities for RTS smoothing.
    pe : {"addsub", "mads", None}, optional
        Arithmetic implementation.
    mem : bool, default: False
        Use named memory interfaces.
    name : str, optional
        Graph name. Defaults to "Information filter".

    Returns
    -------
    SFG
        Inputs: ``y`` (N), ``Y`` (packed NxN), ``F`` (NxN), ``H`` (MxN),
        ``Q`` (packed NxN), ``R`` (packed MxM), ``z`` (M).
        Outputs: ``y_new`` (N), ``Y_new`` (packed NxN).
        With smoother=True append ``x_new``, ``P_new``, ``x_pred``, ``P_pred``,
        ``C`` in the same layouts as kalman_filter.

    Notes
    -----
    Y, R, and the predicted covariance must be positive definite. An improper
    zero-precision prior is not supported. This implementation permits
    singular F and semidefinite Q because it does not invert either matrix.
    """
    builder, M = _builder(N, M, pe, mem)
    y, Y, F, H, Q, R, z = _linear_inputs(
        builder, N, M, state_name="y", covariance_name="Y"
    )
    P = builder.inverse(Y)
    x = builder.matmul(P, y)
    xp, Pp, cross = _predict(builder, x, P, F, Q)
    Yp = builder.inverse(Pp)
    # Solve R against H and z together to share its factorization.
    solved = builder.solve(R, [row + zrow for row, zrow in zip(H, z, strict=True)])
    Ht = builder.transpose(H)
    Ynew = builder.add(Yp, builder.matmul(Ht, [row[:N] for row in solved]))
    ynew = builder.add(
        builder.matmul(Yp, xp), builder.matmul(Ht, [row[N:] for row in solved])
    )
    outputs = builder.output("y_new", ynew, vector=True) + builder.output(
        "Y_new", Ynew, packed=True
    )
    if smoother:
        Pnew = builder.inverse(Ynew)
        outputs += builder.output("x_new", builder.matmul(Pnew, ynew), vector=True)
        outputs += builder.output("P_new", Pnew, packed=True)
        outputs += _smoothing_outputs(builder, xp, Pp, cross)
    return builder.graph(outputs, "Information filter" if name is None else name)


def steady_state_kalman_filter(
    N: int,
    M: int | None = None,
    *,
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    name: str | None = None,
) -> SFG:
    """
    Generate a fixed-gain Kalman state-estimation step.

    Compute x_pred = F x and x_new = x_pred + K (z - H x_pred).
    The gain K must be computed externally for the desired steady state;
    this graph performs no Riccati solve or covariance recursion. K is a
    runtime input and may also be used for other prescribed-gain observers.

    Parameters
    ----------
    N : int
        Positive state dimension.
    M : int, optional
        Positive measurement dimension. Defaults to N.
    pe : {"addsub", "mads", None}, optional
        Arithmetic implementation.
    mem : bool, default: False
        Use named memory interfaces.
    name : str, optional
        Graph name. Defaults to "Steady-state Kalman filter".

    Returns
    -------
    SFG
        Inputs: ``x`` (N), ``F`` (NxN), ``H`` (MxN), ``K`` (NxM), ``z`` (M).
        Output: ``x_new`` (N). General matrices use row-major order.
    """
    builder, M = _builder(N, M, pe, mem)
    x = builder.input("x", N)
    F = builder.input("F", N, N)
    H = builder.input("H", M, N)
    K = builder.input("K", N, M)
    z = builder.input("z", M)
    xp = builder.matmul(F, x)
    result = builder.add(
        xp, builder.matmul(K, builder.add(z, builder.matmul(H, xp), False))
    )
    return builder.graph(
        builder.output("x_new", result, vector=True),
        "Steady-state Kalman filter" if name is None else name,
    )


def rts_smoother(
    N: int,
    *,
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
    name: str | None = None,
) -> SFG:
    """
    Generate one Rauch-Tung-Striebel backward smoothing step.

    Compute G = C inv(P_pred), x_smooth = x + G (x_next - x_pred),
    and P_smooth = P + G (P_next - P_pred) G.T. Here x and P are the
    filtered posterior at k, predictions refer to k+1, and x_next/P_next
    are the smoothed posterior at k+1. The gain uses an LDLT solve.

    Parameters
    ----------
    N : int
        Positive state dimension.
    pe : {"addsub", "mads", None}, optional
        Arithmetic implementation.
    mem : bool, default: False
        Use named memory interfaces.
    name : str, optional
        Graph name. Defaults to "RTS smoother".

    Returns
    -------
    SFG
        Input groups: ``x`` (N), ``P`` (packed NxN), ``x_pred`` (N),
        ``P_pred`` (packed NxN), ``C`` (NxN, row-major), ``x_next`` (N),
        ``P_next`` (packed NxN). Outputs: ``x_smooth`` (N), ``P_smooth``
        (packed NxN). P_pred must be positive definite.

    Notes
    -----
    For a fixed-interval smoother, initialize the last smoothed posterior
    from the last filtered posterior and invoke this graph backward in time.
    C is the cross-covariance between states k and k+1 given observations
    through k. Use P F.T for linear models, P F_jacobian.T for extended
    models, or a supplied cross-covariance from a sigma-point predictor.
    Retaining a finite window and repeating this pass implements fixed-lag
    smoothing; the graph itself stores no window or backward-pass state.
    """
    builder, _ = _builder(N, None, pe, mem)
    x = builder.input("x", N)
    P = builder.input("P", N, packed=True)
    xp = builder.input("x_pred", N)
    Pp = builder.input("P_pred", N, packed=True)
    cross = builder.input("C", N, N)
    next_x = builder.input("x_next", N)
    next_P = builder.input("P_next", N, packed=True)
    gain = builder.transpose(builder.solve(Pp, builder.transpose(cross)))
    result = builder.add(x, builder.matmul(gain, builder.add(next_x, xp, False)))
    covariance = builder.add(
        P,
        builder.matmul(
            builder.matmul(gain, builder.add(next_P, Pp, False)),
            builder.transpose(gain),
        ),
    )
    return builder.graph(
        builder.output("x_smooth", result, vector=True)
        + builder.output("P_smooth", covariance, packed=True),
        "RTS smoother" if name is None else name,
    )


def _builder(N, M, pe, mem):
    for label, size in (("N", N), ("M", N if M is None else M)):
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise ValueError(f"{label} must be a positive integer")
    if pe not in (None, "addsub", "mads"):
        raise ValueError('pe must be "addsub", "mads", or None')
    return _KalmanBuilder(pe, mem), N if M is None else M


def _validate_covariance_update(covariance_update):
    if covariance_update not in ("joseph", "simple"):
        raise ValueError('covariance_update must be "joseph" or "simple"')


class _KalmanBuilder:
    """Build real matrix expressions and named, ordered scalar interfaces."""

    def __init__(self, pe, mem):
        self.arithmetic = _MatrixArithmetic("real", "four", pe)
        self.mem = mem

    def input(self, name, rows, cols=None, *, packed=False):
        vector = cols is None and not packed
        cols = rows if packed else (1 if cols is None else cols)
        lower = [
            [
                self.arithmetic.input(
                    i,
                    j,
                    self.mem,
                    name=f"{name}[{i}]" if vector else f"{name}[{i},{j}]",
                    address=i * (i + 1) // 2 + j if packed else i * cols + j,
                    memory_name=name,
                )
                for j in range(i + 1 if packed else cols)
            ]
            for i in range(rows)
        ]
        if packed:
            return [
                [lower[max(i, j)][min(i, j)] for j in range(rows)] for i in range(rows)
            ]
        return lower

    def output(self, name, matrix, *, packed=False, vector=False):
        rows, cols = len(matrix), len(matrix[0])
        return [
            self.arithmetic.output(
                i,
                j,
                matrix[i][j],
                self.mem,
                name=f"{name}[{i}]" if vector else f"{name}[{i},{j}]",
                address=i * (i + 1) // 2 + j if packed else i * cols + j,
                memory_name=name,
            )
            for i in range(rows)
            for j in range(i + 1 if packed else cols)
        ]

    def graph(self, outputs, name):
        return self.arithmetic.graph(outputs, name)

    @staticmethod
    def transpose(matrix: _Matrix) -> _Matrix:
        return [list(column) for column in zip(*matrix, strict=True)]

    def identity(self, size):
        return [
            [self.arithmetic.constant(int(i == j)) for j in range(size)]
            for i in range(size)
        ]

    def add(self, left: _Matrix, right: _Matrix, is_add=True) -> _Matrix:
        return [
            [
                _qr_addsub(self.arithmetic, a, b, is_add)
                for a, b in zip(row_a, row_b, strict=True)
            ]
            for row_a, row_b in zip(left, right, strict=True)
        ]

    def matmul(self, left: _Matrix, right: _Matrix) -> _Matrix:
        result = []
        for row in left:
            output_row = []
            for column in self.transpose(right):
                value = None
                for a, b in zip(row, column, strict=True):
                    value = _qr_mac(self.arithmetic, value, a, b)
                output_row.append(value)
            result.append(output_row)
        return result

    def solve(self, matrix: _Matrix, rhs: _Matrix) -> _Matrix:
        """Solve symmetric positive definite A X = B using shared LDLT factors."""
        size = len(matrix)
        lower, _, reciprocal = _ldlt_decomposition(matrix, self.arithmetic)
        result = [[None] * len(rhs[0]) for _ in range(size)]
        for column in range(len(rhs[0])):
            forward = []
            for i in range(size):
                value = rhs[i][column]
                for k in range(i):
                    value = _qr_mac(
                        self.arithmetic, value, lower[i][k], forward[k], False
                    )
                forward.append(value)
            for i in range(size - 1, -1, -1):
                value = _qr_mac(self.arithmetic, None, forward[i], reciprocal[i])
                for k in range(i + 1, size):
                    value = _qr_mac(
                        self.arithmetic, value, lower[k][i], result[k][column], False
                    )
                result[i][column] = value
        return result

    def inverse(self, matrix: _Matrix) -> _Matrix:
        return self.solve(matrix, self.identity(len(matrix)))


def _linear_inputs(
    builder, N, M, *, diagonal_noise=False, state_name="x", covariance_name="P"
):
    return (
        builder.input(state_name, N),
        builder.input(covariance_name, N, packed=True),
        builder.input("F", N, N),
        builder.input("H", M, N),
        builder.input("Q", N, packed=True),
        builder.input("R", M, packed=not diagonal_noise),
        builder.input("z", M),
    )


def _predict(builder, x, P, F, Q):
    cross = builder.matmul(P, builder.transpose(F))
    return builder.matmul(F, x), builder.add(builder.matmul(F, cross), Q), cross


def _correct(builder, xp, Pp, H, R, z, method, *, predicted_measurement=None):
    cross = builder.matmul(Pp, builder.transpose(H))
    innovation_covariance = builder.add(builder.matmul(H, cross), R)
    gain = builder.transpose(
        builder.solve(innovation_covariance, builder.transpose(cross))
    )
    hp = (
        builder.matmul(H, xp)
        if predicted_measurement is None
        else predicted_measurement
    )
    result = builder.add(xp, builder.matmul(gain, builder.add(z, hp, False)))
    if method == "joseph":
        residual = builder.add(
            builder.identity(len(Pp)), builder.matmul(gain, H), False
        )
        covariance = builder.add(
            builder.matmul(builder.matmul(residual, Pp), builder.transpose(residual)),
            builder.matmul(builder.matmul(gain, R), builder.transpose(gain)),
        )
    else:
        covariance = builder.add(
            Pp, builder.matmul(gain, builder.transpose(cross)), False
        )
    return result, covariance


def _smoothing_outputs(builder, xp, Pp, cross):
    return (
        builder.output("x_pred", xp, vector=True)
        + builder.output("P_pred", Pp, packed=True)
        + builder.output("C", cross)
    )


def _filter_graph(builder, result, covariance, xp, Pp, cross, smoother, name):
    outputs = builder.output("x_new", result, vector=True) + builder.output(
        "P_new", covariance, packed=True
    )
    if smoother:
        outputs += _smoothing_outputs(builder, xp, Pp, cross)
    return builder.graph(outputs, name)
