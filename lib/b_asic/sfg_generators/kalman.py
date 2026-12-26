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
from b_asic.sfg_generators._validation import (
    _positive_int,
    _validate_choice,
    _validate_pe,
)
from b_asic.sfg_generators.matrix_decomposition import (
    _ldlt_decomposition,
    _qr_addsub,
    _qr_mac,
)

_Matrix = list[list[SignalSourceProvider]]


def kalman_filter(
    N: int,
    M: int | None = None,
    name: str | None = None,
    *,
    covariance_update: Literal["joseph", "simple"] = "joseph",
    smoother: bool = False,
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
) -> SFG:
    r"""
    Generate one linear Kalman prediction and measurement correction.

    From the previous posterior :math:`x,P`, predict the state and covariance,
    then correct them using measurement :math:`z`:

    .. math::

        \begin{aligned}
        x^- &= Fx, & P^- &= FPF^T+Q,\\
        S &= HP^-H^T+R, & K &= P^-H^T S^{-1},\\
        x^+ &= x^-+K(z-Hx^-), & A &= I-KH.
        \end{aligned}

    The Joseph and simple covariance updates are, respectively,

    .. math::

        P^+ = A P^- A^T+KRK^T,\qquad P^+ = P^- - KHP^-.

    The graph solves for :math:`K` by :math:`LDL^T` factorization instead
    of forming :math:`S^{-1}`.

    Parameters
    ----------
    N : int
        Positive state dimension.
    M : int, optional
        Positive measurement dimension. Defaults to :math:`N`.
    name : str, optional
        Graph name. Defaults to ``"Kalman filter"``.
    covariance_update : {"joseph", "simple"}, default: "joseph"
        Select the covariance update. The simple form uses fewer operations.
    smoother : bool, default: False
        Append forward-pass quantities needed by :func:`rts_smoother`.
    pe : {"addsub", "mads", None}, optional
        Arithmetic implementation, matching the matrix generators.
    mem : bool, default: False
        Use named MemoryRead/MemoryWrite groups instead of Input/Output.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs, in order:
        ``x`` (:math:`N`), ``P`` (packed :math:`N\times N`), ``F`` (:math:`N\times N`),
        ``H`` (:math:`M\times N`), ``Q`` (packed :math:`N\times N`), ``R`` (packed
        :math:`M\times M`) and ``z`` (:math:`M`).
        Outputs are ``x_new`` (:math:`N`) and ``P_new`` (packed :math:`N\times N`).
        With ``smoother=True``, append ``x_pred`` (:math:`N`), ``P_pred``
        (packed :math:`N\times N`) and ``C`` (:math:`N\times N`), where :math:`C=PF^T`.

    Notes
    -----
    Matrices are row-major; packed groups contain the lower triangle in
    row order. Feed ``x_new`` and ``P_new`` into the next step. For smoothing,
    retain the filtered outputs and the following step's prediction and
    cross-covariance for :func:`rts_smoother`.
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
    name: str | None = None,
    *,
    covariance_update: Literal["joseph", "simple"] = "joseph",
    smoother: bool = False,
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
) -> SFG:
    r"""
    Generate a Kalman filter with sequential scalar measurement updates.

    Start with :math:`x_0=Fx` and :math:`P_0=FPF^T+Q`. For independent
    measurement noise and row :math:`h_i^T` of :math:`H`, process each
    measurement in order, for :math:`0\le i<M`:

    .. math::

        s_i=h_i^T P_i h_i+R_{ii},\qquad k_i=P_i h_i/s_i,
        \qquad x_{i+1}=x_i+k_i(z_i-h_i^T x_i).

    Update :math:`P_{i+1}` using the Joseph or simple formula in
    :func:`kalman_filter` with :math:`H=h_i^T`, :math:`K=k_i` and :math:`R=R_{ii}`.
    Only scalar innovation reciprocals are needed.

    Parameters
    ----------
    N : int
        Positive state dimension.
    M : int, optional
        Positive measurement dimension. Defaults to :math:`N`.
    name : str, optional
        Graph name. Defaults to ``"Sequential Kalman filter"``.
    covariance_update : {"joseph", "simple"}, default: "joseph"
        Covariance update for each scalar correction; see :func:`kalman_filter`.
    smoother : bool, default: False
        Append ``x_pred``, ``P_pred``, ``C`` for the RTS backward pass.
    pe : {"addsub", "mads", None}, optional
        Arithmetic implementation.
    mem : bool, default: False
        Use named memory interfaces.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs, in order:
        ``x`` (:math:`N`), ``P`` (packed :math:`N\times N`), ``F`` (:math:`N\times N`),
        ``H`` (:math:`M\times N`), ``Q`` (packed :math:`N\times N`), ``R`` (:math:`M`
        diagonal variances) and ``z`` (:math:`M`).
        Outputs are ``x_new`` (:math:`N`) and ``P_new`` (packed :math:`N\times N`).
        With ``smoother=True``, append ``x_pred`` (:math:`N`), ``P_pred``
        (packed :math:`N\times N`) and ``C`` (:math:`N\times N`), where :math:`C=PF^T`.

    Notes
    -----
    Matrices are row-major; packed groups contain the lower triangle in
    row order. Feed ``x_new`` and ``P_new`` into the next step. For smoothing,
    retain the filtered outputs and the following step's prediction and
    cross-covariance for :func:`rts_smoother`.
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
    name: str | None = None,
    *,
    covariance_update: Literal["joseph", "simple"] = "joseph",
    smoother: bool = False,
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
) -> SFG:
    r"""
    Generate an additive-noise extended Kalman filter arithmetic kernel.

    Supply :math:`x^-=f(x)`, :math:`h(x^-)` and the Jacobians :math:`F=f'(x)`,
    :math:`H=h'(x^-)` as inputs. With additive noise, the update is

    .. math::

        P^-=FPF^T+Q,\qquad K=P^-H^T(HP^-H^T+R)^{-1},
        \qquad x^+=x^-+K(z-h(x^-)).

    The covariance update uses the same :math:`H,K` in the Joseph or simple
    formula of :func:`kalman_filter`. The graph neither evaluates the nonlinear
    models nor differentiates them.

    Parameters
    ----------
    N : int
        Positive state dimension.
    M : int, optional
        Positive measurement dimension. Defaults to :math:`N`.
    name : str, optional
        Graph name. Defaults to ``"Extended Kalman filter"``.
    covariance_update : {"joseph", "simple"}, default: "joseph"
        Covariance update; see :func:`kalman_filter`.
    smoother : bool, default: False
        Append ``x_pred`` (the input ``f``), ``P_pred`` and ``C`` for smoothing.
    pe : {"addsub", "mads", None}, optional
        Arithmetic implementation.
    mem : bool, default: False
        Use named memory interfaces.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs, in order:
        ``f`` (:math:`N`), ``P`` (packed :math:`N\times N`), ``F`` (:math:`N\times N`),
        ``H`` (:math:`M\times N`), ``Q`` (packed :math:`N\times N`), ``R`` (packed
        :math:`M\times M`), ``z`` (:math:`M`) and ``h`` (:math:`M`).
        Outputs are ``x_new`` (:math:`N`) and ``P_new`` (packed :math:`N\times N`).
        With ``smoother=True``, append ``x_pred`` (:math:`N`), ``P_pred``
        (packed :math:`N\times N`) and ``C`` (:math:`N\times N`), where :math:`C=PF^T`.

    Notes
    -----
    Matrices are row-major; packed groups contain the lower triangle in
    row order. Feed ``x_new`` and ``P_new`` into the next step. For smoothing,
    retain the filtered outputs and the following step's prediction and
    cross-covariance for :func:`rts_smoother`.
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
    name: str | None = None,
    *,
    smoother: bool = False,
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
) -> SFG:
    r"""
    Generate a linear information-form Kalman filter step.

    Represent the posterior by precision :math:`Y=P^{-1}` and information
    vector :math:`y=Yx`. Predict in moment form and correct in information form:

    .. math::

        \begin{aligned}
        x^- &= FY^{-1}y, & P^- &= FY^{-1}F^T+Q,\\
        Y^+ &= (P^-)^{-1}+H^TR^{-1}H, &
        y^+ &= (P^-)^{-1}x^-+H^TR^{-1}z.
        \end{aligned}

    The solves reuse :math:`LDL^T` factorizations.

    Parameters
    ----------
    N : int
        Positive state dimension.
    M : int, optional
        Positive measurement dimension. Defaults to :math:`N`.
    name : str, optional
        Graph name. Defaults to ``"Information filter"``.
    smoother : bool, default: False
        Also return filtered moments and forward quantities for RTS smoothing.
    pe : {"addsub", "mads", None}, optional
        Arithmetic implementation.
    mem : bool, default: False
        Use named memory interfaces.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs, in order:
        ``y`` (:math:`N`), ``Y`` (packed :math:`N\times N`), ``F`` (:math:`N\times N`),
        ``H`` (:math:`M\times N`), ``Q`` (packed :math:`N\times N`), ``R`` (packed
        :math:`M\times M`) and ``z`` (:math:`M`).
        Outputs are ``y_new`` (:math:`N`) and ``Y_new`` (packed :math:`N\times N`).
        With ``smoother=True``, append ``x_new``, ``P_new``, ``x_pred``, ``P_pred``
        and ``C`` in the layouts of :func:`kalman_filter`.

    Notes
    -----
    Matrices are row-major; packed groups contain the lower triangle in
    row order. :math:`Y`, :math:`R` and :math:`P^-` must be positive definite.
    A zero-precision prior is not supported. The graph does not invert
    :math:`F` or :math:`Q`, so :math:`F` may be singular and :math:`Q` semidefinite.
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
    name: str | None = None,
    *,
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
) -> SFG:
    r"""
    Generate a fixed-gain Kalman state-estimation step.

    For a prescribed gain :math:`K`, the prediction and correction are

    .. math::

        x^-=Fx,\qquad x^+=x^-+K(z-Hx^-).

    Supply :math:`K` at runtime. The graph performs no Riccati solve or
    covariance recursion and also supports other prescribed-gain observers.

    Parameters
    ----------
    N : int
        Positive state dimension.
    M : int, optional
        Positive measurement dimension. Defaults to :math:`N`.
    name : str, optional
        Graph name. Defaults to ``"Steady-state Kalman filter"``.
    pe : {"addsub", "mads", None}, optional
        Arithmetic implementation.
    mem : bool, default: False
        Use named memory interfaces.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs, in order:
        ``x`` (:math:`N`), ``F`` (:math:`N\times N`), ``H`` (:math:`M\times N`),
        ``K`` (:math:`N\times M`) and ``z`` (:math:`M`). Matrices are row-major.
        Output ``x_new`` contains the :math:`N` corrected state entries.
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
    name: str | None = None,
    *,
    pe: Literal["addsub", "mads"] | None = None,
    mem: bool = False,
) -> SFG:
    r"""
    Generate one Rauch-Tung-Striebel backward smoothing step.

    Let :math:`x,P` be the filtered moments at :math:`k`, :math:`x^-,P^-` the
    predictions for :math:`k+1` and :math:`x^s_{k+1},P^s_{k+1}` the smoothed
    moments at :math:`k+1`. The backward update is

    .. math::

        \begin{aligned}
        G &= C(P^-)^{-1},\\
        x^s_k &= x+G(x^s_{k+1}-x^-),\\
        P^s_k &= P+G(P^s_{k+1}-P^-)G^T.
        \end{aligned}

    The gain uses an :math:`LDL^T` solve with positive definite :math:`P^-`.

    Parameters
    ----------
    N : int
        Positive state dimension.
    name : str, optional
        Graph name. Defaults to ``"RTS smoother"``.
    pe : {"addsub", "mads", None}, optional
        Arithmetic implementation.
    mem : bool, default: False
        Use named memory interfaces.

    Returns
    -------
    :class:`~b_asic.sfg.SFG`
        Inputs, in order:
        ``x`` (:math:`N`), ``P`` (packed :math:`N\times N`), ``x_pred`` (:math:`N`),
        ``P_pred`` (packed :math:`N\times N`), ``C`` (:math:`N\times N`, row-major),
        ``x_next`` (:math:`N`) and ``P_next`` (packed :math:`N\times N`).
        Outputs are ``x_smooth`` (:math:`N`) and ``P_smooth`` (packed :math:`N\times N`).
        All packed groups use lower-triangular row order.

    Notes
    -----
    Initialize the last smoothed posterior from the last filtered posterior
    and run backward. The cross-covariance :math:`C` between states at :math:`k`
    and :math:`k+1` given observations through :math:`k` is :math:`PF^T` for linear
    or linearized models. A sigma-point predictor can supply its own :math:`C`.
    Repeating the backward pass over a finite window implements fixed-lag
    smoothing. Store the window and backward-pass state externally.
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
    M = N if M is None else M
    _positive_int(N, "N")
    _positive_int(M, "M")
    _validate_pe(pe)
    return _KalmanBuilder(pe, mem), M


def _validate_covariance_update(covariance_update):
    _validate_choice(covariance_update, "covariance_update", ("joseph", "simple"))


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
