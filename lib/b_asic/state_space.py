"""
B-ASIC State Space Module.

Contains a class for the state-space representation of a linear system.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from b_asic.sfg import SFG


class StateSpace:
    r"""
    State-space representation of a linear system.

    Parameters
    ----------
    A : numpy array or list of lists
        State matrix.
    B : numpy array or list of lists
        Input matrix.
    C : numpy array or list of lists
        Output matrix.
    D : numpy array or list of lists
        Feedthrough matrix.
    """

    __slots__ = ("A", "B", "C", "D", "_n_inputs", "_n_outputs", "_n_states")

    def __init__(
        self,
        A: npt.NDArray | list[list[complex]],
        B: npt.NDArray | list[list[complex]],
        C: npt.NDArray | list[list[complex]],
        D: npt.NDArray | list[list[complex]],
    ) -> None:
        self.A = np.atleast_2d(np.asarray(A, dtype=complex))
        self.B = np.atleast_2d(np.asarray(B, dtype=complex))
        self.C = np.atleast_2d(np.asarray(C, dtype=complex))
        self.D = np.atleast_2d(np.asarray(D, dtype=complex))

        # Convert to float if no complex values present
        has_complex = (
            np.any(np.iscomplex(self.A))
            or np.any(np.iscomplex(self.B))
            or np.any(np.iscomplex(self.C))
            or np.any(np.iscomplex(self.D))
        )

        if not has_complex:
            self.A = self.A.real.astype(float)
            self.B = self.B.real.astype(float)
            self.C = self.C.real.astype(float)
            self.D = self.D.real.astype(float)

        self._n_states = self.A.shape[0]
        self._n_inputs = self.B.shape[1]
        self._n_outputs = self.C.shape[0]

    @classmethod
    def from_sfg(cls, sfg: SFG) -> StateSpace:
        """
        Create a StateSpace representation from an SFG.

        Parameters
        ----------
        sfg : :class:`~b_asic.sfg.SFG`
            Signal flow graph of a linear system.

        Returns
        -------
        :class:`~b_asic.state_space.StateSpace`
            State-space representation of the linear SFG, with one state per delay.
        """
        from b_asic.special_operations import Delay  # noqa: PLC0415

        if sfg.is_multirate:
            raise ValueError(
                "State-space representation requires a single-rate graph. "
                "Use sfg.to_single_rate().sfg."
            )
        if not sfg.is_linear:
            raise ValueError(
                "SFG must be linear to generate state-space representation"
            )

        delays = list(sfg.find_by_type(Delay))
        inputs = list(sfg.input_operations)
        outputs = list(sfg.output_operations)

        n_states = len(delays)
        n_inputs = len(inputs)
        n_outputs = len(outputs)

        A = np.zeros((n_states, n_states), dtype=complex)
        B = np.zeros((n_states, n_inputs), dtype=complex)
        C = np.zeros((n_outputs, n_states), dtype=complex)
        D = np.zeros((n_outputs, n_inputs), dtype=complex)

        if n_states > 0:
            responses_dd = sfg._get_impulse_responses_between_nodes(
                delays, delays, max_iters=2
            )
            cls._populate_matrix_from_responses(
                A, delays, delays, responses_dd, time_index=1
            )

            responses_id = sfg._get_impulse_responses_between_nodes(
                inputs, delays, max_iters=2
            )
            cls._populate_matrix_from_responses(
                B, delays, inputs, responses_id, time_index=1
            )

            responses_do = sfg._get_impulse_responses_between_nodes(
                delays, outputs, max_iters=1
            )
            cls._populate_matrix_from_responses(
                C, outputs, delays, responses_do, time_index=0
            )

        responses_io = sfg._get_impulse_responses_between_nodes(
            inputs, outputs, max_iters=1
        )
        cls._populate_matrix_from_responses(
            D, outputs, inputs, responses_io, time_index=0
        )

        return cls(A, B, C, D)

    @staticmethod
    def _populate_matrix_from_responses(
        matrix: npt.NDArray,
        row_ops: list,
        col_ops: list,
        responses: dict,
        time_index: int,
    ) -> None:
        for col_idx, col_op in enumerate(col_ops):
            for row_idx, row_op in enumerate(row_ops):
                response = responses[(col_op.graph_id, row_op.graph_id)]
                if len(response) > time_index:
                    matrix[row_idx, col_idx] = response[time_index]

    @property
    def equations(self) -> tuple:
        r"""
        Get the state-space equations in symbolic form using SymPy.

        Returns
        -------
        state_equation : :class:`sympy.Equality <sympy.core.relational.Equality>` or None
            Symbolic state-update equation, or None if the system has no states.
        output_equation : :class:`sympy.Equality <sympy.core.relational.Equality>` or None
            Symbolic output equation, or None if the system has no outputs.

        Notes
        -----
        Requires SymPy to be installed.
        """
        try:
            import sympy as sp  # noqa: PLC0415
        except ImportError as e:
            raise ImportError(
                "SymPy is required for symbolic equations. Install with: pip install sympy"
            ) from e

        A_sym = sp.Matrix(self.A)
        B_sym = sp.Matrix(self.B)
        C_sym = sp.Matrix(self.C)
        D_sym = sp.Matrix(self.D)

        x_n = sp.MatrixSymbol("x", self._n_states, 1)
        u_n = sp.MatrixSymbol("u", self._n_inputs, 1)
        y_n = sp.MatrixSymbol("y", self._n_outputs, 1)
        x_n1 = sp.MatrixSymbol("x^+", self._n_states, 1)

        state_eq = (
            sp.Eq(x_n1, A_sym * x_n + B_sym * u_n) if self._n_states > 0 else None
        )
        output_eq = (
            sp.Eq(y_n, C_sym * x_n + D_sym * u_n) if self._n_outputs > 0 else None
        )

        return state_eq, output_eq

    def __repr__(self) -> str:
        """Return a string representation of the state-space system."""
        lines = [
            f"StateSpace ({self._n_states} states, {self._n_inputs} inputs, {self._n_outputs} outputs)",
            f"  A = {np.array2string(self.A, separator=', ')},",
            f"  B = {np.array2string(self.B, separator=', ')},",
            f"  C = {np.array2string(self.C, separator=', ')},",
            f"  D = {np.array2string(self.D, separator=', ')}",
        ]
        return "\n".join(lines)

    def _calc_tfs(self) -> dict[str, tuple[npt.NDArray, npt.NDArray]]:
        # inspired by the scipy.signal.ss2tf implementation
        n_out, n_in = self.D.shape
        transfer_functions = {}

        for input_idx in range(n_in):
            # make SIMO from possibly MIMO system for this input
            B_col = self.B[:, input_idx : input_idx + 1]
            D_col = self.D[:, input_idx : input_idx + 1]

            try:
                den = np.poly(self.A)
            except ValueError:
                den = 1

            if (B_col.size == 0) and (self.C.size == 0):
                num = np.ravel(D_col)
                if (D_col.size == 0) and (self.A.size == 0):
                    den = []
            else:
                num_states = self.A.shape[0]
                type_test = self.A[:, 0] + B_col[:, 0] + self.C[0, :] + D_col + 0.0
                num = np.empty((n_out, num_states + 1), type_test.dtype)
                for k in range(n_out):
                    Ck = np.atleast_2d(self.C[k, :])
                    num[k] = np.poly(self.A - np.dot(B_col, Ck)) + (D_col[k] - 1) * den

            # Clean up numerical errors: set near-zero values to exactly zero
            # if they are trailing, remove them
            tolerance = 1e-14
            if isinstance(den, np.ndarray):
                den = np.where(np.abs(den) < tolerance, 0, den)
                # Remove trailing zeros
                den = np.trim_zeros(den, "b")
            if isinstance(num, np.ndarray):
                num = np.where(np.abs(num) < tolerance, 0, num)
                # Remove trailing zeros for each output
                if num.ndim == 2:
                    trimmed_rows = [
                        np.trim_zeros(num[k], "b") for k in range(num.shape[0])
                    ]
                    # Find max length to ensure all rows have same length
                    max_len = (
                        max(len(row) for row in trimmed_rows) if trimmed_rows else 0
                    )
                    # Pad shorter rows with zeros at the end
                    num = np.array(
                        [np.pad(row, (0, max_len - len(row))) for row in trimmed_rows]
                    )
                else:
                    num = np.trim_zeros(num, "b")

            transfer_functions[f"in{input_idx}"] = (num, den)

        return transfer_functions

    def to_zpk(self):
        """
        Return the zeros, poles, and gain of the state-space representation.

        Returns
        -------
        dict
            See :meth:`~b_asic.transfer_function.TransferFunction.zpk` for the
            return format.
        """
        return self.to_tf().zpk()

    def to_tf(self):
        """
        Convert the state-space representation to a transfer function.

        Returns
        -------
        :class:`~b_asic.transfer_function.TransferFunction`
            The transfer function representation.
        """
        from b_asic.transfer_function import TransferFunction  # noqa: PLC0415

        return TransferFunction.from_state_space(self)
