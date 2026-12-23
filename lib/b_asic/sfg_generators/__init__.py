"""
B-ASIC signal flow graph generators.

This module contains a number of functions generating SFGs for specific functions.
"""

from .adaptive_filters import adaptive_fir
from .control import (
    lead_lag_controller,
    luenberger_observer,
    pd_controller,
    pi_controller,
    pid_controller,
    state_feedback_controller,
)
from .correlation import auto_correlation, cross_correlation
from .digital_filters import cic, direct_form_1_iir, direct_form_2_iir, fir
from .fft import radix_2_dif_fft
from .kalman import (
    extended_kalman_filter,
    information_filter,
    kalman_filter,
    rts_smoother,
    sequential_kalman_filter,
    steady_state_kalman_filter,
)
from .matrix_decomposition import (
    cholesky_decomposition,
    eigenvalue_decomposition,
    ldlt_decomposition,
    qr_decomposition,
    singular_value_decomposition,
)
from .matrix_inversion import (
    Leaf,
    analytical_block_matrix_inverse,
    bidiagonal_matrix_inverse,
    block_cholesky_matrix_inverse,
    block_ldlt_matrix_inverse,
    block_toeplitz_matrix_inverse,
    block_tridiagonal_matrix_inverse,
    cholesky_matrix_inverse,
    hankel_matrix_inverse,
    ldlt_matrix_inverse,
    qr_matrix_inverse,
    schur_matrix_inverse,
    tile_ldlt_matrix_inverse,
    toeplitz_matrix_inverse,
    triangular_matrix_inverse,
    tridiagonal_matrix_inverse,
    vandermonde_matrix_inverse,
)
from .matrix_operations import matrix_multiplication, strassen_matrix_multiplication
from .sorting import (
    bitonic_sort,
    bubble_sort,
    insertion_sort,
    odd_even_merge_sort,
    pairwise_sort,
    shell_sort,
)
from .transforms import walsh_hadamard_transform
from .wave_digital_filters import lattice_wdf, richards, wdf_allpass

__all__ = [
    "Leaf",
    "adaptive_fir",
    "analytical_block_matrix_inverse",
    "auto_correlation",
    "bidiagonal_matrix_inverse",
    "bitonic_sort",
    "block_cholesky_matrix_inverse",
    "block_ldlt_matrix_inverse",
    "block_toeplitz_matrix_inverse",
    "block_tridiagonal_matrix_inverse",
    "bubble_sort",
    "cholesky_decomposition",
    "cholesky_matrix_inverse",
    "cic",
    "cross_correlation",
    "direct_form_1_iir",
    "direct_form_2_iir",
    "eigenvalue_decomposition",
    "extended_kalman_filter",
    "fir",
    "hankel_matrix_inverse",
    "information_filter",
    "insertion_sort",
    "kalman_filter",
    "lattice_wdf",
    "ldlt_decomposition",
    "ldlt_matrix_inverse",
    "lead_lag_controller",
    "luenberger_observer",
    "matrix_multiplication",
    "odd_even_merge_sort",
    "pairwise_sort",
    "pd_controller",
    "pi_controller",
    "pid_controller",
    "qr_decomposition",
    "qr_matrix_inverse",
    "radix_2_dif_fft",
    "richards",
    "rts_smoother",
    "schur_matrix_inverse",
    "sequential_kalman_filter",
    "shell_sort",
    "singular_value_decomposition",
    "state_feedback_controller",
    "steady_state_kalman_filter",
    "strassen_matrix_multiplication",
    "tile_ldlt_matrix_inverse",
    "toeplitz_matrix_inverse",
    "triangular_matrix_inverse",
    "tridiagonal_matrix_inverse",
    "vandermonde_matrix_inverse",
    "walsh_hadamard_transform",
    "wdf_allpass",
]
