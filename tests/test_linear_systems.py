"""Pruebas unitarias y de estabilidad para src/numerics/linear_systems.py."""

import numpy as np
import pytest

from src.numerics.linear_systems import (
    SingularMatrixError,
    compute_residual_norm,
    estimate_condition_number_inf,
    gaussian_elimination_partial_pivoting,
    lu_factorization_doolittle,
    solve_least_squares,
    solve_lu,
)


def test_gaussian_and_lu_residual_near_zero() -> None:
    """Verifica ||A*x - b||_2 ≈ 0 para Eliminación Gaussiana y Factorización PLU."""
    A = np.array(
        [
            [0.0, 2.0, 1.0, -1.0],
            [2.0, 1.0, -1.0, 2.0],
            [1.0, -1.0, 3.0, 1.0],
            [-1.0, 2.0, 1.0, 4.0],
        ],
        dtype=np.float64,
    )
    x_true = np.array([1.5, -2.0, 3.25, 0.5], dtype=np.float64)
    b = A @ x_true

    x_gauss = gaussian_elimination_partial_pivoting(A, b)
    res_gauss = compute_residual_norm(A, x_gauss, b, norm_type="l2")
    assert res_gauss < 1e-13
    assert np.max(np.abs(x_gauss - x_true)) < 1e-13

    P, L, U = lu_factorization_doolittle(A)
    assert np.max(np.abs(P @ A - L @ U)) < 1e-13
    x_lu = solve_lu(P, L, U, b)
    res_lu = compute_residual_norm(A, x_lu, b, norm_type="l2")
    assert res_lu < 1e-13
    assert np.max(np.abs(x_lu - x_true)) < 1e-13


def test_least_squares_recovery() -> None:
    """Valida mínimos cuadrados lineales en sistema sobredeterminado Ax ≈ b."""
    t = np.linspace(0.0, 10.0, 21)
    A = np.column_stack([np.ones_like(t), t, t**2])
    theta_true = np.array([2.5, -1.2, 0.35], dtype=np.float64)
    b = A @ theta_true

    theta_gauss = solve_least_squares(A, b, method="gaussian")
    theta_lu = solve_least_squares(A, b, method="lu")

    assert np.max(np.abs(theta_gauss - theta_true)) < 1e-11
    assert np.max(np.abs(theta_lu - theta_true)) < 1e-11
    assert compute_residual_norm(A, theta_gauss, b) < 1e-11


def test_ill_conditioned_matrix_stability() -> None:
    """Evalúa estabilidad numérica y número de condición frente a matriz de Hilbert 5x5."""
    n = 5
    H = np.array([[1.0 / (i + j + 1.0) for j in range(n)] for i in range(n)], dtype=np.float64)
    x_true = np.ones(n, dtype=np.float64)
    b = H @ x_true

    cond = estimate_condition_number_inf(H)
    assert cond > 1e5  # Hilbert 5x5 es severamente mal condicionada

    x_hat = gaussian_elimination_partial_pivoting(H, b)
    residual = compute_residual_norm(H, x_hat, b, norm_type="l2")
    rel_err = np.max(np.abs(x_hat - x_true)) / np.max(np.abs(x_true))

    assert residual < 1e-10
    assert rel_err < 1e-8


def test_singular_and_invalid_systems_raise_exceptions() -> None:
    """Verifica detección de matrices singulares y dimensiones inválidas."""
    A_sing = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.0, 1.0, 1.0]])
    b = np.array([1.0, 2.0, 3.0])

    with pytest.raises(SingularMatrixError):
        gaussian_elimination_partial_pivoting(A_sing, b)

    with pytest.raises(SingularMatrixError):
        lu_factorization_doolittle(A_sing)

    # Columnas colineales en mínimos cuadrados -> A^T A singular
    A_collinear = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
    with pytest.raises(SingularMatrixError):
        solve_least_squares(A_collinear, np.array([1.0, 2.0, 3.0]))

    with pytest.raises(ValueError):
        gaussian_elimination_partial_pivoting(np.ones((2, 3)), np.ones(2))
