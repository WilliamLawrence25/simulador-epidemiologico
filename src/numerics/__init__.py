"""Módulos de algoritmos numéricos implementados desde cero."""

from src.numerics.interpolation import (
    NaturalCubicSpline,
    compute_natural_cubic_spline_coefficients,
    evaluate_natural_cubic_spline,
    evaluate_newton_polynomial,
    newton_divided_differences,
    reconstruct_time_series,
)
from src.numerics.linear_systems import (
    SingularMatrixError,
    build_normal_equations,
    compute_residual_norm,
    estimate_condition_number_inf,
    gaussian_elimination_partial_pivoting,
    lu_factorization_doolittle,
    solve_least_squares,
    solve_lu,
)
from src.numerics.rk4_solver import rk4_solve, rk4_step

__all__ = [
    "NaturalCubicSpline",
    "compute_natural_cubic_spline_coefficients",
    "evaluate_natural_cubic_spline",
    "evaluate_newton_polynomial",
    "newton_divided_differences",
    "reconstruct_time_series",
    "SingularMatrixError",
    "build_normal_equations",
    "compute_residual_norm",
    "estimate_condition_number_inf",
    "gaussian_elimination_partial_pivoting",
    "lu_factorization_doolittle",
    "solve_least_squares",
    "solve_lu",
    "rk4_solve",
    "rk4_step",
]
