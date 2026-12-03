"""Pruebas unitarias y de validación matemática para src/numerics/interpolation.py."""

import numpy as np
import pytest

from src.numerics.interpolation import (
    NaturalCubicSpline,
    compute_natural_cubic_spline_coefficients,
    evaluate_natural_cubic_spline,
    evaluate_newton_polynomial,
    newton_divided_differences,
    reconstruct_time_series,
)


def test_cubic_spline_analytical_error_and_convergence() -> None:
    """Verifica error absoluto, relativo y convergencia frente a f(x)=sin(x)+0.5cos(0.5x)."""
    f = lambda x: np.sin(x) + 0.5 * np.cos(0.5 * x)
    # Evaluar en el interior [1.5, 4.5] donde no domina el error de frontera natural S''=0
    x_eval = np.linspace(1.5, 4.5, 101)
    y_true = f(x_eval)

    errors_max = []
    for n_nodes in (11, 21, 41):
        x_nodes = np.linspace(0.0, 6.0, n_nodes)
        y_nodes = f(x_nodes)
        spline = NaturalCubicSpline().fit(x_nodes, y_nodes)
        y_hat = spline.evaluate(x_eval)

        abs_err = np.max(np.abs(y_true - y_hat))
        rel_err = abs_err / np.max(np.abs(y_true))
        errors_max.append(float(abs_err))

        assert np.all(np.isfinite(y_hat))
        # El spline debe pasar exactamente por los nodos
        assert np.max(np.abs(spline.evaluate(x_nodes) - y_nodes)) < 1e-12
        assert rel_err < 0.01

    # En el interior de un spline cúbico natural el orden es O(h^4) -> reducción ~16x al dividir h/2
    assert errors_max[1] < errors_max[0] / 10.0
    assert errors_max[2] < errors_max[1] / 10.0
    assert errors_max[2] < 1e-5


def test_newton_polynomial_exact_cubic_and_analytical() -> None:
    """Verifica recuperación exacta de un polinomio cúbico y precisión en función analítica."""
    poly = lambda x: 2.0 * x**3 - 3.0 * x**2 + 4.0 * x - 5.0
    x_nodes = np.array([0.0, 1.0, 2.0, 4.0])
    y_nodes = poly(x_nodes)

    dd = newton_divided_differences(x_nodes, y_nodes)
    x_test = np.linspace(0.0, 4.0, 25)
    y_pred = evaluate_newton_polynomial(x_nodes, dd, x_test)
    assert np.max(np.abs(y_pred - poly(x_test))) < 1e-12

    # Función analítica suave con 11 nodos de Chebyshev para evitar fenómeno de Runge
    g = lambda x: np.exp(-0.2 * x) * np.cos(x)
    k = np.arange(11)
    cheb = 2.5 * (1.0 - np.cos((2 * k + 1) * np.pi / 22.0))
    dd_g = newton_divided_differences(cheb, g(cheb))
    x_eval = np.linspace(0.2, 4.8, 50)
    err_rel = np.max(np.abs(evaluate_newton_polynomial(cheb, dd_g, x_eval) - g(x_eval))) / np.max(np.abs(g(x_eval)))
    assert err_rel < 1e-5


def test_spline_derivative_accuracy() -> None:
    """Verifica la derivada analítica S'(t) del spline frente a f'(x)."""
    f = lambda x: np.sin(0.8 * x) + 2.0
    df = lambda x: 0.8 * np.cos(0.8 * x)
    x_nodes = np.linspace(0.0, 5.0, 26)
    spline = NaturalCubicSpline().fit(x_nodes, f(x_nodes))
    x_mid = np.linspace(0.5, 4.5, 20)
    err_deriv = np.max(np.abs(spline.derivative(x_mid) - df(x_mid)))
    assert err_deriv < 1e-3


def test_reconstruct_time_series_with_20pct_missing() -> None:
    """Reconstruye una curva suave con 20% de vacíos y valida cota no negativa."""
    t_all = np.arange(0.0, 30.0, 1.0)
    y_true = 100.0 * np.exp(-0.08 * (t_all - 10.0) ** 2)
    y_missing = y_true.copy()
    missing_idx = [5, 6, 12, 13, 19, 20]  # 6/30 = 20%
    y_missing[missing_idx] = np.nan

    y_rec_spline = reconstruct_time_series(t_all, y_missing, method="cubic_spline")
    assert not np.any(np.isnan(y_rec_spline))
    assert np.all(y_rec_spline >= 0.0)
    rmse = float(np.sqrt(np.mean((y_rec_spline - y_true) ** 2)))
    assert rmse < 1.5


def test_interpolation_invalid_inputs_raise_value_error() -> None:
    """Comprueba manejo robusto de excepciones ante entradas inválidas."""
    with pytest.raises(ValueError):
        compute_natural_cubic_spline_coefficients([1.0], [2.0])

    with pytest.raises(ValueError):
        compute_natural_cubic_spline_coefficients([0.0, 2.0, 1.0], [1.0, 2.0, 3.0])

    with pytest.raises(ValueError):
        newton_divided_differences([0.0, 1.0, 1.0], [1.0, 2.0, 3.0])

    x = np.array([0.0, 1.0, 2.0])
    coeffs = compute_natural_cubic_spline_coefficients(x, [0.0, 1.0, 0.0])
    with pytest.raises(ValueError):
        evaluate_natural_cubic_spline(x, coeffs, [3.0], allow_extrapolation=False)

    with pytest.raises(ValueError):
        reconstruct_time_series([0.0, 1.0, 2.0], [np.nan, 5.0, np.nan])
