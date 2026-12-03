"""Pruebas de convergencia (h, h/2, h/4) y conservación para src/numerics/rk4_solver.py."""

import numpy as np
import pytest

from src.models.epidemic_models import SEIRModel, SIRModel
from src.numerics.rk4_solver import rk4_solve


def test_rk4_fourth_order_convergence_analytical() -> None:
    """Estudio de convergencia reduciendo paso h -> h/2 -> h/4 frente a solución analítica."""
    lam = 0.35
    rhs = lambda t, y: np.array([-lam * y[0]], dtype=np.float64)
    y0 = np.array([1000.0], dtype=np.float64)
    t_end = 10.0
    exact_final = 1000.0 * np.exp(-lam * t_end)

    steps = [0.4, 0.2, 0.1]
    errors = []
    for h in steps:
        _, y_traj = rk4_solve(rhs, y0, (0.0, t_end), h=h)
        errors.append(abs(float(y_traj[-1, 0]) - exact_final))

    # Orden 4 implica razón ~ 2^4 = 16 al dividir h a la mitad
    ratio_1 = errors[0] / errors[1]
    ratio_2 = errors[1] / errors[2]
    assert 14.0 < ratio_1 < 18.0
    assert 15.0 < ratio_2 < 17.5
    assert errors[2] < 2e-6
    assert errors[2] / exact_final < 1e-7


def test_rk4_sir_convergence_and_conservation_law() -> None:
    """Verifica convergencia (h, h/2, h/4) y conservación estricta S(t)+I(t)+R(t)=N en cada paso."""
    N = 10000.0
    sir = SIRModel(population_n=N, beta=0.42, gamma=0.14)
    y0 = np.array([9950.0, 50.0, 0.0], dtype=np.float64)
    t_end = 40.0

    # Referencia de muy alta precisión (h=0.01)
    _, y_ref = sir.simulate(y0, t_end=t_end, h=0.01)
    ref_final = y_ref[-1]

    errors = []
    for h in (1.0, 0.5, 0.25):
        t_grid, y_traj = sir.simulate(y0, t_end=t_end, h=h)
        # Ley de conservación en CADA iteración
        totals = np.sum(y_traj, axis=1)
        max_cons_err = float(np.max(np.abs(totals - N)))
        assert max_cons_err < 1e-9
        assert np.all(y_traj >= 0.0)

        err = float(np.linalg.norm(y_traj[-1] - ref_final))
        errors.append(err)

    assert errors[0] / errors[1] > 12.0
    assert errors[1] / errors[2] > 12.0
    assert errors[2] < 1e-2


def test_seir_conservation_law() -> None:
    """Verifica conservación poblacional S(t)+E(t)+I(t)+R(t)=N en el modelo SEIR."""
    N = 50000.0
    seir = SEIRModel(population_n=N, beta=0.50, sigma=0.20, gamma=0.125)
    y0 = [49850.0, 100.0, 50.0, 0.0]
    _, y_traj = seir.simulate(y0, t_end=60.0, h=0.25)

    totals = np.sum(y_traj, axis=1)
    assert float(np.max(np.abs(totals - N))) < 1e-9
    assert np.all(y_traj >= 0.0)


def test_rk4_invalid_step_and_span_raise_value_error() -> None:
    """Verifica rechazo de paso h <= 0, horizonte inválido y poblaciones negativas."""
    rhs = lambda t, y: -y
    with pytest.raises(ValueError):
        rk4_solve(rhs, [1.0], (0.0, 5.0), h=0.0)

    with pytest.raises(ValueError):
        rk4_solve(rhs, [1.0], (0.0, 5.0), h=-0.1)

    with pytest.raises(ValueError):
        rk4_solve(rhs, [1.0], (5.0, 5.0), h=0.1)

    sir = SIRModel(population_n=1000.0, beta=0.3, gamma=0.1)
    with pytest.raises(ValueError):
        sir.simulate([1005.0, -5.0, 0.0], t_end=10.0, h=0.25)
