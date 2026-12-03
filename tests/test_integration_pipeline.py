"""Pruebas de integración End-to-End y manejo de errores en CSVs/escenarios."""

import io
from pathlib import Path
import numpy as np
import pytest

from src.models.epidemic_models import (
    DatasetFormatError,
    compute_rmse,
    load_epidemic_csv,
    run_epidemic_pipeline,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_end_to_end_sir_20pct_missing_vs_complete() -> None:
    """Prueba End-to-End: CSV SIR con 20% faltantes -> Spline -> Mínimos Cuadrados -> RK4 -> RMSE."""
    complete_ds = load_epidemic_csv(DATA_DIR / "campus_sir_complete.csv")
    result_gauss = run_epidemic_pipeline(
        DATA_DIR / "campus_sir_missing_20pct.csv",
        model_type="SIR",
        interp_method="cubic_spline",
        linear_method="gaussian",
        h=0.25,
    )
    result_lu = run_epidemic_pipeline(
        DATA_DIR / "campus_sir_missing_20pct.csv",
        model_type="SIR",
        interp_method="cubic_spline",
        linear_method="lu",
        h=0.25,
    )

    assert abs(result_gauss.dataset.missing_ratio - 0.20) < 1e-9
    assert abs(result_gauss.beta - 0.42) < 0.01
    assert abs(result_gauss.gamma - 0.14) < 0.01
    assert abs(result_gauss.r0 - 3.0) < 0.05

    # Gauss y LU deben producir resultados equivalentes
    assert abs(result_gauss.beta - result_lu.beta) < 1e-10
    assert abs(result_gauss.gamma - result_lu.gamma) < 1e-10

    # Evaluación de RMSE diario frente al dataset completo de referencia
    daily_sim_I = result_gauss.y_sim[::4, 1]
    rmse_I = compute_rmse(complete_ds.I_raw, daily_sim_I)
    assert rmse_I < 15.0  # < 0.15% de N=10000
    assert result_gauss.metrics["max_conservation_error"] < 1e-9


def test_end_to_end_seir_20pct_missing_vs_complete() -> None:
    """Prueba End-to-End para el modelo SEIR con 20% de datos faltantes."""
    complete_ds = load_epidemic_csv(DATA_DIR / "city_seir_complete.csv")
    result = run_epidemic_pipeline(
        DATA_DIR / "city_seir_missing_20pct.csv",
        model_type="SEIR",
        interp_method="cubic_spline",
        linear_method="lu",
        h=0.25,
    )

    assert abs(result.dataset.missing_ratio - 0.20) < 1e-9
    assert abs(result.beta - 0.50) < 0.01
    assert abs(result.sigma - 0.20) < 0.01
    assert abs(result.gamma - 0.125) < 0.01

    daily_sim_I = result.y_sim[::4, 2]
    rmse_I = compute_rmse(complete_ds.I_raw, daily_sim_I)
    assert rmse_I < 50.0  # < 0.10% de N=50000
    assert result.metrics["max_conservation_error"] < 1e-9


def test_intervention_flattens_epidemic_curve() -> None:
    """Verifica que una intervención (cuarentena/vacunación) reduzca el pico de infectados."""
    baseline = run_epidemic_pipeline(
        DATA_DIR / "campus_sir_missing_20pct.csv",
        model_type="SIR",
        h=0.25,
    )
    quarantine = run_epidemic_pipeline(
        DATA_DIR / "campus_sir_missing_20pct.csv",
        model_type="SIR",
        h=0.25,
        intervention_day=12.0,
        beta_multiplier=0.55,
        vaccination_rate=0.01,
    )

    assert quarantine.metrics["peak_infected"] < baseline.metrics["peak_infected"] * 0.65
    assert quarantine.metrics["attack_rate_pct"] < baseline.metrics["attack_rate_pct"]


def test_malformed_csv_edge_cases() -> None:
    """Comprueba manejo de errores ante CSVs corruptos, negativos o incompletos."""
    with pytest.raises(DatasetFormatError):
        load_epidemic_csv(io.StringIO(""))

    with pytest.raises(DatasetFormatError):
        load_epidemic_csv(io.StringIO("day,S,I\n0,990,10\n1,980,20\n"))

    with pytest.raises(DatasetFormatError):
        load_epidemic_csv(io.StringIO("day,S,I,R\n0,990,-10,0\n1,980,20,0\n"))

    with pytest.raises(DatasetFormatError):
        load_epidemic_csv(io.StringIO("day,S,I,R\n0,abc,10,0\n1,980,20,0\n"))

    with pytest.raises(DatasetFormatError):
        load_epidemic_csv(io.StringIO("day,S,I,R\n0,990,10,0\n"))
