"""Punto de entrada principal del Simulador Epidemiológico Compartimental (SIR/SEIR).

Permite ejecutar:
    - `python main.py` para iniciar la interfaz gráfica en Streamlit.
    - `python main.py --check` para verificar la integridad del pipeline sin abrir servidor web.
    - `streamlit run main.py` directamente dentro del runtime de Streamlit.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


def _running_inside_streamlit() -> bool:
    """Detecta si el script está siendo ejecutado por el servidor de Streamlit."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:
        return False


def run_self_check() -> int:
    """Ejecuta una verificación rápida End-to-End del núcleo numérico y datasets."""
    from src.models.epidemic_models import run_epidemic_pipeline

    data_file = Path(__file__).resolve().parent / "data" / "campus_sir_missing_20pct.csv"
    res = run_epidemic_pipeline(data_file, model_type="SIR", h=0.25)
    print(
        f"[OK] Pipeline SIR verificado | beta={res.beta:.5f}, gamma={res.gamma:.5f}, "
        f"R0={res.r0:.4f}, pico={res.metrics['peak_infected']:.1f} (día {res.metrics['peak_day']:.1f}), "
        f"error_conservacion={res.metrics['max_conservation_error']:.2e}"
    )
    return 0


def main() -> int:
    """Lanza la aplicación Streamlit o ejecuta la verificación por CLI."""
    if _running_inside_streamlit():
        from src.ui.app import render_app

        render_app()
        return 0

    parser = argparse.ArgumentParser(
        description="Simulador Epidemiológico Compartimental (SIR/SEIR) con RK4, Splines y Sistemas Lineales."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Ejecuta una validación rápida del pipeline numérico y sale sin iniciar el servidor web.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8501,
        help="Puerto HTTP para la interfaz web Streamlit (por defecto: 8501).",
    )
    args = parser.parse_args()

    if args.check:
        return run_self_check()

    app_path = Path(__file__).resolve().parent / "src" / "ui" / "app.py"
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.port",
        str(args.port),
    ]
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
