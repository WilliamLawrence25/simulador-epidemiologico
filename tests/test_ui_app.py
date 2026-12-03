"""Pruebas automatizadas de la interfaz gráfica Streamlit y manejo de errores UI."""

from pathlib import Path
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "src" / "ui" / "app.py"


def test_ui_renders_default_sir_and_switches_to_seir_and_manual() -> None:
    """Verifica renderizado completo en modo SIR, SEIR y modo manual sin excepciones."""
    at = AppTest.from_file(APP_PATH).run(timeout=15)
    assert not at.exception
    assert len(at.metric) == 10
    assert len(at.error) == 0

    # Seleccionar dataset SEIR manteniendo modelo SIR (debe agrupar S+E sin error)
    at.selectbox[0].select("Brote Urbano SEIR (Serie completa de referencia)").run(timeout=15)
    assert not at.exception
    assert len(at.error) == 0
    assert len(at.info) >= 1

    # Cambiar a SEIR en la barra lateral
    at.sidebar.selectbox[0].select("SEIR").run(timeout=15)
    assert not at.exception
    assert len(at.metric) == 10

    # Cambiar a modo manual en la barra lateral
    at.sidebar.radio[0].set_value("Ingreso manual de parámetros").run(timeout=15)
    assert not at.exception
    assert len(at.metric) == 10


def test_ui_rejects_non_positive_step_h_gracefully() -> None:
    """Verifica que h <= 0 muestre un mensaje de error controlado sin excepción."""
    at = AppTest.from_file(APP_PATH).run(timeout=15)
    assert not at.exception

    # Primer number_input en sidebar es h_step
    at.sidebar.number_input[0].set_value(0.0).run(timeout=15)
    assert not at.exception
    assert len(at.error) >= 1
    assert "h > 0" in at.error[0].value
