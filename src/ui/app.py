"""Interfaz gráfica interactiva en Streamlit para el Simulador Epidemiológico (SIR/SEIR).

Conecta el pipeline completo:
    Datos Crudos (CSV / Manual) -> Interpolación -> Calibración (Ax=b) -> Simulación RK4
con controles en tiempo real para escenarios de intervención (cuarentena/vacunación),
métricas clave, gráficas superpuestas y exportación a CSV y PNG.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from src.models.epidemic_models import (
    DatasetFormatError,
    SEIRModel,
    SIRModel,
    compute_epidemic_metrics,
    compute_rmse,
    load_epidemic_csv,
    run_epidemic_pipeline,
)
from src.numerics.linear_systems import SingularMatrixError

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"

BUILTIN_DATASETS: Dict[str, Path] = {
    "Campus Universitario SIR (20% datos faltantes - Fin de semana)": DATA_DIR / "campus_sir_missing_20pct.csv",
    "Campus Universitario SIR (Serie completa de referencia)": DATA_DIR / "campus_sir_complete.csv",
    "Brote Urbano SEIR (20% datos faltantes - Fin de semana)": DATA_DIR / "city_seir_missing_20pct.csv",
    "Brote Urbano SEIR (Serie completa de referencia)": DATA_DIR / "city_seir_complete.csv",
}


def _trajectory_to_csv_bytes(
    t_grid: np.ndarray,
    y_traj: np.ndarray,
    model_type: str,
) -> bytes:
    """Serializa la trayectoria numérica generada por RK4 a bytes UTF-8 en formato CSV."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    if model_type == "SIR":
        writer.writerow(["day", "S", "I", "R", "Total_N"])
        for k in range(t_grid.size):
            s, i, r = float(y_traj[k, 0]), float(y_traj[k, 1]), float(y_traj[k, 2])
            writer.writerow([f"{t_grid[k]:.4f}", f"{s:.4f}", f"{i:.4f}", f"{r:.4f}", f"{s + i + r:.6f}"])
    else:
        writer.writerow(["day", "S", "E", "I", "R", "Total_N"])
        for k in range(t_grid.size):
            s, e, i, r = float(y_traj[k, 0]), float(y_traj[k, 1]), float(y_traj[k, 2]), float(y_traj[k, 3])
            writer.writerow([f"{t_grid[k]:.4f}", f"{s:.4f}", f"{e:.4f}", f"{i:.4f}", f"{r:.4f}", f"{s + e + i + r:.6f}"])
    return buffer.getvalue().encode("utf-8")


def _figure_to_png_bytes(fig: plt.Figure) -> bytes:
    """Exporta una figura de Matplotlib a bytes PNG de alta resolución (200 DPI)."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


def _plot_full_compartments(
    t_sim: np.ndarray,
    y_sim: np.ndarray,
    model_type: str,
    t_raw: Optional[np.ndarray] = None,
    s_raw: Optional[np.ndarray] = None,
    e_raw: Optional[np.ndarray] = None,
    i_raw: Optional[np.ndarray] = None,
    r_raw: Optional[np.ndarray] = None,
    i_interp: Optional[np.ndarray] = None,
    intervention_day: Optional[float] = None,
) -> plt.Figure:
    """Genera la gráfica superpuesta de compartimentos RK4 vs datos crudos e interpolados."""
    fig, ax = plt.subplots(figsize=(10, 5.2))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#fafafa")

    if model_type == "SIR":
        ax.plot(t_sim, y_sim[:, 0], label="S(t) RK4", color="#1f77b4", linewidth=2.2)
        ax.plot(t_sim, y_sim[:, 1], label="I(t) RK4", color="#d62728", linewidth=2.5)
        ax.plot(t_sim, y_sim[:, 2], label="R(t) RK4", color="#2ca02c", linewidth=2.2)
    else:
        ax.plot(t_sim, y_sim[:, 0], label="S(t) RK4", color="#1f77b4", linewidth=2.0)
        ax.plot(t_sim, y_sim[:, 1], label="E(t) RK4", color="#ff7f0e", linewidth=2.0)
        ax.plot(t_sim, y_sim[:, 2], label="I(t) RK4", color="#d62728", linewidth=2.5)
        ax.plot(t_sim, y_sim[:, 3], label="R(t) RK4", color="#2ca02c", linewidth=2.0)

    if t_raw is not None and i_raw is not None:
        valid_i = ~np.isnan(i_raw)
        ax.scatter(
            t_raw[valid_i],
            i_raw[valid_i],
            color="#8b0000",
            s=28,
            zorder=5,
            label="I(t) Datos crudos observados",
        )
        if s_raw is not None:
            valid_s = ~np.isnan(s_raw)
            ax.scatter(t_raw[valid_s], s_raw[valid_s], color="#1f77b4", alpha=0.35, s=16)
        if r_raw is not None:
            valid_r = ~np.isnan(r_raw)
            ax.scatter(t_raw[valid_r], r_raw[valid_r], color="#2ca02c", alpha=0.35, s=16)
        if model_type == "SEIR" and e_raw is not None:
            valid_e = ~np.isnan(e_raw)
            ax.scatter(t_raw[valid_e], e_raw[valid_e], color="#ff7f0e", alpha=0.35, s=16)

        if i_interp is not None:
            missing_i = np.isnan(i_raw)
            if np.any(missing_i):
                ax.scatter(
                    t_raw[missing_i],
                    i_interp[missing_i],
                    marker="x",
                    color="#ff1493",
                    s=45,
                    linewidths=1.8,
                    zorder=6,
                    label="I(t) Días faltantes interpolados",
                )

    if intervention_day is not None:
        ax.axvline(
            x=intervention_day,
            color="#6a1b9a",
            linestyle="--",
            linewidth=1.5,
            label=f"Inicio intervención (día {intervention_day:.0f})",
        )

    ax.set_title(f"Dinámica Compartimental {model_type} — Proyección RK4 y Datos Clínicos", fontsize=12, fontweight="bold")
    ax.set_xlabel("Tiempo (días)", fontsize=10)
    ax.set_ylabel("Número de individuos", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best", fontsize=8.5, frameon=True)
    fig.tight_layout()
    return fig


def _plot_infected_comparison(
    t_base: np.ndarray,
    i_base: np.ndarray,
    t_interv: np.ndarray,
    i_interv: np.ndarray,
    t_raw: Optional[np.ndarray] = None,
    i_raw: Optional[np.ndarray] = None,
    i_interp: Optional[np.ndarray] = None,
    intervention_day: Optional[float] = None,
) -> plt.Figure:
    """Genera gráfica focalizada en Infectados Activos I(t): Línea base vs Intervención."""
    fig, ax = plt.subplots(figsize=(10, 4.6))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#fafafa")

    ax.plot(t_base, i_base, label="I(t) Sin intervención (Línea base RK4)", color="#7f7f7f", linestyle="--", linewidth=2.0)
    ax.plot(t_interv, i_interv, label="I(t) Con escenario de intervención (RK4)", color="#d62728", linewidth=2.6)
    ax.fill_between(t_interv, i_interv, i_base[: i_interv.size] if i_base.size == i_interv.size else i_interv, color="#2ca02c", alpha=0.12)

    if t_raw is not None and i_raw is not None:
        valid = ~np.isnan(i_raw)
        ax.scatter(t_raw[valid], i_raw[valid], color="#111111", s=24, zorder=5, label="Datos observados")
        if i_interp is not None:
            missing = np.isnan(i_raw)
            if np.any(missing):
                ax.scatter(
                    t_raw[missing],
                    i_interp[missing],
                    marker="D",
                    color="#ff7f0e",
                    s=34,
                    zorder=6,
                    label="Vacíos reconstruidos (Interpolación)",
                )

    if intervention_day is not None:
        ax.axvline(x=intervention_day, color="#6a1b9a", linestyle="-.", linewidth=1.5, label=f"Intervención (día {intervention_day:.0f})")

    ax.set_title("Impacto de Intervención en Aplanamiento de Curva de Infectados I(t)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Tiempo (días)", fontsize=10)
    ax.set_ylabel("Infectados activos I(t)", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best", fontsize=8.5, frameon=True)
    fig.tight_layout()
    return fig


def render_app() -> None:
    """Renderiza la aplicación web interactiva en Streamlit."""
    st.set_page_config(
        page_title="Simulador Epidemiológico SIR/SEIR",
        page_icon="🧬",
        layout="wide",
    )

    st.title("Simulador Epidemiológico Compartimental (SIR / SEIR)")
    st.caption(
        "Pipeline Numérico Puro (sin librerías de caja negra): "
        "Interpolación (Splines Cúbicos / Newton) -> Calibración (Mínimos Cuadrados Gauss / LU) -> Integración RK4"
    )

    with st.sidebar:
        st.header("1. Fuente de Datos y Modelo")
        input_mode = st.radio(
            "Modo de entrada",
            options=["Dataset CSV (Pipeline automático)", "Ingreso manual de parámetros"],
        )
        model_type = st.selectbox("Modelo compartimental", options=["SIR", "SEIR"])

        interp_label = st.selectbox(
            "Método de interpolación",
            options=["Splines Cúbicos Naturales", "Polinomio de Newton"],
        )
        interp_method = "cubic_spline" if "Splines" in interp_label else "newton"

        linear_label = st.selectbox(
            "Solucionador lineal (Ax = b)",
            options=["Eliminación Gaussiana (Pivoteo Parcial)", "Factorización LU (Doolittle)"],
        )
        linear_method = "gaussian" if "Gaussiana" in linear_label else "lu"

        st.header("2. Parámetros Temporales RK4")
        h_step = st.number_input("Paso de integración h (días)", min_value=0.0, value=0.25, step=0.05, format="%.3f")
        horizon_t = st.number_input("Horizonte de simulación T (días)", min_value=1.0, value=75.0, step=5.0, format="%.1f")

        st.header("3. Escenario de Intervención")
        enable_intervention = st.checkbox("Activar intervención (cuarentena / vacunación)", value=True)
        intervention_day = st.slider("Día de inicio de intervención", min_value=1, max_value=90, value=15)
        beta_reduction_pct = st.slider(
            "Reducción en tasa de contagio β (%)",
            min_value=0,
            max_value=85,
            value=40,
            help="Simula distanciamiento social, cuarentena o uso de mascarillas.",
        )
        vaccination_rate = st.slider(
            "Tasa diaria de vacunación ν (S → R)",
            min_value=0.0,
            max_value=0.05,
            value=0.005,
            step=0.001,
            format="%.3f",
        )
        hospital_rate_pct = st.slider("Tasa de hospitalización sobre I(t) (%)", min_value=1, max_value=25, value=5)

    # Validación temprana de parámetros numéricos de UI
    if h_step <= 0.0:
        st.error("Error de entrada: El tamaño de paso h debe ser estrictamente positivo (h > 0).")
        return

    beta_mult = (1.0 - beta_reduction_pct / 100.0) if enable_intervention else 1.0
    vacc_rate = vaccination_rate if enable_intervention else 0.0
    interv_day_val: Optional[float] = float(intervention_day) if enable_intervention else None
    hosp_rate = hospital_rate_pct / 100.0

    # Variables comunes de salida
    t_raw: Optional[np.ndarray] = None
    s_raw: Optional[np.ndarray] = None
    e_raw: Optional[np.ndarray] = None
    i_raw: Optional[np.ndarray] = None
    r_raw: Optional[np.ndarray] = None
    i_interp: Optional[np.ndarray] = None
    missing_pct_text = "N/A (Manual)"
    cal_res_text = "N/A"
    cond_text = "N/A"
    rmse_vs_complete: Optional[float] = None

    if input_mode == "Dataset CSV (Pipeline automático)":
        col_src1, col_src2 = st.columns([2, 1])
        with col_src1:
            selected_builtin = st.selectbox(
                "Seleccione un dataset de prueba",
                options=list(BUILTIN_DATASETS.keys()),
            )
        with col_src2:
            uploaded_file = st.file_uploader("O cargue un archivo CSV propio", type=["csv"])

        default_sigma = 0.20
        if model_type == "SEIR":
            default_sigma = st.number_input(
                "Tasa de incubación σ por defecto (1/días, usado si el CSV no tiene columna E)",
                min_value=0.01,
                value=0.20,
                step=0.05,
                format="%.3f",
            )

        try:
            if uploaded_file is not None:
                csv_source = io.StringIO(uploaded_file.getvalue().decode("utf-8"))
                dataset_path: Optional[Path] = None
            else:
                dataset_path = BUILTIN_DATASETS[selected_builtin]
                csv_source = dataset_path

            # Línea base sin intervención
            base_res = run_epidemic_pipeline(
                source=csv_source,
                model_type=model_type,
                interp_method=interp_method,
                linear_method=linear_method,
                t_horizon=float(horizon_t),
                h=float(h_step),
                intervention_day=None,
                beta_multiplier=1.0,
                vaccination_rate=0.0,
                default_sigma=float(default_sigma),
            )
            # Escenario con intervención
            scen_res = run_epidemic_pipeline(
                source=csv_source,
                model_type=model_type,
                interp_method=interp_method,
                linear_method=linear_method,
                t_horizon=float(horizon_t),
                h=float(h_step),
                intervention_day=interv_day_val,
                beta_multiplier=beta_mult,
                vaccination_rate=vacc_rate,
                default_sigma=float(default_sigma),
            )

            # Si se usa dataset con 20% faltantes integrado, calcular RMSE frente al completo
            if uploaded_file is None and dataset_path is not None and "missing_20pct" in dataset_path.name:
                comp_path = DATA_DIR / dataset_path.name.replace("missing_20pct", "complete")
                if comp_path.exists():
                    comp_ds = load_epidemic_csv(comp_path)
                    i_col = 1 if model_type == "SIR" else 2
                    steps_per_day = int(round(1.0 / float(h_step)))
                    if abs(steps_per_day * float(h_step) - 1.0) < 1e-6 and base_res.y_sim.shape[0] >= (comp_ds.t_raw.size - 1) * steps_per_day + 1:
                        sim_daily = base_res.y_sim[: comp_ds.t_raw.size * steps_per_day : steps_per_day, i_col]
                        if sim_daily.size == comp_ds.I_raw.size:
                            rmse_vs_complete = compute_rmse(comp_ds.I_raw, sim_daily)

        except (DatasetFormatError, SingularMatrixError, ValueError, UnicodeDecodeError) as exc:
            st.error(f"No se pudo procesar el dataset: {exc}")
            return

        if model_type == "SIR" and scen_res.dataset.E_raw is not None:
            st.info(
                "Este dataset incluye la columna **E (Expuestos)**. En modo **SIR** se agrupa `S + E` "
                "para conservar la población total N; cambie a **SEIR** en la barra lateral para modelar E(t) por separado."
            )

        t_raw = scen_res.dataset.t_raw
        s_raw = scen_res.dataset.S_raw
        e_raw = scen_res.dataset.E_raw
        i_raw = scen_res.dataset.I_raw
        r_raw = scen_res.dataset.R_raw
        i_interp = scen_res.I_interp
        missing_pct_text = f"{scen_res.dataset.missing_ratio * 100.0:.1f}%"
        cal_res_text = f"{scen_res.calibration_residual:.3f}"
        cond_text = f"{scen_res.normal_matrix_cond:.2f}"

        beta_val = scen_res.beta
        gamma_val = scen_res.gamma
        sigma_val = scen_res.sigma
        r0_val = scen_res.r0
        pop_n = scen_res.dataset.population_n

        t_base, y_base = base_res.t_sim, base_res.y_sim
        t_scen, y_scen = scen_res.t_sim, scen_res.y_sim
        base_metrics = compute_epidemic_metrics(t_base, y_base, pop_n, model_type, beta_val, gamma_val, hosp_rate)
        scen_metrics = compute_epidemic_metrics(t_scen, y_scen, pop_n, model_type, beta_val, gamma_val, hosp_rate)

    else:
        st.subheader("Condiciones Iniciales y Parámetros Epidemiológicos Manuales")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            s0 = st.number_input("S0 (Susceptibles)", min_value=0.0, value=9950.0, step=10.0)
        with c2:
            e0 = st.number_input("E0 (Expuestos)", min_value=0.0, value=100.0 if model_type == "SEIR" else 0.0, step=5.0, disabled=(model_type == "SIR"))
        with c3:
            i0 = st.number_input("I0 (Infectados)", min_value=0.0, value=50.0, step=5.0)
        with c4:
            r0_init = st.number_input("R0 inicial (Recuperados)", min_value=0.0, value=0.0, step=5.0)

        p1, p2, p3 = st.columns(3)
        with p1:
            beta_val = st.number_input("Tasa de transmisión β (1/día)", min_value=0.0, value=0.42, step=0.02, format="%.4f")
        with p2:
            gamma_val = st.number_input("Tasa de recuperación γ (1/día)", min_value=0.001, value=0.14, step=0.01, format="%.4f")
        with p3:
            sigma_val = st.number_input("Tasa de incubación σ (1/día)", min_value=0.01, value=0.20, step=0.02, format="%.4f", disabled=(model_type == "SIR"))

        pop_n = float(s0 + (e0 if model_type == "SEIR" else 0.0) + i0 + r0_init)
        if pop_n <= 0.0:
            st.error("Error de entrada: La población total N debe ser mayor que 0.")
            return

        try:
            if model_type == "SIR":
                y0_vec = [float(s0), float(i0), float(r0_init)]
                base_model = SIRModel(pop_n, float(beta_val), float(gamma_val))
                scen_model = SIRModel(pop_n, float(beta_val), float(gamma_val), interv_day_val, beta_mult, vacc_rate)
                r0_val = base_model.r0
            else:
                y0_vec = [float(s0), float(e0), float(i0), float(r0_init)]
                base_model = SEIRModel(pop_n, float(beta_val), float(sigma_val), float(gamma_val))
                scen_model = SEIRModel(pop_n, float(beta_val), float(sigma_val), float(gamma_val), interv_day_val, beta_mult, vacc_rate)
                r0_val = base_model.r0

            t_base, y_base = base_model.simulate(y0_vec, t_end=float(horizon_t), h=float(h_step))
            t_scen, y_scen = scen_model.simulate(y0_vec, t_end=float(horizon_t), h=float(h_step))
            base_metrics = compute_epidemic_metrics(t_base, y_base, pop_n, model_type, float(beta_val), float(gamma_val), hosp_rate)
            scen_metrics = compute_epidemic_metrics(t_scen, y_scen, pop_n, model_type, float(beta_val), float(gamma_val), hosp_rate)
        except ValueError as exc:
            st.error(f"Error en la simulación: {exc}")
            return

    # Sección de KPIs principales
    st.subheader("Indicadores Clave del Brote y Calibración")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("β / γ", f"{beta_val:.4f} / {gamma_val:.4f}", help="Tasas calibradas o ingresadas (1/día)")
    k2.metric("Número Reproductivo R₀", f"{r0_val:.3f}", help="R0 = beta / gamma")

    peak_delta = scen_metrics["peak_infected"] - base_metrics["peak_infected"]
    peak_delta_pct = (100.0 * peak_delta / base_metrics["peak_infected"]) if base_metrics["peak_infected"] > 0 else 0.0
    k3.metric(
        "Pico de Infectados",
        f"{scen_metrics['peak_infected']:,.0f}",
        delta=f"{peak_delta_pct:+.1f}% vs base" if enable_intervention else None,
        delta_color="inverse",
    )
    k4.metric("Día del Pico", f"Día {scen_metrics['peak_day']:.1f}")
    k5.metric("Camas Requeridas (Pico)", f"{scen_metrics['peak_hospital_beds']:,.0f}")

    # Segunda fila de diagnóstico numérico
    d1, d2, d3, d4, d5 = st.columns(5)
    d1.metric("Población N", f"{pop_n:,.0f}")
    d2.metric("Tasa de Ataque Final", f"{scen_metrics['attack_rate_pct']:.2f}%")
    d3.metric("Error Conservación Máx.", f"{scen_metrics['max_conservation_error']:.2e}")
    d4.metric("Vacíos / Residuo ||Ax-b||", f"{missing_pct_text} | {cal_res_text}")
    d5.metric(
        "RMSE vs Ref." if rmse_vs_complete is not None else "Cond. κ∞(AᵀA)",
        f"{rmse_vs_complete:.2f} casos" if rmse_vs_complete is not None else cond_text,
    )

    # Gráficas interactivas
    i_col_idx = 1 if model_type == "SIR" else 2
    fig_full = _plot_full_compartments(
        t_sim=t_scen,
        y_sim=y_scen,
        model_type=model_type,
        t_raw=t_raw,
        s_raw=s_raw,
        e_raw=e_raw,
        i_raw=i_raw,
        r_raw=r_raw,
        i_interp=i_interp,
        intervention_day=interv_day_val,
    )
    fig_comp = _plot_infected_comparison(
        t_base=t_base,
        i_base=y_base[:, i_col_idx],
        t_interv=t_scen,
        i_interv=y_scen[:, i_col_idx],
        t_raw=t_raw,
        i_raw=i_raw,
        i_interp=i_interp,
        intervention_day=interv_day_val,
    )

    tab1, tab2, tab3 = st.tabs(["Curvas Compartimentales (S, E, I, R)", "Comparativa de Intervención I(t)", "Tabla Numérica RK4"])
    with tab1:
        st.pyplot(fig_full, width="stretch")
    with tab2:
        st.pyplot(fig_comp, width="stretch")
    with tab3:
        table_dict: Dict[str, List[float]] = {"Día": [round(float(v), 4) for v in t_scen]}
        if model_type == "SIR":
            table_dict["S(t)"] = [round(float(v), 2) for v in y_scen[:, 0]]
            table_dict["I(t)"] = [round(float(v), 2) for v in y_scen[:, 1]]
            table_dict["R(t)"] = [round(float(v), 2) for v in y_scen[:, 2]]
        else:
            table_dict["S(t)"] = [round(float(v), 2) for v in y_scen[:, 0]]
            table_dict["E(t)"] = [round(float(v), 2) for v in y_scen[:, 1]]
            table_dict["I(t)"] = [round(float(v), 2) for v in y_scen[:, 2]]
            table_dict["R(t)"] = [round(float(v), 2) for v in y_scen[:, 3]]
        st.dataframe(table_dict, width="stretch", height=360)

    # Exportación de resultados
    st.subheader("Exportación de Resultados")
    exp1, exp2, exp3 = st.columns(3)
    with exp1:
        st.download_button(
            label="Descargar Tabla Numérica RK4 (.csv)",
            data=_trajectory_to_csv_bytes(t_scen, y_scen, model_type),
            file_name=f"simulacion_{model_type.lower()}_rk4.csv",
            mime="text/csv",
        )
    with exp2:
        st.download_button(
            label="Descargar Gráfica Compartimental (.png)",
            data=_figure_to_png_bytes(fig_full),
            file_name=f"grafica_{model_type.lower()}_compartimentos.png",
            mime="image/png",
        )
    with exp3:
        st.download_button(
            label="Descargar Gráfica de Intervención (.png)",
            data=_figure_to_png_bytes(fig_comp),
            file_name=f"grafica_{model_type.lower()}_intervencion.png",
            mime="image/png",
        )

    plt.close(fig_full)
    plt.close(fig_comp)


if __name__ == "__main__":
    render_app()

