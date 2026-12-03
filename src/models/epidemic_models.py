"""Definición de modelos compartimentales SIR/SEIR, calibración y pipeline completo.

Implementa las ecuaciones diferenciales ordinarias de los modelos SIR y SEIR,
carga y validación estricta de datasets CSV con datos faltantes, calibración de
parámetros (beta, gamma, sigma) mediante mínimos cuadrados lineales, cálculo de R0,
métricas de pico epidémico y la integración end-to-end con RK4.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple, Union
import numpy as np

from src.numerics.interpolation import reconstruct_time_series
from src.numerics.linear_systems import (
    build_normal_equations,
    compute_residual_norm,
    estimate_condition_number_inf,
    solve_least_squares,
)
from src.numerics.rk4_solver import rk4_solve


class DatasetFormatError(ValueError):
    """Excepción lanzada cuando un archivo CSV epidemiológico está mal formateado o corrupto."""


@dataclass
class EpidemicDataset:
    """Contenedor estructurado para series temporales epidemiológicas crudas.

    Atributos:
        t_raw (np.ndarray): Vector continuo de días [t_0, ..., t_f].
        S_raw (np.ndarray): Serie de Susceptibles (puede contener np.nan).
        I_raw (np.ndarray): Serie de Infectados activos (puede contener np.nan).
        R_raw (np.ndarray): Serie de Recuperados (puede contener np.nan).
        E_raw (Optional[np.ndarray]): Serie opcional de Expuestos (puede contener np.nan).
        population_n (float): Población total cerrada N estimada a partir de días completos.
        missing_ratio (float): Fracción de registros faltantes en la serie.
    """

    t_raw: np.ndarray
    S_raw: np.ndarray
    I_raw: np.ndarray
    R_raw: np.ndarray
    E_raw: Optional[np.ndarray]
    population_n: float
    missing_ratio: float


@dataclass
class PipelineResult:
    """Resultado integral del pipeline: Interpolación -> Calibración -> RK4.

    Atributos:
        model_type (str): Tipo de modelo ('SIR' o 'SEIR').
        dataset (EpidemicDataset): Datos crudos cargados.
        t_reconstructed (np.ndarray): Días de la serie reconstruida.
        S_interp (np.ndarray): Susceptibles reconstruidos por interpolación.
        I_interp (np.ndarray): Infectados reconstruidos por interpolación.
        R_interp (np.ndarray): Recuperados reconstruidos por interpolación.
        E_interp (Optional[np.ndarray]): Expuestos reconstruidos si existen en el dataset.
        beta (float): Tasa de transmisión calibrada (1/día).
        gamma (float): Tasa de recuperación calibrada (1/día).
        sigma (Optional[float]): Tasa de incubación (1/día) para SEIR.
        r0 (float): Número básico de reproducción R0 = beta / gamma.
        calibration_residual (float): Norma ||A x - b||_2 del ajuste lineal.
        normal_matrix_cond (float): Número de condición kappa_inf(A^T A).
        t_sim (np.ndarray): Malla temporal de la simulación RK4.
        y_sim (np.ndarray): Trayectoria simulada (M, 3) para SIR o (M, 4) para SEIR.
        metrics (Dict[str, float]): Indicadores clave (pico, día del pico, camas, etc.).
    """

    model_type: str
    dataset: EpidemicDataset
    t_reconstructed: np.ndarray
    S_interp: np.ndarray
    I_interp: np.ndarray
    R_interp: np.ndarray
    E_interp: Optional[np.ndarray]
    beta: float
    gamma: float
    sigma: Optional[float]
    r0: float
    calibration_residual: float
    normal_matrix_cond: float
    t_sim: np.ndarray
    y_sim: np.ndarray
    metrics: Dict[str, float]


def _validate_positive_population(population_n: float) -> float:
    """Valida que la población total N sea finita y estrictamente positiva."""
    if not np.isfinite(population_n) or population_n <= 0.0:
        raise ValueError(f"La población total N debe ser > 0; se recibió N={population_n}.")
    return float(population_n)


def _validate_non_negative_rate(value: float, name: str) -> float:
    """Valida que una tasa epidemiológica sea finita y no negativa."""
    if not np.isfinite(value) or value < 0.0:
        raise ValueError(f"El parámetro '{name}' debe ser finito y >= 0; se recibió {value}.")
    return float(value)


def _validate_initial_state(y0: Union[np.ndarray, list, tuple], expected_dim: int, population_n: float) -> np.ndarray:
    """Valida el vector de estado inicial y su coherencia con la población cerrada N."""
    y_arr = np.asarray(y0, dtype=np.float64)
    if y_arr.ndim != 1 or y_arr.size != expected_dim:
        raise ValueError(f"Se esperaba vector inicial de dimensión {expected_dim}; recibido {y_arr.shape}.")
    if not np.all(np.isfinite(y_arr)):
        raise ValueError("Las condiciones iniciales no deben contener NaN ni infinitos.")
    if np.any(y_arr < 0.0):
        raise ValueError("Las poblaciones iniciales no pueden ser negativas.")
    total = float(np.sum(y_arr))
    if abs(total - population_n) > max(1e-3, 1e-4 * population_n):
        raise ValueError(
            f"La suma de compartimentos iniciales ({total:.4f}) no coincide con la población N={population_n:.4f}."
        )
    return y_arr


class SIRModel:
    """Modelo epidemiológico compartimental SIR (Susceptibles, Infectados, Recuperados).

    Sistema de ecuaciones diferenciales ordinarias:
        dS/dt = -(beta(t) / N) * S * I - nu(t) * S
        dI/dt =  (beta(t) / N) * S * I - gamma * I
        dR/dt =  gamma * I + nu(t) * S

    Parámetros:
        population_n (float): Población cerrada total N > 0.
        beta (float): Tasa de transmisión base (1/día).
        gamma (float): Tasa de recuperación (1/día).
        intervention_day (Optional[float]): Día de inicio de intervención no farmacológica/vacunación.
        beta_multiplier (float): Factor multiplicativo sobre beta tras `intervention_day` en [0, 2].
        vaccination_rate (float): Tasa diaria adicional de inmunización S -> R tras `intervention_day`.

    Complejidad computacional:
        Evaluación de `rhs`: O(1) por paso. Simulación completa: O(T / h).
    """

    def __init__(
        self,
        population_n: float,
        beta: float,
        gamma: float,
        intervention_day: Optional[float] = None,
        beta_multiplier: float = 1.0,
        vaccination_rate: float = 0.0,
    ) -> None:
        self.population_n = _validate_positive_population(population_n)
        self.beta = _validate_non_negative_rate(beta, "beta")
        self.gamma = _validate_non_negative_rate(gamma, "gamma")
        self.intervention_day = intervention_day
        if not np.isfinite(beta_multiplier) or beta_multiplier < 0.0:
            raise ValueError(f"beta_multiplier debe ser >= 0; recibido {beta_multiplier}.")
        self.beta_multiplier = float(beta_multiplier)
        self.vaccination_rate = _validate_non_negative_rate(vaccination_rate, "vaccination_rate")

    @property
    def r0(self) -> float:
        """Calcula el número básico de reproducción R0 = beta / gamma."""
        if self.gamma == 0.0:
            return float("inf") if self.beta > 0.0 else 0.0
        return self.beta / self.gamma

    def effective_beta(self, t: float) -> float:
        """Retorna la tasa de transmisión efectiva beta(t) en el instante t."""
        if self.intervention_day is not None and t >= self.intervention_day:
            return self.beta * self.beta_multiplier
        return self.beta

    def effective_vaccination_rate(self, t: float) -> float:
        """Retorna la tasa de vacunación diaria nu(t) activa en el instante t."""
        if self.intervention_day is not None and t >= self.intervention_day:
            return self.vaccination_rate
        return 0.0

    def rhs(self, t: float, y: np.ndarray) -> np.ndarray:
        """Evalúa el campo vectorial f(t, y) = [dS/dt, dI/dt, dR/dt].

        Parámetros:
            t (float): Tiempo actual en días.
            y (np.ndarray): Estado actual [S, I, R].

        Retorno:
            np.ndarray: Derivadas temporales [dS/dt, dI/dt, dR/dt].

        Complejidad computacional:
            Tiempo: O(1), Espacio: O(1).
        """
        s, i, _ = float(y[0]), float(y[1]), float(y[2])
        beta_t = self.effective_beta(t)
        nu_t = self.effective_vaccination_rate(t)

        infection_flow = (beta_t / self.population_n) * s * i
        recovery_flow = self.gamma * i
        vacc_flow = nu_t * s

        ds = -infection_flow - vacc_flow
        di = infection_flow - recovery_flow
        dr = recovery_flow + vacc_flow
        return np.array([ds, di, dr], dtype=np.float64)

    def simulate(
        self,
        y0: Union[np.ndarray, list, tuple],
        t_end: float,
        h: float = 0.25,
        t_start: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Simula la trayectoria SIR mediante RK4 desde `t_start` hasta `t_end`.

        Parámetros:
            y0 (ArrayLike): Condiciones iniciales [S0, I0, R0].
            t_end (float): Horizonte final de simulación en días.
            h (float): Tamaño de paso de integración (h > 0).
            t_start (float): Tiempo inicial (por defecto 0.0).

        Retorno:
            Tuple[np.ndarray, np.ndarray]: `(t_grid, y_traj)` con `y_traj` de forma `(M, 3)`.

        Complejidad computacional:
            Tiempo: O((t_end - t_start) / h), Espacio: O((t_end - t_start) / h).
        """
        y_init = _validate_initial_state(y0, expected_dim=3, population_n=self.population_n)
        return rk4_solve(self.rhs, y_init, (t_start, t_end), h=h, clamp_non_negative=True)


class SEIRModel:
    """Modelo epidemiológico compartimental SEIR (Susceptibles, Expuestos, Infectados, Recuperados).

    Sistema de ecuaciones diferenciales ordinarias:
        dS/dt = -(beta(t) / N) * S * I - nu(t) * S
        dE/dt =  (beta(t) / N) * S * I - sigma * E
        dI/dt =  sigma * E - gamma * I
        dR/dt =  gamma * I + nu(t) * S

    Parámetros:
        population_n (float): Población cerrada total N > 0.
        beta (float): Tasa de transmisión (1/día).
        sigma (float): Tasa de progresión de expuesto a infeccioso (1/periodo de incubación).
        gamma (float): Tasa de recuperación (1/día).
        intervention_day (Optional[float]): Día de inicio de intervención.
        beta_multiplier (float): Factor multiplicativo sobre beta tras `intervention_day`.
        vaccination_rate (float): Tasa diaria de vacunación S -> R tras `intervention_day`.

    Complejidad computacional:
        Evaluación de `rhs`: O(1). Simulación completa: O(T / h).
    """

    def __init__(
        self,
        population_n: float,
        beta: float,
        sigma: float,
        gamma: float,
        intervention_day: Optional[float] = None,
        beta_multiplier: float = 1.0,
        vaccination_rate: float = 0.0,
    ) -> None:
        self.population_n = _validate_positive_population(population_n)
        self.beta = _validate_non_negative_rate(beta, "beta")
        self.sigma = _validate_non_negative_rate(sigma, "sigma")
        self.gamma = _validate_non_negative_rate(gamma, "gamma")
        self.intervention_day = intervention_day
        if not np.isfinite(beta_multiplier) or beta_multiplier < 0.0:
            raise ValueError(f"beta_multiplier debe ser >= 0; recibido {beta_multiplier}.")
        self.beta_multiplier = float(beta_multiplier)
        self.vaccination_rate = _validate_non_negative_rate(vaccination_rate, "vaccination_rate")

    @property
    def r0(self) -> float:
        """Calcula el número básico de reproducción R0 = beta / gamma."""
        if self.gamma == 0.0:
            return float("inf") if self.beta > 0.0 else 0.0
        return self.beta / self.gamma

    def effective_beta(self, t: float) -> float:
        """Retorna la tasa de transmisión efectiva beta(t) en el instante t."""
        if self.intervention_day is not None and t >= self.intervention_day:
            return self.beta * self.beta_multiplier
        return self.beta

    def effective_vaccination_rate(self, t: float) -> float:
        """Retorna la tasa de vacunación diaria nu(t) en el instante t."""
        if self.intervention_day is not None and t >= self.intervention_day:
            return self.vaccination_rate
        return 0.0

    def rhs(self, t: float, y: np.ndarray) -> np.ndarray:
        """Evalúa el campo vectorial f(t, y) = [dS/dt, dE/dt, dI/dt, dR/dt].

        Parámetros:
            t (float): Tiempo actual en días.
            y (np.ndarray): Estado actual [S, E, I, R].

        Retorno:
            np.ndarray: Derivadas temporales [dS/dt, dE/dt, dI/dt, dR/dt].

        Complejidad computacional:
            Tiempo: O(1), Espacio: O(1).
        """
        s, e, i, _ = float(y[0]), float(y[1]), float(y[2]), float(y[3])
        beta_t = self.effective_beta(t)
        nu_t = self.effective_vaccination_rate(t)

        exposure_flow = (beta_t / self.population_n) * s * i
        progression_flow = self.sigma * e
        recovery_flow = self.gamma * i
        vacc_flow = nu_t * s

        ds = -exposure_flow - vacc_flow
        de = exposure_flow - progression_flow
        di = progression_flow - recovery_flow
        dr = recovery_flow + vacc_flow
        return np.array([ds, de, di, dr], dtype=np.float64)

    def simulate(
        self,
        y0: Union[np.ndarray, list, tuple],
        t_end: float,
        h: float = 0.25,
        t_start: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Simula la trayectoria SEIR mediante RK4 desde `t_start` hasta `t_end`.

        Parámetros:
            y0 (ArrayLike): Condiciones iniciales [S0, E0, I0, R0].
            t_end (float): Horizonte final de simulación en días.
            h (float): Tamaño de paso de integración (h > 0).
            t_start (float): Tiempo inicial (por defecto 0.0).

        Retorno:
            Tuple[np.ndarray, np.ndarray]: `(t_grid, y_traj)` con `y_traj` de forma `(M, 4)`.

        Complejidad computacional:
            Tiempo: O((t_end - t_start) / h), Espacio: O((t_end - t_start) / h).
        """
        y_init = _validate_initial_state(y0, expected_dim=4, population_n=self.population_n)
        return rk4_solve(self.rhs, y_init, (t_start, t_end), h=h, clamp_non_negative=True)


def _parse_optional_float(raw_value: Optional[str], row_num: int, col_name: str) -> float:
    """Convierte una celda CSV a float64 o np.nan si representa un dato faltante."""
    if raw_value is None:
        return float("nan")
    cleaned = raw_value.strip()
    if cleaned == "" or cleaned.lower() in {"na", "nan", "null", "none", "-"}:
        return float("nan")
    try:
        val = float(cleaned)
    except ValueError as exc:
        raise DatasetFormatError(
            f"Valor no numérico '{raw_value}' en fila {row_num}, columna '{col_name}'."
        ) from exc
    if not np.isfinite(val):
        raise DatasetFormatError(f"Valor no finito en fila {row_num}, columna '{col_name}'.")
    if val < 0.0:
        raise DatasetFormatError(
            f"Población negativa ({val}) no permitida en fila {row_num}, columna '{col_name}'."
        )
    return val


def load_epidemic_csv(source: Union[str, Path, io.StringIO]) -> EpidemicDataset:
    """Carga y valida un archivo CSV epidemiológico con posibles días o celdas faltantes.

    Soporta tanto celdas vacías (`NaN`/`""`) como filas omitidas (ej. fines de semana),
    reconstruyendo la malla diaria continua con `np.nan` en las fechas faltantes.

    Parámetros:
        source (Union[str, Path, io.StringIO]): Ruta al archivo CSV o buffer de texto.

    Retorno:
        EpidemicDataset: Objeto validado con arreglos crudos, población N y ratio de vacíos.

    Excepciones:
        DatasetFormatError: Si el archivo no existe, faltan columnas requeridas (`day/S/I/R`),
            hay valores negativos/no numéricos, días duplicados o menos de 2 registros válidos.

    Complejidad computacional:
        Tiempo: O(m), Espacio: O(m), donde m es el número de días en la serie.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise DatasetFormatError(f"El archivo CSV '{path}' no existe.")
        text = path.read_text(encoding="utf-8")
    elif isinstance(source, io.StringIO):
        text = source.getvalue()
    else:
        raise DatasetFormatError("Fuente CSV no soportada.")

    if not text.strip():
        raise DatasetFormatError("El archivo CSV está vacío.")

    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        raise DatasetFormatError("El archivo CSV no contiene encabezados válidos.")

    col_map: Dict[str, str] = {col.strip().lower(): col for col in reader.fieldnames if col is not None}

    day_key = None
    for candidate in ("day", "dia", "día", "t", "time"):
        if candidate in col_map:
            day_key = col_map[candidate]
            break
    if day_key is None:
        raise DatasetFormatError("El CSV debe incluir una columna temporal ('day', 'dia' o 't').")

    required_compartments = {}
    for comp in ("s", "i", "r"):
        if comp not in col_map:
            raise DatasetFormatError(f"Falta la columna obligatoria '{comp.upper()}' en el CSV.")
        required_compartments[comp] = col_map[comp]

    e_col = col_map.get("e")

    days_list: List[float] = []
    s_list: List[float] = []
    i_list: List[float] = []
    r_list: List[float] = []
    e_list: List[float] = []

    for row_idx, row in enumerate(reader, start=2):
        raw_day = row.get(day_key)
        if raw_day is None or raw_day.strip() == "":
            raise DatasetFormatError(f"Valor de día faltante en fila {row_idx}.")
        try:
            day_val = float(raw_day.strip())
        except ValueError as exc:
            raise DatasetFormatError(f"Día inválido '{raw_day}' en fila {row_idx}.") from exc
        if not np.isfinite(day_val) or day_val < 0.0:
            raise DatasetFormatError(f"Día negativo o no finito ({day_val}) en fila {row_idx}.")
        if days_list and day_val <= days_list[-1]:
            raise DatasetFormatError(
                f"Los días deben ser estrictamente crecientes (fila {row_idx}: {day_val} <= {days_list[-1]})."
            )

        days_list.append(day_val)
        s_list.append(_parse_optional_float(row.get(required_compartments["s"]), row_idx, "S"))
        i_list.append(_parse_optional_float(row.get(required_compartments["i"]), row_idx, "I"))
        r_list.append(_parse_optional_float(row.get(required_compartments["r"]), row_idx, "R"))
        if e_col is not None:
            e_list.append(_parse_optional_float(row.get(e_col), row_idx, "E"))

    if len(days_list) < 2:
        raise DatasetFormatError("El archivo CSV debe contener al menos 2 filas de datos.")

    # Si los días son enteros con saltos (filas omitidas por fin de semana), expandimos a malla diaria
    is_integer_grid = all(abs(d - round(d)) < 1e-9 for d in days_list)
    if is_integer_grid:
        d_start = int(round(days_list[0]))
        d_end = int(round(days_list[-1]))
        full_days = np.arange(d_start, d_end + 1, dtype=np.float64)
        n_full = full_days.size
        s_arr = np.full(n_full, np.nan, dtype=np.float64)
        i_arr = np.full(n_full, np.nan, dtype=np.float64)
        r_arr = np.full(n_full, np.nan, dtype=np.float64)
        e_arr = np.full(n_full, np.nan, dtype=np.float64) if e_col is not None else None

        for idx, d in enumerate(days_list):
            pos = int(round(d)) - d_start
            s_arr[pos] = s_list[idx]
            i_arr[pos] = i_list[idx]
            r_arr[pos] = r_list[idx]
            if e_arr is not None:
                e_arr[pos] = e_list[idx]
        t_arr = full_days
    else:
        t_arr = np.asarray(days_list, dtype=np.float64)
        s_arr = np.asarray(s_list, dtype=np.float64)
        i_arr = np.asarray(i_list, dtype=np.float64)
        r_arr = np.asarray(r_list, dtype=np.float64)
        e_arr = np.asarray(e_list, dtype=np.float64) if e_col is not None else None

    for name, arr in (("S", s_arr), ("I", i_arr), ("R", r_arr)):
        if int(np.sum(~np.isnan(arr))) < 2:
            raise DatasetFormatError(f"La columna '{name}' requiere al menos 2 datos válidos para interpolar.")
    if e_arr is not None and int(np.sum(~np.isnan(e_arr))) < 2:
        raise DatasetFormatError("La columna 'E' requiere al menos 2 datos válidos para interpolar.")

    # Estimar N desde filas donde todos los compartimentos están presentes
    if e_arr is not None:
        complete_mask = (~np.isnan(s_arr)) & (~np.isnan(e_arr)) & (~np.isnan(i_arr)) & (~np.isnan(r_arr))
        totals = s_arr[complete_mask] + e_arr[complete_mask] + i_arr[complete_mask] + r_arr[complete_mask]
    else:
        complete_mask = (~np.isnan(s_arr)) & (~np.isnan(i_arr)) & (~np.isnan(r_arr))
        totals = s_arr[complete_mask] + i_arr[complete_mask] + r_arr[complete_mask]

    if totals.size == 0:
        raise DatasetFormatError("Debe haber al menos una fila completa para determinar la población total N.")

    population_n = float(np.median(totals))
    if population_n <= 0.0:
        raise DatasetFormatError("La población total N calculada debe ser estrictamente positiva.")

    missing_days = int(np.sum(~complete_mask))
    missing_ratio = float(missing_days) / float(t_arr.size)

    return EpidemicDataset(
        t_raw=t_arr,
        S_raw=s_arr,
        I_raw=i_arr,
        R_raw=r_arr,
        E_raw=e_arr,
        population_n=population_n,
        missing_ratio=missing_ratio,
    )


def calibrate_sir_parameters(
    t: np.ndarray,
    S: np.ndarray,
    I: np.ndarray,
    R: np.ndarray,
    population_n: float,
    linear_method: Literal["gaussian", "lu"] = "gaussian",
) -> Tuple[float, float, float, float]:
    """Calibra (beta, gamma) del modelo SIR mediante mínimos cuadrados lineales (Ax ≈ b).

    Aplica integración trapezoidal de las EDO en cada subintervalo [t_k, t_{k+1}]:
        S_{k+1} - S_k = -beta * (dt_k / (2N)) * (S_k I_k + S_{k+1} I_{k+1})
        I_{k+1} - I_k =  beta * Phi_k - gamma * Psi_k
        R_{k+1} - R_k =  gamma * (dt_k / 2) * (I_k + I_{k+1})

    Parámetros:
        t (np.ndarray): Instantes temporales crecientes de longitud m >= 2.
        S (np.ndarray): Serie reconstruida de Susceptibles.
        I (np.ndarray): Serie reconstruida de Infectados.
        R (np.ndarray): Serie reconstruida de Recuperados.
        population_n (float): Población cerrada total N > 0.
        linear_method (Literal["gaussian", "lu"]): Solucionador lineal para (A^T A)x = A^T b.

    Retorno:
        Tuple[float, float, float, float]: `(beta, gamma, residual_l2, cond_inf_ata)`.

    Excepciones:
        ValueError: Si las dimensiones son inválidas o hay menos de 2 puntos.
        SingularMatrixError: Si la serie no tiene dinámica suficiente para identificar beta y gamma.

    Complejidad computacional:
        Tiempo: O(m), Espacio: O(m), dado que la matriz normal tiene dimensión fija 2x2.
    """
    _validate_positive_population(population_n)
    m = t.size
    if m < 2 or S.size != m or I.size != m or R.size != m:
        raise ValueError("Los vectores t, S, I, R deben tener igual longitud >= 2.")

    n_intervals = m - 1
    A = np.zeros((3 * n_intervals, 2), dtype=np.float64)
    b = np.zeros(3 * n_intervals, dtype=np.float64)

    for k in range(n_intervals):
        dt = float(t[k + 1] - t[k])
        if dt <= 0.0:
            raise ValueError("Los tiempos t deben ser estrictamente crecientes.")

        phi = 0.5 * dt * ((S[k] * I[k] + S[k + 1] * I[k + 1]) / population_n)
        psi = 0.5 * dt * (I[k] + I[k + 1])

        row = 3 * k
        A[row, 0] = -phi
        A[row, 1] = 0.0
        b[row] = S[k + 1] - S[k]

        A[row + 1, 0] = phi
        A[row + 1, 1] = -psi
        b[row + 1] = I[k + 1] - I[k]

        A[row + 2, 0] = 0.0
        A[row + 2, 1] = psi
        b[row + 2] = R[k + 1] - R[k]

    theta = solve_least_squares(A, b, method=linear_method)
    beta = max(0.0, float(theta[0]))
    gamma = max(0.0, float(theta[1]))

    residual = compute_residual_norm(A, np.array([beta, gamma], dtype=np.float64), b, norm_type="l2")
    ata, _ = build_normal_equations(A, b)
    cond_ata = estimate_condition_number_inf(ata)

    return beta, gamma, residual, cond_ata


def calibrate_seir_parameters(
    t: np.ndarray,
    S: np.ndarray,
    E: np.ndarray,
    I: np.ndarray,
    R: np.ndarray,
    population_n: float,
    linear_method: Literal["gaussian", "lu"] = "gaussian",
) -> Tuple[float, float, float, float, float]:
    """Calibra (beta, sigma, gamma) del modelo SEIR mediante mínimos cuadrados lineales.

    Parámetros:
        t (np.ndarray): Instantes temporales crecientes de longitud m >= 2.
        S (np.ndarray): Serie reconstruida de Susceptibles.
        E (np.ndarray): Serie reconstruida de Expuestos.
        I (np.ndarray): Serie reconstruida de Infectados.
        R (np.ndarray): Serie reconstruida de Recuperados.
        population_n (float): Población cerrada total N > 0.
        linear_method (Literal["gaussian", "lu"]): Solucionador lineal para (A^T A)x = A^T b.

    Retorno:
        Tuple[float, float, float, float, float]: `(beta, sigma, gamma, residual_l2, cond_inf_ata)`.

    Complejidad computacional:
        Tiempo: O(m), Espacio: O(m), dado que el sistema normal es 3x3.
    """
    _validate_positive_population(population_n)
    m = t.size
    if m < 2 or S.size != m or E.size != m or I.size != m or R.size != m:
        raise ValueError("Los vectores t, S, E, I, R deben tener igual longitud >= 2.")

    n_intervals = m - 1
    A = np.zeros((4 * n_intervals, 3), dtype=np.float64)
    b = np.zeros(4 * n_intervals, dtype=np.float64)

    for k in range(n_intervals):
        dt = float(t[k + 1] - t[k])
        if dt <= 0.0:
            raise ValueError("Los tiempos t deben ser estrictamente crecientes.")

        phi = 0.5 * dt * ((S[k] * I[k] + S[k + 1] * I[k + 1]) / population_n)
        xi = 0.5 * dt * (E[k] + E[k + 1])
        psi = 0.5 * dt * (I[k] + I[k + 1])

        row = 4 * k
        # dS = -beta * phi
        A[row, 0] = -phi
        b[row] = S[k + 1] - S[k]

        # dE = beta * phi - sigma * xi
        A[row + 1, 0] = phi
        A[row + 1, 1] = -xi
        b[row + 1] = E[k + 1] - E[k]

        # dI = sigma * xi - gamma * psi
        A[row + 2, 1] = xi
        A[row + 2, 2] = -psi
        b[row + 2] = I[k + 1] - I[k]

        # dR = gamma * psi
        A[row + 3, 2] = psi
        b[row + 3] = R[k + 1] - R[k]

    theta = solve_least_squares(A, b, method=linear_method)
    beta = max(0.0, float(theta[0]))
    sigma = max(0.0, float(theta[1]))
    gamma = max(0.0, float(theta[2]))

    residual = compute_residual_norm(A, np.array([beta, sigma, gamma], dtype=np.float64), b, norm_type="l2")
    ata, _ = build_normal_equations(A, b)
    cond_ata = estimate_condition_number_inf(ata)

    return beta, sigma, gamma, residual, cond_ata


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calcula la raíz del error cuadrático medio (RMSE) entre dos series.

    Parámetros:
        y_true (np.ndarray): Serie de referencia observada.
        y_pred (np.ndarray): Serie predicha o simulada.

    Retorno:
        float: Valor escalar del RMSE.

    Excepciones:
        ValueError: Si las longitudes difieren o están vacías.

    Complejidad computacional:
        Tiempo: O(m), Espacio: O(1).
    """
    a = np.asarray(y_true, dtype=np.float64)
    b = np.asarray(y_pred, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("y_true e y_pred deben tener la misma forma no vacía.")
    sq_err = 0.0
    for i in range(a.size):
        diff = float(a.flat[i] - b.flat[i])
        sq_err += diff * diff
    return float(np.sqrt(sq_err / float(a.size)))


def compute_epidemic_metrics(
    t_grid: np.ndarray,
    y_traj: np.ndarray,
    population_n: float,
    model_type: Literal["SIR", "SEIR"],
    beta: float,
    gamma: float,
    hospital_rate: float = 0.05,
) -> Dict[str, float]:
    """Extrae indicadores epidemiológicos y de verificación de conservación poblacional.

    Parámetros:
        t_grid (np.ndarray): Vector temporal de la simulación.
        y_traj (np.ndarray): Matriz de estados (M, 3) para SIR o (M, 4) para SEIR.
        population_n (float): Población cerrada total N.
        model_type (Literal["SIR", "SEIR"]): Tipo de modelo simulado.
        beta (float): Tasa de transmisión.
        gamma (float): Tasa de recuperación.
        hospital_rate (float): Proporción estimada de infectados activos que requieren cama.

    Retorno:
        Dict[str, float]: Diccionario con R0, pico de infectados, día del pico, camas requeridas,
        recuperados finales, tasa de ataque (%) y error máximo de conservación |sum(Y)-N|.

    Complejidad computacional:
        Tiempo: O(M), Espacio: O(1).
    """
    i_idx = 1 if model_type == "SIR" else 2
    r_idx = 2 if model_type == "SIR" else 3

    infected = y_traj[:, i_idx]
    peak_pos = int(np.argmax(infected))
    peak_infected = float(infected[peak_pos])
    peak_day = float(t_grid[peak_pos])

    final_recovered = float(y_traj[-1, r_idx])
    attack_rate_pct = 100.0 * final_recovered / population_n

    max_cons_err = 0.0
    for k in range(t_grid.size):
        total_k = float(np.sum(y_traj[k, :]))
        err_k = abs(total_k - population_n)
        if err_k > max_cons_err:
            max_cons_err = err_k

    r0 = (beta / gamma) if gamma > 0.0 else (float("inf") if beta > 0.0 else 0.0)

    return {
        "r0": float(r0),
        "peak_infected": peak_infected,
        "peak_day": peak_day,
        "peak_hospital_beds": peak_infected * hospital_rate,
        "final_recovered": final_recovered,
        "attack_rate_pct": attack_rate_pct,
        "max_conservation_error": max_cons_err,
    }


def run_epidemic_pipeline(
    source: Union[str, Path, io.StringIO],
    model_type: Literal["SIR", "SEIR"] = "SIR",
    interp_method: Literal["cubic_spline", "newton"] = "cubic_spline",
    linear_method: Literal["gaussian", "lu"] = "gaussian",
    t_horizon: Optional[float] = None,
    h: float = 0.25,
    intervention_day: Optional[float] = None,
    beta_multiplier: float = 1.0,
    vaccination_rate: float = 0.0,
    default_sigma: float = 0.2,
) -> PipelineResult:
    """Ejecuta el pipeline secuencial completo: Datos Crudos -> Interpolación -> Calibración -> RK4.

    Parámetros:
        source (Union[str, Path, io.StringIO]): Ruta o flujo del archivo CSV de entrada.
        model_type (Literal["SIR", "SEIR"]): Modelo compartimental a calibrar y simular.
        interp_method (Literal["cubic_spline", "newton"]): Método de reconstrucción de vacíos.
        linear_method (Literal["gaussian", "lu"]): Solucionador lineal para mínimos cuadrados.
        t_horizon (Optional[float]): Horizonte final T en días (si es None, usa el último día del CSV).
        h (float): Tamaño de paso para RK4 (h > 0).
        intervention_day (Optional[float]): Día en que inicia una intervención sobre beta/vacunación.
        beta_multiplier (float): Factor aplicado a beta desde `intervention_day`.
        vaccination_rate (float): Tasa diaria de vacunación S -> R desde `intervention_day`.
        default_sigma (float): Tasa de incubación por defecto (1/días) si el CSV no incluye columna E.

    Retorno:
        PipelineResult: Estructura completa con series reconstruidas, parámetros calibrados,
        trayectoria RK4 y métricas epidemiológicas.

    Complejidad computacional:
        Tiempo: O(m + T/h) con Splines Cúbicos; O(m^2 + T/h) con Newton.
    """
    dataset = load_epidemic_csv(source)
    t_arr = dataset.t_raw
    n_pop = dataset.population_n

    s_interp = reconstruct_time_series(t_arr, dataset.S_raw, method=interp_method, clamp_non_negative=True)
    i_interp = reconstruct_time_series(t_arr, dataset.I_raw, method=interp_method, clamp_non_negative=True)
    r_interp = reconstruct_time_series(t_arr, dataset.R_raw, method=interp_method, clamp_non_negative=True)

    # Normalizar cada instante interpolado para preservar S + (E) + I + R = N tras interpolar por separado
    e_interp: Optional[np.ndarray] = None
    if dataset.E_raw is not None:
        e_interp = reconstruct_time_series(t_arr, dataset.E_raw, method=interp_method, clamp_non_negative=True)
        for k in range(t_arr.size):
            total_k = s_interp[k] + e_interp[k] + i_interp[k] + r_interp[k]
            if total_k > 0.0:
                scale = n_pop / total_k
                s_interp[k] *= scale
                e_interp[k] *= scale
                i_interp[k] *= scale
                r_interp[k] *= scale
    else:
        for k in range(t_arr.size):
            total_k = s_interp[k] + i_interp[k] + r_interp[k]
            if total_k > 0.0:
                scale = n_pop / total_k
                s_interp[k] *= scale
                i_interp[k] *= scale
                r_interp[k] *= scale

    t_start = float(t_arr[0])
    t_end = float(t_horizon) if t_horizon is not None else float(t_arr[-1])
    if t_end <= t_start:
        raise ValueError(f"El horizonte temporal T={t_end} debe ser mayor que t0={t_start}.")

    if model_type == "SIR":
        # Si el CSV contiene columna E (dataset SEIR), agrupar E dentro de S para conservar S+I+R = N
        s_cal = (s_interp + e_interp) if e_interp is not None else s_interp
        beta, gamma, residual, cond_ata = calibrate_sir_parameters(
            t_arr, s_cal, i_interp, r_interp, n_pop, linear_method=linear_method
        )
        model = SIRModel(
            population_n=n_pop,
            beta=beta,
            gamma=gamma,
            intervention_day=intervention_day,
            beta_multiplier=beta_multiplier,
            vaccination_rate=vaccination_rate,
        )
        y0 = np.array([s_cal[0], i_interp[0], r_interp[0]], dtype=np.float64)
        t_sim, y_sim = model.simulate(y0=y0, t_end=t_end, h=h, t_start=t_start)
        sigma_out: Optional[float] = None
        r0_val = model.r0
    elif model_type == "SEIR":
        if e_interp is not None:
            beta, sigma_val, gamma, residual, cond_ata = calibrate_seir_parameters(
                t_arr, s_interp, e_interp, i_interp, r_interp, n_pop, linear_method=linear_method
            )
            e0 = float(e_interp[0])
            s0 = float(s_interp[0])
        else:
            beta, gamma, residual, cond_ata = calibrate_sir_parameters(
                t_arr, s_interp, i_interp, r_interp, n_pop, linear_method=linear_method
            )
            sigma_val = _validate_non_negative_rate(default_sigma, "default_sigma")
            e0 = 0.0
            s0 = float(s_interp[0])

        model_seir = SEIRModel(
            population_n=n_pop,
            beta=beta,
            sigma=sigma_val,
            gamma=gamma,
            intervention_day=intervention_day,
            beta_multiplier=beta_multiplier,
            vaccination_rate=vaccination_rate,
        )
        y0 = np.array([s0, e0, float(i_interp[0]), float(r_interp[0])], dtype=np.float64)
        t_sim, y_sim = model_seir.simulate(y0=y0, t_end=t_end, h=h, t_start=t_start)
        sigma_out = sigma_val
        r0_val = model_seir.r0
    else:
        raise ValueError(f"Modelo no soportado: '{model_type}'. Use 'SIR' o 'SEIR'.")

    metrics = compute_epidemic_metrics(
        t_grid=t_sim,
        y_traj=y_sim,
        population_n=n_pop,
        model_type=model_type,
        beta=beta,
        gamma=gamma,
    )

    return PipelineResult(
        model_type=model_type,
        dataset=dataset,
        t_reconstructed=t_arr,
        S_interp=s_interp,
        I_interp=i_interp,
        R_interp=r_interp,
        E_interp=e_interp,
        beta=beta,
        gamma=gamma,
        sigma=sigma_out,
        r0=r0_val,
        calibration_residual=residual,
        normal_matrix_cond=cond_ata,
        t_sim=t_sim,
        y_sim=y_sim,
        metrics=metrics,
    )

