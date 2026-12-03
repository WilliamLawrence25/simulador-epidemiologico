"""Módulo de integración numérica mediante Runge-Kutta de 4to Orden (RK4).

Provee un integrador vectorial desde cero para resolver sistemas de ecuaciones
diferenciales ordinarias (EDO) acopladas de primer orden y'(t) = f(t, y(t)).
"""

from __future__ import annotations

from typing import Callable, Tuple, Union
import numpy as np

ArrayLike = Union[np.ndarray, list, tuple]
ODEFunction = Callable[[float, np.ndarray], np.ndarray]


def rk4_step(
    rhs: ODEFunction,
    t: float,
    y: np.ndarray,
    h: float,
) -> np.ndarray:
    """Ejecuta un paso elemental del método clásico de Runge-Kutta de 4to orden (RK4).

    Calcula:
        k1 = f(t, y)
        k2 = f(t + h/2, y + (h/2)*k1)
        k3 = f(t + h/2, y + (h/2)*k2)
        k4 = f(t + h, y + h*k3)
        y_{n+1} = y_n + (h/6)*(k1 + 2*k2 + 2*k3 + k4)

    Parámetros:
        rhs (ODEFunction): Función del lado derecho f(t, y) que retorna un ndarray 1D.
        t (float): Tiempo actual t_n.
        y (np.ndarray): Vector de estado actual y_n de dimensión d.
        h (float): Tamaño de paso temporal (h > 0).

    Retorno:
        np.ndarray: Vector de estado estimado y_{n+1} en t_n + h.

    Excepciones:
        ValueError: Si h <= 0 o si `rhs` devuelve valores no finitos.

    Complejidad computacional:
        Tiempo: O(d + C_f), Espacio: O(d), donde d es la dimensión del estado y C_f el costo de f.
    """
    if h <= 0.0 or not np.isfinite(h):
        raise ValueError(f"El tamaño de paso h debe ser finito y estrictamente positivo; recibido h={h}.")

    half_h = 0.5 * h
    k1 = np.asarray(rhs(t, y), dtype=np.float64)
    k2 = np.asarray(rhs(t + half_h, y + half_h * k1), dtype=np.float64)
    k3 = np.asarray(rhs(t + half_h, y + half_h * k2), dtype=np.float64)
    k4 = np.asarray(rhs(t + h, y + h * k3), dtype=np.float64)

    y_next = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    if not np.all(np.isfinite(y_next)):
        raise ValueError(f"Inestabilidad numérica detectada en t={t}: estado no finito.")
    return y_next


def rk4_solve(
    rhs: ODEFunction,
    y0: ArrayLike,
    t_span: Tuple[float, float],
    h: float,
    clamp_non_negative: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Resuelve un problema de valor inicial y'(t) = f(t, y), y(t0) = y0 mediante RK4.

    Parámetros:
        rhs (ODEFunction): Función del sistema diferencial f(t, y).
        y0 (ArrayLike): Vector de condiciones iniciales de dimensión d.
        t_span (Tuple[float, float]): Intervalo temporal `(t_start, t_end)` con `t_end > t_start`.
        h (float): Tamaño de paso de integración (h > 0).
        clamp_non_negative (bool): Si es True, asegura que las componentes no sean negativas
            por errores de redondeo de punto flotante.

    Retorno:
        Tuple[np.ndarray, np.ndarray]: Tupla `(t_grid, y_traj)` donde `t_grid` tiene forma `(M,)`
        y `y_traj` tiene forma `(M, d)`.

    Excepciones:
        ValueError: Si `h <= 0`, `t_end <= t_start`, `y0` está vacío o contiene NaN/Inf.

    Complejidad computacional:
        Tiempo: O(K * d), Espacio: O(K * d), donde K = ceil((t_end - t_start) / h) y d = len(y0).
    """
    if not np.isfinite(h) or h <= 0.0:
        raise ValueError(f"El tamaño de paso h debe ser > 0; se recibió h={h}.")

    t_start, t_end = float(t_span[0]), float(t_span[1])
    if not np.isfinite(t_start) or not np.isfinite(t_end) or t_end <= t_start:
        raise ValueError(f"Intervalo temporal inválido: t_span=({t_start}, {t_end}). Debe cumplir t_end > t_start.")

    y_init = np.asarray(y0, dtype=np.float64)
    if y_init.ndim != 1 or y_init.size == 0:
        raise ValueError("El vector de condiciones iniciales y0 debe ser un arreglo 1D no vacío.")
    if not np.all(np.isfinite(y_init)):
        raise ValueError("Las condiciones iniciales y0 no deben contener NaN ni infinitos.")

    # Construcción de la malla temporal respetando exactamente t_end
    total_duration = t_end - t_start
    n_full_steps = int(np.floor(total_duration / h + 1e-12))
    remainder = total_duration - n_full_steps * h

    t_list = [t_start]
    y_list = [y_init.copy()]

    t_curr = t_start
    y_curr = y_init.copy()

    for step_idx in range(1, n_full_steps + 1):
        y_curr = rk4_step(rhs, t_curr, y_curr, h)
        if clamp_non_negative:
            y_curr = np.maximum(y_curr, 0.0)
        t_curr = t_start + step_idx * h
        t_list.append(t_curr)
        y_list.append(y_curr.copy())

    if remainder > 1e-9:
        y_curr = rk4_step(rhs, t_curr, y_curr, remainder)
        if clamp_non_negative:
            y_curr = np.maximum(y_curr, 0.0)
        t_list.append(t_end)
        y_list.append(y_curr.copy())

    return np.asarray(t_list, dtype=np.float64), np.vstack(y_list)
