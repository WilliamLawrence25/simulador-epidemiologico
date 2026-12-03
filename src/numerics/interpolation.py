"""Módulo de interpolación numérica implementado desde cero.

Incluye Splines Cúbicos Naturales (con resolución tridiagonal mediante el algoritmo
de Thomas en O(n)) e Interpolación Polinómica de Newton mediante diferencias divididas,
diseñados para reconstruir series temporales epidemiológicas con datos faltantes.
"""

from __future__ import annotations

from typing import Literal, Tuple, Union
import numpy as np

ArrayLike = Union[np.ndarray, list, tuple]


def _validate_nodes(x: ArrayLike, y: ArrayLike, require_strictly_increasing: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Valida los vectores de nodos (x, y) antes de interpolar.

    Parámetros:
        x (ArrayLike): Abscisas de los nodos conocidos.
        y (ArrayLike): Ordenadas correspondientes a cada nodo en `x`.
        require_strictly_increasing (bool): Si es True, exige que `x` sea estrictamente creciente.

    Retorno:
        Tuple[np.ndarray, np.ndarray]: Arreglos 1D tipo float64 validados `(x_arr, y_arr)`.

    Excepciones:
        ValueError: Si las dimensiones difieren, hay menos de 2 puntos, existen valores NaN/Inf
            o los nodos `x` están repetidos o no son estrictamente crecientes.

    Complejidad computacional:
        Tiempo: O(n), Espacio: O(n), donde n es la cantidad de nodos.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)

    if x_arr.ndim != 1 or y_arr.ndim != 1:
        raise ValueError("Los arreglos de nodos x e y deben ser unidimensionales.")
    if x_arr.size != y_arr.size:
        raise ValueError(f"Longitudes incompatibles: len(x)={x_arr.size} != len(y)={y_arr.size}.")
    if x_arr.size < 2:
        raise ValueError("Se requieren al menos 2 nodos para interpolar.")
    if not np.all(np.isfinite(x_arr)) or not np.all(np.isfinite(y_arr)):
        raise ValueError("Los nodos x e y no deben contener valores NaN ni infinitos.")

    if require_strictly_increasing:
        for i in range(x_arr.size - 1):
            if x_arr[i + 1] <= x_arr[i]:
                raise ValueError(
                    f"Los nodos x deben ser estrictamente crecientes (x[{i}]={x_arr[i]} >= x[{i + 1}]={x_arr[i + 1]})."
                )
    else:
        for i in range(x_arr.size):
            for j in range(i + 1, x_arr.size):
                if abs(x_arr[i] - x_arr[j]) <= 1e-14:
                    raise ValueError(f"Existen nodos x duplicados en los índices {i} y {j}: {x_arr[i]}.")

    return x_arr, y_arr


def _solve_tridiagonal_thomas(
    lower: np.ndarray,
    main: np.ndarray,
    upper: np.ndarray,
    rhs: np.ndarray,
) -> np.ndarray:
    """Resuelve un sistema lineal tridiagonal mediante el algoritmo de Thomas (TDMA).

    Parámetros:
        lower (np.ndarray): Subdiagonal de longitud `m - 1` (elementos debajo de la diagonal).
        main (np.ndarray): Diagonal principal de longitud `m`.
        upper (np.ndarray): Superdiagonal de longitud `m - 1` (elementos encima de la diagonal).
        rhs (np.ndarray): Vector de términos independientes de longitud `m`.

    Retorno:
        np.ndarray: Vector solución de longitud `m`.

    Excepciones:
        ValueError: Si las dimensiones son inconsistentes o aparece un pivote nulo.

    Complejidad computacional:
        Tiempo: O(m), Espacio: O(m), donde m es la dimensión del sistema tridiagonal.
    """
    m = main.size
    if m == 0:
        return np.empty(0, dtype=np.float64)
    if rhs.size != m or lower.size != max(0, m - 1) or upper.size != max(0, m - 1):
        raise ValueError("Dimensiones inconsistentes en el sistema tridiagonal.")

    c_prime = np.zeros(m, dtype=np.float64)
    d_prime = np.zeros(m, dtype=np.float64)
    x = np.zeros(m, dtype=np.float64)

    if abs(main[0]) < 1e-15:
        raise ValueError("Pivote nulo en el algoritmo de Thomas (índice 0).")

    if m == 1:
        x[0] = rhs[0] / main[0]
        return x

    c_prime[0] = upper[0] / main[0]
    d_prime[0] = rhs[0] / main[0]

    for i in range(1, m):
        denom = main[i] - lower[i - 1] * c_prime[i - 1]
        if abs(denom) < 1e-15:
            raise ValueError(f"Pivote nulo o casi nulo en el algoritmo de Thomas (índice {i}).")
        if i < m - 1:
            c_prime[i] = upper[i] / denom
        d_prime[i] = (rhs[i] - lower[i - 1] * d_prime[i - 1]) / denom

    x[m - 1] = d_prime[m - 1]
    for i in range(m - 2, -1, -1):
        x[i] = d_prime[i] - c_prime[i] * x[i + 1]

    return x


def compute_natural_cubic_spline_coefficients(
    x: ArrayLike,
    y: ArrayLike,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Calcula los coeficientes de los Splines Cúbicos Naturales para los nodos (x, y).

    En cada subintervalo [x_i, x_{i+1}], el spline está definido como:
        S_i(t) = a_i + b_i*(t - x_i) + c_i*(t - x_i)^2 + d_i*(t - x_i)^3
    con condiciones de frontera naturales S''(x_0) = S''(x_{n-1}) = 0.

    Parámetros:
        x (ArrayLike): Vector estrictamente creciente de n abscisas.
        y (ArrayLike): Vector de n ordenadas asociadas.

    Retorno:
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: Tupla `(a, b, c, d)` de
        arreglos de longitud `n - 1` correspondientes a los `n - 1` tramos cúbicos.

    Excepciones:
        ValueError: Si los nodos no son válidos o `x` no es estrictamente creciente.

    Complejidad computacional:
        Tiempo: O(n), Espacio: O(n), donde n es el número de nodos.
    """
    x_arr, y_arr = _validate_nodes(x, y, require_strictly_increasing=True)
    n = x_arr.size
    h = np.empty(n - 1, dtype=np.float64)
    for i in range(n - 1):
        h[i] = x_arr[i + 1] - x_arr[i]

    a = y_arr[:-1].copy()
    b = np.zeros(n - 1, dtype=np.float64)
    c = np.zeros(n, dtype=np.float64)
    d = np.zeros(n - 1, dtype=np.float64)

    if n == 2:
        b[0] = (y_arr[1] - y_arr[0]) / h[0]
        return a, b, c[:-1], d

    # Sistema tridiagonal para los nodos interiores c[1], ..., c[n-2]
    m = n - 2
    lower = np.zeros(max(0, m - 1), dtype=np.float64)
    main = np.zeros(m, dtype=np.float64)
    upper = np.zeros(max(0, m - 1), dtype=np.float64)
    rhs = np.zeros(m, dtype=np.float64)

    for j in range(m):
        i = j + 1
        main[j] = 2.0 * (h[i - 1] + h[i])
        rhs[j] = 3.0 * ((y_arr[i + 1] - y_arr[i]) / h[i] - (y_arr[i] - y_arr[i - 1]) / h[i - 1])
        if j > 0:
            lower[j - 1] = h[i - 1]
        if j < m - 1:
            upper[j] = h[i]

    c[1:-1] = _solve_tridiagonal_thomas(lower, main, upper, rhs)

    for i in range(n - 1):
        b[i] = (y_arr[i + 1] - y_arr[i]) / h[i] - h[i] * (2.0 * c[i] + c[i + 1]) / 3.0
        d[i] = (c[i + 1] - c[i]) / (3.0 * h[i])

    return a, b, c[:-1].copy(), d


def _find_spline_interval(x_knots: np.ndarray, t: float) -> int:
    """Localiza mediante búsqueda binaria el índice i tal que x_i <= t <= x_{i+1}.

    Parámetros:
        x_knots (np.ndarray): Nodos estrictamente crecientes de longitud n.
        t (float): Punto de evaluación dentro de [x_0, x_{n-1}].

    Retorno:
        int: Índice de intervalo i en [0, n - 2].

    Complejidad computacional:
        Tiempo: O(log n), Espacio: O(1).
    """
    n = x_knots.size
    if t >= x_knots[n - 1]:
        return n - 2
    if t <= x_knots[0]:
        return 0

    low = 0
    high = n - 2
    while low <= high:
        mid = (low + high) // 2
        if x_knots[mid] <= t <= x_knots[mid + 1]:
            return mid
        if t < x_knots[mid]:
            high = mid - 1
        else:
            low = mid + 1
    return max(0, min(n - 2, low))


def evaluate_natural_cubic_spline(
    x_knots: ArrayLike,
    coeffs: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    x_eval: Union[float, ArrayLike],
    allow_extrapolation: bool = False,
) -> np.ndarray:
    """Evalúa un Spline Cúbico Natural previamente ajustado en uno o más puntos.

    Parámetros:
        x_knots (ArrayLike): Vector de nodos originales de longitud n.
        coeffs (Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]): Coeficientes `(a, b, c, d)`.
        x_eval (Union[float, ArrayLike]): Punto escalar o arreglo 1D de puntos donde evaluar.
        allow_extrapolation (bool): Si es False, lanza ValueError si algún punto cae fuera de [x_0, x_{n-1}].

    Retorno:
        np.ndarray: Valores interpolados en `x_eval` como arreglo float64.

    Excepciones:
        ValueError: Si los puntos de evaluación contienen NaN/Inf o están fuera de rango cuando
            `allow_extrapolation` es False.

    Complejidad computacional:
        Tiempo: O(m log n), Espacio: O(m), donde m = len(x_eval) y n = len(x_knots).
    """
    x_arr = np.asarray(x_knots, dtype=np.float64)
    a, b, c, d = coeffs
    scalar_input = np.ndim(x_eval) == 0
    t_arr = np.atleast_1d(np.asarray(x_eval, dtype=np.float64))

    if not np.all(np.isfinite(t_arr)):
        raise ValueError("Los puntos de evaluación no deben contener NaN ni infinitos.")

    x_min, x_max = float(x_arr[0]), float(x_arr[-1])
    if not allow_extrapolation:
        tol = 1e-12
        if np.any(t_arr < x_min - tol) or np.any(t_arr > x_max + tol):
            raise ValueError(
                f"Puntos de evaluación fuera del dominio [{x_min}, {x_max}] sin extrapolación habilitada."
            )

    result = np.empty(t_arr.size, dtype=np.float64)
    for idx in range(t_arr.size):
        t = float(t_arr[idx])
        i = _find_spline_interval(x_arr, t)
        dx = t - float(x_arr[i])
        # Evaluación anidada de Horner: a + dx*(b + dx*(c + dx*d))
        result[idx] = float(a[i]) + dx * (float(b[i]) + dx * (float(c[i]) + dx * float(d[i])))

    return result[0:1] if scalar_input else result


class NaturalCubicSpline:
    """Interpolador por Splines Cúbicos Naturales con interfaz orientada a objetos.

    Parámetros:
        allow_extrapolation (bool): Permite evaluar fuera de [x_0, x_{n-1}] usando los tramos extremos.

    Complejidad computacional:
        Ajuste (`fit`): O(n). Evaluación (`evaluate` / `derivative`): O(m log n).
    """

    def __init__(self, allow_extrapolation: bool = False) -> None:
        self.allow_extrapolation = allow_extrapolation
        self.x_knots: np.ndarray | None = None
        self.coeffs: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

    def fit(self, x: ArrayLike, y: ArrayLike) -> "NaturalCubicSpline":
        """Ajusta los coeficientes del spline cúbico natural a los datos (x, y).

        Parámetros:
            x (ArrayLike): Nodos estrictamente crecientes.
            y (ArrayLike): Valores observados en los nodos `x`.

        Retorno:
            NaturalCubicSpline: La propia instancia ajustada.

        Complejidad computacional:
            Tiempo: O(n), Espacio: O(n).
        """
        x_arr, y_arr = _validate_nodes(x, y, require_strictly_increasing=True)
        self.x_knots = x_arr
        self.coeffs = compute_natural_cubic_spline_coefficients(x_arr, y_arr)
        return self

    def evaluate(self, x_eval: Union[float, ArrayLike]) -> np.ndarray:
        """Evalúa el spline ajustado en `x_eval`.

        Parámetros:
            x_eval (Union[float, ArrayLike]): Puntos de consulta.

        Retorno:
            np.ndarray: Arreglo de valores interpolados.

        Excepciones:
            RuntimeError: Si el spline no ha sido ajustado con `fit`.

        Complejidad computacional:
            Tiempo: O(m log n), Espacio: O(m).
        """
        if self.x_knots is None or self.coeffs is None:
            raise RuntimeError("Debe invocar fit(x, y) antes de evaluar el spline.")
        return evaluate_natural_cubic_spline(
            self.x_knots,
            self.coeffs,
            x_eval,
            allow_extrapolation=self.allow_extrapolation,
        )

    def derivative(self, x_eval: Union[float, ArrayLike]) -> np.ndarray:
        """Evalúa la primera derivada analítica S'(t) del spline cúbico natural.

        Parámetros:
            x_eval (Union[float, ArrayLike]): Puntos donde calcular S'(t).

        Retorno:
            np.ndarray: Valores de S'(t) en `x_eval`.

        Excepciones:
            RuntimeError: Si el spline no ha sido ajustado previamente.
            ValueError: Si existen puntos fuera del rango sin extrapolación habilitada.

        Complejidad computacional:
            Tiempo: O(m log n), Espacio: O(m).
        """
        if self.x_knots is None or self.coeffs is None:
            raise RuntimeError("Debe invocar fit(x, y) antes de derivar el spline.")
        _, b, c, d = self.coeffs
        t_arr = np.atleast_1d(np.asarray(x_eval, dtype=np.float64))
        if not np.all(np.isfinite(t_arr)):
            raise ValueError("Los puntos de derivación no deben contener NaN ni infinitos.")
        x_min, x_max = float(self.x_knots[0]), float(self.x_knots[-1])
        if not self.allow_extrapolation:
            if np.any(t_arr < x_min - 1e-12) or np.any(t_arr > x_max + 1e-12):
                raise ValueError("Puntos fuera del dominio del spline.")

        deriv = np.empty(t_arr.size, dtype=np.float64)
        for idx in range(t_arr.size):
            t = float(t_arr[idx])
            i = _find_spline_interval(self.x_knots, t)
            dx = t - float(self.x_knots[i])
            deriv[idx] = float(b[i]) + dx * (2.0 * float(c[i]) + 3.0 * float(d[i]) * dx)
        return deriv


def newton_divided_differences(x: ArrayLike, y: ArrayLike) -> np.ndarray:
    """Calcula los coeficientes del polinomio interpolante de Newton por diferencias divididas.

    Parámetros:
        x (ArrayLike): Vector de n nodos distintos.
        y (ArrayLike): Vector de n valores correspondientes.

    Retorno:
        np.ndarray: Arreglo de n coeficientes c_k = f[x_0, x_1, ..., x_k].

    Excepciones:
        ValueError: Si hay nodos duplicados, longitudes distintas o valores no finitos.

    Complejidad computacional:
        Tiempo: O(n^2), Espacio: O(n) (actualización in-place sobre la diagonal).
    """
    x_arr, y_arr = _validate_nodes(x, y, require_strictly_increasing=False)
    n = x_arr.size
    coef = y_arr.copy()

    for j in range(1, n):
        for i in range(n - 1, j - 1, -1):
            denom = x_arr[i] - x_arr[i - j]
            if abs(denom) < 1e-15:
                raise ValueError("Nodos demasiado cercanos o duplicados en diferencias divididas.")
            coef[i] = (coef[i] - coef[i - 1]) / denom

    return coef


def evaluate_newton_polynomial(
    x_knots: ArrayLike,
    dd_coeffs: ArrayLike,
    x_eval: Union[float, ArrayLike],
) -> np.ndarray:
    """Evalúa el polinomio de Newton mediante el esquema anidado de Horner.

    Parámetros:
        x_knots (ArrayLike): Vector de n nodos base utilizados en `newton_divided_differences`.
        dd_coeffs (ArrayLike): Coeficientes de diferencias divididas de longitud n.
        x_eval (Union[float, ArrayLike]): Punto o arreglo 1D de puntos donde evaluar.

    Retorno:
        np.ndarray: Arreglo de valores evaluados.

    Excepciones:
        ValueError: Si las dimensiones de nodos y coeficientes no coinciden o `x_eval` tiene NaN/Inf.

    Complejidad computacional:
        Tiempo: O(m * n), Espacio: O(m), donde m = len(x_eval) y n = len(x_knots).
    """
    x_arr = np.asarray(x_knots, dtype=np.float64)
    c_arr = np.asarray(dd_coeffs, dtype=np.float64)
    if x_arr.ndim != 1 or c_arr.ndim != 1 or x_arr.size != c_arr.size:
        raise ValueError("x_knots y dd_coeffs deben ser arreglos 1D de igual longitud.")

    t_arr = np.atleast_1d(np.asarray(x_eval, dtype=np.float64))
    if not np.all(np.isfinite(t_arr)):
        raise ValueError("Los puntos de evaluación no deben contener NaN ni infinitos.")

    n = x_arr.size
    out = np.empty(t_arr.size, dtype=np.float64)
    for idx in range(t_arr.size):
        t = float(t_arr[idx])
        acc = float(c_arr[n - 1])
        for k in range(n - 2, -1, -1):
            acc = acc * (t - float(x_arr[k])) + float(c_arr[k])
        out[idx] = acc
    return out


def reconstruct_time_series(
    t_all: ArrayLike,
    values: ArrayLike,
    method: Literal["cubic_spline", "newton"] = "cubic_spline",
    clamp_non_negative: bool = True,
) -> np.ndarray:
    """Reconstruye una serie temporal con valores faltantes (NaN) mediante interpolación.

    Parámetros:
        t_all (ArrayLike): Vector estrictamente creciente de instantes temporales completos.
        values (ArrayLike): Serie observada de igual longitud que `t_all`, con `np.nan` en
            los días sin reporte.
        method (Literal["cubic_spline", "newton"]): Método de interpolación a utilizar.
        clamp_non_negative (bool): Si es True, trunca valores negativos interpolados a 0.0
            (restricción física para compartimentos poblacionales).

    Retorno:
        np.ndarray: Serie temporal reconstruida sin valores NaN.

    Excepciones:
        ValueError: Si hay menos de 2 puntos válidos, `t_all` no es creciente, existen infinitos
            o el método especificado no es reconocido.

    Complejidad computacional:
        - Con `"cubic_spline"`: Tiempo O(n + m log n), Espacio O(n + m).
        - Con `"newton"`: Tiempo O(n^2 + m*n), Espacio O(n + m).
    """
    t_arr = np.asarray(t_all, dtype=np.float64)
    v_arr = np.asarray(values, dtype=np.float64)

    if t_arr.ndim != 1 or v_arr.ndim != 1 or t_arr.size != v_arr.size:
        raise ValueError("t_all y values deben ser arreglos 1D de la misma longitud.")
    if t_arr.size < 2:
        raise ValueError("La serie debe tener al menos 2 instantes temporales.")
    if not np.all(np.isfinite(t_arr)):
        raise ValueError("El vector de tiempos t_all no debe contener NaN ni infinitos.")
    if np.any(np.isinf(v_arr)):
        raise ValueError("La serie values no debe contener valores infinitos.")
    for i in range(t_arr.size - 1):
        if t_arr[i + 1] <= t_arr[i]:
            raise ValueError("El vector t_all debe ser estrictamente creciente.")

    valid_mask = ~np.isnan(v_arr)
    if int(np.sum(valid_mask)) < 2:
        raise ValueError("Se requieren al menos 2 observaciones válidas (no NaN) para reconstruir.")

    if np.all(valid_mask):
        reconstructed = v_arr.copy()
        if clamp_non_negative:
            reconstructed = np.maximum(reconstructed, 0.0)
        return reconstructed

    t_obs = t_arr[valid_mask]
    y_obs = v_arr[valid_mask]
    missing_mask = ~valid_mask
    t_missing = t_arr[missing_mask]

    if method == "cubic_spline":
        spline = NaturalCubicSpline(allow_extrapolation=True)
        spline.fit(t_obs, y_obs)
        y_missing = spline.evaluate(t_missing)
    elif method == "newton":
        dd = newton_divided_differences(t_obs, y_obs)
        y_missing = evaluate_newton_polynomial(t_obs, dd, t_missing)
    else:
        raise ValueError(f"Método de interpolación no soportado: '{method}'. Use 'cubic_spline' o 'newton'.")

    reconstructed = v_arr.copy()
    reconstructed[missing_mask] = y_missing
    if clamp_non_negative:
        reconstructed = np.maximum(reconstructed, 0.0)
    return reconstructed
