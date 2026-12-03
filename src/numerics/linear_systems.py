"""Módulo de resolución de sistemas lineales y mínimos cuadrados desde cero.

Implementa Eliminación Gaussiana con pivoteo parcial, Factorización LU de Doolittle
con pivoteo parcial (PA = LU), formulación de ecuaciones normales para mínimos
cuadrados lineales Ax ≈ b, cálculo de residuos y número de condición en norma infinito.
No utiliza `numpy.linalg` ni solvers externos.
"""

from __future__ import annotations

from typing import Literal, Tuple, Union
import numpy as np

ArrayLike = Union[np.ndarray, list, tuple]


class SingularMatrixError(ValueError):
    """Excepción lanzada cuando una matriz es singular o numéricamente mal condicionada."""


def _validate_linear_system(A: ArrayLike, b: ArrayLike, square: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Valida dimensiones y finitud de la matriz A y el vector b.

    Parámetros:
        A (ArrayLike): Matriz de coeficientes de tamaño (m, n).
        b (ArrayLike): Vector de términos independientes de longitud m.
        square (bool): Si es True, exige que m == n.

    Retorno:
        Tuple[np.ndarray, np.ndarray]: Copias en float64 `(A_arr, b_arr)`.

    Excepciones:
        ValueError: Si las dimensiones son incompatibles, la matriz está vacía o hay NaN/Inf.

    Complejidad computacional:
        Tiempo: O(m * n), Espacio: O(m * n).
    """
    A_arr = np.asarray(A, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)

    if A_arr.ndim != 2:
        raise ValueError("La matriz A debe ser bidimensional.")
    if b_arr.ndim != 1:
        raise ValueError("El vector b debe ser unidimensional.")
    m, n = A_arr.shape
    if m == 0 or n == 0:
        raise ValueError("La matriz A no puede estar vacía.")
    if square and m != n:
        raise ValueError(f"Se requiere una matriz cuadrada; se recibió forma ({m}, {n}).")
    if b_arr.size != m:
        raise ValueError(f"Dimensión incompatible: A tiene {m} filas pero len(b)={b_arr.size}.")
    if not np.all(np.isfinite(A_arr)) or not np.all(np.isfinite(b_arr)):
        raise ValueError("A y b no deben contener valores NaN ni infinitos.")

    return A_arr.copy(), b_arr.copy()


def gaussian_elimination_partial_pivoting(
    A: ArrayLike,
    b: ArrayLike,
    tol: float = 1e-12,
) -> np.ndarray:
    """Resuelve el sistema lineal cuadrado Ax = b mediante Eliminación Gaussiana con pivoteo parcial.

    Parámetros:
        A (ArrayLike): Matriz cuadrada invertible de tamaño (n, n).
        b (ArrayLike): Vector de términos independientes de longitud n.
        tol (float): Umbral mínimo permitido para el valor absoluto del pivote.

    Retorno:
        np.ndarray: Vector solución x de longitud n.

    Excepciones:
        ValueError: Si las dimensiones son inválidas o existen valores no finitos.
        SingularMatrixError: Si algún pivote resulta menor o igual que `tol`.

    Complejidad computacional:
        Tiempo: O(n^3), Espacio: O(n^2), donde n es el orden de la matriz A.
    """
    U, rhs = _validate_linear_system(A, b, square=True)
    n = U.shape[0]

    for k in range(n):
        # Búsqueda de pivote parcial en la columna k (filas k .. n-1)
        pivot_row = k
        max_val = abs(U[k, k])
        for i in range(k + 1, n):
            val = abs(U[i, k])
            if val > max_val:
                max_val = val
                pivot_row = i

        if max_val <= tol:
            raise SingularMatrixError(
                f"Matriz singular o numéricamente dependiente en columna {k} (|pivote|={max_val:.3e} <= {tol:.3e})."
            )

        if pivot_row != k:
            U[[k, pivot_row], :] = U[[pivot_row, k], :]
            rhs[k], rhs[pivot_row] = rhs[pivot_row], rhs[k]

        pivot = U[k, k]
        for i in range(k + 1, n):
            factor = U[i, k] / pivot
            U[i, k] = 0.0
            for j in range(k + 1, n):
                U[i, j] -= factor * U[k, j]
            rhs[i] -= factor * rhs[k]

    # Sustitución regresiva
    x = np.zeros(n, dtype=np.float64)
    for i in range(n - 1, -1, -1):
        acc = rhs[i]
        for j in range(i + 1, n):
            acc -= U[i, j] * x[j]
        if abs(U[i, i]) <= tol:
            raise SingularMatrixError(f"Elemento diagonal casi nulo en fila {i} durante sustitución regresiva.")
        x[i] = acc / U[i, i]

    return x


def lu_factorization_doolittle(
    A: ArrayLike,
    tol: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calcula la factorización PA = LU mediante el algoritmo de Doolittle con pivoteo parcial.

    Parámetros:
        A (ArrayLike): Matriz cuadrada de tamaño (n, n).
        tol (float): Tolerancia mínima para detectar pivotes nulos.

    Retorno:
        Tuple[np.ndarray, np.ndarray, np.ndarray]: Matrices `(P, L, U)` tales que `P @ A == L @ U`,
        donde `P` es permutación, `L` es triangular inferior unitaria y `U` es triangular superior.

    Excepciones:
        ValueError: Si A no es cuadrada o contiene valores no finitos.
        SingularMatrixError: Si la matriz es singular dentro de la tolerancia `tol`.

    Complejidad computacional:
        Tiempo: O(n^3), Espacio: O(n^2).
    """
    A_arr = np.asarray(A, dtype=np.float64)
    if A_arr.ndim != 2 or A_arr.shape[0] == 0 or A_arr.shape[0] != A_arr.shape[1]:
        raise ValueError("Se requiere una matriz cuadrada no vacía para la factorización LU.")
    if not np.all(np.isfinite(A_arr)):
        raise ValueError("La matriz A no debe contener NaN ni infinitos.")

    n = A_arr.shape[0]
    U = A_arr.copy()
    L = np.eye(n, dtype=np.float64)
    P = np.eye(n, dtype=np.float64)

    for k in range(n):
        pivot_row = k
        max_val = abs(U[k, k])
        for i in range(k + 1, n):
            val = abs(U[i, k])
            if val > max_val:
                max_val = val
                pivot_row = i

        if max_val <= tol:
            raise SingularMatrixError(
                f"Matriz singular en factorización LU en columna {k} (|pivote|={max_val:.3e})."
            )

        if pivot_row != k:
            U[[k, pivot_row], :] = U[[pivot_row, k], :]
            P[[k, pivot_row], :] = P[[pivot_row, k], :]
            if k > 0:
                L[[k, pivot_row], :k] = L[[pivot_row, k], :k]

        for i in range(k + 1, n):
            factor = U[i, k] / U[k, k]
            L[i, k] = factor
            U[i, k] = 0.0
            for j in range(k + 1, n):
                U[i, j] -= factor * U[k, j]

    return P, L, U


def solve_lu(
    P: np.ndarray,
    L: np.ndarray,
    U: np.ndarray,
    b: ArrayLike,
    tol: float = 1e-12,
) -> np.ndarray:
    """Resuelve Ax = b dada la factorización previa PA = LU.

    Parámetros:
        P (np.ndarray): Matriz de permutación (n, n).
        L (np.ndarray): Matriz triangular inferior unitaria (n, n).
        U (np.ndarray): Matriz triangular superior (n, n).
        b (ArrayLike): Vector de términos independientes de longitud n.
        tol (float): Tolerancia mínima para los elementos diagonales de U.

    Retorno:
        np.ndarray: Vector solución x de longitud n.

    Excepciones:
        ValueError: Si las dimensiones no coinciden.
        SingularMatrixError: Si U tiene un elemento diagonal nulo.

    Complejidad computacional:
        Tiempo: O(n^2), Espacio: O(n).
    """
    b_arr = np.asarray(b, dtype=np.float64)
    n = U.shape[0]
    if b_arr.ndim != 1 or b_arr.size != n:
        raise ValueError("Dimensión incompatible entre las matrices LU y el vector b.")

    # Pb mediante producto manual
    pb = np.zeros(n, dtype=np.float64)
    for i in range(n):
        acc = 0.0
        for j in range(n):
            acc += P[i, j] * b_arr[j]
        pb[i] = acc

    # Sustitución progresiva: L y = P b
    y = np.zeros(n, dtype=np.float64)
    for i in range(n):
        acc = pb[i]
        for j in range(i):
            acc -= L[i, j] * y[j]
        y[i] = acc / L[i, i]

    # Sustitución regresiva: U x = y
    x = np.zeros(n, dtype=np.float64)
    for i in range(n - 1, -1, -1):
        if abs(U[i, i]) <= tol:
            raise SingularMatrixError(f"Diagonal nula en U[{i},{i}].")
        acc = y[i]
        for j in range(i + 1, n):
            acc -= U[i, j] * x[j]
        x[i] = acc / U[i, i]

    return x


def build_normal_equations(A: ArrayLike, b: ArrayLike) -> Tuple[np.ndarray, np.ndarray]:
    """Construye el sistema de ecuaciones normales (A^T A) x = A^T b para mínimos cuadrados.

    Parámetros:
        A (ArrayLike): Matriz de diseño de tamaño (m, n) con m >= n.
        b (ArrayLike): Vector objetivo de longitud m.

    Retorno:
        Tuple[np.ndarray, np.ndarray]: Tupla `(ATA, ATb)` de tamaño `(n, n)` y `(n,)`.

    Excepciones:
        ValueError: Si m < n o hay valores no finitos.

    Complejidad computacional:
        Tiempo: O(m * n^2), Espacio: O(n^2).
    """
    A_arr, b_arr = _validate_linear_system(A, b, square=False)
    m, n = A_arr.shape
    if m < n:
        raise ValueError(f"Sistema subdeterminado: se requiere m >= n, pero m={m} < n={n}.")

    ata = np.zeros((n, n), dtype=np.float64)
    atb = np.zeros(n, dtype=np.float64)

    for i in range(n):
        acc_b = 0.0
        for r in range(m):
            acc_b += A_arr[r, i] * b_arr[r]
        atb[i] = acc_b

        for j in range(i, n):
            acc = 0.0
            for r in range(m):
                acc += A_arr[r, i] * A_arr[r, j]
            ata[i, j] = acc
            ata[j, i] = acc

    return ata, atb


def solve_least_squares(
    A: ArrayLike,
    b: ArrayLike,
    method: Literal["gaussian", "lu"] = "gaussian",
    tol: float = 1e-12,
) -> np.ndarray:
    """Resuelve el problema de mínimos cuadrados lineales min_x ||A x - b||_2.

    Formula las ecuaciones normales (A^T A) x = A^T b y las resuelve mediante Eliminación
    Gaussiana con pivoteo parcial o Factorización LU de Doolittle.

    Parámetros:
        A (ArrayLike): Matriz de diseño (m, n) con m >= n.
        b (ArrayLike): Vector de observaciones de longitud m.
        method (Literal["gaussian", "lu"]): Algoritmo directo para el sistema normal.
        tol (float): Tolerancia mínima de pivote para detectar colinealidad/singularidad.

    Retorno:
        np.ndarray: Vector de parámetros estimados x de longitud n.

    Excepciones:
        ValueError: Si el método no es válido o las dimensiones son incorrectas.
        SingularMatrixError: Si A^T A es singular (columnas linealmente dependientes).

    Complejidad computacional:
        Tiempo: O(m * n^2 + n^3), Espacio: O(n^2).
    """
    ata, atb = build_normal_equations(A, b)
    if method == "gaussian":
        return gaussian_elimination_partial_pivoting(ata, atb, tol=tol)
    if method == "lu":
        P, L, U = lu_factorization_doolittle(ata, tol=tol)
        return solve_lu(P, L, U, atb, tol=tol)
    raise ValueError(f"Método lineal no soportado: '{method}'. Use 'gaussian' o 'lu'.")


def compute_residual_norm(
    A: ArrayLike,
    x: ArrayLike,
    b: ArrayLike,
    norm_type: Literal["l2", "inf"] = "l2",
) -> float:
    """Calcula la norma del vector residuo r = A x - b sin usar numpy.linalg.

    Parámetros:
        A (ArrayLike): Matriz de coeficientes (m, n).
        x (ArrayLike): Vector solución candidato de longitud n.
        b (ArrayLike): Vector independiente de longitud m.
        norm_type (Literal["l2", "inf"]): Norma euclidiana ('l2') o del máximo ('inf').

    Retorno:
        float: Valor escalar ||A x - b||.

    Excepciones:
        ValueError: Si las dimensiones son incompatibles o `norm_type` es inválido.

    Complejidad computacional:
        Tiempo: O(m * n), Espacio: O(m).
    """
    A_arr, b_arr = _validate_linear_system(A, b, square=False)
    x_arr = np.asarray(x, dtype=np.float64)
    m, n = A_arr.shape
    if x_arr.ndim != 1 or x_arr.size != n:
        raise ValueError(f"Dimensión incompatible: A tiene {n} columnas pero len(x)={x_arr.size}.")

    residuals = np.empty(m, dtype=np.float64)
    for i in range(m):
        ax_i = 0.0
        for j in range(n):
            ax_i += A_arr[i, j] * x_arr[j]
        residuals[i] = ax_i - b_arr[i]

    if norm_type == "l2":
        sq_sum = 0.0
        for i in range(m):
            sq_sum += residuals[i] * residuals[i]
        return float(np.sqrt(sq_sum))
    if norm_type == "inf":
        max_abs = 0.0
        for i in range(m):
            val = abs(residuals[i])
            if val > max_abs:
                max_abs = val
        return float(max_abs)
    raise ValueError(f"Tipo de norma no soportado: '{norm_type}'.")


def matrix_inf_norm(A: ArrayLike) -> float:
    """Calcula la norma matricial infinito ||A||_inf = max_i sum_j |A_{ij}|.

    Parámetros:
        A (ArrayLike): Matriz bidimensional (m, n).

    Retorno:
        float: Norma infinito de la matriz A.

    Excepciones:
        ValueError: Si A no es bidimensional o está vacía.

    Complejidad computacional:
        Tiempo: O(m * n), Espacio: O(1).
    """
    A_arr = np.asarray(A, dtype=np.float64)
    if A_arr.ndim != 2 or A_arr.size == 0:
        raise ValueError("A debe ser una matriz bidimensional no vacía.")
    m, n = A_arr.shape
    max_row_sum = 0.0
    for i in range(m):
        row_sum = 0.0
        for j in range(n):
            row_sum += abs(A_arr[i, j])
        if row_sum > max_row_sum:
            max_row_sum = row_sum
    return float(max_row_sum)


def invert_matrix_gaussian(A: ArrayLike, tol: float = 1e-12) -> np.ndarray:
    """Calcula la matriz inversa A^{-1} mediante factorización PA = LU y resolución por columnas.

    Parámetros:
        A (ArrayLike): Matriz cuadrada invertible (n, n).
        tol (float): Tolerancia mínima de pivote.

    Retorno:
        np.ndarray: Matriz inversa A^{-1} de tamaño (n, n).

    Excepciones:
        SingularMatrixError: Si la matriz es singular.

    Complejidad computacional:
        Tiempo: O(n^3), Espacio: O(n^2).
    """
    P, L, U = lu_factorization_doolittle(A, tol=tol)
    n = U.shape[0]
    inv_A = np.zeros((n, n), dtype=np.float64)
    for col in range(n):
        e_col = np.zeros(n, dtype=np.float64)
        e_col[col] = 1.0
        inv_A[:, col] = solve_lu(P, L, U, e_col, tol=tol)
    return inv_A


def estimate_condition_number_inf(A: ArrayLike, tol: float = 1e-12) -> float:
    """Calcula el número de condición en norma infinito kappa_inf(A) = ||A||_inf * ||A^{-1}||_inf.

    Parámetros:
        A (ArrayLike): Matriz cuadrada invertible (n, n).
        tol (float): Tolerancia mínima de pivote al invertir A.

    Retorno:
        float: Número de condición kappa_inf(A) >= 1.

    Excepciones:
        SingularMatrixError: Si A es singular dentro de la tolerancia `tol`.

    Complejidad computacional:
        Tiempo: O(n^3), Espacio: O(n^2).
    """
    inv_A = invert_matrix_gaussian(A, tol=tol)
    return matrix_inf_norm(A) * matrix_inf_norm(inv_A)
