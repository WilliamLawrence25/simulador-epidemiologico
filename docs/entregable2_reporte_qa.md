# Segundo Entregable: Documento de Aseguramiento de Calidad (Reporte QA)

**Proyecto:** Simulador Epidemiológico Compartimental (SIR/SEIR)  
**Versión Evaluada:** `v0.9-beta` → Transición a `v1.0-release`  
**Herramienta de Pruebas:** `pytest 9.2.0` sobre Python `3.14.9`  
**Estado Global de Suite Automatizada:** **19/19 pruebas aprobadas (100% PASS en 4.64 s)**

---

## 1. Alcance de la Versión Beta (`v0.9-beta`)

La versión `v0.9-beta` completó al **100%** la implementación de los tres módulos numéricos desde cero y su integración en el flujo secuencial completo:

- **Núcleo Numérico (`src/numerics/`):** Splines Cúbicos Naturales con algoritmo de Thomas ($O(n)$), Interpolación de Newton por diferencias divididas, Eliminación Gaussiana con pivoteo parcial, Factorización LU de Doolittle ($PA=LU$), formulación de ecuaciones normales para mínimos cuadrados y solver vectorial RK4.
- **Modelado y Pipeline (`src/models/epidemic_models.py`):** Clases `SIRModel` y `SEIRModel`, validación de CSVs con detección automática de población $N$, calibración de parámetros $(\beta, \sigma, \gamma)$ y métricas de pico epidémico.
- **Interfaz de Usuario (`src/ui/app.py`):** Dashboard interactivo en Streamlit con carga de CSV, ingreso manual de condiciones iniciales, sliders de intervención en tiempo real (cuarentena y vacunación) y exportación a `.csv` y `.png`.
- **Pendientes cubiertos hacia `v1.0-release`:** Consolidación de documentación científica (Paper IEEE, Perfil de Proyecto, Guion de Sustentación) y verificación automatizada de controles UI mediante `AppTest`.

---

## 2. Pruebas Unitarias y Verificación Matemática (Validation & Verification)

### 2.1 Prueba de Interpolación (Error Absoluto, Relativo y Convergencia)
Se evaluó `NaturalCubicSpline` frente a la función analítica conocida $f(x) = \sin(x) + 0.5\cos(0.5x)$ en el dominio $[0, 6]$, midiendo el error máximo absoluto y relativo en 101 puntos del interior $[1.5, 4.5]$ al refinar el espaciado entre nodos $h_{\text{nodo}}$:

| Nodos ($n$) | Espaciado $h_{\text{nodo}}$ | Error Absoluto Máx. | Error Relativo Máx. | Factor de Reducción |
| :---: | :---: | :---: | :---: | :---: |
| 11 | $0.60$ | $8.5539 \times 10^{-4}$ | $6.2742 \times 10^{-4}$ | — |
| 21 | $0.30$ | $2.1242 \times 10^{-5}$ | $1.5581 \times 10^{-5}$ | $40.27\times$ |
| 41 | $0.15$ | $1.2494 \times 10^{-6}$ | $9.1644 \times 10^{-7}$ | $17.00\times$ |

Adicionalmente:
- La evaluación exacta en los nodos de interpolación presentó residuo $< 10^{-12}$.
- La interpolación polinómica de Newton recuperó exactamente un polinomio cúbico ($2x^3 - 3x^2 + 4x - 5$) con error $< 10^{-12}$ y alcanzó error relativo $< 10^{-5}$ sobre 11 nodos de Chebyshev para $g(x) = e^{-0.2x}\cos(x)$.
- La reconstrucción de una curva gaussiana epidémica con 20% de días vacíos arrojó $\text{RMSE} < 1.5$ sin valores negativos.

### 2.2 Prueba de Sistemas Lineales (Residuos y Estabilidad Numérica)
Se verificó el residuo euclidiano $\|Ax - b\|_2$ y la exactitud frente a soluciones conocidas tanto en un sistema $4\times 4$ bien condicionado (con cero en la posición pivote inicial $A_{00}=0$, forzando pivoteo parcial) como en la matriz de Hilbert $5\times 5$ (severamente mal condicionada):

| Caso de Prueba | $\kappa_\infty(A)$ | Solucionador | Residuo $\|Ax - b\|_2$ | Error Máx. / Relativo |
| :--- | :---: | :--- | :---: | :---: |
| Sistema $4\times 4$ ($A_{00}=0$) | $6.00$ | Eliminación Gaussiana (Pivoteo) | $2.2204 \times 10^{-16}$ | $5.5511 \times 10^{-17}$ (abs.) |
| Sistema $4\times 4$ ($A_{00}=0$) | $6.00$ | Factorización PLU (Doolittle) | $2.2204 \times 10^{-16}$ | $< 10^{-13}$ (abs.) |
| Matriz de Hilbert $5\times 5$ | $943{,}656.00$ | Eliminación Gaussiana (Pivoteo) | $5.0877 \times 10^{-16}$ | $6.1684 \times 10^{-13}$ (rel.) |

Asimismo, se validó la detección controlada de `SingularMatrixError` ante matrices con filas linealmente dependientes y columnas colineales en mínimos cuadrados.

### 2.3 Prueba de RK4: Estudio de Convergencia ($h, h/2, h/4$) y Ley de Conservación

#### A. Convergencia frente a solución analítica ($y' = -0.35 y$, $y(0)=1000$, $T=10$)
Solución exacta: $y(10) = 1000 e^{-3.5} \approx 30.1973834$.

| Paso $h$ | Error Absoluto en $T=10$ | Error Relativo | Razón $E(h)/E(h/2)$ | Orden Empírico $p = \log_2(\text{razón})$ |
| :---: | :---: | :---: | :---: | :---: |
| $0.40$ | $3.8030 \times 10^{-4}$ | $1.2594 \times 10^{-5}$ | — | — |
| $0.20$ | $2.2418 \times 10^{-5}$ | $7.4239 \times 10^{-7}$ | $16.96$ | $4.084$ |
| $0.10$ | $1.3608 \times 10^{-6}$ | $4.5064 \times 10^{-8}$ | $16.47$ | $4.042$ |

#### B. Convergencia en Sistema No Lineal SIR ($N=10{,}000$, $\beta=0.42$, $\gamma=0.14$, $T=40$) y Conservación
Referencia de alta precisión calculada con $h_{\text{ref}} = 0.01$.

| Paso $h$ | Error $L_2$ Final vs Ref. | Razón $E(h)/E(h/2)$ | Orden Empírico $p$ | Error Máx. Conservación $\max_k \|S_k+I_k+R_k - N\|$ |
| :---: | :---: | :---: | :---: | :---: |
| $1.00$ | $5.0214 \times 10^{-2}$ | — | — | $1.8190 \times 10^{-12}$ |
| $0.50$ | $3.4424 \times 10^{-3}$ | $14.59$ | $3.867$ | $5.4570 \times 10^{-12}$ |
| $0.25$ | $2.2543 \times 10^{-4}$ | $15.27$ | $3.933$ | $5.4570 \times 10^{-12}$ |

En el modelo SEIR ($N=50{,}000$, $T=60$, $h=0.25$), el error máximo de conservación $|S+E+I+R-N|$ en todas las iteraciones fue $< 10^{-9}$ (con valor observado de $2.18 \times 10^{-11}$ en el flujo E2E).

---

## 3. Pruebas de Integración (Flujo End-to-End con 20% de Datos Faltantes)

Se probó el flujo completo **CSV Incompleto (20% vacíos de fin de semana) → Splines Cúbicos Naturales → Mínimos Cuadrados → RK4 ($h=0.25$)** comparando la proyección obtenida contra los datasets completos de referencia (`campus_sir_complete.csv` y `city_seir_complete.csv`):

| Escenario E2E | Parámetros Reales | Parámetros Calibrados | $R_0$ Est. | $\kappa_\infty(A^T A)$ | RMSE $I(t)$ vs Ref. | Error Conservación |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **SIR Campus** ($N=10{,}000$, 60 días, 20% vacíos) | $\beta=0.420$, $\gamma=0.140$ | $\hat{\beta}=0.42040$, $\hat{\gamma}=0.14004$ | $3.0020$ | $11.06$ | **$5.63$ casos** ($0.056\%$ de $N$) | $1.09 \times 10^{-11}$ |
| **SEIR Urbano** ($N=50{,}000$, 75 días, 20% vacíos) | $\beta=0.500$, $\sigma=0.200$, $\gamma=0.125$ | $\hat{\beta}=0.50084$, $\hat{\sigma}=0.20000$, $\hat{\gamma}=0.12502$ | $4.0060$ | $29.44$ | **$24.62$ casos** ($0.049\%$ de $N$) | $2.18 \times 10^{-11}$ |

### Validación de Escenarios de Intervención
- **SIR Campus (Cuarentena día 12, reducción de $\beta$ en $45\%$ + vacunación $\nu=0.01$/día):** El pico de infectados activos desciende de $3{,}023.7$ (día $21.5$, $151$ camas) a $1{,}342.6$ (día $20.0$, $67$ camas), logrando una reducción del **$55.6\%$** en la demanda máxima hospitalaria.
- **SEIR Urbano (Intervención día 20, reducción de $\beta$ en $50\%$ + vacunación $\nu=0.005$/día):** El pico de infectados baja de $12{,}016.6$ (día $45.25$, $601$ camas) a $4{,}339.3$ (día $53.25$, $217$ camas), reduciendo el pico en **$63.9\%$** y postergándolo $8.0$ días.

---

## 4. Pruebas de Usabilidad y Manejo de Errores (Edge Cases)

| Caso Límite / Entrada Inválida | Módulo Evaluado | Comportamiento Observado | Resultado |
| :--- | :--- | :--- | :---: |
| Paso de integración $h = 0$ o $h < 0$ en GUI | `src/ui/app.py` (`AppTest`) | Bloquea simulación y muestra `st.error("... h > 0")` sin excepción | **PASS** |
| Paso $h \le 0$ o $T \le t_0$ en solver | `src/numerics/rk4_solver.py` | Lanza `ValueError` descriptivo antes de iterar | **PASS** |
| Población negativa en estado inicial o CSV | `epidemic_models.py` | Lanza `ValueError` / `DatasetFormatError` indicando fila/columna | **PASS** |
| Archivo CSV vacío, sin columnas `S,I,R` o texto no numérico | `load_epidemic_csv` | Captura en UI con `st.error`; lanza `DatasetFormatError` en API | **PASS** |
| Matriz singular o columnas colineales en calibración | `linear_systems.py` | Detecta $\|pivote\| \le 10^{-12}$ y lanza `SingularMatrixError` | **PASS** |
| Nodos duplicados o no crecientes en interpolación | `interpolation.py` | Rechaza entrada con `ValueError` antes de construir sistema | **PASS** |

---

## 5. Registro de Bugs y Plan de Corrección (Changelog hacia `v1.0-release`)

| ID | Incidencia Detectada en Fase Beta | Severidad | Acción Correctiva Implementada | Responsable | Estado |
| :---: | :--- | :---: | :--- | :--- | :---: |
| **QA-01** | Ejecución directa de `pytest` desde consola no incluía la raíz del repositorio en `sys.path`. | Media | Creación de `pytest.ini` con `pythonpath = .` y `testpaths = tests`. | W. Choquehuanca | **Resuelto** |
| **QA-02** | Interpolación independiente de `S, I, R` en días faltantes introducía desvíos decimales leves en la suma $S+I+R \neq N$. | Media | Se añadió renormalización proporcional por instante $t_k$ tras reconstruir cada compartimento para preservar exactamente $N$. | W. Choquehuanca | **Resuelto** |
| **QA-03** | Error de frontera natural $S''(x_0)=S''(x_{n-1})=0$ en Splines reducía el orden aparente si se medía cerca de los extremos. | Baja | Validación separada de convergencia interior $O(h^4)$ y preservación de extremos observados en los datasets. | W. Choquehuanca | **Resuelto** |
| **QA-04** | En pruebas automatizadas `AppTest`, el selector de `Modelo compartimental` debía referenciarse en `at.sidebar.selectbox[0]`. | Baja | Actualización de `tests/test_ui_app.py` con rutas absolutas y selectores explícitos de `sidebar`. | W. Choquehuanca | **Resuelto** |
