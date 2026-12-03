# Primer Entregable: Perfil de Proyecto y Especificación de Requerimientos

---

## 1. Portada y Datos Generales

| Campo | Detalle |
| :--- | :--- |
| **Institución** | Universidad Nacional de San Agustín de Arequipa (UNSA) |
| **Facultad / Escuela** | Facultad de Ingeniería de Producción y Servicios — Escuela Profesional de Ingeniería de Sistemas |
| **Asignatura** | Métodos Numéricos (Semestre VI — Formato GUIA-PRLD-011) |
| **Título del Proyecto** | *Propuesta 1 (Versión A): Desarrollo de un Simulador Epidemiológico Compartimental (SIR/SEIR) mediante Runge-Kutta de 4to Orden, Calibrado por Interpolación de Datos Clínicos y Estimación de Parámetros por Sistemas Lineales* |
| **Autor** | William Herderson Choquehuanca Berna |
| **Docente** | Docente de la Asignatura de Métodos Numéricos (EPIS — UNSA) |
| **Periodo de Ejecución** | 26/11/2026 – 03/12/2026 |
| **Versión Documental** | v1.0 |

---

## 2. Resumen Ejecutivo

La gestión oportuna de brotes infecciosos exige herramientas cuantitativas capaces de transformar registros clínicos discretos e incompletos en proyecciones confiables de demanda hospitalaria y evolución epidemiológica. En la práctica sanitaria regional, los reportes diarios suelen presentar vacíos sistemáticos durante fines de semana y feriados (conocido como *efecto fin de semana*), lo cual impide alimentar directamente modelos continuos basados en ecuaciones diferenciales ordinarias (EDO).

El presente proyecto implementa desde cero un **Simulador Epidemiológico Compartimental (SIR/SEIR)** en Python 3 bajo una arquitectura modular de tres etapas secuenciales (*pipeline* numérico) sin recurrir a librerías de caja negra (`scipy`, `numpy.linalg.solve` o `np.polyfit`):

1. **Etapa 1 — Reconstrucción Temporal (Interpolación):** Recuperación de días sin reporte mediante Splines Cúbicos Naturales (resueltos con el algoritmo de Thomas en $O(n)$) y Polinomios de Newton.
2. **Etapa 2 — Calibración Paramétrica (Sistemas Lineales):** Formulación de mínimos cuadrados lineales $(A^T A)x = A^T b$ mediante cuadratura trapezoidal de las EDOs y resolución directa por Eliminación Gaussiana con pivoteo parcial o Factorización LU de Doolittle ($PA=LU$) para estimar las tasas de transmisión ($\beta$), incubación ($\sigma$) y recuperación ($\gamma$).
3. **Etapa 3 — Simulación y Escenarios (RK4):** Integración numérica de cuarto orden para proyectar la evolución de susceptibles, expuestos, infectados y recuperados, permitiendo evaluar en tiempo real el impacto de intervenciones (cuarentena y vacunación) mediante una interfaz gráfica interactiva en Streamlit.

---

## 3. Planteamiento del Problema y Justificación

### 3.1 Contexto Epidemiológico y Desafíos Computacionales
Los modelos compartimentales clásicos SIR (*Susceptibles–Infectados–Recuperados*) y SEIR (*Susceptibles–Expuestos–Infectados–Recuperados*) describen la propagación de enfermedades infecciosas en una población cerrada $N$ mediante sistemas de EDOs acopladas y no lineales. Sin embargo, su aplicación computacional directa enfrenta tres obstáculos críticos:

1. **Inexistencia de soluciones analíticas cerradas:** La presencia de términos bilineales de interacción ($\frac{\beta}{N} S(t) I(t)$) impide obtener trayectorias explícitas elementales para $S(t), I(t)$ y $R(t)$ en función del tiempo, requiriendo integradores numéricos de alto orden y estabilidad controlada.
2. **Incertidumbre en los parámetros locales:** Las tasas $\beta$, $\gamma$ y $\sigma$ varían según la densidad poblacional, movilidad y respuesta inmunitaria de cada entorno (campus universitario o distrito urbano), por lo que deben calibrarse matemáticamente a partir de observaciones históricas.
3. **Discontinuidad de los datos clínicos:** Los boletines epidemiológicos presentan ausencias en fines de semana y días no laborables (~20% de vacíos en semanas calendario), generando mallas irregulares que distorsionan la estimación de derivadas y parámetros si no se reconstruyen previamente.

### 3.2 Justificación de Implementación desde Cero
El diseño del núcleo matemático sin dependencias externas de alto nivel responde a tres criterios de ingeniería científica:
- **Transparencia algorítmica:** Cada operación elemental (pivoteo parcial, sustitución regresiva, coeficientes del spline y pendientes $k_1, k_2, k_3, k_4$) es auditable línea por línea.
- **Control estricto del error y estabilidad:** Permite medir directamente el residuo $\|Ax - b\|_2$, el número de condición $\kappa_\infty(A^T A)$, el orden empírico de convergencia $O(h^4)$ y la conservación poblacional $|S+E+I+R-N|$.
- **Rigor académico:** Cumple íntegramente los lineamientos de la guía GUIA-PRLD-011 evitando el uso de funciones de caja negra.

---

## 4. Objetivos

### 4.1 Objetivo General
Desarrollar e implementar un simulador computacional basado en modelos epidemiológicos compartimentales (SIR/SEIR) que integre técnicas de interpolación polinómica/segmentaria, resolución de sistemas de ecuaciones lineales y el método numérico de Runge-Kutta de cuarto orden (RK4), con el fin de reconstruir datos clínicos discretos, calibrar los parámetros de contagio y proyectar la evolución temporal de una epidemia.

### 4.2 Objetivos Específicos
1. **Modelado Matemático (`src/models/epidemic_models.py`):** Formular los sistemas diferenciales SIR y SEIR bajo población cerrada $N$, incorporando el número básico de reproducción $R_0 = \beta/\gamma$, métricas de pico epidémico y tasas dinámicas de intervención $\beta(t)$ y vacunación $\nu(t)$.
2. **Módulo de Interpolación (`src/numerics/interpolation.py`):** Programar desde cero Splines Cúbicos Naturales ($O(n)$ mediante Thomas) e Interpolación de Newton por diferencias divididas ($O(n^2)$) para reconstruir series clínicas con ~20% de días faltantes.
3. **Módulo de Calibración Lineal (`src/numerics/linear_systems.py`):** Implementar la construcción de ecuaciones normales para mínimos cuadrados lineales y su solución mediante Eliminación Gaussiana con pivoteo parcial y Factorización LU de Doolittle ($PA=LU$).
4. **Módulo de Integración RK4 (`src/numerics/rk4_solver.py`):** Construir un integrador vectorial de 4to orden para sistemas acoplados con verificación estricta de la ley de conservación poblacional.
5. **Interfaz Gráfica y Validación (`src/ui/app.py`, `tests/`):** Desarrollar una aplicación interactiva en Streamlit con carga de CSV, sliders de intervención en tiempo real, exportación a CSV/PNG y una suite automatizada en `pytest` para validar convergencia, estabilidad y error RMSE.

---

## 5. Marco Teórico y Formulación Matemática

### 5.1 Modelos Compartimentales SIR y SEIR
En una población cerrada constante $N$, el modelo **SIR** divide a los individuos en Susceptibles $S(t)$, Infectados activos $I(t)$ y Recuperados/Inmunes $R(t)$:
$$\frac{dS}{dt} = -\frac{\beta(t)}{N} S(t) I(t) - \nu(t) S(t)$$
$$\frac{dI}{dt} = \frac{\beta(t)}{N} S(t) I(t) - \gamma I(t)$$
$$\frac{dR}{dt} = \gamma I(t) + \nu(t) S(t)$$

Al incorporar el periodo de latencia (expuestos no infecciosos $E(t)$ con tasa de progresión $\sigma = 1/T_{\text{inc}}$), el modelo **SEIR** queda definido por:
$$\frac{dS}{dt} = -\frac{\beta(t)}{N} S(t) I(t) - \nu(t) S(t), \quad \frac{dE}{dt} = \frac{\beta(t)}{N} S(t) I(t) - \sigma E(t)$$
$$\frac{dI}{dt} = \sigma E(t) - \gamma I(t), \quad \frac{dR}{dt} = \gamma I(t) + \nu(t) S(t)$$

En ausencia de intervención ($\beta(t)=\beta, \nu(t)=0$), la suma de las derivadas es idénticamente nula ($\frac{d}{dt}(S+E+I+R) = 0$) y el número básico de reproducción se define como $R_0 = \beta/\gamma$. Si $R_0 > 1$, el brote crece exponencialmente al inicio; reducir $\beta$ por debajo de $\gamma$ o inmunizar susceptibles detiene la expansión epidémica.

### 5.2 Módulo 1 — Interpolación por Splines Cúbicos Naturales y Newton
Dados $n$ nodos observados $(x_i, y_i)$ estrictamente crecientes con $h_i = x_{i+1} - x_i$, un Spline Cúbico Natural define en cada subintervalo $[x_i, x_{i+1}]$ un polinomio cúbico:
$$S_i(t) = a_i + b_i(t - x_i) + c_i(t - x_i)^2 + d_i(t - x_i)^3$$
exigiendo continuidad $C^2$ en los nodos interiores y condiciones naturales de curvatura nula en los extremos ($c_0 = c_{n-1} = 0$). Esto origina un sistema tridiagonal diagonalmente dominante para los coeficientes interiores $c_1, \dots, c_{n-2}$:
$$h_{i-1} c_{i-1} + 2(h_{i-1} + h_i) c_i + h_i c_{i+1} = 3\left(\frac{y_{i+1}-y_i}{h_i} - \frac{y_i-y_{i-1}}{h_{i-1}}\right)$$
el cual se resuelve en tiempo $O(n)$ mediante el algoritmo de Thomas (TDMA). Adicionalmente, se implementa la forma de Newton $P_{n-1}(t) = \sum_{k=0}^{n-1} f[x_0,\dots,x_k]\prod_{j=0}^{k-1}(t-x_j)$ con evaluación anidada de Horner en $O(n)$ por punto.

### 5.3 Módulo 2 — Sistemas Lineales y Mínimos Cuadrados
Para calibrar $(\beta, \gamma)$ sin amplificar ruido mediante diferenciación numérica directa, se integran las ecuaciones del modelo sobre cada subintervalo $[t_k, t_{k+1}]$ mediante la regla del trapecio. Definiendo $\Phi_k = \frac{\Delta t_k}{2N}(S_k I_k + S_{k+1} I_{k+1})$ y $\Psi_k = \frac{\Delta t_k}{2}(I_k + I_{k+1})$, cada paso diario aporta tres ecuaciones lineales en $\theta = [\beta, \gamma]^T$:
$$\begin{bmatrix} -\Phi_k & 0 \\ \Phi_k & -\Psi_k \\ 0 & \Psi_k \end{bmatrix} \begin{bmatrix} \beta \\ \gamma \end{bmatrix} \approx \begin{bmatrix} S_{k+1} - S_k \\ I_{k+1} - I_k \\ R_{k+1} - R_k \end{bmatrix}$$
Análogamente, para SEIR con serie $E(t)$ observada se añade $\Xi_k = \frac{\Delta t_k}{2}(E_k + E_{k+1})$ y un sistema de $4(m-1)\times 3$ para $\theta = [\beta, \sigma, \gamma]^T$. El sistema sobredeterminado $A\theta \approx b$ se transforma en el sistema cuadrado de ecuaciones normales $(A^T A)\theta = A^T b$ y se resuelve mediante:
- **Eliminación Gaussiana con pivoteo parcial:** Seleccionando en cada columna $k$ la fila $p = \arg\max_{i\ge k} |U_{ik}|$ para minimizar errores de redondeo y detectar singularidad si $|U_{pk}| \le 10^{-12}$.
- **Factorización LU de Doolittle con pivoteo ($PA = LU$):** Permitiendo reutilizar la descomposición triangular para múltiples vectores derechos y calcular la inversa/número de condición $\kappa_\infty$.

### 5.4 Módulo 3 — Integración Numérica mediante Runge-Kutta de 4to Orden (RK4)
Para el problema de valor inicial $\mathbf{y}'(t) = \mathbf{f}(t, \mathbf{y}(t))$, $\mathbf{y}(t_0)=\mathbf{y}_0$, el método RK4 avanza con paso $h > 0$ evaluando cuatro pendientes vectoriales:
$$\mathbf{k}_1 = \mathbf{f}(t_n, \mathbf{y}_n), \quad \mathbf{k}_2 = \mathbf{f}\left(t_n + \frac{h}{2}, \mathbf{y}_n + \frac{h}{2}\mathbf{k}_1\right)$$
$$\mathbf{k}_3 = \mathbf{f}\left(t_n + \frac{h}{2}, \mathbf{y}_n + \frac{h}{2}\mathbf{k}_2\right), \quad \mathbf{k}_4 = \mathbf{f}(t_n + h, \mathbf{y}_n + h\mathbf{k}_3)$$
$$\mathbf{y}_{n+1} = \mathbf{y}_n + \frac{h}{6}(\mathbf{k}_1 + 2\mathbf{k}_2 + 2\mathbf{k}_3 + \mathbf{k}_4)$$
El error local de truncamiento es $O(h^5)$ y el error global acumulado es $O(h^4)$. Para escalas epidemiológicas diarias ($\beta, \gamma \in [0.05, 1.0]\text{ día}^{-1}$), se adopta por defecto $h = 0.25$ días (6 horas), manteniendo $|h \cdot \lambda_{\max}| \ll 2.78$ dentro de la región de estabilidad absoluta de RK4 y errores de conservación cercanos al épsilon de máquina ($\sim 10^{-11}$).

---

## 6. Especificación de Requerimientos (SRS Simplificado)

### 6.1 Requerimientos Funcionales (RF)
- **RF-01 (Carga y Validación de CSV):** El sistema debe cargar archivos CSV con columnas `day, S, I, R` (y opcionalmente `E`), aceptando tanto celdas vacías (`NaN`/`""`) como filas omitidas por fin de semana.
- **RF-02 (Reconstrucción Temporal):** El usuario debe poder reconstruir las series incompletas mediante Splines Cúbicos Naturales o Polinomios de Newton.
- **RF-03 (Calibración Automática):** El sistema debe estimar automáticamente $(\beta, \gamma)$ (y $\sigma$ en SEIR cuando exista columna `E`) mediante mínimos cuadrados resueltos por Eliminación Gaussiana o Factorización LU.
- **RF-04 (Simulación Compartimental RK4):** El simulador debe resolver modelos SIR y SEIR tanto desde datos calibrados como por ingreso manual de $(S_0, E_0, I_0, R_0, \beta, \sigma, \gamma, T, h)$.
- **RF-05 (Control de Intervenciones en Tiempo Real):** La interfaz debe proveer controles interactivos para definir el día de intervención, porcentaje de reducción de $\beta$ y tasa diaria de vacunación $\nu$.
- **RF-06 (Visualización e Indicadores):** Se deben graficar superpuestos los datos crudos, los puntos interpolados, la línea base RK4 y la proyección con intervención, mostrando $R_0$, pico de infectados, día del pico, camas hospitalarias y tasa de ataque.
- **RF-07 (Exportación de Resultados):** El usuario debe poder descargar la tabla numérica RK4 en formato `.csv` y las gráficas generadas en `.png` de alta resolución.

### 6.2 Requerimientos No Funcionales (RNF)
- **RNF-01 (Independencia Numérica):** Implementación 100% en Python 3.14; `numpy` restringido al manejo de arreglos y `matplotlib` a gráficos, prohibiendo `scipy`, `numpy.linalg` y `np.polyfit`.
- **RNF-02 (Arquitectura Modular):** Separación estricta entre algoritmos numéricos (`src/numerics/`), modelos de dominio (`src/models/`) y capa de presentación (`src/ui/`).
- **RNF-03 (Documentación y Complejidad):** Todas las funciones públicas deben contar con *docstrings* detallando parámetros, retornos, excepciones y complejidad temporal/espacial.
- **RNF-04 (Rendimiento):** El ciclo completo de reconstrucción, calibración y simulación ($T \le 365$, $h = 0.25$) debe ejecutarse en menos de $200\text{ ms}$.
- **RNF-05 (Manejo Robusto de Excepciones):** El sistema debe capturar e informar sin colapsar matrices singulares (`SingularMatrixError`), archivos CSV corruptos (`DatasetFormatError`), pasos $h \le 0$ y poblaciones negativas.

---

## 7. Arquitectura del Sistema y Plan de Trabajo

### 7.1 Pipeline Secuencial y Arquitectura Modular

```text
+-----------------------+     +------------------------+     +---------------------------+
|   CSV Clínico Crudo   | --> |  Etapa 1: Interpolación | --> |  Etapa 2: Sistemas Lineales|
| (20% vacíos fin sem.) |     |  Splines / Newton      |     |  Mín. Cuadrados (Gauss/LU)|
+-----------------------+     +------------------------+     +---------------------------+
                                                                           |
                                                                           v
+-----------------------+     +------------------------+     +---------------------------+
| Exportación CSV / PNG | <-- | Interfaz Streamlit UI  | <-- |  Etapa 3: Solver RK4      |
| y Métricas (R0, Pico) |     | Sliders Intervención   |     |  Modelos SIR / SEIR       |
+-----------------------+     +------------------------+     +---------------------------+
```

- **`src/numerics/interpolation.py`**: `NaturalCubicSpline`, `_solve_tridiagonal_thomas`, `newton_divided_differences`, `reconstruct_time_series`.
- **`src/numerics/linear_systems.py`**: `gaussian_elimination_partial_pivoting`, `lu_factorization_doolittle`, `solve_lu`, `solve_least_squares`, `estimate_condition_number_inf`.
- **`src/numerics/rk4_solver.py`**: `rk4_step`, `rk4_solve`.
- **`src/models/epidemic_models.py`**: `SIRModel`, `SEIRModel`, `load_epidemic_csv`, `calibrate_sir_parameters`, `calibrate_seir_parameters`, `run_epidemic_pipeline`.
- **`src/ui/app.py`**: Aplicación Streamlit conectada al pipeline y controles de exportación.

### 7.2 Cronograma de Actividades (Diagrama de Gantt)

| Actividad / Fase | 26/11 | 27/11 | 28/11 | 29/11 | 30/11 | 01/12 | 02/12 | 03/12 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **F1:** Modelado SIR/SEIR y datasets sintéticos | ██ | ██ | | | | | | |
| **F1:** Núcleo numérico (Splines, Gauss/LU, RK4) | | ██ | ██ | | | | | |
| **F2:** Pruebas unitarias, convergencia y QA | | | | ██ | ██ | | | |
| **F3:** Desarrollo GUI Streamlit y tag `v0.9-beta` | | | | | ██ | ██ | | |
| **F4:** Reporte QA, Paper IEEE, Guion y `v1.0-release` | | | | | | | ██ | ██ |
