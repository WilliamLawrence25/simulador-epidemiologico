# Guion de Exposición Oral (Sustentación Final: 12–15 Minutos)

**Proyecto:** Simulador Epidemiológico Compartimental (SIR/SEIR) mediante RK4, Calibrado por Interpolación y Sistemas Lineales  
**Ponente:** William Herderson Choquehuanca Berna  
**Duración Total Estimada:** 14 minutos (12 min exposición + 2–3 min preguntas del jurado)

---

## Bloque 1: Gancho y Planteamiento del Problema (2:00 min)

* **Diapositiva 1–2 (Contexto y Gancho):**
  > "Buenos días miembros del jurado y docente. Imaginemos que un brote respiratorio comienza en un campus universitario de 10,000 estudiantes. El lunes tenemos 150 casos, el viernes 380, pero el sábado y domingo las oficinas de registro cierran: tenemos un **vacío del 20% de los datos**, el famoso *efecto fin de semana*. Si intentamos proyectar cuándo colapsará el tópico universitario usando datos incompletos o cajas negras sin validar, nuestra predicción de camas hospitalarias fallará."

* **Ideas clave a destacar:**
  - Tres desafíos de ingeniería numérica:
    1. **EDOs no lineales sin solución analítica cerrada** (término $\frac{\beta}{N} S I$).
    2. **Incertidumbre en parámetros locales** ($\beta$ de contagio y $\gamma$ de recuperación cambian en cada población).
    3. **Series clínicas discontinuas** (20% de días vacíos impiden calibrar directamente).
  - **Restricción cumplida:** Todo el núcleo matemático fue programado **desde cero en Python**, sin `scipy`, `numpy.linalg.solve` ni `np.polyfit`.

---

## Bloque 2: Solución Matemática y Pipeline de 3 Etapas (3:00 min)

* **Diapositiva 3 (Diagrama de Flujo del Pipeline):**
  > "Para resolver esto, diseñamos un *pipeline* secuencial donde la salida de un método numérico alimenta directamente al siguiente:"

  1. **Etapa 1 — Interpolación (`src/numerics/interpolation.py`):**
     - Usamos **Splines Cúbicos Naturales** (con el algoritmo de Thomas en $O(n)$) y también incluimos **Polinomio de Newton** como contraste.
     - Reconstruyen los días de fin de semana con curvas suaves $C^2$ sin las oscilaciones de Runge de polinomios de grado alto.
  2. **Etapa 2 — Sistemas Lineales (`src/numerics/linear_systems.py`):**
     - Integramos las ecuaciones del modelo por regla del trapecio en cada intervalo diario para formar un sistema sobredeterminado $A\theta \approx b$ lineal en $\beta$ y $\gamma$.
     - Formulamos las ecuaciones normales $(A^T A)\theta = A^T b$ y las resolvemos con **Eliminación Gaussiana con pivoteo parcial** o **Factorización LU de Doolittle ($PA=LU$)**.
  3. **Etapa 3 — Integración RK4 (`src/numerics/rk4_solver.py` + `src/models/epidemic_models.py`):**
     - Con $\hat{\beta}$ y $\hat{\gamma}$ calibrados, integramos el sistema acoplado **SIR o SEIR** usando **Runge-Kutta de 4to Orden (RK4)** con paso $h = 0.25$ días, evaluando $k_1, k_2, k_3, k_4$ en cada paso.

---

## Bloque 3: Demo en Vivo del Software en Streamlit (4:30 min)

* **Preparación previa (antes de hablar):** Tener abierta la terminal en la raíz del proyecto y ejecutar `python main.py` (o tener lista la pestaña en `http://localhost:8501`).

* **Paso 1 — Carga de dataset con 20% de vacíos (1:00 min):**
  - Mostrar la barra lateral: Modo `"Dataset CSV (Pipeline automático)"`, Modelo `"SIR"`, Interpolación `"Splines Cúbicos Naturales"`, Solucionador `"Eliminación Gaussiana"`, `h = 0.25`, `T = 60` (o `75`).
  - Seleccionar `"Campus Universitario SIR (20% datos faltantes - Fin de semana)"`.
  - Señalar en la gráfica las **cruces rosas (`x`)**: son exactamente los fines de semana reconstruidos por el Spline sobre los puntos observados.

* **Paso 2 — Calibración automática y KPIs (1:00 min):**
  - Mostrar los indicadores superiores calculados en milisegundos:
    - $\hat{\beta} = 0.4204$, $\hat{\gamma} = 0.1400$, **$R_0 = 3.002$** (frente a los reales $\beta=0.42, \gamma=0.14, R_0=3.0$).
    - **RMSE frente al dataset completo:** solo **$5.63$ casos** en una población de $10{,}000$ ($0.056\%$).
    - **Error de conservación $|S+I+R-N|$:** $1.09 \times 10^{-11}$.

* **Paso 3 — Simulación de intervención en tiempo real (1:30 min):**
  - Activar `"Activar intervención"`, fijar **Día de inicio = 12**, **Reducción de $\beta$ = 45%** (cuarentena/clases virtuales) y **Tasa de vacunación = 0.010**.
  - Cambiar a la pestaña **"Comparativa de Intervención I(t)"**: mostrar en vivo cómo la curva roja se aplana frente a la línea base gris punteada, bajando el pico de **$3{,}024$ a $1{,}343$ infectados** (**$-55.6\%$**) y reduciendo las camas requeridas de **$151$ a $67$**.

* **Paso 4 — Modelo SEIR y Exportación (1:00 min):**
  - Cambiar el selector de modelo a **SEIR** y elegir `"Brote Urbano SEIR (20% datos faltantes)"` ($N=50{,}000$). Mostrar la curva naranja $E(t)$ de expuestos latentes y cómo una intervención en el día 20 baja el pico de $12{,}017$ a $4{,}339$ casos ($-63.9\%$).
  - Mostrar la pestaña **"Tabla Numérica RK4"** y hacer clic en los botones **"Descargar Tabla Numérica RK4 (.csv)"** y **"Descargar Gráfica Compartimental (.png)"**.
  - (Opcional rápido si da tiempo): Poner `h = 0.0` para demostrar el manejo controlado de errores (`st.error` limpio sin caídas).

---

## Bloque 4: Validación Numérica y Resultados de QA (3:00 min)

* **Diapositiva 5–6 (Tablas de Rigor Matemático obtenidas de `pytest`):**
  > "Más allá de que las curvas se vean bien, en Ingeniería y Métodos Numéricos debemos demostrar matemáticamente la convergencia y estabilidad:"

  1. **Interpolación (Splines Cúbicos):** Al duplicar nodos ($n: 11 \to 21 \to 41$), el error máximo frente a $f(x)=\sin(x)+0.5\cos(0.5x)$ cayó de $8.55\times 10^{-4}$ a $1.25\times 10^{-6}$.
  2. **Sistemas Lineales (Estabilidad):** Residuo $\|Ax-b\|_2 = 2.22\times 10^{-16}$ en Gauss y PLU; incluso con la matriz de Hilbert $5\times 5$ ($\kappa_\infty = 943{,}656$), obtuvimos residuo de $5.09\times 10^{-16}$ y error relativo de $6.17\times 10^{-13}$.
  3. **Convergencia RK4 ($h, h/2, h/4$):**
     - En la EDO analítica ($h=0.4 \to 0.2 \to 0.1$), el error se redujo por factores de **$16.96\times$ y $16.47\times$**, demostrando orden empírico **$p = 4.04 \approx 4$**.
     - En el sistema no lineal SIR ($h=1.0 \to 0.5 \to 0.25$), obtuvimos orden empírico **$p = 3.93$** y conservación estricta $|S+I+R-N| \le 5.46\times 10^{-12}$ en cada iteración.
  4. **Suite Automatizada:** **19/19 pruebas unitarias, de integración y de UI aprobadas** con `pytest`.

---

## Bloque 5: Conclusiones y Preguntas del Jurado (2:00 min)

* **Síntesis Final:**
  > "En conclusión, logramos un simulador epidemiológico SIR/SEIR 100% auditable, libre de cajas negras, capaz de reconstruir vacíos del 20% con precisión menor al 0.06% de RMSE, calibrar parámetros mediante mínimos cuadrados y cuantificar el impacto de medidas sanitarias con convergencia de cuarto orden. Como trabajo futuro, el núcleo está listo para incorporar paso adaptativo Runge-Kutta-Fehlberg (RKF45) y redes acopladas entre regiones. Muchas gracias, quedo atento a sus preguntas."

* **Banco de Respuestas Rápidas para Preguntas Probables del Jurado:**
  - *¿Por qué Splines Cúbicos en lugar de Lagrange/Newton para los 60 días?*  
    Porque un polinomio único de grado 47 oscila violentamente en los extremos (fenómeno de Runge); los Splines Cúbicos unen tramos de grado 3 con continuidad $C^2$ en tiempo lineal $O(n)$.
  - *¿Por qué usaron integración trapezoidal en la calibración en vez de derivadas numéricas directas?*  
    Porque la diferenciación numérica amplifica el ruido de reporte diario; integrar las EDOs por trapecios suaviza el ruido manteniendo un sistema lineal exacto en $\beta$ y $\gamma$.
  - *¿Cómo garantizan que `S + I + R = N` no se pierda?*  
    Analíticamente $\frac{d}{dt}(S+I+R) = 0$ en cada evaluación de `rhs`, y RK4 conserva invariantes lineales exactamente salvo redondeo de punto flotante ($\sim 10^{-11}$).
