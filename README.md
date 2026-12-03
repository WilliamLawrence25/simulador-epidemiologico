# Simulador Epidemiológico Compartimental (SIR / SEIR)

Implementación computacional completa desde cero de un simulador epidemiológico basado en **Análisis Numérico** (GUIA-PRLD-011 — Universidad Nacional de San Agustín de Arequipa), integrando un pipeline de tres etapas sin librerías de caja negra (`scipy`, `numpy.linalg.solve`, `np.polyfit`):

1. **Etapa 1 — Reconstrucción de Datos Clínicos (`src/numerics/interpolation.py`)**: Splines Cúbicos Naturales (algoritmo de Thomas $O(n)$) e Interpolación Polinómica de Newton (diferencias divididas) para rellenar vacíos temporales ("efecto fin de semana").
2. **Etapa 2 — Calibración de Parámetros (`src/numerics/linear_systems.py`)**: Formulación de mínimos cuadrados lineales $(A^T A)x = A^T b$ resueltos mediante Eliminación Gaussiana con pivoteo parcial o Factorización LU de Doolittle ($PA=LU$) para estimar $\beta$, $\gamma$ y $\sigma$.
3. **Etapa 3 — Integración Temporal (`src/numerics/rk4_solver.py` y `src/models/epidemic_models.py`)**: Solver vectorial de Runge-Kutta de 4to orden (RK4) para sistemas acoplados SIR y SEIR, con soporte para escenarios dinámicos de cuarentena y vacunación.

## Estructura del Repositorio

```text
simulador-epidemiologico/
├── data/
│   ├── campus_sir_complete.csv          # Referencia completa SIR (N=10,000, 60 días)
│   ├── campus_sir_missing_20pct.csv     # SIR con 20% de días faltantes (fines de semana)
│   ├── city_seir_complete.csv           # Referencia completa SEIR (N=50,000, 75 días)
│   └── city_seir_missing_20pct.csv      # SEIR con 20% de días faltantes
├── docs/
│   ├── entregable1_perfil_proyecto.md   # Perfil, SRS y arquitectura del sistema
│   ├── entregable2_reporte_qa.md        # Reporte de QA, convergencia y validación
│   ├── paper_ieee.tex                   # Paper científico IEEE a dos columnas
│   └── guion_exposicion.md              # Guion de sustentación oral (12-15 min)
├── src/
│   ├── numerics/
│   │   ├── interpolation.py             # Splines Cúbicos Naturales y Newton
│   │   ├── linear_systems.py            # Mínimos cuadrados, Gauss y LU
│   │   └── rk4_solver.py                # Integrador vectorial RK4
│   ├── models/
│   │   └── epidemic_models.py           # Modelos SIR/SEIR, CSV I/O y pipeline
│   └── ui/
│       └── app.py                       # Interfaz web interactiva en Streamlit
├── tests/                               # Suite automatizada en pytest
├── main.py                              # Punto de entrada CLI / GUI
├── pytest.ini
├── requirements.txt
└── README.md
```

## Instalación

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Ejecución

### Iniciar la Interfaz Gráfica (Streamlit)
```bash
python main.py
# o directamente:
streamlit run src/ui/app.py
```

### Verificación rápida del Pipeline (CLI)
```bash
python main.py --check
```

### Ejecutar Suite de Pruebas QA (`pytest`)
```bash
pytest -v
```
