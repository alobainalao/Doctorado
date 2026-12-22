# Simulador ADR / MRMT — línea «sin sumidero»

> Rama `main`: modelo sin término explícito de sumidero $W_-$, con almacenamiento $-S_s\,\partial_t h\,C$ y salida
> libre en $\Gamma_{\rm out}$, en dos discretizaciones (RBF-FD «bfr» y elementos finitos «fenicsx») sobre la misma malla.
> Ver `docs/resultados_modelo_nuevo.md`, `docs/parametros_nitrato.md` y `docs/adjunto_sin_sumidero.pdf`
> (`docs/EQUIVALENCIAS_LEGACY.md` y `docs/PENDIENTES.md` están en `archivo/docs/`). Benchmarks del libro en `benchmarks_libro/`.
> El material histórico (scripts legacy, auditorías, experimentos resueltos y las métricas de las corridas borradas)
> está en `archivo/` (ver `archivo/README.md`); el estado anterior a la limpieza del 12-nov-2026 está en el tag
> `antes-limpieza-2026-11-12`.

Simulación numérica de flujo y transporte en medios porosos (contaminación en
acuíferos), con:

- ADR clásico
- MRMT (multi-rate mass transfer)
- Control óptimo por método adjunto

## Características

- Discretización espacial con RBF-FD
- Interfaz web con Streamlit
- Comparación de curvas de llegada (BTCs)

## Estructura

- `preprocessing/`: generación de matrices y malla (`malla_conos.py`, `malla_compartida.py`)
- `funtions/`: núcleo BFR (RBF-FD): operadores, paso de tiempo, adjunto, optimizador. El nombre del paquete
  conserva la errata histórica; renombrarlo toca ~70 archivos, por eso no se ha hecho
- `fenicsx/`: backend de elementos finitos (directo, adjunto, malla)
- `view/`, `visualization/`: gráficas y animaciones (`view/animation.py` reexporta de `funtions/optimizacion_bfr.py`)
- `postprocessing/`: curvas de llegada (BTCs)
- `config/`: parámetros (`default.json` = benchmark estándar, no tocar) y variantes de las series en `nitrato_*.json`
- `experimentos/`: lanzador único BFR vs FEniCS (catálogo, comparación, optimización) — ver `experimentos/README.md`
- `benchmarks_libro/`, `tests/`: bancos de verificación (Manzoni, Taylor, banco 1D)
- `scripts/`: exportación a presentaciones, animaciones y métricas; `figures/` = salidas
- `docs/`: notas y documentos técnicos vigentes; lo obsoleto, en `archivo/`
- `data/`: entradas y salidas de corridas (no están en git)

## Uso

CLI (parámetros desde `config/default.json`):

```bash
python run.py
```

Interfaz web:

```bash
conda activate bfr_env
streamlit run app.py
```

`run_type` en la configuración selecciona `standard` (simulación directa) u
`optimization` (control óptimo adjunto).

## Validación del gradiente adjunto (checkpoint)

**Estado: ✅ PASADO** (2026-08-25)

El método adjunto implementado en `funtions/utils.py` (`grad_Q`, `grad_zp`) fue
validado contra diferencias finitas centradas sobre `compute_functional` (Sec. 8
de `articulos/optimizacion-adjunto/optimizacion+adjunto.tex`).

**Criterio de aceptación:** error relativo mínimo < 10⁻³ sobre la curva
error vs. δ (log-log) para cada componente del gradiente.

**Resultados obtenidos** (`tests/gradient_checkpoint.py`, `T=5 pasos`, `spacing=60`):

| Componente | Error relativo mínimo | Estado |
|---|---|---|
| `grad_Q[t_0]` | ≪ 10⁻¹⁰ | ✅ OK |
| `grad_Q[t_medio]` | ≪ 10⁻¹⁰ | ✅ OK |
| `grad_Q[t_fin]` | ~10⁻¹² | ✅ OK |
| `grad_zp` | ~10⁻¹⁵ (precisión de máquina) | ✅ OK |

Figura: `tests/gradient_checkpoint.png`.

Las corridas de `conjugate_gradient`/`nonlinear_cg`/`optimize_bfr` generadas
**antes de 2026-08-15** usan el gradiente con signo incorrecto (bug D1,
corregido en `utils.py:grad_Q,grad_zp`) — deben descartarse/repetirse.

## Scripts de análisis (sem 3)

```bash
conda activate bfr_env

# 3 escenarios de optimización base (Pista A, Mes 2)
python -m scripts.optimization_scenarios

# Barrido γ para frente de Pareto (Pista A, Mes 2-3)
python -m scripts.pareto_sweep
```
