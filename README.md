# Proyecto C — AI Testing & Evaluation

Harness de evaluación de productos de IA. Produce **evidencia, no solo una puntuación sin contexto**.

## Objetivo

Evaluar comportamiento de IA en dimensiones que las aserciones tradicionales no capturan: relevancia, alucinaciones, consistencia, robustez, seguridad y salida estructurada. Los resultados se comparan contra una línea base (baseline) para detectar regresiones con intervalos de confianza.

## Método (Incremento 1)

1. **Dataset primero**: 30 casos con input, expected_behavior, rubric, provenance y tags.
2. **Checks deterministas primero**: schema JSON, exact match, field checks, keyword relevance, safety blocklist, latency budget. Sin juez todavía.
3. **Reporte por caso y agregado**: JSON y HTML con cada fallo y su evidencia.
4. **Línea base**: `baselines/increment_1_v1.json` para comparar ejecuciones.

## Estructura

```
datasets/          Casos versionados (JSONL con provenance y tags)
evaluators/        Checks deterministas (juez en incrementos futuros)
runner/            Adaptadores: HTTP API y Project B
reports/           Salida JSON y HTML por ejecución
baselines/         Resultados comprometidos para comparación de regresión
config/            Modelo, prompt, temperature, seed, presupuesto, concurrencia
```

## Instalación

```bash
cd ~/AI-Testing-Evaluation
uv venv
uv sync
uv run ai-eval --help
```

## Ejecutar el Incremento 1

El incremento 1 usa un adaptador HTTP por defecto apuntando a `http://localhost:8000/evaluate`. Para una ejecución de humo sin servidor real, se puede usar un adaptador falso o iniciar el sistema bajo prueba primero.

```bash
uv run ai-eval --config config/eval.json
```

Reportes generados en `reports/`:
- `increment-1_results.json`
- `increment-1_report.html`

## Conexión con Project B y Project A

- **Project A** (`fresco-qa`): capa de ejecución determinista. Corre las pruebas y produce traces.
- **Project B**: usa A como herramienta. Analiza requisitos, diseña casos y genera automatización. B es un sistema bajo prueba para C.
- **Project C**: evalúa comportamiento de IA. Puede puntuar el análisis de requisitos, la calidad de escenarios y las explicaciones de fallo de B. El reporte de regresión de C puede bloquear un cambio al prompt o modelo de B.

B no es el único juez de su propio trabajo: los resultados deterministas de A y la revisión humana son la ground truth.

## Riesgos y mitigaciones

- **Sesgo del juez**: calibrar contra humanos, usar múltiples jueves en casos de alto riesgo, rotar orden de candidatos.
- **Fuga de dataset / sobreajuste**: mantener un set de holdout. No ajustar prompts sobre los mismos casos que se reportan.
- **Deriva del modelo**: pinnear versiones del modelo y registrar parámetros.
- **Ruido estadístico**: usar suficientes casos y reportar intervalos de confianza.
- **Privacidad**: usar datos sintéticos o redactados. Nunca enviar datos reales de clientes a un modelo externo.
- **Coste**: cachear respuestas, presupuestar cada ejecución y muestrear cuando la cobertura completa no sea necesaria.

## Estado de los incrementos

1. ✅ Incremento 1: treinta casos, checks deterministas, sin juez.
2. ✅ Incremento 2: juez rubrico, calibrado con 30 etiquetas humanas, tasa de acuerdo y casos de desacuerdo.
3. ✅ Incremento 3: consistencia (N repeticiones por caso) y robustez (set de paráfrasis), con varianza y tasas.
4. ✅ Incremento 4: reporte de regresión entre dos ejecuciones, deltas por dimensión, coste y latencia.
5. ✅ Incremento 5: integración con CI — ejecución bloqueada si hay regresiones contra baseline.
6. ✅ Incremento 6: intervalos de confianza y significancia — el gate solo bloquea caídas estadísticamente significativas.

## Incremento 4 — Reporte de regresión

### Qué añade

- `src/ai_testing_eval/regression.py`: compara dos ejecuciones (`RunResult`) y produce:
  - `pass_rate_delta`: diferencia en puntos porcentuales entre baseline y nuevo.
  - `dimension_deltas`: delta de pass_rate por cada dimensión (accuracy, relevance, safety, etc.).
  - `regressions`: casos que pasaban en el baseline y fallan en el nuevo (regresiones reales).
  - `improvements`: casos que fallaban en el baseline y pasan en el nuevo.
  - `latency_delta_ms` y `cost_delta_usd`: deltas de latencia media y coste.
- `src/ai_testing_eval/cli.py`: subcomando `ai-eval regression --baseline <json> --new <json>`.
- `RunResult.cost_usd`: campo opcional para registrar el coste de una ejecución.

### Ejecutar una comparación de regresión

```bash
uv run ai-eval regression \
  --baseline reports/baseline_results.json \
  --new reports/new_results.json \
  --output reports
```

El reporte se escribe en `reports/regression_report.json` con:
- `pass_rate_baseline`, `pass_rate_new`, `pass_rate_delta`
- `dimension_deltas`: por dimensión, tasas baseline/nuevo y delta
- `regressions`: casos que pasaban y ahora fallan (con detalles de checks fallados en ambas ejecuciones)
- `improvements`: casos que fallaban y ahora pasan
- `latency_delta_ms`, `cost_delta_usd`

### Conexión con A y B

El reporte de regresión de C puede usarse como **gate de CI** para cambios en B: si un cambio al prompt o modelo de B introduce regresiones en las dimensiones evaluadas por C, el run de regresión las detecta y puede bloquear el despliegue. Los resultados deterministas de A siguen siendo la ground truth para los casos que se pueden verificar sin un juez.

## Incremento 2 — Juez rubrico calibrado

### Qué añade

- `src/ai_testing_eval/llm.py`: cliente LLM mínimo (OpenAI-compatible chat/completions, modo JSON, temperature 0, cache de respuestas por hash de prompt).
- `src/ai_testing_eval/judge.py`: `RubricJudge` que evalúa si la salida del SUT cumple una rúbrica dada la entrada y el comportamiento esperado. Devuelve veredicto (pass/fail), confianza (0-1) y justificación.
- `datasets/calibration.jsonl`: 30 casos con `human_label` (pass/fail) asignado por una persona — la verdad de fondo para calibrar.
- `src/ai_testing_eval/calibration.py`: ejecuta el juez sobre cada caso de calibración, compara con `human_label`, calcula tasa de acuerdo y lista los casos de desacuerdo.
- `src/ai_testing_eval/cli.py`: subcomando `ai-eval calibrate` para ejecutar la calibración.

### Ejecutar la calibración

Requiere configuración del juez en `config/eval.json` (o variables de entorno `QA_MODEL_API_KEY`, `QA_MODEL_NAME`, `QA_MODEL_BASE_URL`):

```bash
uv run ai-eval calibrate --config config/eval.json
```

El reporte se escribe en `reports/calibration_results.json` con:
- `total_cases`, `agreements`, `disagreements`, `agreement_rate`
- `disagreement_details`: casos donde el juez y el humano discrepan, con confianza y justificación del juez.

### Conexión con A y B

Como en el Incremento 1: A ejecuta determinísticamente, B diseña y automatiza, C evalúa el comportamiento de IA. El juez de C puede puntuar el análisis de requisitos, escenarios y explicaciones de fallo de B, pero B no es el único juez de su propio trabajo.

## Incremento 3 — Consistencia y robustez

### Qué añade

- `src/ai_testing_eval/consistency.py`: motor de ejecución repetida y medición de varianza.
  - **Consistencia**: cada caso se ejecuta N veces (default 3). Un caso es consistente si todas las repeticiones dan el mismo veredicto (todas pasan o todas fallan).
  - **Robustez**: cada paráfrasis de un caso se ejecuta y se compara su veredicto con el del input original. Una paráfrasis es robusta si mantiene el mismo veredicto.
- `datasets/paraphrases.jsonl`: 15 paráfrasis de casos del Incremento 1 (inputs reescritos, mismo expected_behavior).
- `src/ai_testing_eval/cli.py`: subcomando `ai-eval consistency` con `--repetitions`, `--paraphrases`, `--dataset`.
- `reports/consistency-results.json`: reporte con tasa de consistencia, varianza media, casos inconsistentes, tasa de robustez y paráfrasis no robustas.

### Ejecutar consistencia y robustez

```bash
uv run ai-eval consistency --config config/eval.json --repetitions 3
```

Opciones:
- `--repetitions N`: número de repeticiones por caso (default: 3)
- `--paraphrases <ruta>`: dataset de paráfrasis (default: `datasets/paraphrases.jsonl`)
- `--dataset <ruta>`: dataset de casos (default: `datasets/increment_1.jsonl`)

### Métricas reportadas

- `consistency_rate`: % de casos con veredicto estable en todas las repeticiones
- `average_variance`: varianza media (0.0 consistente, 1.0 inconsistente)
- `robustness_rate`: % de paráfrasis que mantienen el veredicto del original
- `inconsistent_cases`: lista de casos con veredicto inestable
- `non_robust_paraphrases`: lista de paráfrasis que cambian el veredicto

### Conexión con A y B

Como en los incrementos anteriores: A ejecuta determinísticamente, B diseña y automatiza, C evalúa el comportamiento de IA. La consistencia y robustez son críticas para juzgar si el comportamiento de B (o cualquier sistema bajo prueba) es confiable ante reejecuciones y reescrituras de entrada.

## Incremento 5 — Integración con CI

### Qué añade

- `src/ai_testing_eval/ci.py`: módulo `run_ci_check()` que ejecuta una evaluación contra un sistema bajo prueba, compara con el baseline comprometido en `baselines/` y bloquea (salida con código != 0) si hay regresiones.
- `.github/workflows/ci.yml`: workflow de GitHub Actions que levanta un mock SUT, ejecuta `ai-eval eval`, guarda los resultados como artifact y ejecuta `ai-eval ci` contra el baseline comprometido.
- `tests/mock_sut.py`: sistema bajo prueba simulado para el workflow de CI (responde a POST /evaluate con salidas predecibles).
- `tests/test_ci.py`: 3 tests de integración con CI.
- Subcomando CLI: `ai-eval ci --config config/ci.json --baseline baselines/increment_1_v1.json`.

### Ejecutar el check de CI

```bash
uv run ai-eval ci \
  --config config/ci.json \
  --baseline baselines/increment_1_v1.json \
  --output reports
```

El comando devuelve:
- `0` si no hay regresiones (CI pasa).
- `1` si hay regresiones (CI bloqueado).

### Conexión con Project B

El reporte de regresión de C puede usarse como **gate de CI** para cambios en B: si un cambio al prompt o modelo de B introduce regresiones en las dimensiones evaluadas por C, el run de CI las detecta y bloquea el merge. Los resultados deterministas de A siguen siendo la ground truth para los casos que se pueden verificar sin un juez.

## Incremento 6 — Intervalos de confianza y significancia en el gate

### Qué añade

- `src/ai_testing_eval/stats.py`: intervalo de Wilson para una proporción y test z bilateral para la diferencia entre dos proporciones, con intervalo de confianza de la diferencia. El z-score se calcula con `statistics.NormalDist`, así que cualquier nivel de confianza es válido.
- `src/ai_testing_eval/regression.py`: `compare_runs(..., confidence=0.95)` registra `confidence_level`, `baseline_ci`, `new_ci`, `z_test` (z, p-valor, diferencia e IC) e `is_statistically_significant`.
- `src/ai_testing_eval/ci.py`: el gate solo bloquea cuando la caída de pass_rate es estadísticamente significativa. Una regresión individual que no alcanza significancia se reporta como advertencia y no rompe el merge.
- `config/eval.json`: bloque `statistics.confidence_level` (por defecto `0.95`). `config/ci.json` aplica la misma configuración contra el mock SUT del workflow (puerto 8765).

### Cómo decide el gate

| Situación | Resultado |
| --- | --- |
| Sin regresiones | `0` — CI OK |
| Regresiones, caída no significativa | `0` — CI OK con advertencia |
| Caída de pass_rate significativa (`p < 1 - confidence`) | `1` — CI bloqueado |

El reporte `ci_regression_report.json` incluye el nivel de confianza y los intervalos, de modo que el veredicto se puede reproducir con los mismos parámetros. Con pocos casos, una regresión real puede no ser significativa: el gate la muestra como advertencia en vez de bloquear por ruido. Para aumentarla potencia, se añaden casos al dataset o se sube el nivel de confianza de forma deliberada.

### Ejecutar

```bash
uv run ai-eval ci \
  --config config/ci.json \
  --baseline baselines/increment_1_v1.json \
  --output reports
```

Salida relevante:

```text
Baseline: 100.0% (30/30)
Nuevo:    93.33% (28/30)
Delta:    -6.67 puntos porcentuales
Confianza: 95%
Baseline CI: [0.886, 1.000]
Nuevo CI:    [0.787, 0.985]
Diferencia: -0.067 (IC [-0.154, +0.021], p=0.1421)
```

En este ejemplo la caída no es significativa y el gate no bloquea, pero deja la regresión visible en el reporte.

### Pruebas

- `tests/test_stats.py`: intervalos de Wilson, z-test, entradas inválidas y niveles de confianza.
- `tests/test_ci.py`: caída significativa bloquea, caída pequeña no bloquea y el nivel de confianza se lee de la configuración.
- `tests/test_regression.py`: los campos estadísticos llegan al reporte JSON.
