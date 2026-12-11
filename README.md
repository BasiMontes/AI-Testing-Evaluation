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

## Siguientes incrementos

1. ✅ Incremento 1: treinta casos, checks deterministas, sin juez.
2. Un rubric juez, calibrado con 30 etiquetas humanas y tasa de acuerdo.
3. Consistencia y robustez: repetir cada caso 3 veces y añadir set de paráfrasis.
4. Reporte de regresión: comparar dos versiones de modelo/prompt con deltas por dimensión.
