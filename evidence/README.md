# Evidencia publicada

Snapshots curados de ejecuciones del harness. `reports/` está ignorado por git porque se regenera en cada ejecución; aquí se publica lo que el portfolio necesita para que sus cifras se puedan verificar.

## Contenido

| Archivo | Origen | Qué demuestra |
| --- | --- | --- |
| `increment-1_simulated_results.json` | `ai-eval eval` con `fake-adapter` | Checks deterministas sobre 30 casos: 24 pasan, 6 fallan. Es una simulación didáctica, no un modelo real. |
| `ci_regression_report.json` | `ai-eval ci` contra el mock SUT (puerto 8765) | Gate del Incremento 6: baseline 30/30, nuevo 30/30, Δ 0, p=1.0, sin regresiones. |

## Reglas

- Se copia el JSON completo generado por el harness, sin editar cifras.
- No se publican claves, rutas absolutas ni variables de entorno.
- Un snapshot no se edita: si se regenera la ejecución, se sustituye el archivo y se indica en el commit.
- El adaptador simulado se identifica en el nombre del archivo y en la página.

## Reproducir

```bash
python3 tests/mock_sut.py &
uv run ai-eval ci --config config/ci.json --baseline baselines/increment_1_v1.json --output reports
cp reports/ci_regression_report.json evidence/ci_regression_report.json
```

El reporte de regresión incluye `confidence_level`, los intervalos de Wilson y el test z que justifican la decisión del gate.
