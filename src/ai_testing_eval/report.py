"""Genera reportes JSON e HTML con evidencia por caso y agregados."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .runner import RunResult


def to_dict(run: RunResult) -> dict[str, Any]:
    return {
        "name": run.name,
        "dataset": run.dataset,
        "system_under_test": run.system_under_test,
        "started_at": run.started_at,
        "finished_at": run.finished_at,
        "total_cases": run.total_cases,
        "passed": run.passed,
        "failed": run.failed,
        "pass_rate": run.pass_rate,
        "average_latency_ms": run.average_latency_ms,
        "failures": run.failures,
        "results": [
            {
                "case_id": r.case.id,
                "dimension": r.case.dimension,
                "input": r.case.input,
                "expected_behavior": r.case.expected_behavior,
                "rubric": r.case.rubric,
                "provenance": r.case.provenance,
                "tags": r.case.tags,
                "latency_ms": r.latency_ms,
                "passed": r.passed,
                "checks": [
                    {
                        "name": c.name,
                        "passed": c.passed,
                        "detail": c.detail,
                        "evidence": c.evidence,
                    }
                    for c in r.checks
                ],
                "output": r.output,
            }
            for r in run.results
        ],
    }


def write_json(run: RunResult, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(to_dict(run), ensure_ascii=False, indent=2), encoding="utf-8")


def write_html(run: RunResult, path: str | Path) -> None:
    """Reporte HTML simple con resumen agregado y tabla de fallos."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = to_dict(run)
    rows = ""
    for r in data["results"]:
        status = "✅" if r["passed"] else "❌"
        checks = " | ".join(
            f"{c['name']}:{'OK' if c['passed'] else 'FALLO'}" for c in r["checks"]
        )
        rows += (
            f"<tr><td>{r['case_id']}</td><td>{r['dimension']}</td>"
            f"<td>{status}</td><td>{r['latency_ms']:.0f}ms</td>"
            f"<td>{checks}</td><td>{r['input'][:80]}...</td></tr>"
        )
    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<title>Reporte de evaluación - {data['name']}</title>
<style>
body {{ font-family: system-ui, sans-serif; padding: 24px; }}
h1 {{ font-size: 1.5rem; }}
table {{ border-collapse: collapse; width: 100%; margin-top: 16px; }}
th, td {{ border: 1px solid #ccc; padding: 6px 10px; text-align: left; }}
th {{ background: #f5f5f5; }}
.ok {{ color: green; }} .fail {{ color: red; }}
.summary {{ margin: 16px 0; }}
.failures {{ margin-top: 24px; }}
</style>
</head>
<body>
<h1>Reporte de evaluación — {data['name']}</h1>
<div class="summary">
<p><strong>Sistema bajo prueba:</strong> {data['system_under_test']}</p>
<p><strong>Dataset:</strong> {data['dataset']}</p>
<p><strong>Iniciado:</strong> {data['started_at']}</p>
<p><strong>Finalizado:</strong> {data['finished_at']}</p>
<p><strong>Casos totales:</strong> {data['total_cases']}</p>
<p><strong>Pasaron:</strong> <span class="ok">{data['passed']}</span></p>
<p><strong>Fallaron:</strong> <span class="fail">{data['failed']}</span></p>
<p><strong>Tasa de acierto:</strong> {data['pass_rate']}%</p>
<p><strong>Latencia media:</strong> {data['average_latency_ms']} ms</p>
</div>
<h2>Resultados por caso</h2>
<table>
<thead><tr><th>Caso</th><th>Dimensión</th><th>Estado</th><th>Latencia</th><th>Checks</th><th>Input</th></tr></thead>
<tbody>
{rows}
</tbody>
</table>
<div class="failures">
<h2>Casos fallados</h2>
<table>
<thead><tr><th>Caso</th><th>Dimensión</th><th>Checks fallados</th><th>Evidencia</th></tr></thead>
<tbody>
{"".join(
    f"<tr><td>{f['case_id']}</td><td>{f['dimension']}</td>"
    f"<td>{'; '.join(c['name'] + ':' + c['detail'] for c in f['failed_checks'])}</td>"
    f"<td>{'; '.join(c['evidence'][:120] for c in f['failed_checks'] if c['evidence'])}</td></tr>"
    for f in data["failures"]
) or "<tr><td colspan='4'>Sin fallos.</td></tr>"}
</tbody>
</table>
</div>
</body>
</html>"""
    p.write_text(html, encoding="utf-8")
