"""Integración con CI (Incremento 5).

El subcomando `ai-eval ci` ejecuta una evaluación contra un sistema bajo
prueba, compara con el baseline comprometido en `baselines/` y bloquea
(salida con código != 0) si hay regresiones. Está pensado para usarse como
paso de CI en Project B y en cualquier otro sistema bajo prueba evaluado por C.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from .engine import run_evaluation
from .regression import compare_runs, load_run_from_json, write_json as write_regression_json
from .report import write_json as write_run_json
from .runner import HttpAdapter, ProjectBAdapter


def _build_adapter(sut: dict, config: dict) -> object:
    kind = sut.get("adapter", "http")
    if kind == "http":
        from .runner.adapter_http import HttpAdapter

        return HttpAdapter(
            base_url=sut.get("base_url", "http://localhost:8000"),
            endpoint=sut.get("endpoint", "/evaluate"),
            timeout_seconds=sut.get("timeout_seconds", 30),
        )
    if kind == "project_b":
        from .runner.adapter_project_b import ProjectBAdapter

        return ProjectBAdapter(
            repo_path=sut.get("repo_path", "."),
            stage=sut.get("stage", "analyze"),
        )
    raise ValueError(f"adaptador desconocido: {kind}")


def run_ci_check(
    *,
    config_path: str | Path,
    dataset_path: str | Path | None = None,
    baseline_path: str | Path,
    output_dir: str | Path = "reports",
    adapter: object | None = None,
) -> int:
    """Ejecuta el pipeline de CI: eval + comparación contra baseline.

    Devuelve 0 si no hay regresiones, 1 si las hay o hay error.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        print(f"config no encontrado: {config_path}", file=sys.stderr)
        return 1
    config = json.loads(config_path.read_text(encoding="utf-8"))

    dataset_path = dataset_path or config.get("dataset", "datasets/increment_1.jsonl")
    budget = config.get("budget", {})
    budget_max_ms = budget.get("max_latency_ms", 2000)

    if adapter is None:
        adapter = _build_adapter(config.get("system_under_test", {}), config)

    print(f"Ejecutando evaluación CI: {config.get('name', 'ci-run')}")
    print(f"Dataset: {dataset_path}")
    print(f"Baseline: {baseline_path}")
    print()

    try:
        run = run_evaluation(
            dataset_path=dataset_path,
            adapter=adapter,
            evaluator_names=None,
            budget_max_ms=budget_max_ms,
            system_under_test="ci-run",
        )
    except Exception as exc:  # noqa: BLE001
        print(f"error ejecutando la evaluación: {exc}", file=sys.stderr)
        return 1

    run.finalize()

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    new_json = out_dir / "ci_new_results.json"
    write_run_json(run, new_json)

    try:
        baseline = load_run_from_json(baseline_path)
    except Exception as exc:
        print(f"error cargando baseline: {exc}", file=sys.stderr)
        return 1

    try:
        report = compare_runs(baseline, run)
    except Exception as exc:
        print(f"error comparando contra baseline: {exc}", file=sys.stderr)
        return 1

    regression_json = out_dir / "ci_regression_report.json"
    write_regression_json(report, regression_json)

    print()
    print(f"Baseline: {baseline.pass_rate}% ({baseline.passed}/{baseline.total_cases})")
    print(f"Nuevo:    {run.pass_rate}% ({run.passed}/{run.total_cases})")
    print(f"Delta:    {report.pass_rate_delta} puntos porcentuales")
    print(f"Regresiones: {report.total_regressions}")
    print(f"Mejoras:     {report.total_improvements}")
    if report.latency_delta_ms is not None:
        print(f"Latencia delta: {report.latency_delta_ms} ms")
    if report.cost_delta_usd is not None:
        print(f"Coste delta: ${report.cost_delta_usd:.6f}")
    print(f"Reporte: {regression_json}")
    print()

    if report.regressions:
        print("CI BLOQUEADO: se detectaron regresiones.")
        for r in report.regressions:
            print(f"  REGRESIÓN {r.case_id} [{r.dimension}]: pasaba -> falla")
        return 1

    print("CI OK: no hay regresiones.")
    return 0


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="ai-eval ci",
        description="Ejecuta evaluación CI y compara contra baseline (bloquea si hay regresiones).",
    )
    parser.add_argument("--config", default="config/eval.json")
    parser.add_argument("--dataset", help="sobrescribe la ruta del dataset")
    parser.add_argument("--baseline", required=True, help="ruta al baseline JSON comprometido")
    parser.add_argument("--output", default="reports", help="directorio de reportes")
    args = parser.parse_args(argv)

    return run_ci_check(
        config_path=args.config,
        dataset_path=args.dataset,
        baseline_path=args.baseline,
        output_dir=args.output,
    )


if __name__ == "__main__":
    raise SystemExit(main())
