"""CLI del harness de evaluación (Project C)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .dataset import load_dataset
from .evaluators.deterministic import EVALUATORS
from .report import write_html, write_json
from .engine import run_evaluation
from .runner import HttpAdapter, ProjectBAdapter


def _build_adapter(sut: dict, config: dict) -> object:
    kind = sut.get("adapter", "http")
    if kind == "http":
        return HttpAdapter(
            base_url=sut.get("base_url", "http://localhost:8000"),
            endpoint=sut.get("endpoint", "/evaluate"),
            timeout_seconds=sut.get("timeout_seconds", 30),
        )
    if kind == "project_b":
        return ProjectBAdapter(
            repo_path=sut.get("repo_path", "."),
            stage=sut.get("stage", "analyze"),
        )
    raise ValueError(f"adaptador desconocido: {kind}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ai-eval",
        description="AI Testing & Evaluation harness (Project C) — Incremento 1",
    )
    parser.add_argument("--config", default="config/eval.json", help="ruta al archivo de configuración")
    parser.add_argument("--dataset", help="sobrescribe la ruta del dataset")
    parser.add_argument("--output", default="reports", help="directorio de reportes")
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"config no encontrado: {config_path}", file=sys.stderr)
        return 1
    config = json.loads(config_path.read_text(encoding="utf-8"))

    dataset_path = args.dataset or config.get("dataset", "datasets/increment_1.jsonl")
    evaluator_names = config.get("evaluators", list(EVALUATORS.keys()))
    budget = config.get("budget", {})
    budget_max_ms = budget.get("max_latency_ms", 2000)

    adapter = _build_adapter(config.get("system_under_test", {}), config)

    print(f"Ejecutando evaluación: {config.get('name', 'increment-1')}")
    print(f"Dataset: {dataset_path}")
    print(f"Evaluadores: {', '.join(evaluator_names)}")
    print(f"Presupuesto de latencia: {budget_max_ms} ms")
    print()

    try:
        run = run_evaluation(
            dataset_path=dataset_path,
            adapter=adapter,
            evaluator_names=evaluator_names,
            budget_max_ms=budget_max_ms,
            system_under_test="http-adapter",
        )
    except Exception as exc:  # noqa: BLE001 - CLI surface error
        print(f"error ejecutando la evaluación: {exc}", file=sys.stderr)
        return 1

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{run.name}_results.json"
    html_path = out_dir / f"{run.name}_report.html"
    write_json(run, json_path)
    write_html(run, html_path)

    print()
    print(f"Casos totales: {run.total_cases}")
    print(f"Pasaron: {run.passed}")
    print(f"Fallaron: {run.failed}")
    print(f"Tasa de acierto: {run.pass_rate}%")
    print(f"Latencia media: {run.average_latency_ms} ms")
    print(f"Reporte JSON: {json_path}")
    print(f"Reporte HTML: {html_path}")
    return 0 if run.failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
