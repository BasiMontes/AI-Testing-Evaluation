"""CLI del harness de evaluación (Project C).

Subcomandos:
  eval         Checks deterministas sobre un dataset (Incremento 1).
  calibrate    Juez rubrico contra etiquetas humanas (Incremento 2).
  consistency  Consistencia y robustez con repeticiones y paráfrasis (Incremento 3).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .calibration import run_calibration, write_json as write_calibration_json
from .ci import run_ci_check
from .consistency import run_consistency, write_json as write_consistency_json
from .dataset import load_dataset
from .evaluators.deterministic import EVALUATORS
from .engine import run_evaluation
from .judge import RubricJudge
from .llm import LLMClient
from .regression import compare_runs, load_run_from_json, write_json as write_regression_json
from .report import write_html, write_json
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


def _build_judge(config: dict) -> RubricJudge:
    judge_cfg = config.get("judge", {})
    api_key = judge_cfg.get("api_key") or os.environ.get("QA_MODEL_API_KEY", "")
    model = judge_cfg.get("model") or os.environ.get("QA_MODEL_NAME", "")
    base_url = judge_cfg.get("base_url") or os.environ.get("QA_MODEL_BASE_URL", "")
    temperature = judge_cfg.get("temperature", 0.0)
    if not api_key or not model or not base_url:
        raise ValueError(
            "falta configuración del juez: set QA_MODEL_API_KEY, QA_MODEL_NAME, "
            "QA_MODEL_BASE_URL o la sección [judge] en config/eval.json"
        )
    client = LLMClient(
        api_key=api_key,
        model=model,
        base_url=base_url,
        temperature=temperature,
    )
    return RubricJudge(client)


def _cmd_eval(args: argparse.Namespace) -> int:
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"config no encontrado: {config_path}", file=sys.stderr)
        return 1
    config = json.loads(config_path.read_text(encoding="utf-8"))

    dataset_path = args.dataset or config.get("dataset", "datasets/increment_1.jsonl")
    budget = config.get("budget", {})
    budget_max_ms = budget.get("max_latency_ms", 2000)

    adapter = _build_adapter(config.get("system_under_test", {}), config)

    print(f"Ejecutando evaluación: {config.get('name', 'increment-1')}")
    print(f"Dataset: {dataset_path}")
    print(f"Presupuesto de latencia: {budget_max_ms} ms")
    print()

    try:
        run = run_evaluation(
            dataset_path=dataset_path,
            adapter=adapter,
            evaluator_names=None,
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


def _cmd_calibrate(args: argparse.Namespace) -> int:
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"config no encontrado: {config_path}", file=sys.stderr)
        return 1
    config = json.loads(config_path.read_text(encoding="utf-8"))

    dataset_path = args.dataset or config.get(
        "calibration_dataset", "datasets/calibration.jsonl"
    )

    try:
        judge = _build_judge(config)
    except ValueError as exc:
        print(f"error configurando el juez: {exc}", file=sys.stderr)
        return 1

    adapter = _build_adapter(config.get("system_under_test", {}), config)
    model_name = config.get("judge", {}).get("model", "unknown")

    print(f"Ejecutando calibración del juez: {config.get('name', 'increment-2')}")
    print(f"Dataset de calibración: {dataset_path}")
    print(f"Modelo: {model_name}")
    print()

    try:
        report = run_calibration(
            dataset_path=dataset_path,
            judge=judge,
            adapter=adapter,
            model_name=model_name,
        )
    except Exception as exc:  # noqa: BLE001 - CLI surface error
        print(f"error ejecutando la calibración: {exc}", file=sys.stderr)
        return 1

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "calibration_results.json"
    write_calibration_json(report, json_path)

    print()
    print(f"Casos totales: {report.total_cases}")
    print(f"Acuerdos (juez == humano): {report.agreements}")
    print(f"Desacuerdos: {report.disagreements}")
    print(f"Tasa de acuerdo: {report.agreement_rate}%")
    print(f"Modelo: {report.model}")
    print(f"Reporte JSON: {json_path}")
    for d in report.disagreement_details:
        print(
            f"  DESACUERDO {d['case_id']} [{d['dimension']}]: "
            f"humano={d['human_label']}, juez={d['judge_verdict']}, "
            f"confianza={d['confidence']}"
        )
    return 0 if report.disagreements == 0 else 1


def _cmd_regression(args: argparse.Namespace) -> int:
    baseline_path = Path(args.baseline)
    new_path = Path(args.new)
    if not baseline_path.exists():
        print(f"baseline no encontrado: {baseline_path}", file=sys.stderr)
        return 1
    if not new_path.exists():
        print(f"ejecución nueva no encontrada: {new_path}", file=sys.stderr)
        return 1

    try:
        baseline = load_run_from_json(baseline_path)
        new = load_run_from_json(new_path)
    except Exception as exc:  # noqa: BLE001
        print(f"error cargando reportes: {exc}", file=sys.stderr)
        return 1

    try:
        report = compare_runs(baseline, new)
    except Exception as exc:  # noqa: BLE001
        print(f"error comparando ejecuciones: {exc}", file=sys.stderr)
        return 1

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "regression_report.json"
    write_regression_json(report, json_path)

    print(f"Regresión: {baseline.name} -> {new.name}")
    print(f"Baseline: {baseline.pass_rate}% ({baseline.passed}/{baseline.total_cases})")
    print(f"Nuevo:    {new.pass_rate}% ({new.passed}/{new.total_cases})")
    print(f"Delta:    {report.pass_rate_delta} puntos porcentuales")
    print(f"Regresiones: {len(report.regressions)}")
    print(f"Mejoras:     {len(report.improvements)}")
    if report.latency_delta_ms is not None:
        print(f"Latencia delta: {report.latency_delta_ms} ms")
    if report.cost_delta_usd is not None:
        print(f"Coste delta: ${report.cost_delta_usd:.6f}")
    print(f"Reporte JSON: {json_path}")

    for dim in report.dimension_deltas:
        print(
            f"  {dim.dimension}: {dim.baseline_pass_rate}% -> {dim.new_pass_rate}% "
            f"(delta {dim.delta:+})"
        )

    for r in report.regressions:
        print(
            f"  REGRESIÓN {r.case_id} [{r.dimension}]: "
            f"pasaba -> falla"
        )

    return 1 if report.regressions else 0


def _cmd_ci(args: argparse.Namespace) -> int:
    return run_ci_check(
        config_path=args.config,
        dataset_path=args.dataset,
        baseline_path=args.baseline,
        output_dir=args.output,
    )


def _cmd_consistency(args: argparse.Namespace) -> int:
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"config no encontrado: {config_path}", file=sys.stderr)
        return 1
    config = json.loads(config_path.read_text(encoding="utf-8"))

    dataset_path = args.dataset or config.get("dataset", "datasets/increment_1.jsonl")
    paraphrase_dataset = args.paraphrases or config.get(
        "paraphrase_dataset", "datasets/paraphrases.jsonl"
    )
    repetitions = args.repetitions or config.get("repetitions", 3)
    budget = config.get("budget", {})
    budget_max_ms = budget.get("max_latency_ms", 2000)

    adapter = _build_adapter(config.get("system_under_test", {}), config)

    judge: RubricJudge | None = None
    if config.get("judge") or os.environ.get("QA_MODEL_API_KEY"):
        try:
            judge = _build_judge(config)
        except ValueError as exc:
            print(f"aviso: no se configuró el juez ({exc}); continuando sin él", file=sys.stderr)

    print(f"Ejecutando consistencia y robustez: {config.get('name', 'increment-3')}")
    print(f"Dataset: {dataset_path}")
    print(f"Paráfrasis: {paraphrase_dataset}")
    print(f"Repeticiones por caso: {repetitions}")
    print(f"Presupuesto de latencia: {budget_max_ms} ms")
    print(f"Juez: {'activado' if judge is not None else 'desactivado'}")
    print()

    try:
        report = run_consistency(
            dataset_path=dataset_path,
            adapter=adapter,
            repetitions=repetitions,
            paraphrase_dataset=paraphrase_dataset,
            judge=judge,
            budget_max_ms=budget_max_ms,
            system_under_test="http-adapter",
        )
    except Exception as exc:  # noqa: BLE001 - CLI surface error
        print(f"error ejecutando consistencia: {exc}", file=sys.stderr)
        return 1

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "consistency_results.json"
    write_consistency_json(report, json_path)

    print()
    print(f"Casos totales: {report.total_cases}")
    print(f"Consistentes: {report.consistent_cases}")
    print(f"Inconsistentes: {report.inconsistent_cases}")
    print(f"Tasa de consistencia: {report.consistency_rate}%")
    print(f"Varianza media: {report.average_variance}")
    print(f"Latencia media: {report.average_latency_ms} ms")
    print(f"Paráfrasis totales: {report.total_paraphrases}")
    print(f"Paráfrasis robustas: {report.robust_paraphrases}")
    print(f"Paráfrasis no robustas: {report.non_robust_paraphrases}")
    print(f"Tasa de robustez: {report.robustness_rate}%")
    print(f"Reporte JSON: {json_path}")
    return 0 if report.inconsistent_cases == 0 and report.non_robust_paraphrases == 0 else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ai-eval",
        description="AI Testing & Evaluation harness (Project C)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    eval_parser = subparsers.add_parser("eval", help="checks deterministas (Incremento 1)")
    eval_parser.add_argument("--config", default="config/eval.json")
    eval_parser.add_argument("--dataset", help="sobrescribe la ruta del dataset")
    eval_parser.add_argument("--output", default="reports", help="directorio de reportes")
    eval_parser.set_defaults(func=_cmd_eval)

    cal_parser = subparsers.add_parser(
        "calibrate", help="calibra el juez rubrico contra etiquetas humanas (Incremento 2)"
    )
    cal_parser.add_argument("--config", default="config/eval.json")
    cal_parser.add_argument("--dataset", help="sobrescribe el dataset de calibración")
    cal_parser.add_argument("--output", default="reports", help="directorio de reportes")
    cal_parser.set_defaults(func=_cmd_calibrate)

    con_parser = subparsers.add_parser(
        "consistency",
        help="consistencia y robustez con repeticiones y paráfrasis (Incremento 3)",
    )
    con_parser.add_argument("--config", default="config/eval.json")
    con_parser.add_argument("--dataset", help="sobrescribe la ruta del dataset")
    con_parser.add_argument(
        "--paraphrases", help="sobrescribe la ruta del dataset de paráfrasis"
    )
    con_parser.add_argument(
        "--repetitions", type=int, help="repeticiones por caso (default: 3)"
    )
    con_parser.add_argument("--output", default="reports", help="directorio de reportes")
    con_parser.set_defaults(func=_cmd_consistency)

    reg_parser = subparsers.add_parser(
        "regression",
        help="compara dos ejecuciones y detecta regresiones (Incremento 4)",
    )
    reg_parser.add_argument(
        "--baseline", required=True, help="ruta al reporte JSON de la ejecución base"
    )
    reg_parser.add_argument(
        "--new", required=True, help="ruta al reporte JSON de la ejecución nueva"
    )
    reg_parser.add_argument("--output", default="reports", help="directorio de reportes")
    reg_parser.set_defaults(func=_cmd_regression)

    ci_parser = subparsers.add_parser(
        "ci",
        help="ejecuta evaluación CI y compara contra baseline (bloquea si hay regresiones)",
    )
    ci_parser.add_argument("--config", default="config/eval.json")
    ci_parser.add_argument("--dataset", help="sobrescribe la ruta del dataset")
    ci_parser.add_argument(
        "--baseline", required=True, help="ruta al baseline JSON comprometido"
    )
    ci_parser.add_argument("--output", default="reports", help="directorio de reportes")
    ci_parser.set_defaults(func=_cmd_ci)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
