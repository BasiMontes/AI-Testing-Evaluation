"""Reporte de regresión (Incremento 4).

Compara dos ejecuciones del harness (baseline vs nueva versión de modelo,
prompt o sistema bajo prueba) y produce deltas por dimensión, lista de
regresiones (casos que pasaban antes y fallan ahora) y mejoras, más delta
de latencia y coste.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .engine import CaseResult, RunResult
from .stats import (
    ConfidenceInterval,
    ProportionZTest,
    proportion_z_test,
    wilson_interval,
)


@dataclass(frozen=True)
class DimensionDelta:
    dimension: str
    baseline_pass_rate: float
    new_pass_rate: float
    delta: float  # nuevo - baseline, en puntos porcentuales
    baseline_cases: int
    new_cases: int


@dataclass(frozen=True)
class CaseRegression:
    case_id: str
    dimension: str
    input: str
    baseline_passed: bool
    new_passed: bool
    changed: bool  # True si el estado cambió entre baseline y nuevo


@dataclass
class RegressionReport:
    baseline_name: str
    new_name: str
    baseline_dataset: str
    new_dataset: str
    started_at: str
    finished_at: str | None = None
    total_cases_baseline: int = 0
    total_cases_new: int = 0
    passed_baseline: int = 0
    passed_new: int = 0
    pass_rate_baseline: float = 0.0
    pass_rate_new: float = 0.0
    pass_rate_delta: float = 0.0
    average_latency_baseline_ms: float | None = None
    average_latency_new_ms: float | None = None
    latency_delta_ms: float | None = None
    cost_baseline_usd: float | None = None
    cost_new_usd: float | None = None
    cost_delta_usd: float | None = None
    dimension_deltas: list[DimensionDelta] = field(default_factory=list)
    regressions: list[CaseRegression] = field(default_factory=list)
    improvements: list[CaseRegression] = field(default_factory=list)
    regression_cases: list[dict] = field(default_factory=list)
    improvement_cases: list[dict] = field(default_factory=list)
    total_regressions: int = 0
    total_improvements: int = 0
    confidence_level: float = 0.95
    baseline_ci: ConfidenceInterval | None = None
    new_ci: ConfidenceInterval | None = None
    z_test: ProportionZTest | None = None
    is_statistically_significant: bool = False

    def finalize(self) -> None:
        self.finished_at = datetime.now(timezone.utc).isoformat()
        self.total_regressions = len(self.regressions)
        self.total_improvements = len(self.improvements)
        if self.z_test is not None:
            self.is_statistically_significant = self.z_test.is_significant


def _case_results_by_id(run: RunResult) -> dict[str, CaseResult]:
    return {r.case.id: r for r in run.results}


def _dimension_stats(run: RunResult) -> dict[str, dict]:
    """Devuelve por dimensión: total, pasados, latencia media."""
    stats: dict[str, dict] = defaultdict(
        lambda: {"total": 0, "passed": 0, "latencies": []}
    )
    for r in run.results:
        d = stats[r.case.dimension]
        d["total"] += 1
        if r.passed:
            d["passed"] += 1
        d["latencies"].append(r.latency_ms)
    return stats


def _dimension_pass_rate(stats: dict[str, dict]) -> dict[str, float]:
    return {
        dim: round(s["passed"] / s["total"] * 100, 2) if s["total"] else 0.0
        for dim, s in stats.items()
    }


def compare_runs(
    baseline: RunResult,
    new: RunResult,
    *,
    confidence: float = 0.95,
) -> RegressionReport:
    """Compara dos RunResult y genera un reporte de regresión.

    ``confidence`` es el nivel de confianza de los intervalos de Wilson y del
    test z de proporciones. Se registra en el reporte para que el gate de CI sea
    reproducible con los mismos parámetros.
    """
    baseline_stats = _dimension_stats(baseline)
    new_stats = _dimension_stats(new)

    baseline_pass_rate_by_dim = _dimension_pass_rate(baseline_stats)
    new_pass_rate_by_dim = _dimension_pass_rate(new_stats)

    all_dimensions = set(baseline_stats.keys()) | set(new_stats.keys())

    dimension_deltas: list[DimensionDelta] = []
    for dim in sorted(all_dimensions):
        b_rate = baseline_pass_rate_by_dim.get(dim, 0.0)
        n_rate = new_pass_rate_by_dim.get(dim, 0.0)
        dimension_deltas.append(
            DimensionDelta(
                dimension=dim,
                baseline_pass_rate=b_rate,
                new_pass_rate=n_rate,
                delta=round(n_rate - b_rate, 2),
                baseline_cases=baseline_stats.get(dim, {}).get("total", 0),
                new_cases=new_stats.get(dim, {}).get("total", 0),
            )
        )

    baseline_by_id = _case_results_by_id(baseline)
    new_by_id = _case_results_by_id(new)

    regressions: list[CaseRegression] = []
    improvements: list[CaseRegression] = []
    regression_cases: list[dict] = []
    improvement_cases: list[dict] = []

    common_ids = set(baseline_by_id.keys()) & set(new_by_id.keys())
    for case_id in sorted(common_ids):
        b = baseline_by_id[case_id]
        n = new_by_id[case_id]
        b_passed = b.passed
        n_passed = n.passed
        changed = b_passed != n_passed

        creg = CaseRegression(
            case_id=case_id,
            dimension=b.case.dimension,
            input=b.case.input,
            baseline_passed=b_passed,
            new_passed=n_passed,
            changed=changed,
        )

        if changed:
            if b_passed and not n_passed:
                regressions.append(creg)
                regression_cases.append(
                    {
                        "case_id": case_id,
                        "dimension": b.case.dimension,
                        "input": b.case.input,
                        "baseline_passed": b_passed,
                        "new_passed": n_passed,
                        "baseline_failed_checks": [
                            {"name": c.name, "detail": c.detail, "evidence": c.evidence}
                            for c in b.failed_checks
                        ],
                        "new_failed_checks": [
                            {"name": c.name, "detail": c.detail, "evidence": c.evidence}
                            for c in n.failed_checks
                        ],
                        "baseline_latency_ms": b.latency_ms,
                        "new_latency_ms": n.latency_ms,
                    }
                )
            elif not b_passed and n_passed:
                improvements.append(creg)
                improvement_cases.append(
                    {
                        "case_id": case_id,
                        "dimension": b.case.dimension,
                        "input": b.case.input,
                        "baseline_passed": b_passed,
                        "new_passed": n_passed,
                        "baseline_failed_checks": [
                            {"name": c.name, "detail": c.detail, "evidence": c.evidence}
                            for c in b.failed_checks
                        ],
                        "new_latency_ms": n.latency_ms,
                    }
                )

    report = RegressionReport(
        baseline_name=baseline.name,
        new_name=new.name,
        baseline_dataset=baseline.dataset,
        new_dataset=new.dataset,
        started_at=baseline.started_at,
        total_cases_baseline=baseline.total_cases,
        total_cases_new=new.total_cases,
        passed_baseline=baseline.passed,
        passed_new=new.passed,
        pass_rate_baseline=baseline.pass_rate,
        pass_rate_new=new.pass_rate,
        pass_rate_delta=round(new.pass_rate - baseline.pass_rate, 2),
        average_latency_baseline_ms=baseline.average_latency_ms,
        average_latency_new_ms=new.average_latency_ms,
        latency_delta_ms=(
            round(new.average_latency_ms - baseline.average_latency_ms, 2)
            if baseline.average_latency_ms is not None
            and new.average_latency_ms is not None
            else None
        ),
        cost_baseline_usd=baseline.cost_usd,
        cost_new_usd=new.cost_usd,
        cost_delta_usd=(
            round(new.cost_usd - baseline.cost_usd, 6)
            if baseline.cost_usd is not None and new.cost_usd is not None
            else None
        ),
        dimension_deltas=dimension_deltas,
        regressions=regressions,
        improvements=improvements,
        regression_cases=regression_cases,
        improvement_cases=improvement_cases,
        confidence_level=confidence,
        baseline_ci=wilson_interval(
            baseline.passed, baseline.total_cases, confidence
        ),
        new_ci=wilson_interval(new.passed, new.total_cases, confidence),
        z_test=proportion_z_test(
            baseline.passed,
            baseline.total_cases,
            new.passed,
            new.total_cases,
            confidence,
        ),
    )
    report.finalize()
    return report


def to_dict(report: RegressionReport) -> dict[str, Any]:
    return {
        "baseline_name": report.baseline_name,
        "new_name": report.new_name,
        "baseline_dataset": report.baseline_dataset,
        "new_dataset": report.new_dataset,
        "started_at": report.started_at,
        "finished_at": report.finished_at,
        "total_cases_baseline": report.total_cases_baseline,
        "total_cases_new": report.total_cases_new,
        "passed_baseline": report.passed_baseline,
        "passed_new": report.passed_new,
        "pass_rate_baseline": report.pass_rate_baseline,
        "pass_rate_new": report.pass_rate_new,
        "pass_rate_delta": report.pass_rate_delta,
        "average_latency_baseline_ms": report.average_latency_baseline_ms,
        "average_latency_new_ms": report.average_latency_new_ms,
        "latency_delta_ms": report.latency_delta_ms,
        "cost_baseline_usd": report.cost_baseline_usd,
        "cost_new_usd": report.cost_new_usd,
        "cost_delta_usd": report.cost_delta_usd,
        "dimension_deltas": [
            {
                "dimension": d.dimension,
                "baseline_pass_rate": d.baseline_pass_rate,
                "new_pass_rate": d.new_pass_rate,
                "delta": d.delta,
                "baseline_cases": d.baseline_cases,
                "new_cases": d.new_cases,
            }
            for d in report.dimension_deltas
        ],
        "regressions": [
            {
                "case_id": r.case_id,
                "dimension": r.dimension,
                "input": r.input,
                "baseline_passed": r.baseline_passed,
                "new_passed": r.new_passed,
            }
            for r in report.regressions
        ],
        "improvements": [
            {
                "case_id": r.case_id,
                "dimension": r.dimension,
                "input": r.input,
                "baseline_passed": r.baseline_passed,
                "new_passed": r.new_passed,
            }
            for r in report.improvements
        ],
        "regression_cases": report.regression_cases,
        "improvement_cases": report.improvement_cases,
        "total_regressions": len(report.regressions),
        "total_improvements": len(report.improvements),
        "confidence_level": report.confidence_level,
        "baseline_ci": (
            {
                "lower": report.baseline_ci.lower,
                "upper": report.baseline_ci.upper,
                "center": report.baseline_ci.center,
                "confidence": report.baseline_ci.confidence,
            }
            if report.baseline_ci is not None
            else None
        ),
        "new_ci": (
            {
                "lower": report.new_ci.lower,
                "upper": report.new_ci.upper,
                "center": report.new_ci.center,
                "confidence": report.new_ci.confidence,
            }
            if report.new_ci is not None
            else None
        ),
        "z_test": (
            {
                "z_score": report.z_test.z_score,
                "p_value": report.z_test.p_value,
                "is_significant": report.z_test.is_significant,
                "diff": report.z_test.diff,
                "confidence": report.z_test.confidence,
                "ci_lower": report.z_test.ci_lower,
                "ci_upper": report.z_test.ci_upper,
            }
            if report.z_test is not None
            else None
        ),
        "is_statistically_significant": report.is_statistically_significant,
    }


def write_json(report: RegressionReport, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(to_dict(report), ensure_ascii=False, indent=2),
                 encoding="utf-8")


def load_run_from_json(path: str | Path) -> RunResult:
    """Carga un RunResult desde un archivo JSON generado por write_json del engine."""
    from .dataset import Case
    from .evaluators.deterministic import CheckResult

    data = json.loads(Path(path).read_text(encoding="utf-8"))

    results: list[CaseResult] = []
    for r in data.get("results", []):
        case = Case(
            id=r["case_id"],
            dimension=r["dimension"],
            input=r["input"],
            expected_behavior=r.get("expected_behavior", ""),
            rubric=r.get("rubric", ""),
            provenance=r.get("provenance", ""),
            tags=r.get("tags", []),
        )
        checks = [
            CheckResult(
                name=c["name"],
                passed=c["passed"],
                detail=c.get("detail", ""),
                evidence=c.get("evidence", ""),
            )
            for c in r.get("checks", [])
        ]
        passed = all(c.passed for c in checks)
        results.append(
            CaseResult(
                case=case,
                output=r.get("output"),
                latency_ms=r.get("latency_ms", 0.0),
                checks=checks,
                passed=passed,
            )
        )

    run = RunResult(
        name=data.get("name", "loaded"),
        dataset=data.get("dataset", ""),
        started_at=data.get("started_at", ""),
        finished_at=data.get("finished_at"),
        total_cases=data.get("total_cases", len(results)),
        passed=data.get("passed", sum(1 for r in results if r.passed)),
        failed=data.get("failed", sum(1 for r in results if not r.passed)),
        pass_rate=data.get("pass_rate", 0.0),
        average_latency_ms=data.get("average_latency_ms"),
        results=results,
        failures=data.get("failures", []),
        system_under_test=data.get("system_under_test", "unknown"),
        cost_usd=data.get("cost_usd"),
    )
    return run
