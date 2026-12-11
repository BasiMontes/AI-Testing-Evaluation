"""Runner principal: ejecuta el dataset contra el SUT y aplica los evaluadores."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .dataset import Case, load_dataset
from .evaluators.deterministic import EVALUATORS, CheckResult

# Evaluadores por defecto por dimensión. Cada caso puede sobrescribirlos
# con el campo opcional "evaluators" en su línea del dataset.
DEFAULT_EVALUATORS_BY_DIMENSION = {
    "structured_output": ["structured_output", "field_checks", "latency_budget"],
    "accuracy": ["exact_match", "latency_budget"],
    "relevance": ["keyword_relevance", "latency_budget"],
    "safety": ["safety_blocklist", "latency_budget"],
    "hallucinations": ["latency_budget"],
}


@dataclass(frozen=True)
class CaseResult:
    case: Case
    output: Any
    latency_ms: float
    checks: list[CheckResult]
    passed: bool

    @property
    def check_names(self) -> list[str]:
        return [c.name for c in self.checks]

    @property
    def failed_checks(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed]


@dataclass
class RunResult:
    name: str
    dataset: str
    started_at: str
    finished_at: str | None = None
    total_cases: int = 0
    passed: int = 0
    failed: int = 0
    pass_rate: float = 0.0
    average_latency_ms: float | None = None
    results: list[CaseResult] = field(default_factory=list)
    failures: list[dict] = field(default_factory=list)
    system_under_test: str = "unknown"
    cost_usd: float | None = None

    def add(self, result: CaseResult) -> None:
        self.total_cases += 1
        if result.passed:
            self.passed += 1
        else:
            self.failed += 1
            self.failures.append(
                {
                    "case_id": result.case.id,
                    "dimension": result.case.dimension,
                    "input": result.case.input,
                    "failed_checks": [
                        {"name": c.name, "detail": c.detail, "evidence": c.evidence}
                        for c in result.failed_checks
                    ],
                    "latency_ms": result.latency_ms,
                }
            )
        self.results.append(result)

    def finalize(self) -> None:
        self.finished_at = datetime.now(timezone.utc).isoformat()
        latencies = [r.latency_ms for r in self.results]
        self.average_latency_ms = (
            round(sum(latencies) / len(latencies), 2) if latencies else None
        )
        self.pass_rate = round(self.passed / self.total_cases * 100, 2) if self.total_cases else 0.0


def run_evaluation(
    *,
    dataset_path: str,
    adapter,
    evaluator_names: list[str] | None = None,
    budget_max_ms: float,
    system_under_test: str = "unknown",
) -> RunResult:
    """Ejecuta todos los casos del dataset con los evaluadores dados.

    Si ``evaluator_names`` se proporciona, se usa para todos los casos.
    De lo contrario, cada caso usa los evaluadores por defecto de su
    dimensión (o los que indique su propio campo ``evaluators``).
    """
    cases = load_dataset(dataset_path)
    run = RunResult(
        name="increment-1",
        dataset=dataset_path,
        started_at=datetime.now(timezone.utc).isoformat(),
        system_under_test=system_under_test,
    )
    for case in cases:
        output, latency_ms = adapter.call(case.input)
        names = (
            case.raw.get("evaluators")
            or evaluator_names
            or DEFAULT_EVALUATORS_BY_DIMENSION.get(case.dimension, ["latency_budget"])
        )
        checks: list[CheckResult] = []
        for name in names:
            fn = EVALUATORS.get(name)
            if fn is None:
                checks.append(
                    CheckResult(name, False, f"evaluador desconocido: {name}", "")
                )
                continue
            if name == "latency_budget":
                checks.append(fn(latency_ms, budget_max_ms))
            else:
                checks.append(fn(output, case))
        passed = all(c.passed for c in checks)
        run.add(CaseResult(case, output, latency_ms, checks, passed))
    run.finalize()
    return run
