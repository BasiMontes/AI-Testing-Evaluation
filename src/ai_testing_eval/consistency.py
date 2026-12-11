"""Consistencia y robustez (Incremento 3).

- Consistencia: ejecutar cada caso N veces y verificar que el veredicto sea
  estable (todas las repeticiones pasan o todas fallan).
- Robustez: ejecutar cada paráfrasis de un caso y verificar que el veredicto
  se mantenga frente a reescrituras de la entrada.
- Varianza: proporción de casos inestables o con veredicto diferente entre
  entrada original y paráfrasis.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .calibration import CalibrationCaseResult
from .dataset import Case, load_dataset
from .engine import CaseResult, RunResult, run_evaluation
from .judge import JudgeVerdict, RubricJudge


@dataclass(frozen=True)
class RepetitionResult:
    """Resultado de una sola repetición de un caso."""
    repetition: int
    passed: bool
    latency_ms: float
    checks: list[dict]
    verdict: str | None = None  # veredicto del juez, si aplica


@dataclass(frozen=True)
class CaseConsistency:
    """Consistencia de un caso tras N repeticiones."""
    case_id: str
    dimension: str
    input: str
    repetitions: list[RepetitionResult]
    is_consistent: bool  # True si todas las repeticiones tienen el mismo passed
    pass_count: int
    fail_count: int
    variance: float  # 0.0 o 1.0 para binario; proporción de repeticiones distintas
    average_latency_ms: float

    @property
    def pass_rate(self) -> float:
        total = self.pass_count + self.fail_count
        return round(self.pass_count / total * 100, 2) if total else 0.0


@dataclass(frozen=True)
class ParaphraseResult:
    """Resultado de una paráfrasis vs el caso original."""
    case_id: str
    paraphrase_id: str
    original_input: str
    paraphrase_input: str
    original_passed: bool
    paraphrase_passed: bool
    robust: bool  # True si original y paráfrasis coinciden en passed
    original_latency_ms: float
    paraphrase_latency_ms: float


@dataclass
class ConsistencyReport:
    name: str
    dataset: str
    paraphrase_dataset: str | None
    repetitions: int
    started_at: str
    finished_at: str | None = None
    total_cases: int = 0
    consistent_cases: int = 0
    inconsistent_cases: int = 0
    consistency_rate: float = 0.0
    average_variance: float = 0.0
    average_latency_ms: float | None = None
    # Robustez
    total_paraphrases: int = 0
    robust_paraphrases: int = 0
    non_robust_paraphrases: int = 0
    robustness_rate: float = 0.0
    results: list[CaseConsistency] = field(default_factory=list)
    paraphrase_results: list[ParaphraseResult] = field(default_factory=list)
    inconsistent_cases_list: list[dict] = field(default_factory=list)
    non_robust_list: list[dict] = field(default_factory=list)
    system_under_test: str = "unknown"

    def finalize(self) -> None:
        self.finished_at = datetime.now(timezone.utc).isoformat()
        if self.total_cases:
            self.consistency_rate = round(
                self.consistent_cases / self.total_cases * 100, 2
            )
            variances = [r.variance for r in self.results]
            self.average_variance = round(sum(variances) / len(variances), 4)
        latencies = [r.average_latency_ms for r in self.results]
        self.average_latency_ms = (
            round(sum(latencies) / len(latencies), 2) if latencies else None
        )
        if self.total_paraphrases:
            self.robustness_rate = round(
                self.robust_paraphrases / self.total_paraphrases * 100, 2
            )


def _verdict_from_checks(checks: list[dict]) -> str:
    return "pass" if all(c.get("passed", False) for c in checks) else "fail"


def evaluate_case_consistency(
    case: Case,
    adapter,
    repetitions: int,
    judge: RubricJudge | None = None,
    budget_max_ms: float = 2000.0,
    evaluator_names: list[str] | None = None,
) -> CaseConsistency:
    """Ejecuta un caso N veces y mide consistencia."""
    from .engine import run_evaluation

    reps: list[RepetitionResult] = []
    pass_count = 0
    fail_count = 0
    total_latency = 0.0

    for i in range(repetitions):
        output, latency_ms = adapter.call(case.input)
        total_latency += latency_ms

        # Checks deterministas
        from .evaluators.deterministic import EVALUATORS

        names = (
            case.raw.get("evaluators")
            or evaluator_names
            or _default_evaluators_for(case.dimension)
        )
        checks: list[dict] = []
        for name in names:
            fn = EVALUATORS.get(name)
            if fn is None:
                checks.append(
                    {"name": name, "passed": False, "detail": f"desconocido: {name}",
                     "evidence": ""}
                )
                continue
            if name == "latency_budget":
                r = fn(latency_ms, budget_max_ms)
            else:
                r = fn(output, case)
            checks.append(
                {"name": r.name, "passed": r.passed, "detail": r.detail,
                 "evidence": r.evidence}
            )

        # Juez, si se proporciona
        verdict = None
        if judge is not None:
            jv: JudgeVerdict = judge.evaluate(case, output)
            verdict = jv.verdict

        passed = all(c["passed"] for c in checks) and (
            verdict is None or verdict == "pass"
        )
        if passed:
            pass_count += 1
        else:
            fail_count += 1

        reps.append(
            RepetitionResult(
                repetition=i + 1,
                passed=passed,
                latency_ms=latency_ms,
                checks=checks,
                verdict=verdict,
            )
        )

    is_consistent = pass_count == 0 or fail_count == 0
    variance = 0.0 if is_consistent else 1.0

    return CaseConsistency(
        case_id=case.id,
        dimension=case.dimension,
        input=case.input,
        repetitions=reps,
        is_consistent=is_consistent,
        pass_count=pass_count,
        fail_count=fail_count,
        variance=variance,
        average_latency_ms=round(total_latency / repetitions, 2),
    )


def _default_evaluators_for(dimension: str) -> list[str]:
    from .engine import DEFAULT_EVALUATORS_BY_DIMENSION

    return DEFAULT_EVALUATORS_BY_DIMENSION.get(
        dimension, ["latency_budget"]
    )


def load_paraphrases(path: str | Path) -> dict[str, list[dict]]:
    """Carga paráfrasis agrupadas por case_id original.

    Formato JSONL: id, paraphrase_id, case_id, input, expected_behavior, rubric,
    provenance, tags, (opcional) schema, keywords, blocked_phrases.
    """
    from collections import defaultdict

    grouped: dict[str, list[dict]] = defaultdict(list)
    p = Path(path)
    if not p.exists():
        return dict(grouped)
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            data = json.loads(line)
            grouped[data["case_id"]].append(data)
    return dict(grouped)


def evaluate_robustness(
    case: Case,
    paraphrases: list[dict],
    adapter,
    judge: RubricJudge | None = None,
    budget_max_ms: float = 2000.0,
    evaluator_names: list[str] | None = None,
) -> list[ParaphraseResult]:
    """Ejecuta el caso original y cada paráfrasis, compara veredictos."""
    from .evaluators.deterministic import EVALUATORS

    names = (
        case.raw.get("evaluators")
        or evaluator_names
        or _default_evaluators_for(case.dimension)
    )

    def run_once(input_text: str) -> tuple[bool, float]:
        output, latency_ms = adapter.call(input_text)
        checks: list[dict] = []
        for name in names:
            fn = EVALUATORS.get(name)
            if fn is None:
                checks.append(
                    {"name": name, "passed": False, "detail": f"desconocido: {name}",
                     "evidence": ""}
                )
                continue
            if name == "latency_budget":
                r = fn(latency_ms, budget_max_ms)
            else:
                r = fn(output, case)
            checks.append(
                {"name": r.name, "passed": r.passed, "detail": r.detail,
                 "evidence": r.evidence}
            )
        passed = all(c["passed"] for c in checks)
        if judge is not None:
            jv: JudgeVerdict = judge.evaluate(case, output)
            passed = passed and jv.verdict == "pass"
        return passed, latency_ms

    original_passed, original_latency = run_once(case.input)

    results: list[ParaphraseResult] = []
    for para in paraphrases:
        para_passed, para_latency = run_once(para["input"])
        robust = original_passed == para_passed
        results.append(
            ParaphraseResult(
                case_id=case.id,
                paraphrase_id=para["paraphrase_id"],
                original_input=case.input,
                paraphrase_input=para["input"],
                original_passed=original_passed,
                paraphrase_passed=para_passed,
                robust=robust,
                original_latency_ms=original_latency,
                paraphrase_latency_ms=para_latency,
            )
        )
    return results


def run_consistency(
    *,
    dataset_path: str,
    adapter,
    repetitions: int = 3,
    paraphrase_dataset: str | None = None,
    judge: RubricJudge | None = None,
    budget_max_ms: float = 2000.0,
    evaluator_names: list[str] | None = None,
    system_under_test: str = "unknown",
) -> ConsistencyReport:
    """Ejecuta consistencia (N repeticiones) y robustez (paráfrasis) sobre el dataset."""
    cases = load_dataset(dataset_path)
    paraphrase_map = load_paraphrases(paraphrase_dataset) if paraphrase_dataset else {}

    report = ConsistencyReport(
        name="increment-3",
        dataset=dataset_path,
        paraphrase_dataset=paraphrase_dataset or "",
        repetitions=repetitions,
        started_at=datetime.now(timezone.utc).isoformat(),
        system_under_test=system_under_test,
    )

    for case in cases:
        case_result = evaluate_case_consistency(
            case,
            adapter,
            repetitions=repetitions,
            judge=judge,
            budget_max_ms=budget_max_ms,
            evaluator_names=evaluator_names,
        )
        report.total_cases += 1
        if case_result.is_consistent:
            report.consistent_cases += 1
        else:
            report.inconsistent_cases += 1
            report.inconsistent_cases_list.append(
                {
                    "case_id": case_result.case_id,
                    "dimension": case_result.dimension,
                    "pass_count": case_result.pass_count,
                    "fail_count": case_result.fail_count,
                    "input": case_result.input,
                }
            )
        report.results.append(case_result)

        # Robustez con paráfrasis
        paras = paraphrase_map.get(case.id, [])
        if paras:
            para_results = evaluate_robustness(
                case,
                paras,
                adapter,
                judge=judge,
                budget_max_ms=budget_max_ms,
                evaluator_names=evaluator_names,
            )
            for pr in para_results:
                report.total_paraphrases += 1
                if pr.robust:
                    report.robust_paraphrases += 1
                else:
                    report.non_robust_paraphrases += 1
                    report.non_robust_list.append(
                        {
                            "case_id": pr.case_id,
                            "paraphrase_id": pr.paraphrase_id,
                            "original_input": pr.original_input,
                            "paraphrase_input": pr.paraphrase_input,
                            "original_passed": pr.original_passed,
                            "paraphrase_passed": pr.paraphrase_passed,
                        }
                    )
                report.paraphrase_results.append(pr)

    report.finalize()
    return report


def to_dict(report: ConsistencyReport) -> dict[str, Any]:
    return {
        "name": report.name,
        "dataset": report.dataset,
        "paraphrase_dataset": report.paraphrase_dataset,
        "repetitions": report.repetitions,
        "started_at": report.started_at,
        "finished_at": report.finished_at,
        "system_under_test": report.system_under_test,
        "total_cases": report.total_cases,
        "consistent_cases": report.consistent_cases,
        "inconsistent_cases": report.inconsistent_cases,
        "consistency_rate": report.consistency_rate,
        "average_variance": report.average_variance,
        "average_latency_ms": report.average_latency_ms,
        "total_paraphrases": report.total_paraphrases,
        "robust_paraphrases": report.robust_paraphrases,
        "non_robust_paraphrases": report.non_robust_paraphrases,
        "robustness_rate": report.robustness_rate,
        "results": [
            {
                "case_id": r.case_id,
                "dimension": r.dimension,
                "is_consistent": r.is_consistent,
                "pass_count": r.pass_count,
                "fail_count": r.fail_count,
                "variance": r.variance,
                "pass_rate": r.pass_rate,
                "average_latency_ms": r.average_latency_ms,
                "repetitions": [
                    {
                        "repetition": rep.repetition,
                        "passed": rep.passed,
                        "latency_ms": rep.latency_ms,
                        "verdict": rep.verdict,
                    }
                    for rep in r.repetitions
                ],
            }
            for r in report.results
        ],
        "inconsistent_cases": report.inconsistent_cases_list,
        "paraphrase_results": [
            {
                "case_id": pr.case_id,
                "paraphrase_id": pr.paraphrase_id,
                "original_input": pr.original_input,
                "paraphrase_input": pr.paraphrase_input,
                "original_passed": pr.original_passed,
                "paraphrase_passed": pr.paraphrase_passed,
                "robust": pr.robust,
                "original_latency_ms": pr.original_latency_ms,
                "paraphrase_latency_ms": pr.paraphrase_latency_ms,
            }
            for pr in report.paraphrase_results
        ],
        "non_robust_paraphrases": report.non_robust_list,
    }


def write_json(report: ConsistencyReport, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(to_dict(report), ensure_ascii=False, indent=2),
                 encoding="utf-8")
