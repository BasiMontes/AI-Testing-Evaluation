"""Calibración del juez rubrico contra etiquetas humanas (Incremento 2).

Ejecuta el juez sobre un dataset de calibración que lleva human_label
(la verdad de fondo asignada por una persona) y compara el veredicto del
juez con esa etiqueta. Reporta tasa de acuerdo y los casos donde discrepan.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .dataset import Case, load_dataset
from .judge import RubricJudge, JudgeVerdict


@dataclass(frozen=True)
class CalibrationCaseResult:
    case_id: str
    dimension: str
    human_label: str
    judge_verdict: str
    agreement: bool
    confidence: float
    justification: str
    latency_ms: float
    input: str


@dataclass
class CalibrationReport:
    dataset: str
    model: str
    started_at: str
    finished_at: str | None = None
    total_cases: int = 0
    agreements: int = 0
    disagreements: int = 0
    agreement_rate: float = 0.0
    results: list[CalibrationCaseResult] = field(default_factory=list)

    @property
    def disagreement_details(self) -> list[dict]:
        return [
            {
                "case_id": r.case_id,
                "dimension": r.dimension,
                "input": r.input,
                "human_label": r.human_label,
                "judge_verdict": r.judge_verdict,
                "confidence": r.confidence,
                "justification": r.justification,
                "latency_ms": r.latency_ms,
            }
            for r in self.results
            if not r.agreement
        ]

    def finalize(self) -> None:
        self.finished_at = datetime.now(timezone.utc).isoformat()
        if self.total_cases:
            self.agreement_rate = round(self.agreements / self.total_cases * 100, 2)


def to_dict(report: CalibrationReport) -> dict[str, Any]:
    return {
        "dataset": report.dataset,
        "model": report.model,
        "started_at": report.started_at,
        "finished_at": report.finished_at,
        "total_cases": report.total_cases,
        "agreements": report.agreements,
        "disagreements": report.disagreements,
        "agreement_rate": report.agreement_rate,
        "results": [
            {
                "case_id": r.case_id,
                "dimension": r.dimension,
                "human_label": r.human_label,
                "judge_verdict": r.judge_verdict,
                "agreement": r.agreement,
                "confidence": r.confidence,
                "justification": r.justification,
                "latency_ms": r.latency_ms,
                "input": r.input,
            }
            for r in report.results
        ],
        "disagreement_details": report.disagreement_details,
    }


def write_json(report: CalibrationReport, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(to_dict(report), ensure_ascii=False, indent=2), encoding="utf-8")


def run_calibration(
    *,
    dataset_path: str,
    judge: RubricJudge,
    adapter,
    model_name: str = "unknown",
) -> CalibrationReport:
    """Ejecuta el juez sobre cada caso de calibración y compara con human_label.

    `adapter.call(input_text)` debe devolver la salida del sistema bajo prueba
    para ese input (igual que en el runner de evaluación).
    """
    cases = load_dataset(dataset_path)
    report = CalibrationReport(
        dataset=dataset_path,
        model=model_name,
        started_at=datetime.now(timezone.utc).isoformat(),
    )
    for case in cases:
        human_label = str(case.raw.get("human_label", "")).strip().lower()
        if human_label not in ("pass", "fail"):
            raise CalibrationError(
                f"caso {case.id}: human_label inválido {human_label!r} (usa 'pass' o 'fail')"
            )

        output, latency_ms = adapter.call(case.input)
        verdict = judge.evaluate(case, output)
        agreement = verdict.verdict == human_label

        if agreement:
            report.agreements += 1
        else:
            report.disagreements += 1

        report.total_cases += 1
        report.results.append(
            CalibrationCaseResult(
                case_id=case.id,
                dimension=case.dimension,
                human_label=human_label,
                judge_verdict=verdict.verdict,
                agreement=agreement,
                confidence=verdict.confidence,
                justification=verdict.justification,
                latency_ms=latency_ms,
                input=case.input,
            )
        )
    report.finalize()
    return report


class CalibrationError(RuntimeError):
    pass
