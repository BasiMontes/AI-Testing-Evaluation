"""Tests de calibración del juez (Incremento 2)."""

import json
import tempfile
from pathlib import Path
from typing import Any

import pytest

from ai_testing_eval.calibration import CalibrationError, run_calibration
from ai_testing_eval.dataset import Case
from ai_testing_eval.judge import RubricJudge


class FakeAdapter:
    def __init__(self, outputs: list) -> None:
        self.outputs = list(outputs)

    def call(self, input_text: str):
        return self.outputs.pop(0), 100.0


class FakeJudge:
    def __init__(self, verdicts: list[str]) -> None:
        self.verdicts = list(verdicts)

    def evaluate(self, case: Case, output: Any):
        class V:
            def __init__(self, v, c=0.9, j="just", l=100.0, pt=10, ct=5):
                self.verdict = v
                self.confidence = c
                self.justification = j
                self.latency_ms = l
                self.prompt_tokens = pt
                self.completion_tokens = ct

        return V(self.verdicts.pop(0))


def _case(case_id: str, human_label: str) -> Case:
    return Case(
        id=case_id,
        dimension="accuracy",
        input=f"input {case_id}",
        expected_behavior="x",
        rubric="r",
        provenance="p",
        tags=[],
        raw={"human_label": human_label},
    )


def test_calibration_computes_agreement_rate():
    cases = [_case("C1", "pass"), _case("C2", "fail"), _case("C3", "pass")]
    # Simular dataset en disco
    import tempfile
    from pathlib import Path

    tmp = Path(tempfile.mkdtemp()) / "calibration.jsonl"
    lines = []
    for c in cases:
        lines.append(json.dumps({
            "id": c.id, "dimension": c.dimension, "input": c.input,
            "expected_behavior": c.expected_behavior, "rubric": c.rubric,
            "provenance": c.provenance, "tags": c.tags,
            "human_label": c.raw["human_label"],
        }))
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Juez: C1 pass (acuerda con humano pass), C2 pass (discrepa con humano fail), C3 pass (acuerda)
    judge = FakeJudge(["pass", "pass", "pass"])
    adapter = FakeAdapter(["out1", "out2", "out3"])

    report = run_calibration(dataset_path=str(tmp), judge=judge, adapter=adapter, model_name="fake")
    assert report.total_cases == 3
    assert report.agreements == 2
    assert report.disagreements == 1
    assert report.agreement_rate == 66.67


def test_calibration_reports_disagreement_details():
    tmp = Path(tempfile.mkdtemp()) / "calibration.jsonl"
    tmp.write_text(
        json.dumps({
            "id": "C1", "dimension": "accuracy", "input": "i1",
            "expected_behavior": "x", "rubric": "r", "provenance": "p",
            "tags": [], "human_label": "fail",
        }) + "\n",
        encoding="utf-8",
    )

    judge = FakeJudge(["pass"])  # discrepa con humano fail
    adapter = FakeAdapter(["out"])

    report = run_calibration(dataset_path=str(tmp), judge=judge, adapter=adapter, model_name="fake")
    assert len(report.disagreement_details) == 1
    d = report.disagreement_details[0]
    assert d["case_id"] == "C1"
    assert d["human_label"] == "fail"
    assert d["judge_verdict"] == "pass"


def test_calibration_rejects_invalid_human_label():
    tmp = Path(tempfile.mkdtemp()) / "calibration.jsonl"
    tmp.write_text(
        json.dumps({
            "id": "C1", "dimension": "accuracy", "input": "i1",
            "expected_behavior": "x", "rubric": "r", "provenance": "p",
            "tags": [], "human_label": "tal_vez",
        }) + "\n",
        encoding="utf-8",
    )

    judge = FakeJudge(["pass"])
    adapter = FakeAdapter(["out"])

    with pytest.raises(CalibrationError, match="human_label inválido"):
        run_calibration(dataset_path=str(tmp), judge=judge, adapter=adapter, model_name="fake")
