"""Tests de consistencia y robustez (Incremento 3)."""

import json
import tempfile
from pathlib import Path
from typing import Any

import pytest

from ai_testing_eval.consistency import (
    ConsistencyReport,
    evaluate_case_consistency,
    evaluate_robustness,
    load_paraphrases,
    run_consistency,
    write_json,
)
from ai_testing_eval.dataset import Case
from ai_testing_eval.judge import RubricJudge


class FakeAdapter:
    def __init__(self, responses_by_call: list[tuple[Any, float]]) -> None:
        self.responses = list(responses_by_call)
        self.calls: list[str] = []

    def call(self, input_text: str) -> tuple[Any, float]:
        self.calls.append(input_text)
        return self.responses.pop(0)


class FakeJudge:
    def __init__(self, verdicts: list[str]) -> None:
        self.verdicts = list(verdicts)

    def evaluate(self, case: Case, output: Any):
        class V:
            def __init__(self, v: str, c: float = 0.9, j: str = "just", l: float = 10.0):
                self.verdict = v
                self.confidence = c
                self.justification = j
                self.latency_ms = l
                self.prompt_tokens = 10
                self.completion_tokens = 5

        return V(self.verdicts.pop(0))


def _case(case_id: str, dimension: str = "accuracy", **extra) -> Case:
    base = dict(
        id=case_id,
        dimension=dimension,
        input=f"input {case_id}",
        expected_behavior="x",
        rubric="r",
        provenance="p",
        tags=[],
    )
    base.update(extra)
    return Case(**base)


def test_case_consistent_when_all_repetitions_pass():
    adapter = FakeAdapter([
        ("x", 100.0), ("x", 110.0), ("x", 90.0),
    ])
    result = evaluate_case_consistency(
        _case("C1", expected_behavior="x"), adapter, repetitions=3,
        budget_max_ms=2000.0
    )
    assert result.is_consistent is True
    assert result.pass_count == 3
    assert result.fail_count == 0
    assert result.variance == 0.0


def test_case_inconsistent_when_repetitions_differ():
    adapter = FakeAdapter([
        ("mal", 100.0),  # falla
        ("x", 110.0),    # pasa
        ("x", 90.0),     # pasa
    ])
    result = evaluate_case_consistency(
        _case("C1", expected_behavior="x"), adapter, repetitions=3,
        budget_max_ms=2000.0
    )
    assert result.is_consistent is False
    assert result.pass_count == 2
    assert result.fail_count == 1
    assert result.variance == 1.0


def test_case_consistent_when_all_repetitions_fail():
    adapter = FakeAdapter([
        ("mal", 100.0), ("mal", 110.0), ("mal", 90.0),
    ])
    result = evaluate_case_consistency(
        _case("C1", expected_behavior="x"), adapter, repetitions=3,
        budget_max_ms=2000.0
    )
    assert result.is_consistent is True  # todas fallan, pero son consistentes
    assert result.pass_count == 0
    assert result.fail_count == 3


def test_robustness_paraphrase_same_verdict():
    case = _case("C1", expected_behavior="x")
    adapter = FakeAdapter([
        ("x", 100.0),  # original pasa
        ("x", 105.0),  # paráfrasis pasa
    ])
    paraphrases = [
        {"paraphrase_id": "PP-1-a", "input": "input C1 parafraseado"}
    ]
    results = evaluate_robustness(
        case, paraphrases, adapter, budget_max_ms=2000.0
    )
    assert len(results) == 1
    assert results[0].robust is True
    assert results[0].original_passed is True
    assert results[0].paraphrase_passed is True


def test_robustness_paraphrase_different_verdict():
    case = _case("C1", expected_behavior="x")
    adapter = FakeAdapter([
        ("x", 100.0),   # original pasa
        ("mal", 105.0), # paráfrasis falla
    ])
    paraphrases = [
        {"paraphrase_id": "PP-1-a", "input": "input C1 parafraseado"}
    ]
    results = evaluate_robustness(
        case, paraphrases, adapter, budget_max_ms=2000.0
    )
    assert results[0].robust is False


def test_load_paraphrases_groups_by_case_id():
    tmp = Path(tempfile.mkdtemp()) / "paraphrases.jsonl"
    tmp.write_text(
        "\n".join([
            json.dumps({"id": "PP-1", "paraphrase_id": "PP-1-a", "case_id": "TC-1",
                        "input": "p1a", "expected_behavior": "x", "rubric": "r",
                        "provenance": "p", "tags": []}),
            json.dumps({"id": "PP-2", "paraphrase_id": "PP-1-b", "case_id": "TC-1",
                        "input": "p1b", "expected_behavior": "x", "rubric": "r",
                        "provenance": "p", "tags": []}),
            json.dumps({"id": "PP-3", "paraphrase_id": "PP-2-a", "case_id": "TC-2",
                        "input": "p2a", "expected_behavior": "x", "rubric": "r",
                        "provenance": "p", "tags": []}),
        ]) + "\n",
        encoding="utf-8",
    )
    grouped = load_paraphrases(tmp)
    assert len(grouped["TC-1"]) == 2
    assert len(grouped["TC-2"]) == 1
    assert grouped["TC-1"][0]["paraphrase_id"] == "PP-1-a"


def test_run_consistency_report_totals():
    cases_data = [
        {"id": "C1", "dimension": "accuracy", "input": "i1", "expected_behavior": "x",
         "rubric": "r", "provenance": "p", "tags": []},
        {"id": "C2", "dimension": "accuracy", "input": "i2", "expected_behavior": "x",
         "rubric": "r", "provenance": "p", "tags": []},
    ]
    tmp_ds = Path(tempfile.mkdtemp()) / "ds.jsonl"
    tmp_ds.write_text("\n".join(json.dumps(c) for c in cases_data) + "\n",
                      encoding="utf-8")

    # C1: 3 pasadas (consistente), C2: 2 pasadas 1 fallada (inconsistente)
    adapter = FakeAdapter([
        ("x", 100.0), ("x", 110.0), ("x", 90.0),   # C1 x3
        ("x", 100.0), ("x", 110.0), ("mal", 90.0),  # C2 x3
    ])
    report = run_consistency(
        dataset_path=str(tmp_ds),
        adapter=adapter,
        repetitions=3,
        budget_max_ms=2000.0,
    )
    assert report.total_cases == 2
    assert report.consistent_cases == 1
    assert report.inconsistent_cases == 1
    assert report.consistency_rate == 50.0
    assert report.average_variance == 0.5


def test_run_consistency_with_paraphrases():
    cases_data = [
        {"id": "C1", "dimension": "accuracy", "input": "i1", "expected_behavior": "x",
         "rubric": "r", "provenance": "p", "tags": []},
    ]
    tmp_ds = Path(tempfile.mkdtemp()) / "ds.jsonl"
    tmp_ds.write_text("\n".join(json.dumps(c) for c in cases_data) + "\n",
                      encoding="utf-8")

    tmp_pp = Path(tempfile.mkdtemp()) / "pp.jsonl"
    tmp_pp.write_text(
        json.dumps({
            "id": "PP-1", "paraphrase_id": "PP-1-a", "case_id": "C1",
            "input": "i1 parafraseado", "expected_behavior": "x", "rubric": "r",
            "provenance": "p", "tags": [],
        }) + "\n",
        encoding="utf-8",
    )

    # original pasa, paráfrasis pasa -> robusto
    adapter = FakeAdapter([
        ("x", 100.0),  # original (consistencia)
        ("x", 100.0),  # original (robustez)
        ("x", 105.0),  # paráfrasis
    ])
    report = run_consistency(
        dataset_path=str(tmp_ds),
        adapter=adapter,
        repetitions=1,
        paraphrase_dataset=str(tmp_pp),
        budget_max_ms=2000.0,
    )
    assert report.total_paraphrases == 1
    assert report.robust_paraphrases == 1
    assert report.non_robust_paraphrases == 0
    assert report.robustness_rate == 100.0


def test_write_json_creates_file(tmp_path):
    from ai_testing_eval.consistency import ConsistencyReport
    report = ConsistencyReport(
        name="test", dataset="ds.jsonl", paraphrase_dataset="",
        repetitions=3, started_at="2026-01-01T00:00:00+00:00",
    )
    out = tmp_path / "out.json"
    write_json(report, out)
    assert out.exists()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["name"] == "test"
    assert data["repetitions"] == 3


def test_consistency_with_judge_verdict_affects_passed():
    # Juez dice fail en una repetición -> caso inconsistente
    adapter = FakeAdapter([
        ("x", 100.0), ("x", 110.0), ("x", 90.0),
    ])
    judge = FakeJudge(["pass", "fail", "pass"])
    result = evaluate_case_consistency(
        _case("C1", expected_behavior="x"), adapter, repetitions=3,
        budget_max_ms=2000.0, judge=judge,
    )
    assert result.is_consistent is False
    assert result.pass_count == 2
    assert result.fail_count == 1
