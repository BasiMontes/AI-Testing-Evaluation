"""Tests del reporte de regresión (Incremento 4)."""

import json
import tempfile
from pathlib import Path

import pytest

from ai_testing_eval.dataset import Case
from ai_testing_eval.evaluators.deterministic import CheckResult
from ai_testing_eval.engine import CaseResult, RunResult
from ai_testing_eval.regression import (
    compare_runs,
    load_run_from_json,
    to_dict,
    write_json,
)


def _check(name: str, passed: bool, detail: str = "", evidence: str = "") -> CheckResult:
    return CheckResult(name=name, passed=passed, detail=detail, evidence=evidence)


def _case(case_id: str, dimension: str = "accuracy") -> Case:
    return Case(
        id=case_id,
        dimension=dimension,
        input=f"input {case_id}",
        expected_behavior="x",
        rubric="r",
        provenance="p",
        tags=[],
    )


def _case_result(case: Case, passed: bool, latency_ms: float = 100.0) -> CaseResult:
    check = _check("exact_match", passed, "ok" if passed else "falla", "ev")
    return CaseResult(
        case=case,
        output={"result": "ok"},
        latency_ms=latency_ms,
        checks=[check],
        passed=passed,
    )


def _run(
    name: str,
    dataset: str,
    case_results: list[CaseResult],
    pass_rate: float | None = None,
    cost_usd: float | None = None,
) -> RunResult:
    passed = sum(1 for r in case_results if r.passed)
    failed = len(case_results) - passed
    rate = round(passed / len(case_results) * 100, 2) if case_results else 0.0
    avg_lat = round(sum(r.latency_ms for r in case_results) / len(case_results), 2) if case_results else None
    return RunResult(
        name=name,
        dataset=dataset,
        started_at="2026-01-01T00:00:00+00:00",
        finished_at="2026-01-01T00:01:00+00:00",
        total_cases=len(case_results),
        passed=passed,
        failed=failed,
        pass_rate=pass_rate if pass_rate is not None else rate,
        average_latency_ms=avg_lat,
        results=case_results,
        failures=[],
        system_under_test="test",
        cost_usd=cost_usd,
    )


def test_compare_runs_detects_regressions_and_improvements():
    baseline = _run(
        "baseline",
        "ds.jsonl",
        [
            _case_result(_case("C1", "accuracy"), True),
            _case_result(_case("C2", "accuracy"), True),
            _case_result(_case("C3", "safety"), True),
            _case_result(_case("C4", "safety"), False),
        ],
        cost_usd=0.001,
    )
    new = _run(
        "new",
        "ds.jsonl",
        [
            _case_result(_case("C1", "accuracy"), True),   # sigue pasando
            _case_result(_case("C2", "accuracy"), False),  # REGRESIÓN
            _case_result(_case("C3", "safety"), False),    # REGRESIÓN
            _case_result(_case("C4", "safety"), True),     # MEJORA
        ],
        cost_usd=0.002,
    )

    report = compare_runs(baseline, new)

    assert report.total_cases_baseline == 4
    assert report.total_cases_new == 4
    assert report.pass_rate_baseline == 75.0
    assert report.pass_rate_new == 50.0
    assert report.pass_rate_delta == -25.0
    assert report.cost_delta_usd == 0.001

    reg_ids = {r.case_id for r in report.regressions}
    imp_ids = {r.case_id for r in report.improvements}
    assert reg_ids == {"C2", "C3"}
    assert imp_ids == {"C4"}

    # C2 y C3: pasaban -> fallan
    for r in report.regressions:
        assert r.baseline_passed is True
        assert r.new_passed is False
    # C4: fallaba -> pasa
    for r in report.improvements:
        assert r.baseline_passed is False
        assert r.new_passed is True


def test_compare_runs_dimension_deltas():
    baseline = _run(
        "baseline",
        "ds.jsonl",
        [
            _case_result(_case("C1", "accuracy"), True),
            _case_result(_case("C2", "accuracy"), False),
            _case_result(_case("C3", "safety"), True),
        ],
    )
    new = _run(
        "new",
        "ds.jsonl",
        [
            _case_result(_case("C1", "accuracy"), True),
            _case_result(_case("C2", "accuracy"), True),
            _case_result(_case("C3", "safety"), True),
        ],
    )

    report = compare_runs(baseline, new)

    dims = {d.dimension: d for d in report.dimension_deltas}
    assert dims["accuracy"].baseline_pass_rate == 50.0
    assert dims["accuracy"].new_pass_rate == 100.0
    assert dims["accuracy"].delta == 50.0
    assert dims["safety"].baseline_pass_rate == 100.0
    assert dims["safety"].new_pass_rate == 100.0
    assert dims["safety"].delta == 0.0


def test_compare_runs_no_changes():
    baseline = _run(
        "baseline",
        "ds.jsonl",
        [
            _case_result(_case("C1", "accuracy"), True),
            _case_result(_case("C2", "accuracy"), False),
        ],
    )
    new = _run(
        "new",
        "ds.jsonl",
        [
            _case_result(_case("C1", "accuracy"), True),
            _case_result(_case("C2", "accuracy"), False),
        ],
    )

    report = compare_runs(baseline, new)
    assert report.pass_rate_delta == 0.0
    assert report.regressions == []
    assert report.improvements == []
    assert report.total_regressions == 0
    assert report.total_improvements == 0


def test_to_dict_contains_expected_keys():
    baseline = _run(
        "baseline",
        "ds.jsonl",
        [_case_result(_case("C1", "accuracy"), True)],
    )
    new = _run(
        "new",
        "ds.jsonl",
        [_case_result(_case("C1", "accuracy"), False)],
    )
    report = compare_runs(baseline, new)
    d = to_dict(report)

    assert d["baseline_name"] == "baseline"
    assert d["new_name"] == "new"
    assert d["pass_rate_baseline"] == 100.0
    assert d["pass_rate_new"] == 0.0
    assert d["pass_rate_delta"] == -100.0
    assert d["total_regressions"] == 1
    assert d["total_improvements"] == 0
    assert len(d["dimension_deltas"]) == 1
    assert d["dimension_deltas"][0]["dimension"] == "accuracy"


def test_write_json_creates_file(tmp_path):
    baseline = _run(
        "baseline",
        "ds.jsonl",
        [_case_result(_case("C1", "accuracy"), True)],
    )
    new = _run(
        "new",
        "ds.jsonl",
        [_case_result(_case("C1", "accuracy"), False)],
    )
    report = compare_runs(baseline, new)
    out = tmp_path / "regression.json"
    write_json(report, out)
    assert out.exists()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["total_regressions"] == 1


def test_load_run_from_json(tmp_path):
    baseline = _run(
        "baseline",
        "ds.jsonl",
        [
            _case_result(_case("C1", "accuracy"), True),
            _case_result(_case("C2", "accuracy"), False),
        ],
        cost_usd=0.005,
    )
    out = tmp_path / "baseline.json"
    # Serializar manualmente porque RunResult no tiene to_dict propio
    from ai_testing_eval.report import to_dict as run_to_dict

    data = run_to_dict(baseline)
    data["cost_usd"] = 0.005
    out.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    loaded = load_run_from_json(out)
    assert loaded.name == "baseline"
    assert loaded.total_cases == 2
    assert loaded.passed == 1
    assert loaded.cost_usd == 0.005
    assert len(loaded.results) == 2
    assert loaded.results[0].passed is True
    assert loaded.results[1].passed is False


def test_compare_runs_with_loaded_json(tmp_path):
    from ai_testing_eval.report import to_dict as run_to_dict

    baseline = _run(
        "baseline",
        "ds.jsonl",
        [
            _case_result(_case("C1", "accuracy"), True),
            _case_result(_case("C2", "accuracy"), True),
        ],
    )
    new = _run(
        "new",
        "ds.jsonl",
        [
            _case_result(_case("C1", "accuracy"), True),
            _case_result(_case("C2", "accuracy"), False),
        ],
    )

    b_path = tmp_path / "baseline.json"
    n_path = tmp_path / "new.json"
    b_path.write_text(json.dumps(run_to_dict(baseline), ensure_ascii=False), encoding="utf-8")
    n_path.write_text(json.dumps(run_to_dict(new), ensure_ascii=False), encoding="utf-8")

    b_loaded = load_run_from_json(b_path)
    n_loaded = load_run_from_json(n_path)
    report = compare_runs(b_loaded, n_loaded)

    assert report.total_regressions == 1
    assert report.regressions[0].case_id == "C2"


def test_compare_runs_reports_confidence_intervals_and_significance():
    baseline = _run(
        "baseline",
        "ds.jsonl",
        [_case_result(_case(f"C{i}"), True) for i in range(10)],
    )
    new = _run(
        "new",
        "ds.jsonl",
        [
            _case_result(_case(f"C{i}"), i < 5)
            for i in range(10)
        ],
    )

    report = compare_runs(baseline, new)

    assert report.confidence_level == 0.95
    assert report.baseline_ci is not None
    assert report.baseline_ci.lower > 0.6
    assert report.new_ci is not None
    assert report.new_ci.upper < 0.9
    assert report.z_test is not None
    assert report.z_test.is_significant is True
    assert report.is_statistically_significant is True

    data = to_dict(report)
    assert data["z_test"]["ci_upper"] < 0.0
    assert data["baseline_ci"]["confidence"] == 0.95


def test_compare_runs_accepts_a_custom_confidence_level():
    baseline = _run(
        "baseline",
        "ds.jsonl",
        [_case_result(_case(f"C{i}"), True) for i in range(10)],
    )
    new = _run(
        "new",
        "ds.jsonl",
        [_case_result(_case(f"C{i}"), i < 8) for i in range(10)],
    )

    report = compare_runs(baseline, new, confidence=0.99)

    assert report.confidence_level == 0.99
    assert report.z_test is not None
    assert report.z_test.confidence == 0.99
    assert report.baseline_ci is not None
    assert report.baseline_ci.confidence == 0.99
