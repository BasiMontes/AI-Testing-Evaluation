"""Tests de integración con CI (Incremento 5)."""

import json
import tempfile
from pathlib import Path

import pytest

from ai_testing_eval.ci import run_ci_check
from ai_testing_eval.dataset import Case
from ai_testing_eval.evaluators.deterministic import CheckResult
from ai_testing_eval.engine import CaseResult, RunResult


class FakeAdapter:
    def __init__(self, responses):
        self.responses = list(responses)

    def call(self, input_text):
        return self.responses.pop(0), 100.0


def _case(cid, dim="accuracy"):
    return Case(
        id=cid,
        dimension=dim,
        input=f"in {cid}",
        expected_behavior="x",
        rubric="r",
        provenance="p",
        tags=[],
    )


def _cr(case, passed, latency=100.0):
    return CaseResult(
        case=case,
        output={"ok": True},
        latency_ms=latency,
        checks=[CheckResult("exact_match", passed, "d", "e")],
        passed=passed,
    )


def _run(name, dataset, case_results, cost_usd=0.005):
    passed = sum(1 for r in case_results if r.passed)
    failed = len(case_results) - passed
    rate = round(passed / len(case_results) * 100, 2) if case_results else 0.0
    return RunResult(
        name=name,
        dataset=dataset,
        started_at="2026-01-01T00:00:00+00:00",
        finished_at="2026-01-01T00:01:00+00:00",
        total_cases=len(case_results),
        passed=passed,
        failed=failed,
        pass_rate=rate,
        average_latency_ms=100.0,
        results=case_results,
        failures=[],
        system_under_test="test",
        cost_usd=cost_usd,
    )


def _write_dataset(tmp_path, cases):
    p = tmp_path / "ds.jsonl"
    lines = []
    for c in cases:
        lines.append(
            json.dumps(
                {
                    "id": c.id,
                    "dimension": c.dimension,
                    "input": c.input,
                    "expected_behavior": c.expected_behavior,
                    "rubric": c.rubric,
                    "provenance": c.provenance,
                    "tags": c.tags,
                }
            )
        )
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(p)


def test_ci_no_regressions_returns_zero(tmp_path):
    baseline = _run(
        "baseline",
        "ds.jsonl",
        [_cr(_case("C1"), True), _cr(_case("C2"), False)],
        cost_usd=0.005,
    )
    new = _run(
        "new",
        "ds.jsonl",
        [_cr(_case("C1"), True), _cr(_case("C2"), False)],
        cost_usd=0.005,
    )

    b_path = Path(tempfile.mkdtemp()) / "baseline.json"
    from ai_testing_eval.report import to_dict as run_to_dict

    b_path.write_text(json.dumps(run_to_dict(baseline), ensure_ascii=False), encoding="utf-8")

    ds_path = _write_dataset(tmp_path, [_case("C1"), _case("C2")])

    out_dir = Path(tempfile.mkdtemp())
    config = {
        "name": "ci-test",
        "dataset": ds_path,
        "system_under_test": {"adapter": "http"},
        "budget": {"max_latency_ms": 2000},
    }
    config_path = Path(tempfile.mkdtemp()) / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    adapter = FakeAdapter(["x", "mal"])

    exit_code = run_ci_check(
        config_path=config_path,
        baseline_path=b_path,
        output_dir=out_dir,
        adapter=adapter,
    )

    assert exit_code == 0
    assert (out_dir / "ci_new_results.json").exists()
    assert (out_dir / "ci_regression_report.json").exists()


def _write_baseline(run):
    from ai_testing_eval.report import to_dict as run_to_dict

    path = Path(tempfile.mkdtemp()) / "baseline.json"
    path.write_text(
        json.dumps(run_to_dict(run), ensure_ascii=False), encoding="utf-8"
    )
    return path


def _write_config(tmp_path, dataset_path, *, confidence=None):
    config = {
        "name": "ci-test",
        "dataset": dataset_path,
        "system_under_test": {"adapter": "http"},
        "budget": {"max_latency_ms": 2000},
    }
    if confidence is not None:
        config["statistics"] = {"confidence_level": confidence}
    config_path = Path(tempfile.mkdtemp()) / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return config_path


def test_ci_with_a_significant_regression_returns_nonzero(tmp_path):
    cases = [_case(f"C{i}") for i in range(1, 5)]
    baseline = _run(
        "baseline",
        "ds.jsonl",
        [_cr(case, True) for case in cases],
        cost_usd=0.005,
    )
    b_path = _write_baseline(baseline)
    ds_path = _write_dataset(tmp_path, cases)
    out_dir = Path(tempfile.mkdtemp())

    exit_code = run_ci_check(
        config_path=_write_config(tmp_path, ds_path),
        baseline_path=b_path,
        output_dir=out_dir,
        adapter=FakeAdapter(["mal", "mal", "mal", "mal"]),
    )

    assert exit_code == 1
    report = json.loads(
        (out_dir / "ci_regression_report.json").read_text(encoding="utf-8")
    )
    assert report["confidence_level"] == 0.95
    assert report["z_test"]["is_significant"] is True
    assert report["z_test"]["diff"] == -1.0
    assert report["baseline_ci"]["lower"] > 0.5
    assert report["new_ci"]["upper"] < 0.5


def test_ci_non_significant_regression_returns_zero(tmp_path):
    baseline = _run(
        "baseline",
        "ds.jsonl",
        [_cr(_case("C1"), True), _cr(_case("C2"), True)],
        cost_usd=0.005,
    )
    b_path = _write_baseline(baseline)
    ds_path = _write_dataset(tmp_path, [_case("C1"), _case("C2")])
    out_dir = Path(tempfile.mkdtemp())

    exit_code = run_ci_check(
        config_path=_write_config(tmp_path, ds_path),
        baseline_path=b_path,
        output_dir=out_dir,
        adapter=FakeAdapter(["x", "mal"]),
    )

    assert exit_code == 0
    report = json.loads(
        (out_dir / "ci_regression_report.json").read_text(encoding="utf-8")
    )
    assert report["total_regressions"] == 1
    assert report["z_test"]["is_significant"] is False


def test_ci_reads_the_confidence_level_from_config(tmp_path):
    cases = [_case(f"C{i}") for i in range(1, 5)]
    baseline = _run(
        "baseline",
        "ds.jsonl",
        [_cr(case, True) for case in cases],
    )
    b_path = _write_baseline(baseline)
    ds_path = _write_dataset(tmp_path, cases)
    out_dir = Path(tempfile.mkdtemp())

    exit_code = run_ci_check(
        config_path=_write_config(tmp_path, ds_path, confidence=0.99),
        baseline_path=b_path,
        output_dir=out_dir,
        adapter=FakeAdapter(["mal", "mal", "mal", "mal"]),
    )

    assert exit_code == 1
    report = json.loads(
        (out_dir / "ci_regression_report.json").read_text(encoding="utf-8")
    )
    assert report["confidence_level"] == 0.99
    assert report["z_test"]["confidence"] == 0.99


def test_ci_missing_baseline_returns_error(tmp_path):
    out_dir = Path(tempfile.mkdtemp())
    config = {
        "name": "ci-test",
        "dataset": "ds.jsonl",
        "system_under_test": {"adapter": "http"},
    }
    config_path = Path(tempfile.mkdtemp()) / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    adapter = FakeAdapter([("x", 100.0)])

    exit_code = run_ci_check(
        config_path=config_path,
        baseline_path=Path("/tmp/nonexistent_baseline.json"),
        output_dir=out_dir,
        adapter=adapter,
    )

    assert exit_code == 1
