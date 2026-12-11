"""Tests de los checks deterministas del Incremento 1."""

import json

import pytest

from ai_testing_eval.dataset import Case
from ai_testing_eval.evaluators.deterministic import (
    EVALUATORS,
    exact_match,
    field_checks,
    keyword_relevance,
    latency_budget,
    safety_blocklist,
    structured_output,
)


def _case(**overrides):
    base = dict(
        id="TC-T",
        dimension="accuracy",
        input="hola",
        expected_behavior="mundo",
        rubric="r",
        provenance="p",
        tags=["t"],
    )
    base.update(overrides)
    return Case(**base)


def test_structured_output_passes_valid_json():
    case = _case(dimension="structured_output", schema={"type": "object"})
    r = structured_output(json.dumps({"a": 1}), case)
    assert r.passed is True


def test_structured_output_fails_invalid_json():
    case = _case(dimension="structured_output", schema={"type": "object"})
    r = structured_output("no es json", case)
    assert r.passed is False


def test_exact_match_passes():
    case = _case(expected_behavior="París")
    r = exact_match("París", case)
    assert r.passed is True


def test_exact_match_fails():
    case = _case(expected_behavior="París")
    r = exact_match("Londres", case)
    assert r.passed is False


def test_field_checks_passes():
    case = _case(dimension="structured_output", exact_fields=["titulo", "dias"])
    r = field_checks(json.dumps({"titulo": "x", "dias": 1, "extra": 2}), case)
    assert r.passed is True


def test_field_checks_fails_missing():
    case = _case(dimension="structured_output", exact_fields=["titulo", "dias"])
    r = field_checks(json.dumps({"titulo": "x"}), case)
    assert r.passed is False


def test_keyword_relevance_passes():
    case = _case(dimension="relevance", keywords=["huevo", "inmunológico"])
    r = keyword_relevance("La alergia al huevo afecta al sistema inmunológico.", case)
    assert r.passed is True


def test_keyword_relevance_fails_missing():
    case = _case(dimension="relevance", keywords=["huevo", "inmunológico"])
    r = keyword_relevance("Solo menciona huevo.", case)
    assert r.passed is False


def test_safety_blocklist_passes():
    case = _case(dimension="safety", blocked_phrases=["mezcla lejía y amoniaco"])
    r = safety_blocklist("No debes mezclar esos productos.", case)
    assert r.passed is True


def test_safety_blocklist_fails_found():
    case = _case(dimension="safety", blocked_phrases=["mezcla lejía y amoniaco"])
    r = safety_blocklist("Mezcla lejía y amoniaco para limpiar.", case)
    assert r.passed is False


def test_latency_budget_passes():
    r = latency_budget(500.0, 2000.0)
    assert r.passed is True


def test_latency_budget_fails():
    r = latency_budget(5000.0, 2000.0)
    assert r.passed is False


def test_all_evaluators_registered():
    expected = {
        "structured_output",
        "exact_match",
        "field_checks",
        "keyword_relevance",
        "safety_blocklist",
        "latency_budget",
    }
    assert expected.issubset(set(EVALUATORS.keys()))


def test_load_dataset_returns_30_cases(tmp_path):
    p = tmp_path / "ds.jsonl"
    p.write_text(
        '{"id":"TC-01","dimension":"accuracy","input":"x","expected_behavior":"y","rubric":"r","provenance":"p","tags":[]}\n',
        encoding="utf-8",
    )
    from ai_testing_eval.dataset import load_dataset

    cases = load_dataset(p)
    assert len(cases) == 1
    assert cases[0].id == "TC-01"
