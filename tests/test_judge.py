"""Tests del juez rubrico (Incremento 2)."""

import json

import pytest

from ai_testing_eval.dataset import Case
from ai_testing_eval.judge import JudgeError, RubricJudge


class FakeLLMClient:
    provider = "fake"
    model = "fake-model"

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def chat_json(self, system: str, user: str):
        self.calls.append((system, user))
        text = self.responses.pop(0)

        class FakeUsage:
            def get(self, key, default=None):
                return default

        class FakeResponse:
            def __init__(self, text: str):
                self.text = text
                self.prompt_tokens = 10
                self.completion_tokens = 5
                self.latency_ms = 100.0
                self.raw = {"usage": {}}

        return FakeResponse(text)


def _case(**overrides):
    base = dict(
        id="TC-T",
        dimension="accuracy",
        input="hola",
        expected_behavior="mundo",
        rubric="la respuesta debe ser exactamente mundo",
        provenance="p",
        tags=["t"],
    )
    base.update(overrides)
    return Case(**base)


def test_judge_passes_when_verdict_is_pass():
    client = FakeLLMClient(['{"verdict": "pass", "confidence": 0.9, "justification": "correcto"}'])
    judge = RubricJudge(client)
    case = _case()
    verdict = judge.evaluate(case, "mundo")
    assert verdict.verdict == "pass"
    assert verdict.confidence == 0.9
    assert verdict.justification == "correcto"
    assert verdict.case_id == "TC-T"


def test_judge_fails_when_verdict_is_fail():
    client = FakeLLMClient(['{"verdict": "fail", "confidence": 0.7, "justification": "no coincide"}'])
    judge = RubricJudge(client)
    case = _case()
    verdict = judge.evaluate(case, "otra cosa")
    assert verdict.verdict == "fail"


def test_judge_normalizes_invalid_verdict_to_fail():
    client = FakeLLMClient(['{"verdict": "tal_vez", "confidence": 0.5, "justification": "dudoso"}'])
    judge = RubricJudge(client)
    case = _case()
    verdict = judge.evaluate(case, "x")
    assert verdict.verdict == "fail"


def test_judge_clamps_confidence():
    client = FakeLLMClient(['{"verdict": "pass", "confidence": 1.5, "justification": "ok"}'])
    judge = RubricJudge(client)
    case = _case()
    verdict = judge.evaluate(case, "x")
    assert verdict.confidence == 1.0


def test_judge_raises_on_invalid_json():
    client = FakeLLMClient(["no es json"])
    judge = RubricJudge(client)
    case = _case()
    with pytest.raises(JudgeError, match="no devolvió JSON válido"):
        judge.evaluate(case, "x")


def test_judge_calls_llm_with_system_and_user():
    client = FakeLLMClient(['{"verdict": "pass", "confidence": 1.0, "justification": "ok"}'])
    judge = RubricJudge(client)
    case = _case()
    judge.evaluate(case, "mundo")
    system, user = client.calls[0]
    assert "juez experto" in system.lower()
    assert case.input in user
    assert case.rubric in user
    assert "mundo" in user


def test_judge_records_llm_metadata():
    client = FakeLLMClient(['{"verdict": "pass", "confidence": 0.8, "justification": "ok"}'])
    judge = RubricJudge(client)
    case = _case()
    verdict = judge.evaluate(case, "mundo")
    assert verdict.latency_ms == 100.0
    assert verdict.prompt_tokens == 10
    assert verdict.completion_tokens == 5
