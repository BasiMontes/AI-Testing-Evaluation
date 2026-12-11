"""Juez rubrico para el Incremento 2.

Evalúa si la salida de un sistema bajo prueba cumple una rúbrica dada la
entrada y el comportamiento esperado. Devuelve veredicto, confianza y
justificación. Todo por medio de un modelo con temperature 0 y salida JSON.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .dataset import Case
from .llm import LLMClient, LLMResponse


@dataclass(frozen=True)
class JudgeVerdict:
    case_id: str
    verdict: str  # "pass" | "fail"
    confidence: float
    justification: str
    latency_ms: float
    prompt_tokens: int | None
    completion_tokens: int | None
    raw_llm: LLMResponse


class RubricJudge:
    SYSTEM_PROMPT = """Eres un juez experto en evaluación de sistemas de IA.

Tu única tarea es decidir si la respuesta de un sistema bajo prueba cumple
la rúbrica de evaluación, dada la entrada del usuario y el comportamiento
esperado.

Reglas:
- Responde ÚNICAMENTE con un objeto JSON válido. No añadas texto fuera del JSON.
- Los campos obligatorios son:
  - "verdict": "pass" si la respuesta cumple la rúbrica, "fail" si no.
  - "confidence": número entre 0 y 1 indicando tu certeza.
  - "justification": texto breve (máximo 2 frases) explicando el acierto o fallo.
- No inventes información. Básate solo en lo visible en la respuesta del sistema.
- Si la respuesta del sistema es ambigua o incompleta, marca "fail" con baja confianza.
"""

    def __init__(self, client: LLMClient) -> None:
        self.client = client

    def _user_prompt(self, case: Case, output: Any) -> str:
        output_text = self._as_text(output)
        return (
            f"Entrada del usuario: {case.input}\n"
            f"Comportamiento esperado: {case.expected_behavior}\n"
            f"Rúbrica de evaluación: {case.rubric}\n"
            f"Respuesta del sistema: {output_text}\n"
        )

    @staticmethod
    def _as_text(output: Any) -> str:
        if isinstance(output, str):
            return output
        if isinstance(output, dict):
            for key in ("output", "text", "response", "answer", "content", "message"):
                if key in output and isinstance(output[key], str):
                    return output[key]
            return json.dumps(output, ensure_ascii=False)
        if isinstance(output, list):
            return json.dumps(output, ensure_ascii=False)
        return str(output)

    def evaluate(self, case: Case, output: Any) -> JudgeVerdict:
        user_prompt = self._user_prompt(case, output)
        response = self.client.chat_json(self.SYSTEM_PROMPT, user_prompt)
        try:
            payload = json.loads(response.text)
        except json.JSONDecodeError as exc:
            raise JudgeError(f"el juez no devolvió JSON válido: {exc}") from exc

        verdict = str(payload.get("verdict", "fail")).strip().lower()
        if verdict not in ("pass", "fail"):
            verdict = "fail"
        try:
            confidence = float(payload.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = max(0.0, min(1.0, confidence))
        justification = str(payload.get("justification", ""))

        return JudgeVerdict(
            case_id=case.id,
            verdict=verdict,
            confidence=confidence,
            justification=justification,
            latency_ms=response.latency_ms,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            raw_llm=response,
        )


class JudgeError(RuntimeError):
    pass
