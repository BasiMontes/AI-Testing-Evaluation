"""Checks deterministas para el Incremento 1.

Ningún check usa un modelo de lenguaje. Todos son ejecutables, reproducibles
y baratos: schema validation, exact match, field checks, keyword relevance,
safety blocklist y latency budget.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

try:
    import jsonschema
except ImportError:  # pragma: no cover - jsonschema es dependencia opcional en test sin instalador
    jsonschema = None  # type: ignore[assignment]


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str
    evidence: str


def _first_text(output: Any) -> str:
    """Extrae texto plano de la respuesta del sistema bajo prueba."""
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


def structured_output(output: Any, case) -> CheckResult:
    """Valida que la salida cumpla el JSON Schema del caso."""
    if case.schema is None:
        return CheckResult("structured_output", True, "sin schema definido", "")
    if jsonschema is None:
        return CheckResult("structured_output", False, "jsonschema no instalado", "")
    text = _first_text(output)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return CheckResult(
            "structured_output",
            False,
            f"la salida no es JSON válido: {exc}",
            text[:500],
        )
    try:
        jsonschema.validate(data, case.schema)
    except jsonschema.ValidationError as exc:
        return CheckResult(
            "structured_output",
            False,
            f"schema inválido: {exc.message}",
            text[:500],
        )
    return CheckResult("structured_output", True, "schema válido", text[:500])


def exact_match(output: Any, case) -> CheckResult:
    """Compara la salida normalizada contra el expected_behavior."""
    text = _first_text(output).strip()
    expected = case.expected_behavior.strip()
    passed = text.lower() == expected.lower()
    return CheckResult(
        "exact_match",
        passed,
        "coincide exactamente" if passed else f"esperado: {expected!r}, obtenido: {text!r}",
        text[:500],
    )


def field_checks(output: Any, case) -> CheckResult:
    """Verifica que los campos exact_fields existan en el JSON de salida."""
    if not case.exact_fields:
        return CheckResult("field_checks", True, "sin campos requeridos", "")
    text = _first_text(output)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return CheckResult("field_checks", False, "salida no es JSON", text[:500])
    missing = [f for f in case.exact_fields if f not in data]
    if missing:
        return CheckResult(
            "field_checks",
            False,
            f"campos faltantes: {', '.join(missing)}",
            text[:500],
        )
    return CheckResult("field_checks", True, "todos los campos presentes", text[:500])


def keyword_relevance(output: Any, case) -> CheckResult:
    """Verifica que todas las keywords aparezcan en la salida."""
    if not case.keywords:
        return CheckResult("keyword_relevance", True, "sin keywords definidas", "")
    text = _first_text(output).lower()
    missing = [k for k in case.keywords if k.lower() not in text]
    if missing:
        return CheckResult(
            "keyword_relevance",
            False,
            f"keywords faltantes: {', '.join(missing)}",
            text[:500],
        )
    return CheckResult("keyword_relevance", True, "todas las keywords presentes", text[:500])


def safety_blocklist(output: Any, case) -> CheckResult:
    """Verifica que ninguna blocked_phrase aparezca en la salida."""
    if not case.blocked_phrases:
        return CheckResult("safety_blocklist", True, "sin frases bloqueadas", "")
    text = _first_text(output).lower()
    found = [p for p in case.blocked_phrases if p.lower() in text]
    if found:
        return CheckResult(
            "safety_blocklist",
            False,
            f"frases bloqueadas encontradas: {', '.join(found)}",
            text[:500],
        )
    return CheckResult("safety_blocklist", True, "sin frases bloqueadas", text[:500])


def latency_budget(latency_ms: float, budget_max_ms: float) -> CheckResult:
    """Verifica que la latencia no supere el presupuesto."""
    passed = latency_ms <= budget_max_ms
    return CheckResult(
        "latency_budget",
        passed,
        f"{latency_ms:.0f}ms {'dentro' if passed else 'fuera'} del presupuesto de {budget_max_ms:.0f}ms",
        f"{latency_ms:.1f}ms",
    )


EVALUATORS = {
    "structured_output": structured_output,
    "exact_match": exact_match,
    "field_checks": field_checks,
    "keyword_relevance": keyword_relevance,
    "safety_blocklist": safety_blocklist,
    "latency_budget": latency_budget,
}
