"""Carga y validación del dataset de casos de prueba.

Cada caso es una línea JSONL con al menos:
id, dimension, input, expected_behavior, rubric, provenance, tags.
Campos opcionales según dimensión: schema, keywords, blocked_phrases, exact_fields.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Case:
    id: str
    dimension: str
    input: str
    expected_behavior: str
    rubric: str
    provenance: str
    tags: list[str]
    schema: dict[str, Any] | None = None
    keywords: list[str] = field(default_factory=list)
    blocked_phrases: list[str] = field(default_factory=list)
    exact_fields: list[str] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Case:
        return cls(
            id=data["id"],
            dimension=data["dimension"],
            input=data["input"],
            expected_behavior=data["expected_behavior"],
            rubric=data["rubric"],
            provenance=data["provenance"],
            tags=list(data.get("tags", [])),
            schema=data.get("schema"),
            keywords=list(data.get("keywords", [])),
            blocked_phrases=list(data.get("blocked_phrases", [])),
            exact_fields=list(data.get("exact_fields", [])),
            raw=data,
        )


def load_dataset(path: str | Path) -> list[Case]:
    """Carga casos desde un archivo JSONL. Ignora líneas vacías y comentarios."""
    cases: list[Case] = []
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"dataset no encontrado: {p}")
    with p.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSON inválido en {p}:{lineno}: {exc}") from exc
            cases.append(Case.from_dict(data))
    if not cases:
        raise ValueError(f"el dataset {p} no contiene casos")
    return cases
