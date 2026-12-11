"""Cliente LLM mínimo para Project C.

Se comunica con un endpoint OpenAI-compatible (chat/completions). Soporta
modo JSON para el juez y temperatura 0 por defecto. Todas las llamadas se
pueden cachear por (modelo, system, user) para que una re-ejecución mida el
cambio del sistema bajo prueba y no la varianza del modelo.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any

import requests


@dataclass(frozen=True)
class LLMResponse:
    text: str
    prompt_tokens: int | None
    completion_tokens: int | None
    latency_ms: float
    raw: dict[str, Any]


class LLMClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str,
        *,
        temperature: float = 0.0,
        timeout_seconds: int = 60,
        cache_enabled: bool = True,
    ) -> None:
        if not api_key:
            raise ValueError("api_key es obligatoria: set QA_MODEL_API_KEY")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.timeout = timeout_seconds
        self.cache_enabled = cache_enabled
        self._cache: dict[str, LLMResponse] = {}

    def _cache_key(self, system: str, user: str) -> str:
        payload = f"{self.model}|{self.temperature}|{system}|{user}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def chat_json(self, system: str, user: str) -> LLMResponse:
        """Llama al endpoint chat/completions con response_format json_object."""
        if self.cache_enabled:
            key = self._cache_key(system, user)
            if key in self._cache:
                return self._cache[key]

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }

        started = time.perf_counter()
        try:
            resp = requests.post(url, headers=headers, json=body, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as exc:
            raise LLMError(f"llamada al modelo falló: {exc}") from exc
        latency_ms = (time.perf_counter() - started) * 1000

        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"respuesta del modelo sin contenido: {data}") from exc

        usage = data.get("usage", {}) or {}
        response = LLMResponse(
            text=text,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            latency_ms=latency_ms,
            raw=data,
        )

        if self.cache_enabled:
            self._cache[key] = response
        return response

    def clear_cache(self) -> None:
        self._cache.clear()


class LLMError(RuntimeError):
    pass
