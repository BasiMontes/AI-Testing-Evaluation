"""Adaptador HTTP para el sistema bajo prueba."""

from __future__ import annotations

import json
import time
from typing import Any

import requests


class HttpAdapter:
    def __init__(self, base_url: str, endpoint: str, timeout_seconds: int = 30):
        self.base_url = base_url.rstrip("/")
        self.endpoint = endpoint
        self.timeout = timeout_seconds

    def call(self, input_text: str) -> tuple[Any, float]:
        """Envía el input al sistema bajo prueba y devuelve (respuesta, latency_ms)."""
        url = f"{self.base_url}{self.endpoint}"
        start = time.perf_counter()
        try:
            resp = requests.post(
                url,
                json={"input": input_text},
                timeout=self.timeout,
                headers={"Content-Type": "application/json"},
            )
            resp.raise_for_status()
            try:
                output: Any = resp.json()
            except ValueError:
                output = resp.text
        except requests.RequestException as exc:
            output = {"error": str(exc)}
        latency_ms = (time.perf_counter() - start) * 1000
        return output, latency_ms
