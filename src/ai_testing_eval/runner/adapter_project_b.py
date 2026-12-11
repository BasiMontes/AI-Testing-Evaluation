"""Adaptador que ejecuta una etapa de Project B como sistema bajo prueba.

Delegada en la CLI de Project B (`qa`) con el run id del caso. Está pensada
para que C pueda evaluar la calidad del análisis, planificación y diagnóstico
que genera B, sin que B sea el único juez de su propio trabajo.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any


class ProjectBAdapter:
    """Ejecuta `qa <stage> <run-id>` y captura la salida como salida del SUT."""

    def __init__(self, repo_path: str | Path, stage: str = "analyze"):
        self.repo_path = Path(repo_path)
        self.stage = stage

    def call(self, input_text: str) -> tuple[Any, float]:
        """input_text se interpreta como run-id de Project B."""
        start = time.perf_counter()
        try:
            completed = subprocess.run(
                ["uv", "run", "qa", self.stage, input_text],
                cwd=self.repo_path,
                capture_output=True,
                text=True,
                timeout=120,
            )
            output: Any = {
                "stdout": completed.stdout,
                "stderr": completed.stderr,
                "returncode": completed.returncode,
            }
        except (subprocess.TimeoutExpired, FileNotFoundError) as exc:
            output = {"error": str(exc)}
        latency_ms = (time.perf_counter() - start) * 1000
        return output, latency_ms
