"""Adaptadores para el sistema bajo prueba y runner principal."""

from .adapter_http import HttpAdapter
from .adapter_project_b import ProjectBAdapter
from ..engine import run_evaluation, RunResult, CaseResult

__all__ = [
    "HttpAdapter",
    "ProjectBAdapter",
    "run_evaluation",
    "RunResult",
    "CaseResult",
]
