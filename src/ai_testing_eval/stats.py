"""Estadísticas para intervalos de confianza y tests de significancia.

Utilizados por el Incremento 6 para evitar bloquear el gate de CI por ruido
estadístico cuando la diferencia entre baseline y nuevo run no es significativa.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist


@dataclass(frozen=True)
class ConfidenceInterval:
    lower: float
    upper: float
    center: float
    confidence: float


@dataclass(frozen=True)
class ProportionZTest:
    z_score: float
    p_value: float
    is_significant: bool
    diff: float  # p2 - p1
    confidence: float
    ci_lower: float
    ci_upper: float


def _validate_confidence(confidence: float) -> None:
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence debe estar entre 0 y 1")


def _validate_counts(successes: int, total: int) -> None:
    if total < 0:
        raise ValueError("total no puede ser negativo")
    if successes < 0 or successes > total:
        raise ValueError("successes debe estar entre 0 y total")


def _z_score(confidence: float) -> float:
    """Devuelve el z-score bilateral para un nivel de confianza dado."""
    _validate_confidence(confidence)
    return NormalDist().inv_cdf(1.0 - (1.0 - confidence) / 2.0)


def wilson_interval(
    successes: int,
    total: int,
    confidence: float = 0.95,
) -> ConfidenceInterval:
    """Intervalo de confianza de Wilson para una proporción binomial.

    Más robusto que el intervalo de Wald cuando la proporción está cerca de 0
    o 1, o cuando el tamaño muestral es pequeño (p. ej. 30 casos).
    """
    _validate_confidence(confidence)
    _validate_counts(successes, total)
    if total == 0:
        return ConfidenceInterval(0.0, 0.0, 0.0, confidence)

    z = _z_score(confidence)
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    margin = (
        z
        / denominator
        * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total))
    )
    lower = max(0.0, center - margin)
    upper = min(1.0, center + margin)
    return ConfidenceInterval(lower, upper, center, confidence)


def proportion_z_test(
    successes1: int,
    total1: int,
    successes2: int,
    total2: int,
    confidence: float = 0.95,
) -> ProportionZTest:
    """Test z bilateral para la diferencia entre dos proporciones.

    Usa el error estándar agrupado bajo la hipótesis nula para el p-valor, y el
    error estándar no agrupado para el intervalo de confianza de la diferencia.
    """
    _validate_confidence(confidence)
    _validate_counts(successes1, total1)
    _validate_counts(successes2, total2)

    if total1 == 0 or total2 == 0:
        return ProportionZTest(0.0, 1.0, False, 0.0, confidence, 0.0, 0.0)

    p1 = successes1 / total1
    p2 = successes2 / total2
    diff = p2 - p1
    pooled = (successes1 + successes2) / (total1 + total2)

    se_pooled = math.sqrt(
        pooled * (1.0 - pooled) * (1.0 / total1 + 1.0 / total2)
    )
    if se_pooled <= 0:
        z_score = 0.0
        p_value = 1.0
    else:
        z_score = diff / se_pooled
        p_value = math.erfc(abs(z_score) / math.sqrt(2.0))

    se_diff = math.sqrt(
        p1 * (1.0 - p1) / total1 + p2 * (1.0 - p2) / total2
    )
    margin = _z_score(confidence) * se_diff
    ci_lower = max(-1.0, diff - margin)
    ci_upper = min(1.0, diff + margin)

    return ProportionZTest(
        z_score=z_score,
        p_value=p_value,
        is_significant=p_value < 1.0 - confidence,
        diff=diff,
        confidence=confidence,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
    )
