"""Tests de intervalos de confianza y significancia (Incremento 6)."""

import pytest

from ai_testing_eval.stats import (
    proportion_z_test,
    wilson_interval,
)


def test_wilson_interval_for_zero_successes():
    ci = wilson_interval(0, 10)

    assert ci.lower == 0.0
    assert 0.2 < ci.upper < 0.32
    assert ci.confidence == 0.95


def test_wilson_interval_for_all_successes():
    ci = wilson_interval(10, 10)

    assert ci.upper == 1.0
    assert 0.68 < ci.lower < 0.75


def test_wilson_interval_for_half_successes():
    ci = wilson_interval(50, 100)

    assert 0.40 < ci.lower < 0.41
    assert 0.59 < ci.upper < 0.60


def test_wilson_interval_empty_sample_is_neutral():
    ci = wilson_interval(0, 0)

    assert (ci.lower, ci.upper, ci.center) == (0.0, 0.0, 0.0)


def test_wilson_interval_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="confidence"):
        wilson_interval(1, 2, 1.5)
    with pytest.raises(ValueError, match="successes"):
        wilson_interval(3, 2)


def test_z_test_detects_a_large_drop():
    result = proportion_z_test(10, 10, 5, 10)

    assert result.diff == -0.5
    assert result.is_significant is True
    assert result.p_value < 0.05
    assert result.ci_upper < 0.0


def test_z_test_does_not_flag_a_small_difference():
    result = proportion_z_test(8, 10, 9, 10)

    assert result.diff == pytest.approx(0.1)
    assert result.is_significant is False
    assert result.p_value > 0.05
    assert result.ci_lower < 0.0 < result.ci_upper


def test_z_test_empty_sample_is_not_significant():
    result = proportion_z_test(0, 0, 1, 1)

    assert result.is_significant is False
    assert result.p_value == 1.0
    assert result.diff == 0.0


def test_z_test_uses_the_requested_confidence():
    result = proportion_z_test(8, 10, 9, 10, confidence=0.80)

    assert result.confidence == 0.80
    assert result.ci_lower < result.diff < result.ci_upper
