"""Hand-computed (independently re-derived, not just re-calling the function under test)
verification of the Hoeffding bound formula."""
from __future__ import annotations

import math

import pytest

from tact.stats import hoeffding_ci_for_rates


def test_hoeffding_ci_matches_hand_computed_formula():
    rates = [0.0, 0.0, 1.0, 1.0, 0.0]
    result = hoeffding_ci_for_rates(rates, confidence=0.90)

    n = 5
    mean = 0.4
    delta = 0.10
    expected_eps = math.sqrt(math.log(2.0 / delta) / (2.0 * n))

    assert result.n == n
    assert result.mean == pytest.approx(mean)
    assert result.eps == pytest.approx(expected_eps)
    assert result.lo == pytest.approx(max(0.0, mean - expected_eps))
    assert result.hi == pytest.approx(min(1.0, mean + expected_eps))


def test_hoeffding_ci_empty_returns_none():
    assert hoeffding_ci_for_rates([]) is None


def test_hoeffding_ci_clip_behavior():
    rates = [1.0] * 10  # mean=1.0 -> hi would exceed 1.0 without clipping
    unclipped = hoeffding_ci_for_rates(rates, confidence=0.90, clip=False)
    clipped = hoeffding_ci_for_rates(rates, confidence=0.90, clip=True)

    assert unclipped.hi > 1.0
    assert clipped.hi == 1.0
    assert clipped.mean == unclipped.mean == 1.0
