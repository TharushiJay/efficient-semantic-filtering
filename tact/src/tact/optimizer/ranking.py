"""Ranks candidate schedules by a weighted score over precision, recall, and cost. Minmax-
normalizes each metric across the candidate pool, inverts cost (lower is better), normalizes the
user's weights to sum to 1 (falling back to equal thirds if all zero), computes a weighted sum,
and sorts descending. Equal scores are broken by lower cost, then higher precision, then higher
recall, then fewer repeated calls. Every float key is rounded before comparing: two schedules
whose estimates agree mathematically can still differ in the last bit, since their numbers come
from different arithmetic, and an exact compare would let that noise decide the order instead of
the tie-breaks. Pure function over in-memory estimates."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from tact.optimizer.estimator import ScheduleEstimate

# Decimal places kept when comparing scores, costs, and rates. Far coarser than float noise
# (~1e-16), far finer than any real difference between candidates.
TIE_DECIMALS = 9


@dataclass(frozen=True)
class Weights:
    precision: float
    recall: float
    cost: float

    def normalized(self) -> "Weights":
        total = self.precision + self.recall + self.cost
        if total <= 0:
            return Weights(1 / 3, 1 / 3, 1 / 3)
        return Weights(self.precision / total, self.recall / total, self.cost / total)


@dataclass(frozen=True)
class RankedScheduleEstimate:
    estimate: ScheduleEstimate
    precision_norm: float
    recall_norm: float
    cost_norm_inv: float
    score: float


def _minmax(values: list[float]) -> list[float]:
    lo, hi = min(values), max(values)
    if math.isclose(hi, lo):
        return [0.5] * len(values)
    return [(v - lo) / (hi - lo) for v in values]


def rank_schedules(
    estimates: Sequence[ScheduleEstimate], weights: Weights
) -> list[RankedScheduleEstimate]:
    if not estimates:
        return []

    w = weights.normalized()
    p_norm = _minmax([e.precision for e in estimates])
    r_norm = _minmax([e.recall for e in estimates])
    c_inv = [1.0 - c for c in _minmax([e.total_cost_usd for e in estimates])]

    ranked = [
        RankedScheduleEstimate(
            estimate=e,
            precision_norm=p_norm[i],
            recall_norm=r_norm[i],
            cost_norm_inv=c_inv[i],
            score=w.precision * p_norm[i] + w.recall * r_norm[i] + w.cost * c_inv[i],
        )
        for i, e in enumerate(estimates)
    ]
    ranked.sort(key=lambda r: (
        -_tie(r.score),
        _tie(r.estimate.total_cost_usd),
        -_tie(r.estimate.precision),
        -_tie(r.estimate.recall),
        _repeat_count(r.estimate),
    ))
    return ranked


def _tie(value: float) -> float:
    return round(value, TIE_DECIMALS)


def _repeat_count(estimate: ScheduleEstimate) -> int:
    """Calls implied by the schedule. A repeated embedding matches one call on precision,
    recall, and cost, so this last key keeps the single call."""
    schedule = estimate.schedule
    return schedule.op_a.repeats + (schedule.op_b.repeats if schedule.op_b is not None else 0)
