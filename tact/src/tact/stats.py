"""Statistics used by profiling. Pure, no I/O."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class HoeffdingCI:
    n: int
    mean: float
    eps: float
    lo: float
    hi: float


def hoeffding_ci_for_rates(
    rates: Sequence[float], confidence: float = 0.90, clip: bool = True
) -> HoeffdingCI | None:
    """rates is a sequence of per-observation 0/1 outcomes -- one sample per LLM invocation
    (or, for a grid call, per cell within it), for both 1x1 and grid operators alike, not an
    operator-type-dependent batching rule (see architecture-plan.md's Profiling design
    requirements). Returns None when there are no samples at all (e.g. a profiling sample with
    zero negatives has no FPR samples to bound) -- the caller stores this as NULL, not as a
    fabricated zero-width interval."""
    n = len(rates)
    if n == 0:
        return None
    mean = sum(rates) / n
    delta = 1.0 - confidence
    eps = math.sqrt(math.log(2.0 / delta) / (2.0 * n))
    lo, hi = mean - eps, mean + eps
    if clip:
        lo, hi = max(0.0, lo), min(1.0, hi)
    return HoeffdingCI(n=n, mean=mean, eps=eps, lo=lo, hi=hi)
