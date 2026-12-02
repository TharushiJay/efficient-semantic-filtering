"""Event dataclasses + the on_progress convention: Callable[[Event], None] | None. A UI can be
layered on top later via this hook; no UI is part of this build."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Union


@dataclass(frozen=True)
class ProfilingOperatorStarted:
    operator_key: str


@dataclass(frozen=True)
class ProfilingOperatorFinished:
    operator_key: str
    n_samples: int
    cost_usd_total: float


@dataclass(frozen=True)
class OptimizationFinished:
    n_candidates: int
    top_schedule_key: str


@dataclass(frozen=True)
class ExecutionStageFinished:
    stage_index: int
    operator_key: str
    n_survivors: int
    n_rejected: int
    n_failed: int
    cost_usd: float


Event = Union[ProfilingOperatorStarted, ProfilingOperatorFinished, OptimizationFinished, ExecutionStageFinished]
OnProgress = Callable[[Event], None]
