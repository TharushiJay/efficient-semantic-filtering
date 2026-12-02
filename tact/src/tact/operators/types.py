"""Operator and Schedule types: typed values, never encoded strings. An operator's
configuration is a structured object with an explicit serialization for cache keys -- never
assembled or parsed from a string convention."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import ClassVar, Literal, Union


@dataclass(frozen=True)
class EmbeddingOperator:
    # top-p% on a 0-100 scale, not a fixed similarity score. Required: each value is a distinct
    # operator chosen by the profiling sweep, so there's no sensible default.
    threshold: float
    clip_model: str = "ViT-B-32-quickgelu"
    pretrained: str = "openai"
    repeats: int = 1  # 1 or 2 (OR-of-2-trials ensemble)
    kind: ClassVar[str] = "embedding"


@dataclass(frozen=True)
class GridLLMOperator:
    model: str
    grid_size: int  # 1 == the 1x1 "verifier" operator
    repeats: int = 1
    # How two calls combine when repeats=2. OR accepts if either call says yes; AND accepts
    # only if both do. Ignored when repeats=1.
    repeat_mode: Literal["AND", "OR"] = "OR"
    kind: ClassVar[str] = "grid_llm"


Operator = Union[EmbeddingOperator, GridLLMOperator]


def operator_to_dict(op: Operator) -> dict:
    if isinstance(op, EmbeddingOperator):
        return {
            "kind": op.kind, "clip_model": op.clip_model, "pretrained": op.pretrained,
            "threshold": op.threshold, "repeats": op.repeats,
        }
    return {
        "kind": op.kind, "model": op.model, "grid_size": op.grid_size,
        "repeats": op.repeats, "repeat_mode": op.repeat_mode,
    }


def operator_from_dict(data: dict) -> Operator:
    """Inverse of operator_to_dict, for operators read back from the database. Operator JSON
    written before `repeat_mode` existed has no such key and gets the dataclass default."""
    fields = {k: v for k, v in data.items() if k != "kind"}
    if data["kind"] == EmbeddingOperator.kind:
        return EmbeddingOperator(**fields)
    if data["kind"] == GridLLMOperator.kind:
        return GridLLMOperator(**fields)
    raise ValueError(f"Unknown operator kind {data['kind']!r}")


def operator_cache_key(op: Operator) -> str:
    """Canonical JSON (sorted keys), stable across runs and Python dict-ordering quirks."""
    return json.dumps(operator_to_dict(op), sort_keys=True)


def operator_display_label(op: Operator) -> str:
    """Human text only, never parsed back."""
    if isinstance(op, EmbeddingOperator):
        label = f"embedding@p{op.threshold}"
    else:
        size = f"{op.grid_size}x{op.grid_size}" if op.grid_size > 1 else "1x1"
        label = f"{op.model}@{size}"
    if op.repeats <= 1:
        return label
    mode = op.repeat_mode if isinstance(op, GridLLMOperator) else "OR"
    return f"{label} (x{op.repeats} {mode})"


@dataclass(frozen=True)
class Schedule:
    op_a: Operator
    op_b: Operator | None = None
    mode: Literal["AND", "OR"] = "AND"  # meaningful only when op_b is set

    def cache_key(self) -> str:
        parts = [operator_cache_key(self.op_a)]
        if self.op_b is not None:
            parts.append(self.mode)
            parts.append(operator_cache_key(self.op_b))
        return "|".join(parts)


def schedule_to_dict(schedule: Schedule) -> dict:
    return {
        "op_a": operator_to_dict(schedule.op_a),
        "op_b": operator_to_dict(schedule.op_b) if schedule.op_b is not None else None,
        "mode": schedule.mode,
    }
