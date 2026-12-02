"""Centralized prompt templates + their structured-output schemas. An operator is executed with
exactly the same prompt it was profiled with (see architecture-plan.md's Execution design
requirements) — this module is the single place that prompt/schema pairing is defined, so
profiling and execution can never silently drift apart. Structured output (JSON schema) is used
throughout instead of free-text coordinates parsed with regex, so a malformed or unexpected
model response can't silently corrupt a result."""
from __future__ import annotations

SCHEMA_SINGLE: dict = {
    "name": "single_image_result",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {"contains_target": {"type": "boolean"}},
        "required": ["contains_target"],
        "additionalProperties": False,
    },
}

SCHEMA_GRID: dict = {
    "name": "grid_result",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "positive_indices": {"type": "array", "items": {"type": "integer"}}
        },
        "required": ["positive_indices"],
        "additionalProperties": False,
    },
}


def prompt_single(predicate: str) -> str:
    return (
        f"Does this image contain {predicate}? Evaluate the predicate carefully using "
        "visual cues, then answer."
    )


def prompt_labeled(grid_size: int, predicate: str) -> str:
    n = grid_size * grid_size
    return (
        f"This image is a {grid_size}x{grid_size} grid of {n} sub-images. Each sub-image has "
        f"its index number (1 to {n}) printed in its top-left corner. Identify the numbers of "
        f"every sub-image that contains {predicate}. If none do, return an empty list."
    )
