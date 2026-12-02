"""Runs the profiling sample through a reference model (a strong, trusted model) to produce
pseudo ground-truth labels for a predicate. This IS just a grid_size=1 single_image call with a
highly capable model -- not a special code path -- reusing the same prompt/schema/client every
other 1x1 operator uses, so the reference labeling can never silently drift from what profiling
itself measures for a 1x1 GridLLMOperator."""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from PIL import Image

from tact.config import LLM_MAX_WORKERS
from tact.datasets.catalog import ImageId, ImageRecord
from tact.llm.client import LLMClient
from tact.llm.prompts import SCHEMA_SINGLE, prompt_single


@dataclass(frozen=True)
class PseudoGroundTruthLabel:
    image_id: ImageId
    contains_predicate: bool | None  # None if the call errored
    response_text: str | None
    cost_usd: float
    time_sec: float
    error: str | None


@dataclass(frozen=True)
class ReferenceRunResult:
    reference_model: str
    labels: list[PseudoGroundTruthLabel]
    total_cost_usd: float
    total_time_sec: float

    def as_gt_labels(self) -> dict[ImageId, bool]:
        """Labels with contains_predicate=None (errored calls) are excluded -- an unknown label
        contributes no signal, and downstream profiling treats a missing key as "no ground
        truth available for this image" rather than assuming a default."""
        return {
            label.image_id: label.contains_predicate
            for label in self.labels
            if label.contains_predicate is not None
        }


def run_reference_labeling(
    client: LLMClient,
    model: str,
    predicate: str,
    records: list[ImageRecord],
    *,
    max_workers: int = LLM_MAX_WORKERS,
) -> ReferenceRunResult:
    prompt = prompt_single(predicate)
    t0 = time.time()

    def _label_one(record: ImageRecord) -> PseudoGroundTruthLabel:
        image = Image.open(record.abs_path)
        result = client.complete_with_image(model, image, prompt, SCHEMA_SINGLE)
        contains = bool(result.parsed.get("contains_target")) if result.parsed is not None else None
        return PseudoGroundTruthLabel(
            image_id=record.image_id,
            contains_predicate=contains,
            response_text=json.dumps(result.parsed) if result.parsed is not None else None,
            cost_usd=result.cost_usd or 0.0,
            time_sec=result.latency_sec,
            error=result.error,
        )

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        labels = list(executor.map(_label_one, records))  # .map preserves input order

    return ReferenceRunResult(
        reference_model=model,
        labels=labels,
        total_cost_usd=sum(l.cost_usd for l in labels),
        total_time_sec=time.time() - t0,
    )
