"""Scan a dataset root -> ImageRecord list. ImageId is assigned ONCE, here, via a sorted rglob
over the dataset root. Nothing downstream re-derives identity from a filename convention or
directory-listing order — every module receives ImageId values already resolved."""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

from tact.datasets.registry import Dataset

ImageId = str  # POSIX path relative to the dataset root

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class ImageRecord:
    dataset: str
    image_id: ImageId
    abs_path: Path
    category: str | None = None  # populated by datasets/ground_truth.py, if the dataset has one


def scan_dataset(dataset: Dataset) -> list[ImageRecord]:
    """Sorted rglob over dataset.root_path; ImageId is the POSIX path relative to the root."""
    paths = sorted(
        p for p in dataset.root_path.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    return [
        ImageRecord(
            dataset=dataset.name,
            image_id=p.relative_to(dataset.root_path).as_posix(),
            abs_path=p,
        )
        for p in paths
    ]


def sample_for_profiling(
    records: list[ImageRecord], percent: float, seed: int | None = None
) -> list[ImageRecord]:
    """Uniform random sample, sized by percentage of the full catalog. Stratified sampling
    (biased toward the predicted decision boundary and a spread of high/low scores) is a
    documented future improvement, not required for the initial build -- see
    architecture-plan.md's Future Improvements."""
    rng = random.Random(seed)
    n = max(1, round(len(records) * percent / 100))
    return rng.sample(records, min(n, len(records)))
