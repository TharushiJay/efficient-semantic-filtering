"""Generic ground-truth loader: reads a dataset's `Index,Category,image_path` CSV and resolves
a predicate's `positive_categories` set into the ImageIds that are positive for it. This is the
only place ground truth is read from disk; downstream code receives already-resolved sets.
Ported from transfer_profiling_calibration/run_experiment.py's load_ground_truth, generalized
beyond the STL-10-specific predicate list."""
from __future__ import annotations

import csv

from tact.datasets.catalog import ImageId, ImageRecord
from tact.datasets.registry import Dataset


def load_categories(dataset: Dataset) -> dict[ImageId, str]:
    """Single category per image, when the ground-truth file has a Category column.

    COCO and FSC147 store one 0/1 column per query instead, so this returns an empty
    map for those files. Profiling does not need a category; execution scores those
    datasets from the query column.
    """
    if dataset.ground_truth_path is None:
        raise ValueError(f"Dataset {dataset.name!r} has no ground_truth_path configured")
    with open(dataset.ground_truth_path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    category_key = next((key for key in rows[0] if key.lower() == "category"), None)
    if category_key is None:
        return {}
    return {row["image_path"]: row[category_key] for row in rows}


def annotate_categories(records: list[ImageRecord], categories: dict[ImageId, str]) -> list[ImageRecord]:
    """Returns new ImageRecords with `.category` populated from the ground-truth lookup (an
    image with no ground-truth row keeps category=None)."""
    return [
        ImageRecord(
            dataset=r.dataset, image_id=r.image_id, abs_path=r.abs_path,
            category=categories.get(r.image_id),
        )
        for r in records
    ]


def positive_ids_from_column(dataset: Dataset, column: str) -> set[ImageId]:
    """Image ids whose ground-truth row has 1 in `column` (the q1–q9 columns on COCO and FSC147)."""
    if dataset.ground_truth_path is None:
        raise ValueError(f"Dataset {dataset.name!r} has no ground_truth_path configured")
    with open(dataset.ground_truth_path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or column not in rows[0]:
        raise ValueError(f"Column {column!r} is not in {dataset.ground_truth_path}")
    return {row["image_path"] for row in rows if str(row[column]).strip() in {"1", "1.0"}}


def resolve_positive_ids(categories: dict[ImageId, str], positive_categories: set[str]) -> set[ImageId]:
    """A predicate's positive_categories can name more than one category (e.g. "vehicle" ->
    {"airplane","car","truck","ship"}) -- plain set membership, no special "reference class"
    scoping mechanism needed. An image whose category isn't in positive_categories is correctly
    negative, whether or not it belongs to some other named super/sub-category (see
    docs/queries/stl10.md's negation-predicate note)."""
    return {image_id for image_id, cat in categories.items() if cat in positive_categories}
