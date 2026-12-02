"""Scores a schedule's final survivor set against real ground truth. Works for any dataset with
configured positive_categories -- nothing hardcoded to one specific dataset."""
from __future__ import annotations

from dataclasses import dataclass

from tact.datasets.catalog import ImageId


@dataclass(frozen=True)
class RealMetrics:
    precision: float
    recall: float
    f1: float
    true_positives: int
    false_positives: int
    false_negatives: int
    total_real_positives: int


def score_against_ground_truth(
    evaluated_ids: set[ImageId], survivor_ids: set[ImageId], real_positive_ids: set[ImageId],
) -> RealMetrics:
    """evaluated_ids: every image this run actually produced a verdict for (schedule survivors
    and rejects, plus any trusted-profiling-sample images folded into the result). survivor_ids:
    the final predicted-positive set. real_positive_ids: ground-truth positives for this
    predicate, dataset-wide -- restricted here to `evaluated_ids` since anything never evaluated
    can't contribute a TP/FP/FN either way."""
    real_positives_in_scope = real_positive_ids & evaluated_ids
    tp = len(survivor_ids & real_positives_in_scope)
    fp = len(survivor_ids - real_positives_in_scope)
    fn = len(real_positives_in_scope - survivor_ids)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return RealMetrics(
        precision=precision, recall=recall, f1=f1,
        true_positives=tp, false_positives=fp, false_negatives=fn,
        total_real_positives=len(real_positives_in_scope),
    )
