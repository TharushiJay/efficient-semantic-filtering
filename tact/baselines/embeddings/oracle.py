"""Choose the shortest CLIP-ranking prefix with the best F1.

Labels pick the cutoff. The kept images are exactly that prefix, in rank order.
"""
from __future__ import annotations


def _f1(tp: int, fp: int, fn: int) -> float:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    if precision + recall == 0.0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def select_prefix(
    ranked_ids: list[str], positives: set[str],
) -> tuple[list[str], float]:
    """Return the kept ids and the F1 of that prefix.

    `ranked_ids` is highest cosine similarity first. The empty prefix has F1 0.
    A later prefix replaces it only when its F1 is strictly higher, so ties keep
    the shorter prefix.
    """
    total_positives = len(set(ranked_ids) & positives)
    best_k = 0
    best_f1 = 0.0
    true_positives = 0
    for k, image_id in enumerate(ranked_ids, start=1):
        if image_id in positives:
            true_positives += 1
        false_positives = k - true_positives
        false_negatives = total_positives - true_positives
        score = _f1(true_positives, false_positives, false_negatives)
        if score > best_f1:
            best_f1 = score
            best_k = k
    return ranked_ids[:best_k], best_f1
