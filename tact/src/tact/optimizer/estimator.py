"""Pure AND/OR propagation math: given two profiled operators' measured FPR/FNR (always the
conservative upper bound -- this is the one place in the optimizer that decision is made, see
architecture-plan.md's Profiling module-boundary note), estimates a candidate schedule's
precision/recall/cost extrapolated to the full dataset.

Execution order is decided by cost, not by which profile was passed as op_a vs op_b: whichever
operator is cheaper per image is treated as running over the full candidate set, the other only
over the relevant subset (AND: the cheap operator's accepted set; OR: its rejected set). This is
genuinely new logic -- the reference implementation's one cost-saving path ("cascade") only ever
ran its positionally-first operator over everyone, never the operator that was actually
cheaper."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from tact.operators.types import EmbeddingOperator, Schedule
from tact.profiling.engine import OperatorProfile


@dataclass(frozen=True)
class ScheduleEstimate:
    schedule: Schedule
    precision: float
    recall: float
    f1: float
    total_cost_usd: float
    fpr: float
    fnr: float


def _f1(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _confusion_at_scale(
    profile: OperatorProfile, n_pos: float, n_neg: float
) -> tuple[float, float, float, float]:
    """(TP, FP, FN, TN) extrapolated to n_pos+n_neg images, using each rate's conservative upper
    bound. A profile with no samples of a given class (fpr or fnr is None) is treated as 0 error
    on that side -- the same "no evidence of error" assumption already implicit in extrapolating
    a sampled rate to the rest of the dataset the operator was never actually run on."""
    fpr_hi = profile.fpr.hi if profile.fpr is not None else 0.0
    fnr_hi = profile.fnr.hi if profile.fnr is not None else 0.0
    fp = fpr_hi * n_neg
    fn = fnr_hi * n_pos
    tp = n_pos - fn
    tn = n_neg - fp
    return tp, fp, fn, tn


def _stats_from_confusion(
    tp: float, fp: float, fn: float, tn: float
) -> tuple[float, float, float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    return precision, recall, _f1(precision, recall), fpr, fnr


def estimate_pair(
    op_a: OperatorProfile,
    op_b: OperatorProfile | None,
    mode: Literal["AND", "OR"],
    dataset_size: int,
    positive_ratio: float,
    profiling_sample_size: int,
) -> ScheduleEstimate:
    n_pos = dataset_size * positive_ratio
    n_neg = dataset_size - n_pos
    schedule = Schedule(op_a=op_a.operator, op_b=(op_b.operator if op_b else None), mode=mode)

    if op_b is None:
        tp, fp, fn, tn = _confusion_at_scale(op_a, n_pos, n_neg)
        precision, recall, f1, fpr, fnr = _stats_from_confusion(tp, fp, fn, tn)
        cost = op_a.cost_usd_total * (dataset_size / profiling_sample_size)
        return ScheduleEstimate(schedule, precision, recall, f1, cost, fpr, fnr)

    # The math below assumes the two operators' errors are independent given ground truth. Two
    # embedding cutoffs on the same score are nested, not independent, so the result would be
    # wrong; candidates.py never generates such pairs.
    if isinstance(op_a.operator, EmbeddingOperator) and isinstance(op_b.operator, EmbeddingOperator):
        raise ValueError("estimate_pair does not support embedding+embedding pairs")

    cheap, expensive = (
        (op_a, op_b) if op_a.cost_usd_per_image <= op_b.cost_usd_per_image else (op_b, op_a)
    )

    tp1, fp1, fn1, tn1 = _confusion_at_scale(cheap, n_pos, n_neg)
    exp_fpr_hi = expensive.fpr.hi if expensive.fpr is not None else 0.0
    exp_fnr_hi = expensive.fnr.hi if expensive.fnr is not None else 0.0
    cost_per_image_expensive = expensive.cost_usd_per_image

    if mode == "AND":
        # Only the cheap operator's accepted set (its predicted positives) needs the expensive
        # operator's judgment -- anything the cheap operator already rejected can't be positive
        # under AND regardless of what the expensive operator would say.
        accepted = tp1 + fp1
        fn2 = exp_fnr_hi * tp1  # of stage-1's true positives, some wrongly rejected at stage 2
        fp2 = exp_fpr_hi * fp1  # of stage-1's false positives, some wrongly re-accepted
        tp, fp, fn = tp1 - fn2, fp2, fn1 + fn2
        tn = n_neg - fp
        cost_expensive = cost_per_image_expensive * accepted
    else:  # OR
        # Only the cheap operator's rejected set needs the expensive operator's judgment --
        # anything the cheap operator already accepted is positive under OR regardless.
        rejected = fn1 + tn1
        tp = tp1 + (1.0 - exp_fnr_hi) * fn1  # rescues some of stage-1's missed positives
        fn = exp_fnr_hi * fn1
        fp = fp1 + exp_fpr_hi * tn1  # introduces some new false positives from stage-1's true negatives
        tn = (1.0 - exp_fpr_hi) * tn1
        cost_expensive = cost_per_image_expensive * rejected

    precision, recall, f1, fpr, fnr = _stats_from_confusion(tp, fp, fn, tn)
    cost_cheap = cheap.cost_usd_total * (dataset_size / profiling_sample_size)
    return ScheduleEstimate(schedule, precision, recall, f1, cost_cheap + cost_expensive, fpr, fnr)
