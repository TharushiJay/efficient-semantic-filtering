"""Phase 5 tests: ensemble transform, AND/OR estimation math, ranking, candidate generation,
and schedule_estimates/schedule_rankings persistence -- all pure computation + local SQLite,
no LLM calls involved."""
from __future__ import annotations

import pytest

from tact.operators.types import EmbeddingOperator, GridLLMOperator, Schedule
from tact.optimizer.candidates import generate_candidate_pairs
from tact.optimizer.ensemble import repeated_invocation_profile
from tact.optimizer.estimator import estimate_pair
from tact.optimizer.ranking import Weights, rank_schedules
from tact.persistence import db, repository
from tact.profiling.engine import OperatorProfile
from tact.stats import HoeffdingCI


def _ci(mean: float, n: int = 10, eps: float = 0.0) -> HoeffdingCI:
    """eps=0 by default in these fixtures so hi == mean exactly -- estimate_pair always uses the
    conservative .hi bound, and a nonzero eps would make hand-computed expected values need to
    account for eps too. Tests that care about eps/CI-width behavior use a nonzero eps
    explicitly."""
    return HoeffdingCI(n=n, mean=mean, eps=eps, lo=max(0.0, mean - eps), hi=min(1.0, mean + eps))


def _profile(operator, fpr_mean, fnr_mean, cost_usd_total=1.0, n_samples=100) -> OperatorProfile:
    return OperatorProfile(
        operator=operator, profiling_run_id=1, n_samples=n_samples,
        fpr=_ci(fpr_mean) if fpr_mean is not None else None,
        fnr=_ci(fnr_mean) if fnr_mean is not None else None,
        cost_usd_total=cost_usd_total, cost_usd_per_image=cost_usd_total / n_samples,
        time_sec_total=5.0,
    )


# --- ensemble.py ---------------------------------------------------------------------------


def test_repeated_invocation_fully_independent():
    profile = _profile(GridLLMOperator(model="gpt-5-mini", grid_size=1), fpr_mean=0.2, fnr_mean=0.3)
    result = repeated_invocation_profile(profile, correlation=0.0)

    assert result.fpr.mean == pytest.approx(1 - (1 - 0.2) ** 2)
    assert result.fnr.mean == pytest.approx(0.3 ** 2)
    assert result.operator.repeats == 2
    assert result.operator.repeat_mode == "OR"
    assert result.cost_usd_total == pytest.approx(2.0)
    assert result.time_sec_total == pytest.approx(10.0)


def test_repeated_invocation_and_independent_requires_both_calls():
    profile = _profile(GridLLMOperator(model="gpt-5-mini", grid_size=1), fpr_mean=0.2, fnr_mean=0.3)
    result = repeated_invocation_profile(profile, correlation=0.0, mode="AND")

    assert result.fpr.mean == pytest.approx(0.2 ** 2)
    assert result.fnr.mean == pytest.approx(1 - (1 - 0.3) ** 2)
    assert result.operator.repeats == 2
    assert result.operator.repeat_mode == "AND"
    assert result.cost_usd_total == pytest.approx(2.0)


def test_repeated_invocation_fully_correlated_is_noop_on_rates():
    profile = _profile(EmbeddingOperator(threshold=10), fpr_mean=0.2, fnr_mean=0.3)
    result = repeated_invocation_profile(profile, correlation=1.0)

    assert result.fpr.mean == pytest.approx(0.2)
    assert result.fnr.mean == pytest.approx(0.3)
    assert result.cost_usd_total == pytest.approx(2.0)  # cost still doubles regardless


def test_default_correlation_is_per_operator_kind():
    embedding_result = repeated_invocation_profile(_profile(EmbeddingOperator(threshold=10), 0.2, 0.3))
    llm_result = repeated_invocation_profile(_profile(GridLLMOperator(model="m", grid_size=2), 0.2, 0.3))

    assert embedding_result.fpr.mean == pytest.approx(0.2)  # c=1 default -> unchanged
    assert llm_result.fpr.mean == pytest.approx(1 - (1 - 0.2) ** 2)  # c=0 default -> independent


def test_repeated_invocation_preserves_none_ci():
    profile = _profile(GridLLMOperator(model="m", grid_size=1), fpr_mean=None, fnr_mean=0.1)
    result = repeated_invocation_profile(profile, correlation=0.0)
    assert result.fpr is None


# --- estimator.py --------------------------------------------------------------------------


def test_estimate_single_operator_hand_computed():
    profile = _profile(GridLLMOperator(model="m", grid_size=1), fpr_mean=0.1, fnr_mean=0.2, cost_usd_total=5.0)
    est = estimate_pair(profile, None, "AND", dataset_size=1000, positive_ratio=0.1, profiling_sample_size=100)

    # n_pos=100, n_neg=900 -> FP=90, FN=20, TP=80, TN=810
    assert est.precision == pytest.approx(80 / 170)
    assert est.recall == pytest.approx(0.8)
    assert est.f1 == pytest.approx(16 / 27)
    assert est.fpr == pytest.approx(0.1)
    assert est.fnr == pytest.approx(0.2)
    assert est.total_cost_usd == pytest.approx(50.0)  # 5.0 * (1000/100)


def test_estimate_and_pair_hand_computed_and_order_independent():
    cheap = _profile(EmbeddingOperator(threshold=10), fpr_mean=0.1, fnr_mean=0.2, cost_usd_total=1.0, n_samples=100)
    expensive = _profile(GridLLMOperator(model="m", grid_size=1), fpr_mean=0.05, fnr_mean=0.1, cost_usd_total=5.0, n_samples=100)

    est_normal = estimate_pair(cheap, expensive, "AND", 1000, 0.1, 100)
    est_swapped = estimate_pair(expensive, cheap, "AND", 1000, 0.1, 100)

    # TP1=80,FP1=90,FN1=20,TN1=810 (cheap alone); fn2=0.1*80=8, fp2=0.05*90=4.5
    # tp=72, fp=4.5, fn=28, tn=895.5
    assert est_normal.precision == pytest.approx(72 / 76.5)
    assert est_normal.recall == pytest.approx(0.72)
    assert est_normal.total_cost_usd == pytest.approx(10.0 + 0.05 * 170)  # cheap full + expensive*accepted

    # Cheap/expensive selection is by cost, not argument order -> identical result either way.
    assert est_swapped.precision == pytest.approx(est_normal.precision)
    assert est_swapped.total_cost_usd == pytest.approx(est_normal.total_cost_usd)


def test_estimate_or_pair_hand_computed():
    cheap = _profile(EmbeddingOperator(threshold=10), fpr_mean=0.1, fnr_mean=0.2, cost_usd_total=1.0, n_samples=100)
    expensive = _profile(GridLLMOperator(model="m", grid_size=1), fpr_mean=0.05, fnr_mean=0.1, cost_usd_total=5.0, n_samples=100)

    est = estimate_pair(cheap, expensive, "OR", 1000, 0.1, 100)

    # TP1=80,FP1=90,FN1=20,TN1=810; tp=80+0.9*20=98, fn=0.1*20=2, fp=90+0.05*810=130.5, tn=0.95*810=769.5
    assert est.recall == pytest.approx(0.98)
    assert est.precision == pytest.approx(98 / 228.5)
    assert est.total_cost_usd == pytest.approx(10.0 + 0.05 * 830)  # cheap full + expensive*rejected


def test_estimate_schedule_identity_preserves_caller_order():
    op_a = _profile(EmbeddingOperator(threshold=10), 0.1, 0.2)
    op_b = _profile(GridLLMOperator(model="m", grid_size=1), 0.05, 0.1)
    est = estimate_pair(op_a, op_b, "AND", 1000, 0.1, 100)
    # Schedule identity reflects the caller's op_a/op_b, regardless of which is cost-cheaper --
    # execution order is a separate, later decision, not baked into Schedule identity.
    assert est.schedule.op_a == op_a.operator
    assert est.schedule.op_b == op_b.operator


# --- ranking.py ----------------------------------------------------------------------------


def _estimate(schedule, precision, recall, cost):
    from tact.optimizer.estimator import ScheduleEstimate
    return ScheduleEstimate(schedule=schedule, precision=precision, recall=recall,
                             f1=0.0, total_cost_usd=cost, fpr=0.0, fnr=0.0)


def test_rank_schedules_precision_heavy_picks_highest_precision():
    s1 = _estimate(Schedule(op_a=EmbeddingOperator(threshold=10)), precision=0.9, recall=0.5, cost=1.0)
    s2 = _estimate(Schedule(op_a=EmbeddingOperator(threshold=50)), precision=0.5, recall=0.9, cost=1.0)

    ranked = rank_schedules([s1, s2], Weights(precision=1.0, recall=0.0, cost=0.0))
    assert ranked[0].estimate is s1
    assert ranked[0].precision_norm == pytest.approx(1.0)


def test_rank_schedules_equal_weights_fallback_on_all_zero():
    s1 = _estimate(Schedule(op_a=EmbeddingOperator(threshold=10)), precision=0.9, recall=0.1, cost=1.0)
    s2 = _estimate(Schedule(op_a=EmbeddingOperator(threshold=50)), precision=0.1, recall=0.9, cost=1.0)
    ranked = rank_schedules([s1, s2], Weights(0.0, 0.0, 0.0))
    # equal thirds weighting -> tie on symmetric precision/recall swap, cost identical -> stable order by score
    assert len(ranked) == 2
    assert ranked[0].score == pytest.approx(ranked[1].score)


def test_rank_schedules_tie_break_by_lower_cost():
    s1 = _estimate(Schedule(op_a=EmbeddingOperator(threshold=10)), precision=0.5, recall=0.5, cost=5.0)
    s2 = _estimate(Schedule(op_a=EmbeddingOperator(threshold=50)), precision=0.5, recall=0.5, cost=1.0)
    ranked = rank_schedules([s1, s2], Weights(1.0, 1.0, 0.0))  # cost weight 0 -> pure precision/recall tie
    assert ranked[0].estimate.total_cost_usd == 1.0  # cheaper wins the tie


def test_tie_break_ignores_last_bit_float_noise():
    # Two schedules with the same precision up to float noise, as when a repeated operator and
    # an AND pair reach the same estimate through different arithmetic. Without rounding, the
    # 1-ulp-higher score would win and the cheaper schedule would never be considered.
    precision = 0.556508938520043
    expensive = _estimate(
        Schedule(op_a=GridLLMOperator(model="m", grid_size=2, repeats=2, repeat_mode="AND")),
        precision=precision, recall=0.32, cost=0.22,
    )
    cheap = _estimate(
        Schedule(op_a=EmbeddingOperator(threshold=10), op_b=GridLLMOperator(model="m", grid_size=2), mode="AND"),
        precision=precision - 1e-16, recall=0.32, cost=0.02,
    )
    worse = _estimate(Schedule(op_a=EmbeddingOperator(threshold=50)), precision=0.1, recall=0.9, cost=0.0)
    ranked = rank_schedules([expensive, cheap, worse], Weights(precision=1.0, recall=0.0, cost=0.0))
    assert ranked[0].score != ranked[1].score  # the noise really is there
    assert ranked[0].estimate is cheap


def test_cost_tie_broken_by_higher_precision_then_recall():
    low = _estimate(Schedule(op_a=EmbeddingOperator(threshold=1)), precision=0.0, recall=0.0, cost=0.0)
    high = _estimate(Schedule(op_a=EmbeddingOperator(threshold=10)), precision=0.3, recall=0.5, cost=0.0)
    ranked = rank_schedules([low, high], Weights(precision=0.0, recall=0.0, cost=1.0))
    assert ranked[0].estimate is high


def test_recall_tie_broken_by_lower_cost_then_higher_precision():
    expensive = _estimate(Schedule(op_a=EmbeddingOperator(threshold=90)), precision=0.2, recall=0.8, cost=1.0)
    cheap_low_precision = _estimate(Schedule(op_a=EmbeddingOperator(threshold=60)), precision=0.1, recall=0.8, cost=0.1)
    cheap_high_precision = _estimate(Schedule(op_a=EmbeddingOperator(threshold=95)), precision=0.4, recall=0.8, cost=0.1)
    ranked = rank_schedules(
        [expensive, cheap_low_precision, cheap_high_precision],
        Weights(precision=0.0, recall=1.0, cost=0.0),
    )
    assert ranked[0].estimate is cheap_high_precision
    assert ranked[1].estimate is cheap_low_precision


def test_full_tie_prefers_fewer_repeated_calls():
    twice = _estimate(
        Schedule(op_a=GridLLMOperator(model="m", grid_size=1, repeats=2, repeat_mode="OR")),
        precision=0.5, recall=0.5, cost=0.0,
    )
    once = _estimate(
        Schedule(op_a=GridLLMOperator(model="m", grid_size=1, repeats=1)),
        precision=0.5, recall=0.5, cost=0.0,
    )
    ranked = rank_schedules([twice, once], Weights(precision=0.0, recall=0.0, cost=1.0))
    assert ranked[0].estimate.schedule.op_a.repeats == 1


def test_rank_schedules_empty_returns_empty():
    assert rank_schedules([], Weights(1, 1, 1)) == []


# --- candidates.py -------------------------------------------------------------------------


def test_generate_candidate_pairs_no_self_pairing_and_correct_count():
    profiles = [
        _profile(EmbeddingOperator(threshold=10), 0.1, 0.1),
        _profile(GridLLMOperator(model="a", grid_size=1), 0.1, 0.1),
        _profile(GridLLMOperator(model="b", grid_size=2), 0.1, 0.1),
    ]
    schedules = generate_candidate_pairs(profiles)

    singles = [s for s in schedules if s.op_b is None]
    pairs = [s for s in schedules if s.op_b is not None]

    # 3 plain + 3 OR-repeats + AND-repeats for the 2 language-model filters only
    assert len(singles) == 8
    assert len(pairs) == 6  # C(3,2)=3 pairs x 2 modes (AND, OR) -- no self-pairing
    for s in pairs:
        assert s.op_a != s.op_b
    and_repeats = [s.op_a for s in singles if getattr(s.op_a, "repeat_mode", "OR") == "AND"]
    assert len(and_repeats) == 2
    assert all(isinstance(op, GridLLMOperator) and op.repeats == 2 for op in and_repeats)


def test_generate_candidate_pairs_skips_embedding_embedding_pairs():
    emb10, emb20 = EmbeddingOperator(threshold=10), EmbeddingOperator(threshold=20)
    llm = GridLLMOperator(model="a", grid_size=1)
    profiles = [_profile(emb10, 0.1, 0.1), _profile(emb20, 0.1, 0.1), _profile(llm, 0.1, 0.1)]

    pairs = [s for s in generate_candidate_pairs(profiles) if s.op_b is not None]
    pair_sets = [{s.op_a, s.op_b} for s in pairs]

    assert {emb10, emb20} not in pair_sets
    assert pair_sets.count({emb10, llm}) == 2  # AND + OR
    assert pair_sets.count({emb20, llm}) == 2
    assert len(pairs) == 4


def test_estimate_pair_rejects_embedding_embedding():
    a = _profile(EmbeddingOperator(threshold=10), 0.1, 0.2)
    b = _profile(EmbeddingOperator(threshold=20), 0.2, 0.1)
    with pytest.raises(ValueError, match="embedding\\+embedding"):
        estimate_pair(a, b, "AND", 1000, 0.1, 100)


# --- persistence: schedule_estimates / schedule_rankings caching ---------------------------


def test_schedule_estimates_and_top_ranking_persist_and_read_back(tmp_path):
    op = GridLLMOperator(model="m", grid_size=1)
    profile = _profile(op, fpr_mean=0.1, fnr_mean=0.2, cost_usd_total=5.0)
    estimate = estimate_pair(profile, None, "AND", 1000, 0.1, 100)

    conn = db.init(tmp_path / "test.db")
    ref_run_id = repository.insert_reference_run(
        conn, dataset="fixture", predicate="an airplane", reference_model="gpt-5.6-luna",
        sample_percent=100.0, sample_seed=42, n_images=100, total_cost_usd=0.0, total_time_sec=0.0,
    )
    profiling_run_id = repository.insert_profiling_run(
        conn, dataset="fixture", predicate="an airplane", reference_run_id=ref_run_id
    )

    ids = repository.insert_schedule_estimates(conn, profiling_run_id, [estimate])
    schedule_estimate_id = ids[estimate.schedule.cache_key()]

    weights = Weights(precision=1.0, recall=0.0, cost=0.0)
    ranked = rank_schedules([estimate], weights)
    repository.insert_top_ranking(conn, profiling_run_id, weights, schedule_estimate_id, ranked[0].score)

    cached = repository.get_cached_top_ranking(conn, profiling_run_id, weights)
    assert cached is not None
    assert cached["ranked_score"] == pytest.approx(ranked[0].score)
    assert cached["precision"] == pytest.approx(estimate.precision)

    # Re-querying with the same weights returns the identical cached row without recomputation.
    cached_again = repository.get_cached_top_ranking(conn, profiling_run_id, weights)
    assert cached_again["schedule_key"] == cached["schedule_key"]
    conn.close()


def test_get_cached_top_ranking_returns_none_when_not_cached(tmp_path):
    conn = db.init(tmp_path / "test.db")
    ref_run_id = repository.insert_reference_run(
        conn, dataset="fixture", predicate="p", reference_model="m",
        sample_percent=100.0, sample_seed=1, n_images=10, total_cost_usd=0.0, total_time_sec=0.0,
    )
    profiling_run_id = repository.insert_profiling_run(conn, dataset="fixture", predicate="p", reference_run_id=ref_run_id)
    assert repository.get_cached_top_ranking(conn, profiling_run_id, Weights(1, 0, 0)) is None
    conn.close()
