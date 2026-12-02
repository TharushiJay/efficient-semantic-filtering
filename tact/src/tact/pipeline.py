"""Top-level orchestration: run_profiling(), run_optimization(), run_execution(). Each phase
produces a typed, in-memory result that flows directly to the next -- SQLite is the persistence
tier, not the mechanism phases use to hand off state to each other."""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, replace

from tact.config import LLM_MAX_WORKERS
from tact.datasets.catalog import ImageId, ImageRecord, sample_for_profiling, scan_dataset
from tact.datasets.ground_truth import annotate_categories, load_categories
from tact.datasets.registry import Dataset
from tact.embeddings.index import EmbeddingIndex
from tact.events import OnProgress, ProfilingOperatorFinished, ProfilingOperatorStarted, OptimizationFinished
from tact.execution.engine import ExecutionResult, execute_schedule
from tact.llm.client import LLMClient
from tact.llm.cost import get_model_capability
from tact.operators.types import GridLLMOperator, Operator, operator_cache_key
from tact.optimizer.candidates import generate_candidate_pairs
from tact.optimizer.ensemble import repeated_invocation_profile
from tact.optimizer.estimator import ScheduleEstimate, estimate_pair
from tact.optimizer.ranking import RankedScheduleEstimate, Weights, rank_schedules
from tact.persistence import repository
from tact.profiling.engine import OperatorProfile, profile_operator
from tact.profiling.reference_model import run_reference_labeling


@dataclass(frozen=True)
class ProfilingResult:
    profiling_run_id: int
    reference_run_id: int
    profiles: list[OperatorProfile]
    sample: list[ImageRecord]
    positive_ratio: float
    gt_labels: dict[ImageId, bool]


def run_profiling(
    conn: sqlite3.Connection,
    dataset: Dataset,
    predicate: str,
    reference_model: str,
    operators: list[Operator],
    *,
    sample_percent: float = 10.0,
    sample_seed: int | None = 42,
    llm_client: LLMClient | None = None,
    embedding_index: EmbeddingIndex | None = None,
    on_progress: OnProgress | None = None,
) -> ProfilingResult:
    # Every model must have a configured price before anything is paid for: otherwise the run
    # would stop at the first unpriced operator, after reference labeling was already paid for.
    get_model_capability(reference_model)
    for operator in operators:
        if isinstance(operator, GridLLMOperator):
            get_model_capability(operator.model)

    all_records = scan_dataset(dataset)
    if dataset.ground_truth_path is not None:
        all_records = annotate_categories(all_records, load_categories(dataset))
    sample = sample_for_profiling(all_records, sample_percent, sample_seed)

    if llm_client is None:
        llm_client = LLMClient()
    ref_result = run_reference_labeling(llm_client, reference_model, predicate, sample)
    gt_labels = ref_result.as_gt_labels()
    positive_ratio = (sum(gt_labels.values()) / len(gt_labels)) if gt_labels else 0.0

    ref_run_id = repository.insert_reference_run(
        conn, dataset=dataset.name, predicate=predicate, reference_model=reference_model,
        sample_percent=sample_percent, sample_seed=sample_seed, n_images=len(sample),
        total_cost_usd=ref_result.total_cost_usd, total_time_sec=ref_result.total_time_sec,
    )
    repository.insert_pseudo_gt_labels(conn, ref_run_id, ref_result.labels)
    profiling_run_id = repository.insert_profiling_run(
        conn, dataset=dataset.name, predicate=predicate, reference_run_id=ref_run_id
    )

    profiles: list[OperatorProfile] = []
    for operator in operators:
        if on_progress:
            on_progress(ProfilingOperatorStarted(operator_cache_key(operator)))
        profile = profile_operator(
            operator, profiling_run_id, sample, gt_labels, predicate,
            llm_client=llm_client, embedding_index=embedding_index,
        )
        repository.insert_operator_profile(conn, profile)
        profiles.append(profile)
        if on_progress:
            on_progress(ProfilingOperatorFinished(
                operator_cache_key(operator), profile.n_samples, profile.cost_usd_total
            ))

    return ProfilingResult(
        profiling_run_id=profiling_run_id, reference_run_id=ref_run_id,
        profiles=profiles, sample=sample, positive_ratio=positive_ratio, gt_labels=gt_labels,
    )


def load_profiling_result(
    conn: sqlite3.Connection, dataset: Dataset, profiling_run_id: int
) -> ProfilingResult:
    """Rebuilds what run_profiling returned for an earlier run, from tact.db alone, so
    optimization and execution can use it without profiling again. No LLM calls.

    The sample is re-drawn with the run's stored percent and seed and must be exactly the images
    the reference model labeled; if it isn't, the dataset on disk changed since that run and
    the stored profiles no longer describe it, so this refuses rather than mixing the two."""
    run = repository.get_profiling_run(conn, profiling_run_id)
    if run["dataset"] != dataset.name:
        raise ValueError(
            f"Profiling run {profiling_run_id} is for dataset {run['dataset']!r}, not {dataset.name!r}"
        )
    labels = repository.get_pseudo_gt_labels(conn, run["reference_run_id"])

    all_records = scan_dataset(dataset)
    if dataset.ground_truth_path is not None:
        all_records = annotate_categories(all_records, load_categories(dataset))
    if run["sample_seed"] is not None:
        sample = sample_for_profiling(all_records, run["sample_percent"], run["sample_seed"])
        if {r.image_id for r in sample} != set(labels):
            raise ValueError(
                f"Profiling run {profiling_run_id}'s sample no longer matches dataset "
                f"{dataset.name!r} on disk; profile again"
            )
    else:
        sample = [r for r in all_records if r.image_id in labels]

    gt_labels = {image_id: label for image_id, label in labels.items() if label is not None}
    return ProfilingResult(
        profiling_run_id=profiling_run_id,
        reference_run_id=run["reference_run_id"],
        profiles=repository.get_operator_profiles(conn, profiling_run_id),
        sample=sample,
        positive_ratio=(sum(gt_labels.values()) / len(gt_labels)) if gt_labels else 0.0,
        gt_labels=gt_labels,
    )


def _derived_profiles(profile: OperatorProfile) -> list[OperatorProfile]:
    """Same derived forms candidates.py emits, so a schedule's operator always has a profile.
    OR-of-two-calls for every filter; AND-of-two-calls for language-model filters only."""
    derived = [repeated_invocation_profile(profile)]
    if profile.operator.kind == "grid_llm":
        derived.append(repeated_invocation_profile(profile, mode="AND"))
    return derived


def _profile_lookup(profiles: list[OperatorProfile]) -> dict[str, OperatorProfile]:
    lookup = {operator_cache_key(p.operator): p for p in profiles}
    for p in profiles:
        for derived in _derived_profiles(p):
            lookup[operator_cache_key(derived.operator)] = derived
    return lookup


def run_optimization(
    conn: sqlite3.Connection,
    profiling_run_id: int,
    profiles: list[OperatorProfile],
    dataset_size: int,
    positive_ratio: float,
    profiling_sample_size: int,
    weights: Weights,
    *,
    on_progress: OnProgress | None = None,
) -> list[RankedScheduleEstimate]:
    lookup = _profile_lookup(profiles)
    schedules = generate_candidate_pairs(profiles)

    estimates: list[ScheduleEstimate] = []
    for schedule in schedules:
        op_a_profile = lookup[operator_cache_key(schedule.op_a)]
        op_b_profile = lookup[operator_cache_key(schedule.op_b)] if schedule.op_b is not None else None
        estimates.append(estimate_pair(
            op_a_profile, op_b_profile, schedule.mode, dataset_size, positive_ratio, profiling_sample_size
        ))

    estimate_ids = repository.insert_schedule_estimates(conn, profiling_run_id, estimates)
    ranked = rank_schedules(estimates, weights)
    top = ranked[0]
    repository.insert_top_ranking(
        conn, profiling_run_id, weights, estimate_ids[top.estimate.schedule.cache_key()], top.score
    )

    if on_progress:
        on_progress(OptimizationFinished(len(estimates), top.estimate.schedule.cache_key()))

    return ranked


def run_execution(
    conn: sqlite3.Connection,
    dataset: Dataset,
    predicate: str,
    profiling_run_id: int,
    ranked_estimate: RankedScheduleEstimate,
    profiles: list[OperatorProfile],
    profiling_result: ProfilingResult,
    *,
    real_positive_ids: set[ImageId] | None = None,
    llm_client: LLMClient | None = None,
    embedding_index: EmbeddingIndex | None = None,
    included_profiling_sample: bool = True,
    on_progress: OnProgress | None = None,
    max_workers: int = LLM_MAX_WORKERS,
) -> ExecutionResult:
    lookup = _profile_lookup(profiles)
    schedule = ranked_estimate.estimate.schedule
    op_a_profile = lookup[operator_cache_key(schedule.op_a)]
    op_b_profile = lookup[operator_cache_key(schedule.op_b)] if schedule.op_b is not None else None

    all_records = scan_dataset(dataset)
    sample_ids = {r.image_id for r in profiling_result.sample}
    remaining_records = [r for r in all_records if r.image_id not in sample_ids]
    trusted_positive_ids = frozenset(
        image_id for image_id, positive in profiling_result.gt_labels.items() if positive
    )

    # profiling_cost_usd/profiling_time_sec: architecture-plan.md specifies these as derived by
    # joining execution_runs back to its profiling_run's reference_run + summed operator_profiles
    # at READ time, not re-entered here. That reporting-side join isn't implemented yet in this
    # pass; 0.0 is an honest placeholder, not a silent wrong answer -- reported total cost still
    # excludes profiling until that join exists.
    result = execute_schedule(
        op_a_profile, op_b_profile, schedule.mode, remaining_records,
        dataset.name, predicate, profiling_run_id,
        llm_client=llm_client, embedding_index=embedding_index,
        estimate=ranked_estimate.estimate,
        profiling_cost_usd=0.0, profiling_time_sec=0.0,
        included_profiling_sample=included_profiling_sample,
        trusted_positive_ids=trusted_positive_ids,
        real_positive_ids=real_positive_ids,
        on_progress=on_progress,
        max_workers=max_workers,
    )

    run_id = repository.insert_execution_run(conn, result)
    repository.insert_execution_stage_results(conn, run_id, result.stage_results)
    repository.insert_execution_image_results(conn, run_id, result.stage_results)
    return replace(result, run_id=run_id)
