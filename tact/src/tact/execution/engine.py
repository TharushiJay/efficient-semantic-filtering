"""Runs a selected schedule over a set of images and produces real, measured results.

Execution order is decided by cost, not by which profile was passed as op_a vs op_b -- the same
rule optimizer/estimator.py uses to *estimate* cost is used here to actually *run* things in
that order: whichever operator is cheaper (by profiled cost_usd_per_image) evaluates the full
candidate set; the other only evaluates the relevant subset (AND: the cheap operator's survivors;
OR: its rejects, plus anything it failed to evaluate). This applies uniformly to AND and OR --
neither mode gets a weaker cost behavior than the other.

LLM calls within a pass are independent, so they run concurrently (up to `max_workers`, same
pattern as profiling). Grid manifests are laid out before any call goes out (via
grids/builder.py, the same implementation profiling uses), so each tile position is fixed to its
source ImageId regardless of which parallel call happens to return first, and executor.map()
returns results in input order, so aggregation stays order-faithful.

Every image gets exactly one outcome per stage -- survived, rejected, or failed -- tracked
explicitly, never silently dropped. A grid's incomplete tail is judged too: when this stage
already completed a full grid, the tail is placed in one more grid filled out with the leading
images of that previous grid, and answers on those filler cells are discarded. When the stage
never completed a full grid, the tail is judged one image at a time with the same model.
Profiling does not do this; it still measures full grids only."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal

from PIL import Image

from tact.config import LLM_MAX_WORKERS
from tact.datasets.catalog import ImageId, ImageRecord
from tact.embeddings.index import EmbeddingIndex
from tact.events import ExecutionStageFinished, OnProgress
from tact.execution.scoring import RealMetrics, score_against_ground_truth
from tact.grids.builder import GridCell, GridManifest, batch_into_grids, build_grid, label_grid
from tact.grids.responses import positive_records_from_response
from tact.operators.types import operator_cache_key
from tact.llm.client import LLMClient
from tact.llm.prompts import SCHEMA_GRID, SCHEMA_SINGLE, prompt_labeled, prompt_single
from tact.operators.types import EmbeddingOperator, GridLLMOperator, Operator, Schedule
from tact.optimizer.estimator import ScheduleEstimate
from tact.profiling.engine import OperatorProfile


@dataclass(frozen=True)
class StageResult:
    operator: Operator
    input_ids: tuple[ImageId, ...]
    survivor_ids: tuple[ImageId, ...]
    rejected_ids: tuple[ImageId, ...]
    failed_ids: tuple[ImageId, ...]
    cost_usd: float
    time_sec: float


@dataclass(frozen=True)
class ExecutionResult:
    run_id: int  # placeholder (0) until persisted -- persistence/repository assigns the real id
    dataset: str
    predicate: str
    schedule: Schedule
    profiling_run_id: int
    stage_results: tuple[StageResult, ...]
    final_survivor_ids: frozenset[ImageId]
    total_cost_usd: float
    elapsed_sec: float
    profiling_cost_usd: float
    profiling_time_sec: float
    metrics: RealMetrics | None
    estimate: ScheduleEstimate | None
    included_profiling_sample: bool
    n_from_schedule: int
    n_from_trusted_profiling_labels: int


# --- per-operator evaluation -------------------------------------------------------------------


def _evaluate_embedding(
    profile: OperatorProfile, records: list[ImageRecord], predicate: str, embedding_index: EmbeddingIndex
) -> tuple[set[ImageId], set[ImageId], set[ImageId], float, float]:
    """Applies the absolute score cutoff measured during profiling, never a percentile
    recomputed over `records`: a percentile always passes p% of whatever it's given, so
    recomputing it on a subset would run a different rule than the one profiled. The operator is
    deterministic, so repeats>1 changes nothing -- no second pass, no extra cost."""
    if profile.score_cutoff is None:
        raise ValueError(
            f"Embedding profile for {operator_cache_key(profile.operator)} has no score_cutoff; "
            "re-run profiling for this operator"
        )
    scores = embedding_index.score(predicate, subset=[r.image_id for r in records])
    survivors = {image_id for image_id, s in scores.items() if s >= profile.score_cutoff}
    rejected = set(scores.keys()) - survivors
    return survivors, rejected, set(), 0.0, 0.0


def _judge_singles(
    operator: GridLLMOperator, records: list[ImageRecord], predicate: str, llm_client: LLMClient,
    max_workers: int,
) -> tuple[set[ImageId], set[ImageId], float, float]:
    positive_ids: set[ImageId] = set()
    failed_ids: set[ImageId] = set()
    cost_total = 0.0
    time_total = 0.0
    prompt = prompt_single(predicate)

    def _call(record: ImageRecord):
        image = Image.open(record.abs_path)
        return llm_client.complete_with_image(operator.model, image, prompt, SCHEMA_SINGLE)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(_call, records))

    for record, result in zip(records, results):
        cost_total += result.cost_usd or 0.0
        time_total += result.latency_sec
        if result.parsed is None:
            failed_ids.add(record.image_id)
            continue
        if bool(result.parsed.get("contains_target")):
            positive_ids.add(record.image_id)
    return positive_ids, failed_ids, cost_total, time_total


def _tail_manifest(previous: GridManifest, tail: list[ImageRecord], grid_size: int) -> GridManifest:
    """One full grid: the unevaluated tail in the leading cells, then the leading images of
    `previous` as fillers. A completed grid has more images than the tail needs, so each filler
    is a distinct image used once."""
    n = grid_size * grid_size
    fillers = [cell.record for cell in previous.cells[:n - len(tail)]]
    ordered = list(tail) + fillers
    cells = tuple(
        GridCell(cell_index=i + 1, row=i // grid_size, col=i % grid_size, record=record)
        for i, record in enumerate(ordered)
    )
    return GridManifest(grid_size=grid_size, cells=cells)


def _judge_grid(
    operator: GridLLMOperator, manifest: GridManifest, predicate: str, llm_client: LLMClient,
    *, keep_ids: set[ImageId] | None = None,
) -> tuple[set[ImageId], set[ImageId], float, float]:
    """`keep_ids` limits which images a positive or failed response may affect. Filler cells in
    a padded tail grid are omitted, so a second answer cannot replace the verdict they already
    received in their original grid."""
    labeled = label_grid(build_grid(manifest), manifest)
    result = llm_client.complete_with_image(
        operator.model, labeled, prompt_labeled(operator.grid_size, predicate), SCHEMA_GRID,
    )
    covered = [cell.record.image_id for cell in manifest.cells]
    if keep_ids is not None:
        covered = [image_id for image_id in covered if image_id in keep_ids]
    if result.parsed is None:
        return set(), set(covered), result.cost_usd or 0.0, result.latency_sec
    positive = {
        record.image_id
        for record in positive_records_from_response(result.parsed, manifest)
        if keep_ids is None or record.image_id in keep_ids
    }
    return positive, set(), result.cost_usd or 0.0, result.latency_sec


def _run_grid_llm_pass(
    operator: GridLLMOperator, records: list[ImageRecord], predicate: str, llm_client: LLMClient,
    max_workers: int,
) -> tuple[set[ImageId], set[ImageId], float, float]:
    if operator.grid_size == 1:
        return _judge_singles(operator, records, predicate, llm_client, max_workers)

    manifests, tail = batch_into_grids(records, operator.grid_size)
    if not manifests:
        return _judge_singles(operator, tail, predicate, llm_client, max_workers)

    # The padded tail grid only reuses the previous grid's images as fillers, never its answers,
    # so it is dispatched alongside the full grids rather than after them.
    jobs: list[tuple[GridManifest, set[ImageId] | None]] = [(m, None) for m in manifests]
    if tail:
        padded = _tail_manifest(manifests[-1], tail, operator.grid_size)
        jobs.append((padded, {record.image_id for record in tail}))

    def _call(job: tuple[GridManifest, set[ImageId] | None]):
        manifest, keep_ids = job
        return _judge_grid(operator, manifest, predicate, llm_client, keep_ids=keep_ids)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(_call, jobs))

    positive_ids: set[ImageId] = set()
    failed_ids: set[ImageId] = set()
    cost_total = 0.0
    time_total = 0.0
    for positive, failed, cost, elapsed in results:
        positive_ids |= positive
        failed_ids |= failed
        cost_total += cost
        time_total += elapsed
    return positive_ids, failed_ids, cost_total, time_total


def _evaluate_grid_llm(
    operator: GridLLMOperator, records: list[ImageRecord], predicate: str, llm_client: LLMClient,
    max_workers: int,
) -> tuple[set[ImageId], set[ImageId], set[ImageId], float, float]:
    """repeats=2 runs the same call twice at the model's default (unset) temperature: gpt-5-mini
    and gpt-5-nano reject any explicit temperature other than the default 1.0 (confirmed via
    tests/check_temperature_support.py), so per-call temperature overrides aren't available as a
    way to force variability. Default temperature is already 1.0, not deterministic, so two
    unset-temperature calls are still genuinely independent draws. repeat_mode="OR" keeps an
    image if either pass says yes. repeat_mode="AND" keeps it only if both passes say yes; one
    successful no is enough to reject, and a call that fails before both have said yes is
    `failed`, never silently coerced into rejected."""
    all_ids = [r.image_id for r in records]
    yes_count = {i: 0 for i in all_ids}
    no_count = {i: 0 for i in all_ids}
    err_count = {i: 0 for i in all_ids}
    cost_total = 0.0
    time_total = 0.0

    for _ in range(operator.repeats):
        pass_positive, pass_failed, cost, time_ = _run_grid_llm_pass(
            operator, records, predicate, llm_client, max_workers
        )
        cost_total += cost
        time_total += time_
        for i in all_ids:
            if i in pass_positive:
                yes_count[i] += 1
            elif i in pass_failed:
                err_count[i] += 1
            else:
                no_count[i] += 1

    survivors: set[ImageId] = set()
    rejected: set[ImageId] = set()
    failed: set[ImageId] = set()
    for i in all_ids:
        if operator.repeats > 1 and operator.repeat_mode == "AND":
            if no_count[i] > 0:
                rejected.add(i)
            elif yes_count[i] == operator.repeats:
                survivors.add(i)
            else:
                failed.add(i)
        elif yes_count[i] > 0:
            survivors.add(i)
        elif err_count[i] > 0:
            failed.add(i)
        else:
            rejected.add(i)
    return survivors, rejected, failed, cost_total, time_total


def _evaluate_operator(
    profile: OperatorProfile, records: list[ImageRecord], predicate: str,
    *, llm_client: LLMClient | None, embedding_index: EmbeddingIndex | None, max_workers: int,
) -> tuple[set[ImageId], set[ImageId], set[ImageId], float, float]:
    if not records:
        return set(), set(), set(), 0.0, 0.0
    operator = profile.operator
    if isinstance(operator, EmbeddingOperator):
        if embedding_index is None:
            raise ValueError("embedding_index is required to execute an EmbeddingOperator")
        return _evaluate_embedding(profile, records, predicate, embedding_index)
    if llm_client is None:
        raise ValueError("llm_client is required to execute a GridLLMOperator")
    return _evaluate_grid_llm(operator, records, predicate, llm_client, max_workers)


# --- schedule execution --------------------------------------------------------------------


def execute_schedule(
    op_a_profile: OperatorProfile,
    op_b_profile: OperatorProfile | None,
    mode: Literal["AND", "OR"],
    records: list[ImageRecord],
    dataset: str,
    predicate: str,
    profiling_run_id: int,
    *,
    llm_client: LLMClient | None = None,
    embedding_index: EmbeddingIndex | None = None,
    estimate: ScheduleEstimate | None = None,
    profiling_cost_usd: float = 0.0,
    profiling_time_sec: float = 0.0,
    included_profiling_sample: bool = True,
    trusted_positive_ids: frozenset[ImageId] = frozenset(),
    real_positive_ids: set[ImageId] | None = None,
    on_progress: OnProgress | None = None,
    max_workers: int = LLM_MAX_WORKERS,
) -> ExecutionResult:
    """`trusted_positive_ids` are profiling-sample images the reference model already labeled
    positive -- folded into the final result rather than re-run through the schedule, per the
    locked "profiling sample = free wins" decision (see architecture-plan.md's Context). Only
    folded in when `included_profiling_sample` is True; the flag and the
    n_from_schedule/n_from_trusted_profiling_labels split are always reported regardless, so this
    is never a silent merge. `real_positive_ids` is real ground truth for this predicate; when
    None (dataset has no configured categories), `metrics` is None."""
    t0 = time.time()
    schedule = Schedule(
        op_a=op_a_profile.operator, op_b=(op_b_profile.operator if op_b_profile else None), mode=mode
    )
    stage_results: list[StageResult] = []

    def _emit(stage: StageResult) -> None:
        if on_progress is None:
            return
        on_progress(ExecutionStageFinished(
            stage_index=len(stage_results) - 1, operator_key=operator_cache_key(stage.operator),
            n_survivors=len(stage.survivor_ids), n_rejected=len(stage.rejected_ids),
            n_failed=len(stage.failed_ids), cost_usd=stage.cost_usd,
        ))

    if op_b_profile is None:
        survivors, rejected, failed, cost, stage_time = _evaluate_operator(
            op_a_profile, records, predicate, llm_client=llm_client, embedding_index=embedding_index,
            max_workers=max_workers,
        )
        stage_results.append(StageResult(
            operator=op_a_profile.operator,
            input_ids=tuple(r.image_id for r in records),
            survivor_ids=tuple(survivors), rejected_ids=tuple(rejected), failed_ids=tuple(failed),
            cost_usd=cost, time_sec=stage_time,
        ))
        _emit(stage_results[-1])
        final_survivors = set(survivors)
    else:
        # Cost-based ordering: the cheaper operator (by profiled cost_usd_per_image) always runs
        # over the full set; the pricier one only over the relevant subset. Applied identically
        # regardless of which profile the caller passed as op_a vs op_b.
        cheap_profile, expensive_profile = (
            (op_a_profile, op_b_profile)
            if op_a_profile.cost_usd_per_image <= op_b_profile.cost_usd_per_image
            else (op_b_profile, op_a_profile)
        )
        cheap_survivors, cheap_rejected, cheap_failed, cheap_cost, cheap_time = _evaluate_operator(
            cheap_profile, records, predicate, llm_client=llm_client, embedding_index=embedding_index,
            max_workers=max_workers,
        )
        stage_results.append(StageResult(
            operator=cheap_profile.operator,
            input_ids=tuple(r.image_id for r in records),
            survivor_ids=tuple(cheap_survivors), rejected_ids=tuple(cheap_rejected), failed_ids=tuple(cheap_failed),
            cost_usd=cheap_cost, time_sec=cheap_time,
        ))
        _emit(stage_results[-1])

        if mode == "AND":
            # Only the cheap operator's accepted set can still be positive under AND.
            subset_ids = cheap_survivors
        else:
            # Only the cheap operator's rejects (and anything it failed to evaluate) still need
            # a second look under OR -- anything it already accepted is final-positive.
            subset_ids = cheap_rejected | cheap_failed
        # Iterate `records` (a list, deterministic order) and filter by set membership, rather
        # than iterating `subset_ids` (a set) directly -- Python's per-process hash
        # randomization makes raw set iteration order unpredictable across runs, which would
        # make grid-cell composition (and therefore LLM responses) nondeterministic.
        subset_records = [r for r in records if r.image_id in subset_ids]

        exp_survivors, exp_rejected, exp_failed, exp_cost, exp_time = _evaluate_operator(
            expensive_profile, subset_records, predicate,
            llm_client=llm_client, embedding_index=embedding_index,
            max_workers=max_workers,
        )
        stage_results.append(StageResult(
            operator=expensive_profile.operator,
            input_ids=tuple(r.image_id for r in subset_records),
            survivor_ids=tuple(exp_survivors), rejected_ids=tuple(exp_rejected), failed_ids=tuple(exp_failed),
            cost_usd=exp_cost, time_sec=exp_time,
        ))
        _emit(stage_results[-1])

        final_survivors = set(exp_survivors) if mode == "AND" else (cheap_survivors | exp_survivors)

    trusted = trusted_positive_ids if included_profiling_sample else frozenset()
    final_with_trusted = final_survivors | trusted
    n_from_schedule = len(final_survivors)
    n_from_trusted = len(trusted)

    metrics = None
    if real_positive_ids is not None:
        evaluated_ids = {r.image_id for r in records} | trusted
        metrics = score_against_ground_truth(evaluated_ids, final_with_trusted, real_positive_ids)

    return ExecutionResult(
        run_id=0,
        dataset=dataset, predicate=predicate, schedule=schedule, profiling_run_id=profiling_run_id,
        stage_results=tuple(stage_results),
        final_survivor_ids=frozenset(final_with_trusted),
        total_cost_usd=sum(s.cost_usd for s in stage_results),
        elapsed_sec=time.time() - t0,
        profiling_cost_usd=profiling_cost_usd, profiling_time_sec=profiling_time_sec,
        metrics=metrics, estimate=estimate,
        included_profiling_sample=included_profiling_sample,
        n_from_schedule=n_from_schedule, n_from_trusted_profiling_labels=n_from_trusted,
    )
