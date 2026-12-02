"""Profiles a single operator (embedding or grid-LLM) against a sample of images with known
labels. Profiling's job ends at "measure FPR/FNR/cost/latency per operator, with a confidence
interval" -- it does not decide how conservative to be; that decision (using the interval's
upper bound when estimating a schedule) belongs to schedule optimization (see
architecture-plan.md's Profiling / module-boundary note).

Sample granularity: one FPR/FNR sample per evaluated unit -- one image for grid_size=1, one cell
for grid_size>1 (a single grid call evaluates grid_size**2 cells, each an independent TP/FP/FN/TN
outcome) -- applied uniformly, never batched into artificial groups the way the reference
implementation batched grid_size=1 results into chunks of 5 while leaving grid_size>1
unbatched."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from PIL import Image

from tact.config import LLM_MAX_WORKERS
from tact.datasets.catalog import ImageId, ImageRecord
from tact.embeddings.index import EmbeddingIndex, percentile_cutoff
from tact.grids.builder import batch_into_grids, build_grid, label_grid
from tact.grids.responses import positive_records_from_response
from tact.llm.client import LLMClient
from tact.llm.prompts import SCHEMA_GRID, SCHEMA_SINGLE, prompt_labeled, prompt_single
from tact.operators.types import EmbeddingOperator, GridLLMOperator, Operator
from tact.stats import HoeffdingCI, hoeffding_ci_for_rates


@dataclass(frozen=True)
class ImageObservation:
    """One operator's verdict on one profiling-sample image, kept so later analysis (error
    correlation between operators, alternative confidence intervals, per-image error patterns)
    doesn't need the LLM calls to be re-run."""
    image_id: ImageId
    reference_label: bool
    predicted: bool | None  # None if the LLM call covering this image failed
    call_index: int | None  # which LLM call (0-based) produced the verdict; None for embedding
    cell_index: int | None  # 1-based grid cell within that call; None for 1x1 and embedding
    score: float | None  # CLIP similarity; embedding operators only


@dataclass(frozen=True)
class OperatorProfile:
    operator: Operator
    profiling_run_id: int
    n_samples: int
    fpr: HoeffdingCI | None
    fnr: HoeffdingCI | None
    cost_usd_total: float
    cost_usd_per_image: float
    time_sec_total: float
    # Embedding operators only: the absolute CLIP score cutoff that the top-p% percentile
    # resolved to on the profiling sample. Execution applies this exact cutoff rather than
    # recomputing a percentile over whatever subset it receives.
    score_cutoff: float | None = None
    # Measured per-image verdicts. Empty for derived profiles (e.g. the repeats=2 transform),
    # which are computed from rates rather than measured.
    observations: tuple[ImageObservation, ...] = ()


def profile_operator(
    operator: Operator,
    profiling_run_id: int,
    records: list[ImageRecord],
    gt_labels: dict[ImageId, bool],
    predicate: str,
    *,
    llm_client: LLMClient | None = None,
    embedding_index: EmbeddingIndex | None = None,
    max_workers: int = LLM_MAX_WORKERS,
) -> OperatorProfile:
    if isinstance(operator, EmbeddingOperator):
        if embedding_index is None:
            raise ValueError("embedding_index is required to profile an EmbeddingOperator")
        return _profile_embedding(operator, profiling_run_id, records, gt_labels, predicate, embedding_index)

    if llm_client is None:
        raise ValueError("llm_client is required to profile a GridLLMOperator")
    return _profile_grid_llm(
        operator, profiling_run_id, records, gt_labels, predicate, llm_client, max_workers=max_workers
    )


def _finalize(
    operator: Operator, profiling_run_id: int, n_samples: int,
    observations: list[ImageObservation], costs: list[float], times: list[float],
    *, score_cutoff: float | None = None,
) -> OperatorProfile:
    """FPR/FNR samples come straight from the observations, so the persisted per-image rows and
    the aggregate rates can never disagree. A failed call's images (predicted=None) contribute
    no rate sample."""
    fpr_bits = [1.0 if o.predicted else 0.0 for o in observations
                if o.predicted is not None and not o.reference_label]
    fnr_bits = [0.0 if o.predicted else 1.0 for o in observations
                if o.predicted is not None and o.reference_label]
    fpr = hoeffding_ci_for_rates(fpr_bits) if fpr_bits else None
    fnr = hoeffding_ci_for_rates(fnr_bits) if fnr_bits else None
    cost_total = sum(costs)
    return OperatorProfile(
        operator=operator, profiling_run_id=profiling_run_id, n_samples=n_samples,
        fpr=fpr, fnr=fnr,
        cost_usd_total=cost_total,
        cost_usd_per_image=(cost_total / n_samples) if n_samples else 0.0,
        time_sec_total=sum(times),
        score_cutoff=score_cutoff,
        observations=tuple(observations),
    )


def _profile_embedding(
    operator: EmbeddingOperator, profiling_run_id: int, records: list[ImageRecord],
    gt_labels: dict[ImageId, bool], predicate: str, embedding_index: EmbeddingIndex,
) -> OperatorProfile:
    evaluable = [r for r in records if r.image_id in gt_labels]
    scores = embedding_index.score(predicate, subset=[r.image_id for r in evaluable])
    cutoff = percentile_cutoff(scores, operator.threshold)

    observations = [
        ImageObservation(
            image_id=r.image_id, reference_label=gt_labels[r.image_id],
            predicted=scores[r.image_id] >= cutoff, call_index=None, cell_index=None,
            score=scores[r.image_id],
        )
        for r in evaluable
    ]
    # No LLM calls -- embedding scoring is free.
    return _finalize(
        operator, profiling_run_id, len(evaluable), observations, [], [], score_cutoff=cutoff
    )


def _profile_grid_llm(
    operator: GridLLMOperator, profiling_run_id: int, records: list[ImageRecord],
    gt_labels: dict[ImageId, bool], predicate: str, llm_client: LLMClient,
    *, max_workers: int = LLM_MAX_WORKERS,
) -> OperatorProfile:
    """LLM calls for this operator are independent of each other, so they're dispatched
    concurrently (same pattern and default as reference_model.run_reference_labeling) --
    executor.map() preserves input order in the returned results regardless of which worker
    thread finishes first, so aggregation below stays a plain, single-threaded, order-faithful
    loop; only the calls themselves overlap."""
    evaluable = [r for r in records if r.image_id in gt_labels]
    observations: list[ImageObservation] = []
    costs: list[float] = []
    times: list[float] = []
    n_evaluated = 0

    if operator.grid_size == 1:
        prompt = prompt_single(predicate)

        def _call_record(record: ImageRecord):
            image = Image.open(record.abs_path)
            return llm_client.complete_with_image(operator.model, image, prompt, SCHEMA_SINGLE)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(_call_record, evaluable))

        for call_index, (record, result) in enumerate(zip(evaluable, results)):
            costs.append(result.cost_usd or 0.0)
            times.append(result.latency_sec)
            n_evaluated += 1
            predicted = None if result.parsed is None else bool(result.parsed.get("contains_target"))
            observations.append(ImageObservation(
                image_id=record.image_id, reference_label=gt_labels[record.image_id],
                predicted=predicted, call_index=call_index, cell_index=None, score=None,
            ))
    else:
        manifests, _dropped = batch_into_grids(evaluable, operator.grid_size)
        prompt = prompt_labeled(operator.grid_size, predicate)

        def _call_manifest(manifest):
            labeled = label_grid(build_grid(manifest), manifest)
            return llm_client.complete_with_image(operator.model, labeled, prompt, SCHEMA_GRID)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(_call_manifest, manifests))

        for call_index, (manifest, result) in enumerate(zip(manifests, results)):
            costs.append(result.cost_usd or 0.0)
            times.append(result.latency_sec)
            n_evaluated += len(manifest.cells)
            positive_ids = (
                None if result.parsed is None
                else {r.image_id for r in positive_records_from_response(result.parsed, manifest)}
            )
            for cell in manifest.cells:
                image_id = cell.record.image_id
                observations.append(ImageObservation(
                    image_id=image_id, reference_label=gt_labels[image_id],
                    predicted=None if positive_ids is None else image_id in positive_ids,
                    call_index=call_index, cell_index=cell.cell_index, score=None,
                ))

    return _finalize(operator, profiling_run_id, n_evaluated, observations, costs, times)
