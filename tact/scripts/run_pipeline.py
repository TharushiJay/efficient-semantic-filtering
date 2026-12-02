"""Driver script: profile, optimize, and (optionally) execute one predicate on a registered dataset.

Profiling runs only when tact.db has no successful profiling run for the same dataset, predicate,
reference model, sample settings, and operator set; otherwise that run is loaded and reused, so
changing --weights re-optimizes the existing profiles without new LLM calls. Execution runs only
with --execute, since every execution pays for LLM calls.

A profiling stage that actually runs writes one row to docs/run-results.md, and each execution
writes one row for its weight setting. The same predicate text replaces its existing row.

Usage:
    export OPENAI_API_KEY=...                      # not needed to re-optimize an existing run
    python scripts/run_pipeline.py                            # profile if needed, then optimize
    python scripts/run_pipeline.py --profile-only             # profile if needed, then stop
    python scripts/run_pipeline.py --weights 1 0 0            # re-rank the same profiles
    python scripts/run_pipeline.py --weights 1 0 0 --execute  # ...and run the winning schedule
    python scripts/run_pipeline.py --dataset coco --query 1 --weights 1 0 0 --execute
    python scripts/run_pipeline.py --reprofile                # profile again even if a run matches
    python scripts/run_pipeline.py --use-cached               # reuse cached LLM responses

Before running:
  - Without --query, PREDICATE and POSITIVE_CATEGORIES below are the filter and its STL-10
    category positives, used only to score an execution. --query reads both from
    baselines/queries.py for the chosen --dataset.
  - --dataset must be a key in configs/datasets.yaml. To profile your own images, add an
    entry there first (root_path relative to the repo root; ground_truth_path is optional --
    only needed for real precision/recall at the execution stage).
  - Profiling calls a real reference-model LLM to generate pseudo-ground-truth labels for
    PREDICATE (see tact.pipeline.run_profiling), and every GridLLMOperator makes real LLM calls
    too -- both cost money. EmbeddingOperators are free (CLIP only, no LLM calls).
  - Every individual LLM response is cached to disk via CachingLLMClient (see
    _llm_response_cache.py) under cache/llm_responses/, keyed by (model, exact image content,
    prompt, schema), so any raw response can be retrieved later without spending again.
  - By default every LLM call is fresh: no cached response is reused, so the recorded cost is money
    actually spent and the recorded time is real wall-clock time, and LLM answers are re-sampled.
    --use-cached reuses cached responses instead; a reused response carries its ORIGINAL cost,
    while the recorded time is this run's wall-clock, so the two no longer describe the same run.
"""
from __future__ import annotations

import argparse
import sys
import time

from tact.config import REPO_ROOT

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.queries import get_query, positive_ids  # noqa: E402
from tact.datasets.catalog import scan_dataset  # noqa: E402
from tact.datasets.ground_truth import load_categories, resolve_positive_ids  # noqa: E402
from tact.datasets.registry import DatasetRegistry  # noqa: E402
from tact.embeddings.index import DEFAULT_PERCENTILES, EmbeddingIndex
from tact.execution.scoring import RealMetrics
from tact.llm.client import LLMClient
from tact.operators.types import EmbeddingOperator, GridLLMOperator
from tact.optimizer.ranking import Weights
from tact.persistence import db, repository
from tact.pipeline import load_profiling_result, run_execution, run_optimization, run_profiling
from tact.results_log import RESULTS_PATH, append_execution, append_profiling, schedule_label

from _llm_response_cache import CachingLLMClient, llm_response_cache_path

# STL-10's "airplane" category (101/1000 images) is this predicate's ground truth -- see
# docs/queries/stl10.md item #1. Profiling doesn't use it (it labels its own sample via
# REFERENCE_MODEL); only execution does, to score the result against real labels.
# Q1 - an airplane {"airplane"}
# Q2 - a cat or a dog {"cat", "dog"}
# Q3 - a vehicle that is not a car {"airplane", "truck", "ship"}
PREDICATE = "a vehicle that is not a car"
POSITIVE_CATEGORIES = {"airplane", "truck", "ship"}  
DATASET_NAME = "stl10"
REFERENCE_MODEL = "gpt-5.6-luna"
SAMPLE_PERCENT = 10.0
SAMPLE_SEED = 42

GRID_SIZES = [1, 2, 3, 4, 5]
LLM_MODELS = ["gpt-4o-mini", "gpt-4.1-mini"]

operators = (
    [EmbeddingOperator(threshold=p) for p in DEFAULT_PERCENTILES]  # top-1%..top-95% sweep
    # Grid size outer, model inner, so consecutive operators alternate models. Running one
    # model's operators back to back bursts its tokens-per-minute limit (gpt-4o-mini charges
    # ~2,900 tokens per low-detail image) and turns into rate-limit retries.
    + [GridLLMOperator(model=model, grid_size=g) for g in GRID_SIZES for model in LLM_MODELS]
)

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument(
    "--weights", nargs=3, type=float, default=[0.5, 0.5, 0.2],
    metavar=("PRECISION", "RECALL", "COST"),
    help="optimizer weights for precision, recall, and cost (default: 0.5 0.5 0.2)",
)
stage = parser.add_mutually_exclusive_group()
stage.add_argument(
    "--profile-only", action="store_true",
    help="stop after profiling, before optimization and execution",
)
stage.add_argument(
    "--execute", action="store_true",
    help="run the top-ranked schedule on the dataset (makes LLM calls)",
)
parser.add_argument(
    "--reprofile", action="store_true",
    help="profile again even if a matching profiling run exists",
)
parser.add_argument(
    "--use-cached", action="store_true",
    help="reuse cached LLM responses instead of calling the API for every request",
)
parser.add_argument(
    "--dataset", default=DATASET_NAME, choices=DatasetRegistry.load().names(),
    help="dataset key in configs/datasets.yaml (default: stl10)",
)
parser.add_argument(
    "--query", type=int, choices=list(range(1, 10)),
    help="query number from docs/queries/<dataset>.md; required unless --dataset stl10",
)
args = parser.parse_args()
weights = Weights(*args.weights)
DATASET_NAME = args.dataset
selected_query = None
if args.query is not None:
    selected_query = get_query(args.query, DATASET_NAME)
    PREDICATE = selected_query.predicate
elif DATASET_NAME != "stl10":
    parser.error("--query is required when --dataset is not stl10")

dataset = DatasetRegistry.load().get(DATASET_NAME)
all_records = scan_dataset(dataset)
conn = db.init(REPO_ROOT / "tact.db")

_llm_client: CachingLLMClient | None = None
_embedding_index: EmbeddingIndex | None = None


def llm_client() -> CachingLLMClient:
    """Created on first use, so re-optimizing an existing run needs no API key."""
    global _llm_client
    if _llm_client is None:
        _llm_client = CachingLLMClient(
            LLMClient(), llm_response_cache_path(DATASET_NAME, PREDICATE), use_cached=args.use_cached,
        )  # reads OPENAI_API_KEY; caches every response to disk
    return _llm_client


def embedding_index() -> EmbeddingIndex:
    global _embedding_index
    if _embedding_index is None:
        _embedding_index = EmbeddingIndex.build_or_load(
            dataset.name, all_records, cache_dir=REPO_ROOT / "cache" / "clip",
        )
    return _embedding_index


# --- Profiling ---------------------------------------------------------------------------
existing_run_id = None if args.reprofile else repository.find_profiling_run(
    conn, dataset=DATASET_NAME, predicate=PREDICATE, reference_model=REFERENCE_MODEL,
    operators=operators, sample_percent=SAMPLE_PERCENT, sample_seed=SAMPLE_SEED,
)

if existing_run_id is not None:
    profiling_result = load_profiling_result(conn, dataset, existing_run_id)
    created_at = repository.get_profiling_run(conn, existing_run_id)["created_at"]
    print(f"Reusing profiling run {existing_run_id} (profiled {created_at} UTC); no profiling calls made")
else:
    t0 = time.perf_counter()
    profiling_result = run_profiling(
        conn, dataset, predicate=PREDICATE, reference_model=REFERENCE_MODEL,
        operators=operators, sample_percent=SAMPLE_PERCENT, sample_seed=SAMPLE_SEED,
        llm_client=llm_client(), embedding_index=embedding_index(),
    )
    profiling_seconds = time.perf_counter() - t0
    ref_cost = conn.execute(
        "SELECT total_cost_usd FROM reference_runs WHERE id = ?",
        (profiling_result.reference_run_id,),
    ).fetchone()["total_cost_usd"]
    profiling_cost = ref_cost + sum(profile.cost_usd_total for profile in profiling_result.profiles)
    append_profiling(RESULTS_PATH, PREDICATE, profiling_cost, profiling_seconds, dataset=DATASET_NAME)
    print(f"Profiled as run {profiling_result.profiling_run_id} "
          f"in {profiling_seconds:.1f}s for ${profiling_cost:.4f}; recorded in {RESULTS_PATH}")

print(f"positive_ratio = {profiling_result.positive_ratio:.4f}, "
      f"sample size = {len(profiling_result.sample)}")
for profile in profiling_result.profiles:
    fpr = profile.fpr.hi if profile.fpr is not None else None
    fnr = profile.fnr.hi if profile.fnr is not None else None
    print(f"  {profile.operator} -> fpr_hi={fpr}, fnr_hi={fnr}, "
          f"cost_usd_total={profile.cost_usd_total:.4f}")

if args.profile_only:
    print(f"\nStopped after profiling (--profile-only). Profiling run "
          f"{profiling_result.profiling_run_id} is saved; run without --profile-only to optimize it.")
    raise SystemExit(0)

# --- Optimization ------------------------------------------------------------------------
ranked = run_optimization(
    conn, profiling_result.profiling_run_id, profiling_result.profiles,
    dataset_size=len(all_records), positive_ratio=profiling_result.positive_ratio,
    profiling_sample_size=len(profiling_result.sample),
    weights=weights,
)
print(f"\nTop schedules for weights precision={weights.precision:g}, "
      f"recall={weights.recall:g}, cost={weights.cost:g} (estimates):")
for rank, candidate in enumerate(ranked[:5], start=1):
    estimate = candidate.estimate
    print(f"  {rank}. {schedule_label(estimate.schedule):55s} score={candidate.score:.3f}  "
          f"P={estimate.precision:.3f} R={estimate.recall:.3f} F1={estimate.f1:.3f} "
          f"${estimate.total_cost_usd:.4f}")

# --- Execution ---------------------------------------------------------------------------
if not args.execute:
    print("\nExecution skipped; add --execute to run the top schedule.")
else:
    if selected_query is not None:
        real_positive_ids = positive_ids(dataset, selected_query)
    else:
        real_positive_ids = resolve_positive_ids(load_categories(dataset), POSITIVE_CATEGORIES)
    # execution_runs allows one row per (profiling run, schedule). When another weight setting
    # already picked and ran this schedule, its stored result is reused for this setting's
    # row instead of paying for the same schedule again -- and instead of failing on the
    # UNIQUE constraint after every LLM call has already been paid for.
    top_schedule = ranked[0].estimate.schedule
    existing = repository.find_execution_run(
        conn, DATASET_NAME, PREDICATE, profiling_result.profiling_run_id, top_schedule.cache_key(),
    )
    if existing is not None:
        metrics = None
        if existing["precision"] is not None:
            metrics = RealMetrics(
                precision=existing["precision"], recall=existing["recall"], f1=existing["f1"],
                true_positives=existing["true_positives"], false_positives=existing["false_positives"],
                false_negatives=existing["false_negatives"],
                total_real_positives=existing["total_real_positives"],
            )
        append_execution(
            RESULTS_PATH, PREDICATE, weights, top_schedule, metrics,
            existing["total_cost_usd"], existing["elapsed_sec"], dataset=DATASET_NAME,
        )
        print(f"\n{schedule_label(top_schedule)} already ran for this profiling run as execution "
              f"{existing['id']}; reused its result instead of running it again.")
        if metrics is not None:
            print(f"  precision={metrics.precision:.4f} recall={metrics.recall:.4f} f1={metrics.f1:.4f}")
        print(f"Recorded execution in {RESULTS_PATH}")
    else:
        result = run_execution(
            conn, dataset, predicate=PREDICATE, profiling_run_id=profiling_result.profiling_run_id,
            ranked_estimate=ranked[0], profiles=profiling_result.profiles,
            profiling_result=profiling_result,
            real_positive_ids=real_positive_ids,
            llm_client=llm_client(), embedding_index=embedding_index(),
        )
        append_execution(
            RESULTS_PATH, PREDICATE, weights, result.schedule, result.metrics,
            result.total_cost_usd, result.elapsed_sec, dataset=DATASET_NAME,
        )
        print(f"\nExecuted {schedule_label(result.schedule)} as run {result.run_id}: "
              f"{len(result.final_survivor_ids)} images kept, ${result.total_cost_usd:.4f}, "
              f"{result.elapsed_sec:.1f}s")
        if result.metrics is not None:
            m = result.metrics
            print(f"  precision={m.precision:.4f} recall={m.recall:.4f} f1={m.f1:.4f}")
        print(f"Recorded execution in {RESULTS_PATH}")
