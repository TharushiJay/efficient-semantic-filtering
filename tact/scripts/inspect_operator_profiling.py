"""Profile a LIST of operators (e.g. every LLM grid size 1-5, or the full embedding percentile
sweep) against the sample + gt_labels already cached by scripts/inspect_reference_labeling.py --
no re-run of reference labeling, no DB writes. Each operator is profiled via
`profiling.engine.profile_operator()` directly -- the same function run_profiling() calls
internally per operator -- so behavior here is identical to what the full pipeline would do.

Run inspect_reference_labeling.py first. This script will refuse to run if its cache is
missing.

Each operator's OperatorProfile (fpr/fnr CIs, cost_usd_total, cost_usd_per_image,
time_sec_total) is cached to disk under cache/operator_profiles/, keyed by that operator's
operator_cache_key(). The cache is written incrementally, after each operator finishes, so a
crash or API error partway through OPERATORS does not lose already-profiled entries. Re-running
for operators already present in the cache overwrites just those entries; anything already
cached from a prior run (e.g. embedding operators from a previous pass) is kept.

Every individual LLM response (one per image for grid_size=1, one per grid composite for
grid_size>1) is additionally cached via CachingLLMClient (see _llm_response_cache.py) under
cache/llm_responses/ -- so re-profiling an operator you've already profiled, or re-running after
a crash, never re-invokes the LLM for a call already made, and any raw response can be retrieved
later without spending on the LLM again.

Usage:
    export OPENAI_API_KEY=...        # only needed if OPERATORS contains a GridLLMOperator
    python scripts/inspect_operator_profiling.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from tact.datasets.catalog import scan_dataset
from tact.datasets.registry import DatasetRegistry
from tact.embeddings.index import DEFAULT_PERCENTILES, EmbeddingIndex
from tact.llm.client import LLMClient
from tact.operators.types import EmbeddingOperator, GridLLMOperator, Operator, operator_cache_key, operator_to_dict
from tact.profiling.engine import OperatorProfile, profile_operator
from tact.stats import HoeffdingCI
from tact.config import REPO_ROOT

from inspect_reference_labeling import (  # reuse the same cache-path convention
    DATASET_NAME, PREDICATE, REFERENCE_MODEL, cache_path,
)
from _llm_response_cache import CachingLLMClient, llm_response_cache_path

# --- Pick the operators to profile in this run. Swap this list for the next component. ------
LLM_MODELS = ["gpt-5-mini", "gpt-5-nano", "gpt-4.1-mini"]
GRID_SIZES = [1, 2, 3, 4, 5]
OPERATORS: list[Operator] = [
    GridLLMOperator(model=model, grid_size=g) for model in LLM_MODELS for g in GRID_SIZES
]

# Next run, comment the block above and uncomment this one:
# OPERATORS: list[Operator] = [EmbeddingOperator(threshold=p) for p in DEFAULT_PERCENTILES]


def profile_cache_path(dataset_name: str, predicate: str) -> Path:
    key = hashlib.sha1(predicate.encode()).hexdigest()[:12]
    return REPO_ROOT / "cache" / "operator_profiles" / f"{dataset_name}_{key}.json"


def _serialize_ci(ci: HoeffdingCI | None) -> dict | None:
    if ci is None:
        return None
    return {"n": ci.n, "mean": ci.mean, "eps": ci.eps, "lo": ci.lo, "hi": ci.hi}


def _serialize_profile(profile: OperatorProfile) -> dict:
    return {
        "operator": operator_to_dict(profile.operator),
        "n_samples": profile.n_samples,
        "fpr": _serialize_ci(profile.fpr),
        "fnr": _serialize_ci(profile.fnr),
        "cost_usd_total": profile.cost_usd_total,
        "cost_usd_per_image": profile.cost_usd_per_image,
        "time_sec_total": profile.time_sec_total,
    }


def _save(out_path: Path, cache: dict) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(cache, indent=2))


cache_file = cache_path(DATASET_NAME, PREDICATE, REFERENCE_MODEL)
if not cache_file.exists():
    raise SystemExit(
        f"No cached reference labels at {cache_file}.\n"
        f"Run scripts/inspect_reference_labeling.py first."
    )
cached = json.loads(cache_file.read_text())
gt_labels: dict[str, bool] = cached["gt_labels"]
sample_image_ids: set[str] = set(cached["sample_image_ids"])
print(f"Loaded cache: {len(sample_image_ids)} sampled images, {len(gt_labels)} labeled "
      f"(reference_model={cached['reference_model']})")

dataset = DatasetRegistry.load().get(DATASET_NAME)
all_records = scan_dataset(dataset)
sample = [r for r in all_records if r.image_id in sample_image_ids]
assert len(sample) == len(sample_image_ids), "dataset on disk has changed since caching"

# Build only what this batch actually needs -- a pure-LLM sweep never touches CLIP, a pure-
# embedding sweep never touches the OpenAI client.
embedding_index = None
if any(isinstance(op, EmbeddingOperator) for op in OPERATORS):
    embedding_index = EmbeddingIndex.build_or_load(
        dataset.name, all_records, cache_dir=REPO_ROOT / "cache" / "clip",
    )
llm_client = None
if any(isinstance(op, GridLLMOperator) for op in OPERATORS):
    llm_client = CachingLLMClient(
        LLMClient(), llm_response_cache_path(DATASET_NAME, PREDICATE)
    )  # reads OPENAI_API_KEY; caches every response to disk

out_path = profile_cache_path(DATASET_NAME, PREDICATE)
profile_cache = json.loads(out_path.read_text()) if out_path.exists() else {}

for i, operator in enumerate(OPERATORS, start=1):
    print(f"\n[{i}/{len(OPERATORS)}] profiling {operator} ...")
    profile = profile_operator(
        operator, profiling_run_id=0, records=sample, gt_labels=gt_labels, predicate=PREDICATE,
        llm_client=llm_client, embedding_index=embedding_index,
    )
    print(f"  n_samples={profile.n_samples}  fpr={profile.fpr}  fnr={profile.fnr}")
    print(f"  cost_usd_total={profile.cost_usd_total:.5f}  time_sec_total={profile.time_sec_total:.2f}")

    profile_cache[operator_cache_key(profile.operator)] = _serialize_profile(profile)
    _save(out_path, profile_cache)  # incremental -- survives a crash/error mid-sweep

print(f"\nDone. {len(profile_cache)} operator(s) total cached at {out_path}")
if llm_client is not None:
    print(f"LLM response cache: {llm_client.hits} hit, {llm_client.misses} miss")
