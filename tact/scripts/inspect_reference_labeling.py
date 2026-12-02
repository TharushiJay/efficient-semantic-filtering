"""Standalone sanity check: run just the reference-model pseudo-GT labeling step for a
predicate and inspect the results, before spending on the full profiling run (embedding sweep
+ grid-LLM operators) in scripts/run_pipeline.py.

Uses the exact same dataset/predicate/sample_percent/sample_seed as run_pipeline.py so the
100-image sample here is identical to what run_profiling() would draw -- this only costs the
reference model's ~100 calls, nothing else.

Since STL-10 ships real category labels, this also checks the reference model's pseudo-labels
against the real "airplane" ground truth, so you can see how trustworthy gpt-5.6-luna's labels
are for this predicate before treating them as ground truth for every other operator's FPR/FNR.

Results (the sample's image ids + gt_labels) are cached to disk under cache/reference_labels/
so the next component -- scripts/inspect_operator_profiling.py -- can profile individual
operators against these exact labels WITHOUT re-calling the reference model (which costs
money). Re-running this script recomputes and overwrites the cache; it does not append to it.

Every individual reference-model response is additionally cached via CachingLLMClient (see
_llm_response_cache.py) under cache/llm_responses/ -- so re-running this script (e.g. after
changing SAMPLE_PERCENT and getting a partially-overlapping sample) only pays for images it
hasn't already labeled with gpt-5.6-luna, and any raw response can be retrieved later without
spending on the LLM again.

Usage:
    export OPENAI_API_KEY=...
    python scripts/inspect_reference_labeling.py
    python scripts/inspect_reference_labeling.py --dataset coco --query 1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from tact.config import REPO_ROOT

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.queries import get_query, positive_ids  # noqa: E402
from tact.datasets.catalog import scan_dataset, sample_for_profiling  # noqa: E402
from tact.datasets.registry import DatasetRegistry  # noqa: E402
from tact.llm.client import LLMClient
from tact.profiling.reference_model import run_reference_labeling

from _llm_response_cache import CachingLLMClient, llm_response_cache_path

PREDICATE = "an airplane"
DATASET_NAME = "stl10"
REFERENCE_MODEL = "gpt-5.6-luna"
SAMPLE_PERCENT = 10.0
SAMPLE_SEED = 42


def cache_path(dataset_name: str, predicate: str, reference_model: str) -> Path:
    key = hashlib.sha1(f"{predicate}::{reference_model}".encode()).hexdigest()[:12]
    return REPO_ROOT / "cache" / "reference_labels" / f"{dataset_name}_{key}.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dataset", default=DATASET_NAME, choices=DatasetRegistry.load().names(),
        help="dataset key in configs/datasets.yaml (default: stl10)",
    )
    parser.add_argument(
        "--query", type=int, choices=list(range(1, 10)),
        help="query number from docs/queries/<dataset>.md; default is the script's PREDICATE",
    )
    args = parser.parse_args()
    dataset_name = args.dataset
    if args.query is not None:
        query = get_query(args.query, dataset_name)
        predicate = query.predicate
    else:
        if dataset_name != "stl10":
            parser.error("--query is required when --dataset is not stl10")
        query = None
        predicate = PREDICATE

    dataset = DatasetRegistry.load().get(dataset_name)
    llm_client = CachingLLMClient(
        LLMClient(), llm_response_cache_path(dataset_name, predicate)
    )  # reads OPENAI_API_KEY; caches every response to disk

    all_records = scan_dataset(dataset)
    sample = sample_for_profiling(all_records, SAMPLE_PERCENT, SAMPLE_SEED)
    print(f"Sampled {len(sample)} / {len(all_records)} images (seed={SAMPLE_SEED})")

    ref_result = run_reference_labeling(llm_client, REFERENCE_MODEL, predicate, sample)

    gt_labels = ref_result.as_gt_labels()
    n_errored = len(ref_result.labels) - len(gt_labels)
    n_positive = sum(gt_labels.values())

    print(f"\nReference model : {ref_result.reference_model}")
    print(f"Total cost       : ${ref_result.total_cost_usd:.4f}")
    print(f"Total time       : {ref_result.total_time_sec:.1f}s")
    print(f"Errored calls    : {n_errored} / {len(ref_result.labels)}")
    print(f"LLM response cache: {llm_client.hits} hit, {llm_client.misses} miss")
    print(f"Labeled positive : {n_positive} / {len(gt_labels)}  (positive_ratio={n_positive / len(gt_labels):.4f})")

    # Per-image detail -- flag errors first, then show a few labeled examples.
    print("\nErrored images:")
    for label in ref_result.labels:
        if label.error is not None:
            print(f"  {label.image_id}: {label.error}")

    print("\nSample of labeled images:")
    for label in ref_result.labels[:15]:
        status = "ERROR" if label.error else ("POSITIVE" if label.contains_predicate else "negative")
        print(f"  {label.image_id:30s} {status:10s} cost=${label.cost_usd:.5f}  {label.response_text}")

    # Compare the reference labels with this query's real positives.
    if dataset.ground_truth_path is not None:
        if query is not None:
            real_positive_ids = positive_ids(dataset, query)
            gt_name = query.ground_truth_column or "positive categories"
        else:
            from tact.datasets.ground_truth import load_categories, resolve_positive_ids
            real_positive_ids = resolve_positive_ids(load_categories(dataset), {"airplane"})
            gt_name = "category == 'airplane'"

        tp = fp = fn = tn = 0
        for image_id, predicted in gt_labels.items():
            actual = image_id in real_positive_ids
            tp += predicted and actual
            fp += predicted and not actual
            fn += (not predicted) and actual
            tn += (not predicted) and not actual

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        print(f"\nAgainst real ground truth ({gt_name}):")
        print(f"  TP={tp}  FP={fp}  FN={fn}  TN={tn}")
        print(f"  precision={precision:.4f}  recall={recall:.4f}")
        print(f"  Real positives in sample: {sum(1 for r in sample if r.image_id in real_positive_ids)}")

    # --- Cache sample + gt_labels for the next component (inspect_operator_profiling.py) ----
    out_path = cache_path(dataset_name, predicate, REFERENCE_MODEL)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "dataset": dataset_name,
        "predicate": predicate,
        "reference_model": REFERENCE_MODEL,
        "sample_percent": SAMPLE_PERCENT,
        "sample_seed": SAMPLE_SEED,
        "sample_image_ids": [r.image_id for r in sample],  # full sample, including errored images
        "gt_labels": gt_labels,  # only non-errored labels -- same as ProfilingResult.gt_labels
        "total_cost_usd": ref_result.total_cost_usd,
        "total_time_sec": ref_result.total_time_sec,
    }, indent=2))
    print(f"\nCached sample + gt_labels to {out_path}")


if __name__ == "__main__":
    main()
