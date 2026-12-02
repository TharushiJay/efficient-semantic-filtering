"""Run one query through the proxy baseline.

A 10% sample (seed 42) is labeled by gpt-4.1-mini. Logistic regression on the cached CLIP
image vectors learns those labels. The classifier judges the other images only when its F1
on the sample is at least 0.9. Otherwise gpt-4.1-mini labels the rest. Dataset labels are
used only to score the result.

Usage:
    export OPENAI_API_KEY=...
    python baselines/proxy/run_filter.py --query 1
    python baselines/proxy/run_filter.py --dataset coco --query 1

--query is 1 through 9, matching docs/queries/<dataset>.md. --dataset defaults to stl10.
Each finished run writes a JSON summary and one row in docs/baseline-results.md.
Running the same dataset and query again replaces that row. STL-10 JSON stays in
results/qN.json. Other datasets write results/<dataset>/qN.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from _llm_response_cache import CachingLLMClient, llm_response_cache_path  # noqa: E402
from baselines.proxy.model import F1_FLOOR, fit_proxy, predict_positive  # noqa: E402
from baselines.queries import dataset_queries, filter_question, get_query, positive_ids  # noqa: E402
from baselines.results_log import RESULTS_PATH, append_baseline  # noqa: E402
from tact.config import LLM_MAX_WORKERS, REPO_ROOT as TACT_ROOT  # noqa: E402
from tact.datasets.catalog import sample_for_profiling, scan_dataset  # noqa: E402
from tact.datasets.registry import DatasetRegistry  # noqa: E402
from tact.embeddings.index import EmbeddingIndex  # noqa: E402
from tact.execution.scoring import score_against_ground_truth  # noqa: E402
from tact.llm.client import LLMClient  # noqa: E402
from tact.llm.prompts import SCHEMA_SINGLE  # noqa: E402

LABEL_MODEL = "gpt-4.1-mini"
CLIP_MODEL = "ViT-B-32-quickgelu"
PRETRAINED = "openai"
APPROACH = "Proxy"
SAMPLE_PERCENT = 10.0
SAMPLE_SEED = 42
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def result_path(dataset_name: str, query_number: int) -> Path:
    """STL-10 keeps results/qN.json. Other datasets use results/<dataset>/qN.json."""
    name = f"q{query_number}.json"
    if dataset_name == "stl10":
        return RESULTS_DIR / name
    return RESULTS_DIR / dataset_name / name


def _rows(index: EmbeddingIndex, image_ids: list[str]) -> np.ndarray:
    position = {image_id: i for i, image_id in enumerate(index.image_ids)}
    chosen = [position[image_id] for image_id in image_ids]
    return index.features[chosen].detach().cpu().numpy().astype(np.float64)


def label_records(client, predicate: str, records) -> tuple[dict[str, bool], float, int]:
    """Yes/no from gpt-4.1-mini. A failed call is omitted, not treated as no."""
    prompt = filter_question(predicate)

    def one(record):
        with Image.open(record.abs_path) as image:
            result = client.complete_with_image(LABEL_MODEL, image, prompt, SCHEMA_SINGLE)
        answer = None if result.parsed is None else bool(result.parsed.get("contains_target"))
        return record.image_id, answer, result.cost_usd or 0.0, result.error

    with ThreadPoolExecutor(max_workers=LLM_MAX_WORKERS) as executor:
        labeled = list(executor.map(one, records))
    answers = {image_id: answer for image_id, answer, _, _ in labeled if answer is not None}
    cost = sum(cost for _, _, cost, _ in labeled)
    failures = sum(1 for _, answer, _, _ in labeled if answer is None)
    return answers, cost, failures


def run(query_number: int, dataset_name: str, index: EmbeddingIndex | None = None, records=None) -> dict:
    query = get_query(query_number, dataset_name)
    dataset = DatasetRegistry.load().get(dataset_name)
    if records is None:
        records = scan_dataset(dataset)
    if index is None:
        index = EmbeddingIndex.build_or_load(
            dataset.name, records, cache_dir=TACT_ROOT / "cache" / "clip",
            clip_model=CLIP_MODEL, pretrained=PRETRAINED,
        )
    image_ids = [record.image_id for record in records]
    sample = sample_for_profiling(records, SAMPLE_PERCENT, SAMPLE_SEED)
    sample_ids = {record.image_id for record in sample}
    rest = [record for record in records if record.image_id not in sample_ids]

    client = CachingLLMClient(
        LLMClient(), llm_response_cache_path(dataset_name, query.predicate),
    )
    started = time.perf_counter()
    sample_answers, cost, sample_failures = label_records(client, query.predicate, sample)
    labeled_ids = [image_id for image_id in image_ids if image_id in sample_answers]
    if labeled_ids:
        fit = fit_proxy(
            _rows(index, labeled_ids),
            np.array([1 if sample_answers[image_id] else 0 for image_id in labeled_ids], dtype=int),
        )
    else:
        fit = fit_proxy(np.zeros((0, 1)), np.zeros((0,), dtype=int))
    answers = dict(sample_answers)
    if fit.accepted and rest:
        rest_ids = [record.image_id for record in rest]
        predicted = predict_positive(fit, _rows(index, rest_ids))
        answers.update({image_id: bool(yes) for image_id, yes in zip(rest_ids, predicted)})
    else:
        rest_answers, rest_cost, _ = label_records(client, query.predicate, rest)
        cost += rest_cost
        answers.update(rest_answers)
    elapsed = time.perf_counter() - started

    kept = [image_id for image_id in image_ids if answers.get(image_id) is True]
    positives = positive_ids(dataset, query)
    metrics = score_against_ground_truth(set(answers), set(kept), positives)
    summary = {
        "baseline": "proxy",
        "dataset": dataset_name,
        "query": query.number,
        "predicate": query.predicate,
        "label_model": LABEL_MODEL,
        "embedding_model": CLIP_MODEL,
        "classifier": "logistic_regression",
        "sample_percent": 10,
        "sample_seed": SAMPLE_SEED,
        "n_labeled": len(sample),
        "n_positive_labels": fit.n_positive_labels,
        "n_negative_labels": fit.n_negative_labels,
        "skipped_fit": fit.skipped_fit,
        "insample_f1": fit.insample_f1,
        "f1_floor": F1_FLOOR,
        "accepted": fit.accepted,
        "n_images": len(image_ids),
        "n_kept": len(kept),
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
        "cost_usd": round(cost, 8),
        "time_sec": round(elapsed, 3),
        "kept_ids": kept,
    }
    out_path = result_path(dataset_name, query.number)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    append_baseline(
        RESULTS_PATH, query.number, query.predicate, APPROACH, LABEL_MODEL,
        metrics.precision, metrics.recall, metrics.f1, cost, elapsed,
        dataset=dataset_name,
    )
    gate = "accepted" if fit.accepted else "fallback"
    insample = "none" if fit.insample_f1 is None else f"{fit.insample_f1:.4f}"
    print(
        f"{dataset_name} Q{query.number} {query.predicate}: {gate} "
        f"insample_f1={insample} labels={fit.n_positive_labels}/{fit.n_negative_labels} "
        f"precision={metrics.precision:.4f} recall={metrics.recall:.4f} f1={metrics.f1:.4f} "
        f"kept={len(kept)} cost=${cost:.4f} time={elapsed:.3f}s "
        f"cache_hits={client.hits} misses={client.misses} sample_failures={sample_failures}"
    )
    print(f"Wrote {out_path}")
    print(f"Updated {RESULTS_PATH}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dataset", default="stl10", choices=DatasetRegistry.load().names(),
        help="dataset key in configs/datasets.yaml (default: stl10)",
    )
    parser.add_argument(
        "--query", type=int, required=True, choices=[query.number for query in dataset_queries("stl10")],
        help="query number from docs/queries/<dataset>.md",
    )
    args = parser.parse_args()
    run(args.query, args.dataset)


if __name__ == "__main__":
    main()
