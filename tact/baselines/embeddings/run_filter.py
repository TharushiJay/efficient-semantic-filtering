"""Run one query through the embeddings oracle.

Images are ranked by CLIP cosine similarity to the predicate text, using the same
ViT-B-32-quickgelu index as TACT. Ground-truth labels choose the shortest prefix of
that ranking with the best F1. No language-model call is made.

Usage:
    python baselines/embeddings/run_filter.py --query 1
    python baselines/embeddings/run_filter.py --dataset coco --query 1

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
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from baselines.embeddings.oracle import select_prefix  # noqa: E402
from baselines.queries import dataset_queries, get_query, positive_ids  # noqa: E402
from baselines.results_log import RESULTS_PATH, append_baseline  # noqa: E402
from tact.config import REPO_ROOT as TACT_ROOT  # noqa: E402
from tact.datasets.catalog import scan_dataset  # noqa: E402
from tact.datasets.registry import DatasetRegistry  # noqa: E402
from tact.embeddings.index import EmbeddingIndex  # noqa: E402
from tact.execution.scoring import score_against_ground_truth  # noqa: E402

CLIP_MODEL = "ViT-B-32-quickgelu"
PRETRAINED = "openai"
APPROACH = "Embeddings oracle"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def result_path(dataset_name: str, query_number: int) -> Path:
    """STL-10 keeps results/qN.json. Other datasets use results/<dataset>/qN.json."""
    name = f"q{query_number}.json"
    if dataset_name == "stl10":
        return RESULTS_DIR / name
    return RESULTS_DIR / dataset_name / name


def rank_images(scores: dict[str, float]) -> list[str]:
    """Highest cosine similarity first. Equal scores break by image id."""
    return sorted(scores, key=lambda image_id: (-scores[image_id], image_id))


def run(query_number: int, dataset_name: str) -> dict:
    query = get_query(query_number, dataset_name)
    dataset = DatasetRegistry.load().get(dataset_name)
    records = scan_dataset(dataset)
    image_ids = [record.image_id for record in records]
    positives = positive_ids(dataset, query)

    index = EmbeddingIndex.build_or_load(
        dataset.name, records, cache_dir=TACT_ROOT / "cache" / "clip",
        clip_model=CLIP_MODEL, pretrained=PRETRAINED,
    )
    started = time.perf_counter()
    scores = index.score(query.predicate)
    ranked = rank_images(scores)
    kept, _ = select_prefix(ranked, positives)
    elapsed = time.perf_counter() - started

    metrics = score_against_ground_truth(set(image_ids), set(kept), positives)
    cutoff = scores[kept[-1]] if kept else None
    summary = {
        "baseline": "embeddings",
        "dataset": dataset_name,
        "query": query.number,
        "predicate": query.predicate,
        "model": CLIP_MODEL,
        "n_images": len(image_ids),
        "n_kept": len(kept),
        "prefix_length": len(kept),
        "cutoff_score": cutoff,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
        "cost_usd": 0.0,
        "time_sec": round(elapsed, 3),
        "kept_ids": kept,
    }
    out_path = result_path(dataset_name, query.number)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    append_baseline(
        RESULTS_PATH, query.number, query.predicate, APPROACH, CLIP_MODEL,
        metrics.precision, metrics.recall, metrics.f1, 0.0, elapsed,
        dataset=dataset_name,
    )
    cutoff_text = "none" if cutoff is None else f"{cutoff:.4f}"
    print(
        f"{dataset_name} Q{query.number} {query.predicate}: precision={metrics.precision:.4f} "
        f"recall={metrics.recall:.4f} f1={metrics.f1:.4f} "
        f"kept={len(kept)} cutoff={cutoff_text} time={elapsed:.3f}s"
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
