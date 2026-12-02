"""Run one query through ThalamusDB.

ThalamusDB filters with nlfilter over image paths stored in DuckDB. The model is
gpt-4.1-mini (baselines/thalamusdb/models.json). The package requires Python 3.12 or newer.

Usage:
    export OPENAI_API_KEY=...
    python baselines/thalamusdb/run_filter.py --query 1
    python baselines/thalamusdb/run_filter.py --dataset coco --query 1

--query is 1 through 9, matching docs/queries/<dataset>.md. --dataset defaults to stl10.
The call limits are set above the library defaults so a 1,000-image scan is not cut off
at 600 seconds or 1,000 calls. Each finished run also adds a row to docs/baseline-results.md.
Running the same dataset, query, and approach again replaces that row. STL-10 JSON stays in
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

from baselines.queries import dataset_queries, filter_question, get_query, positive_ids  # noqa: E402
from baselines.results_log import RESULTS_PATH, append_baseline  # noqa: E402
from tact.datasets.catalog import scan_dataset  # noqa: E402
from tact.datasets.registry import DatasetRegistry  # noqa: E402
from tact.execution.scoring import score_against_ground_truth  # noqa: E402
from tact.llm.cost import compute_cost, UsageNormalized  # noqa: E402

MODEL = "gpt-4.1-mini"
MODEL_CONFIG = Path(__file__).resolve().parent / "models.json"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Defaults in the installed library stop at 600 seconds and 1,000 calls. STL-10 has 1,000
# images and one call each, so those caps can return a partial set.
MAX_SECONDS = 7200
MAX_CALLS = 5000
MAX_TOKENS = 5_000_000


def sql_for(predicate: str) -> str:
    condition = filter_question(predicate).replace("'", "''")
    return (
        "SELECT image_id FROM images "
        f"WHERE nlfilter(image_path, '{condition}')"
    )


def load_image_table(db, dataset_name: str) -> list[str]:
    dataset = DatasetRegistry.load().get(dataset_name)
    records = scan_dataset(dataset)
    db.con.execute("DROP TABLE IF EXISTS images")
    db.con.execute("CREATE TABLE images (image_id VARCHAR, image_path VARCHAR)")
    db.con.executemany(
        "INSERT INTO images VALUES (?, ?)",
        [(record.image_id, str(record.abs_path)) for record in records],
    )
    return [record.image_id for record in records]


def _token_cost(counters) -> tuple[float, int, int]:
    prompt_tokens = counters.total_input_tokens()
    completion_tokens = counters.total_output_tokens()
    cost = compute_cost(MODEL, UsageNormalized(prompt_tokens, completion_tokens))
    return cost, prompt_tokens, completion_tokens


def result_path(dataset_name: str, query_number: int) -> Path:
    """STL-10 keeps results/qN.json. Other datasets use results/<dataset>/qN.json."""
    if dataset_name == "stl10":
        return RESULTS_DIR / f"q{query_number}.json"
    return RESULTS_DIR / dataset_name / f"q{query_number}.json"


def run(query_number: int, dataset_name: str) -> dict:
    try:
        from tdb.data.relational import Database
        from tdb.execution.constraints import Constraints
        from tdb.execution.engine import ExecutionEngine
        from tdb.queries.query import Query
    except ImportError as exc:
        raise SystemExit(
            "ThalamusDB is not importable. Install it with Python 3.12 or newer: "
            "pip install thalamusdb"
        ) from exc

    query = get_query(query_number, dataset_name)
    db_path = Path(__file__).resolve().parent / f"{dataset_name}.duckdb"
    db = Database(str(db_path))
    image_ids = load_image_table(db, dataset_name)
    engine = ExecutionEngine(db, dop=20, model_config_path=str(MODEL_CONFIG))
    constraints = Constraints(
        max_seconds=MAX_SECONDS, max_calls=MAX_CALLS, max_tokens=MAX_TOKENS, max_error=0,
    )
    started = time.perf_counter()
    result, counters = engine.run(Query(db, sql_for(query.predicate)), constraints)
    elapsed = time.perf_counter() - started

    kept = [] if result is None or result.empty else result["image_id"].astype(str).tolist()
    cost, prompt_tokens, completion_tokens = _token_cost(counters)
    unprocessed = counters.unprocessed_tasks

    dataset = DatasetRegistry.load().get(dataset_name)
    positives = positive_ids(dataset, query)
    metrics = score_against_ground_truth(set(image_ids), set(kept), positives)
    summary = {
        "baseline": "thalamusdb",
        "dataset": dataset_name,
        "query": query.number,
        "predicate": query.predicate,
        "model": MODEL,
        "n_images": len(image_ids),
        "n_kept": len(kept),
        "n_unprocessed": unprocessed,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
        "cost_usd": cost,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "time_sec": round(elapsed, 3),
        "kept_ids": kept,
    }
    out_path = result_path(dataset_name, query.number)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    append_baseline(
        RESULTS_PATH, query.number, query.predicate, "ThalamusDB", MODEL,
        metrics.precision, metrics.recall, metrics.f1, cost, elapsed,
        dataset=dataset_name,
    )
    print(
        f"Q{query.number} {query.predicate}: precision={metrics.precision:.4f} "
        f"recall={metrics.recall:.4f} f1={metrics.f1:.4f} "
        f"cost=${cost:.4f} time={elapsed:.1f}s kept={len(kept)} "
        f"unprocessed={unprocessed}"
    )
    print(f"Wrote {out_path}")
    print(f"Updated {RESULTS_PATH}")
    if unprocessed:
        print(
            "ThalamusDB left rows unjudged. Those images are absent from the result, "
            "so this score treats them as rejected."
        )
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
