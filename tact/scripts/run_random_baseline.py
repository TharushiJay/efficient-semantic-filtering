"""Ablation Experiment 1: random schedule baseline (R-Uniform).

For each query of a dataset, draws K schedules uniformly at random (seeded, without
replacement) from the same candidate space the optimizer ranks, and executes them with the
normal engine on the images outside the profiling sample. Only the selection step differs from
TACT: profiling run, operators, embedding cutoffs, execution, and result assembly are the same.

Paper: Section 9; see README.md, "Reproducing the paper".

Usage:
    python scripts/run_random_baseline.py --dataset coco --k 10 --dry-run   # draws + estimates only
    python scripts/run_random_baseline.py --dataset coco --k 10             # execute (LLM calls)

The draws are written to <out>/draws.csv before anything is executed. A draw that matches a
schedule already executed for the same profiling run (e.g. TACT's own selection) reuses that
run instead of executing again. LLM calls are fresh by default (no response cache reuse), so the
recorded costs are money actually spent.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import sys
import time
from pathlib import Path

from tact.config import REPO_ROOT

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.queries import dataset_queries, positive_ids  # noqa: E402
from tact.datasets.catalog import scan_dataset  # noqa: E402
from tact.datasets.registry import DatasetRegistry  # noqa: E402
from tact.embeddings.index import EmbeddingIndex  # noqa: E402
from tact.llm.client import LLMClient  # noqa: E402
from tact.operators.types import operator_cache_key  # noqa: E402
from tact.optimizer.candidates import generate_candidate_pairs  # noqa: E402
from tact.optimizer.estimator import estimate_pair  # noqa: E402
from tact.optimizer.ranking import RankedScheduleEstimate  # noqa: E402
from tact.persistence import db, repository  # noqa: E402
from tact.pipeline import _profile_lookup, load_profiling_result, run_execution  # noqa: E402
from tact.results_log import schedule_label  # noqa: E402

from _llm_response_cache import CachingLLMClient, llm_response_cache_path  # noqa: E402

DEFAULT_OUT = REPO_ROOT / "experiments" / "ablations" / "random_baseline"
SEED_BASE = 1000
FIELDS = [
    "dataset", "query", "predicate", "profiling_run_id", "seed", "draw_idx", "schedule_key",
    "schedule_label", "est_precision", "est_recall", "est_cost_usd_900",
    "execution_run_id", "reused", "precision", "recall", "f1", "cost_usd", "elapsed_sec",
]


def profiling_run_for(conn, dataset: str, predicate: str) -> int:
    rows = conn.execute(
        "SELECT id FROM profiling_runs WHERE dataset = ? AND predicate = ? ORDER BY id",
        (dataset, predicate),
    ).fetchall()
    if len(rows) != 1:
        raise RuntimeError(f"Expected exactly one profiling run for {dataset}/{predicate!r}, got {len(rows)}")
    return rows[0]["id"]


def candidate_estimates(conn, profiling_run_id: int, profiling_result, n_images: int):
    """The optimizer's candidate set and estimates, rebuilt exactly as run_optimization does,
    without writing to the database. Checked against the stored schedule_estimates."""
    profiles = profiling_result.profiles
    lookup = _profile_lookup(profiles)
    estimates = []
    for schedule in generate_candidate_pairs(profiles):
        a = lookup[operator_cache_key(schedule.op_a)]
        b = lookup[operator_cache_key(schedule.op_b)] if schedule.op_b is not None else None
        estimates.append(estimate_pair(
            a, b, schedule.mode, n_images, profiling_result.positive_ratio, len(profiling_result.sample)
        ))
    stored = {
        r["schedule_key"]: r["total_cost_usd"]
        for r in conn.execute(
            "SELECT schedule_key, total_cost_usd FROM schedule_estimates WHERE profiling_run_id = ?",
            (profiling_run_id,),
        )
    }
    keys = {e.schedule.cache_key() for e in estimates}
    if keys != set(stored):
        raise RuntimeError(f"Run {profiling_run_id}: rebuilt candidates differ from stored schedule_estimates")
    for e in estimates:
        if not math.isclose(e.total_cost_usd, stored[e.schedule.cache_key()], rel_tol=1e-9, abs_tol=1e-12):
            raise RuntimeError(f"Run {profiling_run_id}: estimate mismatch for {e.schedule.cache_key()}")
    return sorted(estimates, key=lambda e: e.schedule.cache_key())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default="coco")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--queries", type=int, nargs="*", help="query numbers (default: all)")
    parser.add_argument("--dry-run", action="store_true", help="write draws.csv, execute nothing")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    dataset = DatasetRegistry.load().get(args.dataset)
    all_records = scan_dataset(dataset)
    n_remaining_scale = None
    conn = db.init(REPO_ROOT / "tact.db")
    args.out.mkdir(parents=True, exist_ok=True)
    draws_path = args.out / "draws.csv"

    queries = [q for q in dataset_queries(args.dataset) if not args.queries or q.number in args.queries]

    # --- Draw (and record) everything first --------------------------------------------------
    plan = []
    for query in queries:
        run_id = profiling_run_for(conn, args.dataset, query.predicate)
        profiling_result = load_profiling_result(conn, dataset, run_id)
        estimates = candidate_estimates(conn, run_id, profiling_result, len(all_records))
        n_remaining_scale = (len(all_records) - len(profiling_result.sample)) / len(all_records)
        seed = SEED_BASE + query.number
        drawn = random.Random(seed).sample(estimates, args.k)
        plan.append((query, run_id, profiling_result, seed, drawn, len(estimates)))

    rows = []
    for query, run_id, _, seed, drawn, n_cand in plan:
        for idx, est in enumerate(drawn):
            rows.append({
                "dataset": args.dataset, "query": query.number, "predicate": query.predicate,
                "profiling_run_id": run_id, "seed": seed, "draw_idx": idx,
                "schedule_key": est.schedule.cache_key(), "schedule_label": schedule_label(est.schedule),
                "est_precision": est.precision, "est_recall": est.recall,
                "est_cost_usd_900": est.total_cost_usd * n_remaining_scale,
            })
        print(f"Q{query.number} {query.predicate!r}: run {run_id}, {n_cand} candidates, seed {seed}")

    if not draws_path.exists() or args.dry_run:
        with open(draws_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    else:
        # Executing after a dry run: the draws on disk must be the ones being executed.
        with open(draws_path) as f:
            on_disk = [(int(r["query"]), int(r["draw_idx"]), r["schedule_key"]) for r in csv.DictReader(f)]
        planned = [(r["query"], r["draw_idx"], r["schedule_key"]) for r in rows]
        if not set(planned) <= set(on_disk):
            raise RuntimeError("draws.csv on disk does not contain these draws; refusing to execute")

    total_est = sum(r["est_cost_usd_900"] for r in rows)
    print(f"\n{len(rows)} draws; total estimated execution cost ${total_est:.2f} (900 images each)")
    if args.dry_run:
        print(f"Dry run: wrote {draws_path}; nothing executed.")
        return

    # --- Execute -------------------------------------------------------------------------------
    embedding_index = EmbeddingIndex.build_or_load(dataset.name, all_records, cache_dir=REPO_ROOT / "cache" / "clip")
    results_path = args.out / f"results_{args.dataset}.csv"
    done = set()
    if results_path.exists():
        with open(results_path) as f:
            done = {(int(r["query"]), int(r["draw_idx"])) for r in csv.DictReader(f)}
    new_file = not results_path.exists()
    out_f = open(results_path, "a", newline="")
    writer = csv.DictWriter(out_f, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()

    row_iter = iter(rows)
    for query, run_id, profiling_result, seed, drawn, _ in plan:
        real_positive_ids = positive_ids(dataset, query)
        llm = CachingLLMClient(LLMClient(), llm_response_cache_path(args.dataset, query.predicate), use_cached=False)
        for idx, est in enumerate(drawn):
            row = next(row_iter)
            if (query.number, idx) in done:
                continue
            key = est.schedule.cache_key()
            existing = repository.find_execution_run(conn, args.dataset, query.predicate, run_id, key)
            t0 = time.perf_counter()
            if existing is not None:
                exec_id, reused = existing["id"], True
            else:
                result = run_execution(
                    conn, dataset, predicate=query.predicate, profiling_run_id=run_id,
                    ranked_estimate=RankedScheduleEstimate(est, math.nan, math.nan, math.nan, math.nan),
                    profiles=profiling_result.profiles, profiling_result=profiling_result,
                    real_positive_ids=real_positive_ids, llm_client=llm, embedding_index=embedding_index,
                )
                exec_id, reused = result.run_id, False
            rec = conn.execute("SELECT * FROM execution_runs WHERE id = ?", (exec_id,)).fetchone()
            row.update({
                "execution_run_id": exec_id, "reused": int(reused),
                "precision": rec["precision"], "recall": rec["recall"], "f1": rec["f1"],
                "cost_usd": rec["total_cost_usd"], "elapsed_sec": rec["elapsed_sec"],
            })
            writer.writerow(row)
            out_f.flush()
            print(f"Q{query.number} draw {idx}: {row['schedule_label']:60s} "
                  f"P={rec['precision']:.3f} R={rec['recall']:.3f} F1={rec['f1']:.3f} "
                  f"${rec['total_cost_usd']:.4f} {'(reused)' if reused else f'{time.perf_counter() - t0:.0f}s'}")
    out_f.close()
    print(f"\nWrote {results_path}")


if __name__ == "__main__":
    main()
