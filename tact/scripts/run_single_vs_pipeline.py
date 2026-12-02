"""Ablation Experiment 2: best single operator vs. pipeline.

For every query and weight setting, re-ranks the stored candidate estimates twice: over all
450 candidates (TACT's selection) and over the 25 single operators only (one operator, invoked
once; min-max normalization over that restricted set). Executes each best single operator on the
images outside the profiling sample with the normal engine, reusing an existing execution when
the same schedule already ran. TACT's own selections were executed earlier and are read from
tact.db.

Paper: Section 9; see README.md, "Reproducing the paper".

Usage:
    python scripts/run_single_vs_pipeline.py --dry-run     # selections + estimated cost only
    python scripts/run_single_vs_pipeline.py               # execute (LLM calls)
"""
from __future__ import annotations

import argparse
import csv
import math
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
from tact.operators.types import GridLLMOperator  # noqa: E402
from tact.optimizer.ranking import RankedScheduleEstimate, Weights, rank_schedules  # noqa: E402
from tact.persistence import db, repository  # noqa: E402
from tact.pipeline import load_profiling_result, run_execution  # noqa: E402
from tact.results_log import schedule_label  # noqa: E402

from _llm_response_cache import CachingLLMClient, llm_response_cache_path  # noqa: E402
from run_random_baseline import candidate_estimates, profiling_run_for  # noqa: E402

DEFAULT_OUT = REPO_ROOT / "experiments" / "ablations" / "single_vs_pipeline"
DATASETS = ["stl10", "coco", "fsc147"]
WEIGHTS = {"P": (1.0, 0.0, 0.0), "R": (0.0, 1.0, 0.0), "C": (0.0, 0.0, 1.0), "B": (0.5, 0.5, 0.2)}
FIELDS = [
    "dataset", "query", "predicate", "profiling_run_id", "weights",
    "tact_key", "tact_label", "tact_type", "is_pipeline", "ranker_agrees",
    "tact_run_id", "tact_precision", "tact_recall", "tact_f1", "tact_cost",
    "single_key", "single_label", "single_est_cost_900", "single_run_id", "single_reused",
    "single_precision", "single_recall", "single_f1", "single_cost", "cost_max_900",
]


def schedule_type(schedule) -> str:
    if schedule.op_b is not None:
        llm = sum(isinstance(op, GridLLMOperator) for op in (schedule.op_a, schedule.op_b))
        return f"{'LLM-LLM' if llm == 2 else 'Emb-LLM'} pair ({schedule.mode})"
    op = schedule.op_a
    kind = "LLM" if isinstance(op, GridLLMOperator) else "embedding"
    if op.repeats > 1:
        mode = op.repeat_mode if isinstance(op, GridLLMOperator) else "OR"
        return f"Repeated {kind} ({mode})"
    return f"Single {kind}"


def is_single(schedule) -> bool:
    return schedule.op_b is None and schedule.op_a.repeats == 1


def stored_selection(conn, run_id: int, w) -> str:
    return conn.execute(
        """SELECT e.schedule_key FROM schedule_rankings r
           JOIN schedule_estimates e ON e.id = r.schedule_estimate_id
           WHERE r.profiling_run_id = ? AND weight_precision = ? AND weight_recall = ? AND weight_cost = ?""",
        (run_id, *w),
    ).fetchone()[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    conn = db.init(REPO_ROOT / "tact.db")

    rows, total_est, to_run = [], 0.0, set()
    contexts = {}
    for ds_name in args.datasets:
        dataset = DatasetRegistry.load().get(ds_name)
        all_records = scan_dataset(dataset)
        for query in dataset_queries(ds_name):
            run_id = profiling_run_for(conn, ds_name, query.predicate)
            prof = load_profiling_result(conn, dataset, run_id)
            estimates = candidate_estimates(conn, run_id, prof, len(all_records))  # sorted by key
            scale = (len(all_records) - len(prof.sample)) / len(all_records)
            cost_max = max(e.total_cost_usd for e in estimates) * scale
            singles = [e for e in estimates if is_single(e.schedule)]
            assert len(singles) == 25, (ds_name, query.number, len(singles))
            contexts[(ds_name, query.number)] = (dataset, all_records, query, run_id, prof)
            for wname, w in WEIGHTS.items():
                tact_key = stored_selection(conn, run_id, w)
                tact_est = next(e for e in estimates if e.schedule.cache_key() == tact_key)
                ranked_all = rank_schedules(estimates, Weights(*w))
                best_single = rank_schedules(singles, Weights(*w))[0]
                s_key = best_single.estimate.schedule.cache_key()
                existing = repository.find_execution_run(conn, ds_name, query.predicate, run_id, s_key)
                if existing is None and (ds_name, query.number, s_key) not in to_run:
                    to_run.add((ds_name, query.number, s_key))
                    total_est += best_single.estimate.total_cost_usd * scale
                rows.append({
                    "dataset": ds_name, "query": query.number, "predicate": query.predicate,
                    "profiling_run_id": run_id, "weights": wname,
                    "tact_key": tact_key, "tact_label": schedule_label(tact_est.schedule),
                    "tact_type": schedule_type(tact_est.schedule),
                    "is_pipeline": int(not is_single(tact_est.schedule)),
                    "ranker_agrees": int(ranked_all[0].estimate.schedule.cache_key() == tact_key),
                    "single_key": s_key, "single_label": schedule_label(best_single.estimate.schedule),
                    "single_est_cost_900": best_single.estimate.total_cost_usd * scale,
                    "cost_max_900": cost_max,
                    "_single": best_single,
                })
        print(f"{ds_name}: ranked {len(dataset_queries(ds_name))} queries")

    n_pipe = sum(r["is_pipeline"] for r in rows)
    print(f"\n{len(rows)} selections, {n_pipe} pipelines ({n_pipe / len(rows):.0%}); "
          f"ranker agrees with stored selection on {sum(r['ranker_agrees'] for r in rows)}/{len(rows)}")
    print(f"{len(to_run)} distinct single-operator schedules to execute, estimated ${total_est:.2f}")
    for ds, q, key in sorted(to_run):
        r = next(x for x in rows if (x["dataset"], x["query"], x["single_key"]) == (ds, q, key))
        print(f"  {ds} Q{q}: {r['single_label']}  est ${r['single_est_cost_900']:.3f}")
    if args.dry_run:
        return

    # --- Execute the single operators that have not run yet, then fill in measured metrics ----
    indexes = {}
    for ds, q, key in sorted(to_run):
        dataset, all_records, query, run_id, prof = contexts[(ds, q)]
        if repository.find_execution_run(conn, ds, query.predicate, run_id, key) is not None:
            continue
        if ds not in indexes:
            indexes[ds] = EmbeddingIndex.build_or_load(ds, all_records, cache_dir=REPO_ROOT / "cache" / "clip")
        r = next(x for x in rows if (x["dataset"], x["query"], x["single_key"]) == (ds, q, key))
        single = r["_single"]
        t0 = time.perf_counter()
        result = run_execution(
            conn, dataset, predicate=query.predicate, profiling_run_id=run_id,
            ranked_estimate=RankedScheduleEstimate(single.estimate, math.nan, math.nan, math.nan, math.nan),
            profiles=prof.profiles, profiling_result=prof,
            real_positive_ids=positive_ids(dataset, query),
            llm_client=CachingLLMClient(LLMClient(), llm_response_cache_path(ds, query.predicate), use_cached=False),
            embedding_index=indexes[ds],
        )
        m = result.metrics
        print(f"{ds} Q{q}: {r['single_label']:30s} P={m.precision:.3f} R={m.recall:.3f} F1={m.f1:.3f} "
              f"${result.total_cost_usd:.4f} {time.perf_counter() - t0:.0f}s")

    for r in rows:
        r.pop("_single")
        for side, key in (("tact", r["tact_key"]), ("single", r["single_key"])):
            rec = repository.find_execution_run(conn, r["dataset"], r["predicate"], r["profiling_run_id"], key)
            r[f"{side}_run_id"] = rec["id"]
            r[f"{side}_precision"], r[f"{side}_recall"], r[f"{side}_f1"] = rec["precision"], rec["recall"], rec["f1"]
            r[f"{side}_cost"] = rec["total_cost_usd"]
        r["single_reused"] = int((r["dataset"], r["query"], r["single_key"]) not in to_run)

    path = args.out / "selections.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
