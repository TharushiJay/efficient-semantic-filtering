"""Run one query through Lotus.

Two variants, both using gpt-4.1-mini as the main model:

    exact    sem_filter with no cascade. Every image is judged by gpt-4.1-mini.
    cascade  a gpt-4o-mini helper scores every image, and gpt-4.1-mini judges the
             uncertain band. --case selects the targets:

             precision   precision_target=1, recall_target=0
             recall      precision_target=0, recall_target=1
             cost        precision_target=0, recall_target=0

Those targets are floors on agreement with gpt-4.1-mini, not weights and not agreement
with the dataset labels. A target of 0 turns that constraint off.

Images are sent with detail "low", the same setting TACT and ThalamusDB use.

Usage:
    export OPENAI_API_KEY=...
    python baselines/lotus/run_filter.py --query 1 --variant exact
    python baselines/lotus/run_filter.py --dataset coco --query 1 --variant exact
    python baselines/lotus/run_filter.py --query 1 --variant cascade --case precision

--query is 1 through 9, matching docs/queries/<dataset>.md. --dataset defaults to stl10.
Each finished run also adds a row to docs/baseline-results.md. Running the same dataset,
query, and variant again replaces that row. STL-10 JSON stays in results/qN-*.json.
Other datasets write results/<dataset>/qN-*.json.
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

from baselines.queries import dataset_queries, get_query, positive_ids  # noqa: E402
from baselines.results_log import RESULTS_PATH, append_baseline, approach_name  # noqa: E402
from tact.datasets.catalog import scan_dataset  # noqa: E402
from tact.datasets.registry import DatasetRegistry  # noqa: E402
from tact.execution.scoring import score_against_ground_truth  # noqa: E402
from tact.llm.cost import compute_cost, UsageNormalized  # noqa: E402

ORACLE_MODEL = "gpt-4.1-mini"
HELPER_MODEL = "gpt-4o-mini"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

# (precision_target, recall_target). 0 turns that constraint off.
CASES = {
    "precision": (1.0, 0.0),
    "recall": (0.0, 1.0),
    "cost": (0.0, 0.0),
}
SAMPLING_PERCENTAGE = 0.1
FAILURE_PROBABILITY = 0.2
# The gpt-4.1-mini account limit is 200,000 tokens per minute. Lotus stays under a
# 180,000 cap and sends at most 16 images at once, so one burst cannot use the rest
# of that minute.
TPM_LIMIT = 180_000
MAX_BATCH_SIZE = 16


def lotus_instruction(predicate: str) -> str:
    return (
        f"Does {{image}} contain {predicate}? Evaluate the predicate carefully using "
        "visual cues, then answer."
    )


def _use_low_image_detail() -> None:
    """Send every image with detail "low", as TACT and ThalamusDB do. Lotus omits the field,
    so OpenAI falls back to "auto". Every Lotus prompt builds its image parts through
    task_instructions.context_formatter, so wrapping that one function covers the oracle and
    the cascade helper."""
    from lotus.templates import task_instructions

    original = task_instructions.context_formatter
    if getattr(original, "_low_detail", False):
        return

    def context_formatter(multimodal_data):
        text, image_inputs = original(multimodal_data)
        for part in image_inputs:
            if part.get("type") == "image_url":
                part["image_url"]["detail"] = "low"
        return text, image_inputs

    context_formatter._low_detail = True
    task_instructions.context_formatter = context_formatter


def _image_array(paths: list[str]):
    try:
        from lotus.dtype_extensions import ImageArray
    except ImportError:
        from lotus.utils import ImageArray
    return ImageArray(paths)


def _usage(lm) -> tuple[int, int]:
    stats = getattr(lm, "stats", None)
    if stats is None:
        return 0, 0
    usage = getattr(stats, "physical_usage", None)
    if usage is None:
        usage = getattr(stats, "total_usage", None)
    if usage is None:
        return 0, 0
    return int(usage.prompt_tokens), int(usage.completion_tokens)


def _reset(lm) -> None:
    reset = getattr(lm, "reset_stats", None)
    if reset is not None:
        reset()


def _priced(model: str, before: tuple[int, int], after: tuple[int, int]) -> float:
    prompt = max(0, after[0] - before[0])
    completion = max(0, after[1] - before[1])
    if prompt == 0 and completion == 0:
        return 0.0
    return compute_cost(model, UsageNormalized(prompt, completion))


def result_path(dataset_name: str, query_number: int, label: str) -> Path:
    """STL-10 keeps results/qN-*.json. Other datasets use results/<dataset>/."""
    name = f"q{query_number}-{label}.json"
    if dataset_name == "stl10":
        return RESULTS_DIR / name
    return RESULTS_DIR / dataset_name / name


def run(query_number: int, variant: str, case: str | None, dataset_name: str) -> dict:
    try:
        import lotus
        import pandas as pd
        from lotus.models import LM
    except ImportError as exc:
        raise SystemExit("Lotus is not importable. Install it with: pip install lotus-ai") from exc
    _use_low_image_detail()

    query = get_query(query_number, dataset_name)
    dataset = DatasetRegistry.load().get(dataset_name)
    records = scan_dataset(dataset)
    image_ids = [record.image_id for record in records]
    frame = pd.DataFrame({
        "image_id": image_ids,
        "image": _image_array([str(record.abs_path) for record in records]),
    })

    oracle = LM(model=ORACLE_MODEL, max_batch_size=MAX_BATCH_SIZE, tpm_limit=TPM_LIMIT, num_retries=5)
    helper = (
        LM(model=HELPER_MODEL, max_batch_size=MAX_BATCH_SIZE, tpm_limit=TPM_LIMIT, num_retries=5)
        if variant == "cascade"
        else None
    )
    if helper is None:
        lotus.settings.configure(lm=oracle)
    else:
        lotus.settings.configure(lm=oracle, helper_lm=helper)
    _reset(oracle)
    if helper is not None:
        _reset(helper)
    oracle_before = _usage(oracle)
    helper_before = _usage(helper) if helper is not None else (0, 0)

    kwargs = {
        "return_all": True,
        "suffix": "_keep",
    }
    if variant == "cascade":
        from lotus.types import CascadeArgs
        precision_target, recall_target = CASES[case]
        kwargs["cascade_args"] = CascadeArgs(
            precision_target=precision_target,
            recall_target=recall_target,
            sampling_percentage=SAMPLING_PERCENTAGE,
            failure_probability=FAILURE_PROBABILITY,
        )
        kwargs["return_stats"] = True

    started = time.perf_counter()
    result = frame.sem_filter(lotus_instruction(query.predicate), **kwargs)
    elapsed = time.perf_counter() - started
    judged = result[0] if isinstance(result, tuple) else result

    kept = judged.loc[judged["_keep"].astype(bool), "image_id"].astype(str).tolist()
    cost = _priced(ORACLE_MODEL, oracle_before, _usage(oracle))
    if helper is not None:
        cost += _priced(HELPER_MODEL, helper_before, _usage(helper))
    cost = round(cost, 8)

    positives = positive_ids(dataset, query)
    metrics = score_against_ground_truth(set(image_ids), set(kept), positives)
    label = variant if variant == "exact" else f"cascade-{case}"
    summary = {
        "baseline": "lotus",
        "dataset": dataset_name,
        "variant": label,
        "query": query.number,
        "predicate": query.predicate,
        "model": ORACLE_MODEL,
        "helper_model": HELPER_MODEL if variant == "cascade" else None,
        "precision_target": None if case is None else CASES[case][0],
        "recall_target": None if case is None else CASES[case][1],
        "n_images": len(image_ids),
        "n_kept": len(kept),
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
        "cost_usd": cost,
        "time_sec": round(elapsed, 3),
        "kept_ids": kept,
    }
    out_path = result_path(dataset_name, query.number, label)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    if variant == "cascade":
        approach = approach_name("Lotus cascade", case)
        query_label = f"{HELPER_MODEL} helper, {ORACLE_MODEL}"
    else:
        approach = approach_name("Lotus exact")
        query_label = ORACLE_MODEL
    append_baseline(
        RESULTS_PATH, query.number, query.predicate, approach, query_label,
        metrics.precision, metrics.recall, metrics.f1, cost, elapsed,
        dataset=dataset_name,
    )
    print(
        f"Q{query.number} {query.predicate} ({label}): precision={metrics.precision:.4f} "
        f"recall={metrics.recall:.4f} f1={metrics.f1:.4f} "
        f"cost=${cost:.4f} time={elapsed:.1f}s kept={len(kept)}"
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
    parser.add_argument("--variant", required=True, choices=["exact", "cascade"])
    parser.add_argument("--case", choices=sorted(CASES), help="required when --variant cascade")
    args = parser.parse_args()
    if args.variant == "cascade" and args.case is None:
        parser.error("--case is required when --variant cascade")
    if args.variant == "exact" and args.case is not None:
        parser.error("--case is only used with --variant cascade")
    run(args.query, args.variant, args.case, args.dataset)


if __name__ == "__main__":
    main()
