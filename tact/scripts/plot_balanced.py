"""Compare TACT at one mixed weight setting against ThalamusDB and Lotus exact.

Reads docs/run-results.md and docs/baseline-results.md, the same files as
plot_comparison.py, and covers queries 1, 4, and 7 on STL-10, COCO, and FSC147. TACT's
execution row for the weight setting is matched by its approach label (`precision = 0.5,
recall = 0.5, cost = 0.2` by default). Its cost and time are reported twice: execution
alone, and execution plus that predicate's profiling row, since profiling is part of what
TACT spent to choose the schedule. The baselines have no profiling stage, so their total
equals their run.

The figure has the same layout as q1-q4-q7-tradeoff.png: one block per dataset, with
precision, recall, and F1 placed against cost (top row) and wall-clock time (bottom row).
A point toward the upper left is better. TACT's execution run is a filled marker; the
hollow marker joined to it adds profiling cost and time. A query whose TACT run is missing
has no TACT marker and is marked "not run" in the table.

    python scripts/plot_balanced.py
    python scripts/plot_balanced.py --weights 0.5 0.5 0.2
    python scripts/plot_balanced.py --out docs/figures/balanced-q1-q4-q7.png

The same command writes the table next to the figure, with a .md suffix.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import plot_comparison as results
import plot_tradeoff as tradeoff

REPO_ROOT = results.REPO_ROOT
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from tact.optimizer.ranking import Weights  # noqa: E402
from tact.results_log import approach_label  # noqa: E402

DEFAULT_OUT = REPO_ROOT / "docs" / "figures" / "balanced-q1-q4-q7.png"
DEFAULT_WEIGHTS = (0.5, 0.5, 0.2)
DATASETS = ("stl10", "coco", "fsc147")


@dataclass(frozen=True)
class Comparison:
    """One query's three systems. `tact` and `profiling` are None when that run is missing."""
    number: int
    predicate: str
    thalamus: results.ResultRow | None
    lotus: results.ResultRow | None
    tact: results.ResultRow | None
    profiling: results.ResultRow | None

    def total_cost(self) -> float | None:
        if self.tact is None or self.tact.cost is None:
            return None
        profiling = self.profiling.cost if self.profiling and self.profiling.cost else 0.0
        return self.tact.cost + profiling

    def total_time(self) -> float | None:
        if self.tact is None or self.tact.time_sec is None:
            return None
        profiling = self.profiling.time_sec if self.profiling and self.profiling.time_sec else 0.0
        return self.tact.time_sec + profiling


def _find(rows, dataset: str, predicate: str, source: str, approach: str, *, prefix: bool):
    match = None
    for row in rows:
        if row.dataset != dataset or row.source != source or row.predicate != predicate:
            continue
        if (row.approach.startswith(approach) if prefix else row.approach == approach):
            match = row  # a later row replaces an earlier one, as in plot_comparison
    return match


def comparisons(rows, dataset: str, weights: Weights) -> list[Comparison]:
    label = approach_label(weights)
    out = []
    for number, predicate in results.queries_by_number(dataset=dataset):
        out.append(Comparison(
            number=number,
            predicate=predicate,
            thalamus=_find(rows, dataset, predicate, "baseline", "ThalamusDB", prefix=True),
            lotus=_find(rows, dataset, predicate, "baseline", "Lotus exact", prefix=True),
            tact=_find(rows, dataset, predicate, "tact", label, prefix=False),
            profiling=_find(rows, dataset, predicate, "tact", "Profiling", prefix=False),
        ))
    return out


def _best(values: list[float | None], *, highest: bool) -> float | None:
    present = [v for v in values if v is not None]
    if not present:
        return None
    return max(present) if highest else min(present)


def _bold_if(text: str, value: float | None, best: float | None) -> str:
    if text and value is not None and best is not None and round(value, 4) == round(best, 4):
        return f"**{text}**"
    return text


def table(rows, weights: Weights) -> str:
    label = approach_label(weights)
    lines = [
        f"TACT rows are the execution run with weights `{label}`. **Cost** and **Time** are "
        "that run alone. **Total cost** and **Total time** add the predicate's profiling "
        "stage, which TACT pays to choose the schedule. ThalamusDB and Lotus exact have no "
        "profiling stage, so their totals equal their run. Bold marks the best F1 and the "
        "lowest total cost for each query.",
        "",
        "STL-10 Q1 profiling time is summed call latency, because wall-clock time was not "
        "stored for that run. Every other time is wall-clock seconds.",
        "",
    ]
    header = (
        "| Query | ID | Approach | Plan | Precision | Recall | F1 | Cost ($) | Total cost ($) "
        "| Time (s) | Total time (s) |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    )
    for dataset in DATASETS:
        lines += [f"## {results.DATASET_TITLES[dataset]}", "", *header]
        for c in comparisons(rows, dataset, weights):
            entries = [
                ("ThalamusDB", c.thalamus, c.thalamus.cost if c.thalamus else None,
                 c.thalamus.time_sec if c.thalamus else None),
                ("Lotus exact", c.lotus, c.lotus.cost if c.lotus else None,
                 c.lotus.time_sec if c.lotus else None),
                ("TACT", c.tact, c.total_cost(), c.total_time()),
            ]
            best_f1 = _best([r.f1 if r else None for _, r, _, _ in entries], highest=True)
            best_cost = _best([total for _, _, total, _ in entries], highest=False)
            for name, row, total_cost, total_time in entries:
                predicate = c.predicate.replace("|", "/")
                if row is None:
                    lines.append(f"| Q{c.number} | {predicate} | {name} | not run |  |  |  |  |  |  |  |")
                    continue
                approach = f"TACT, {label}" if name == "TACT" else name
                lines.append("| " + " | ".join([
                    f"Q{c.number}",
                    predicate,
                    approach,
                    row.detail.replace("|", "/"),
                    results._metric(row.precision),
                    results._metric(row.recall),
                    _bold_if(results._metric(row.f1), row.f1, best_f1),
                    results._money(row.cost),
                    _bold_if(results._money(total_cost), total_cost, best_cost),
                    results._seconds(row.time_sec),
                    results._seconds(total_time) if total_time is not None else "",
                ]) + " |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def balanced_points(rows, weights: Weights, dataset: str):
    """Panels for one dataset, in plot_tradeoff's shape: (title, ylabel, log_y, points) with
    points (query number, system, cost, metric, time). TACT appears twice: its execution run,
    and a "TACT total" point at the same metric with profiling added to cost and time."""
    panels = []
    for title, metric in (("Precision", "precision"), ("Recall", "recall"), ("F1", "f1")):
        points = []
        for c in comparisons(rows, dataset, weights):
            for name, row in (("TACT", c.tact), ("ThalamusDB", c.thalamus), ("Lotus exact", c.lotus)):
                if row is not None:
                    points.append((c.number, name, row.cost, row.value(metric), row.time_sec))
            if c.tact is not None:
                points.append((c.number, "TACT total", c.total_cost(), c.tact.value(metric), c.total_time()))
        panels.append((title, title, False, points))
    return panels


def plot(rows, weights: Weights, out_path: Path) -> None:
    drawn = [
        (dataset, results.queries_by_number(dataset=dataset), balanced_points(rows, weights, dataset))
        for dataset in DATASETS
    ]
    tradeoff.draw_blocks(drawn, out_path, tact_label=f"TACT ({approach_label(weights)})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", nargs=3, type=float, default=list(DEFAULT_WEIGHTS),
                        metavar=("PRECISION", "RECALL", "COST"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    weights = Weights(*args.weights)
    rows = results.load_rows()
    plot(rows, weights, args.out)
    table_path = args.out.with_suffix(".md")
    table_path.write_text(table(rows, weights))
    missing = [
        f"{dataset} Q{c.number}"
        for dataset in DATASETS
        for c in comparisons(rows, dataset, weights)
        if c.tact is None
    ]
    print(f"Wrote {args.out}")
    print(f"Wrote {table_path}")
    if missing:
        print("No TACT run for " + approach_label(weights) + ": " + ", ".join(missing))


if __name__ == "__main__":
    main()
