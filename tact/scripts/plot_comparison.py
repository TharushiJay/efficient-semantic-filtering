"""Plot TACT, Lotus, and ThalamusDB on queries 1, 4, and 7.

Reads docs/run-results.md and docs/baseline-results.md and matches rows by predicate
text within one dataset. The top row has one panel per priority and plots only the
metric that priority is aiming for. The bottom row plots the time of those same runs.
Each panel shows TACT's matching setting, ThalamusDB, and Lotus exact. Profiling rows
are left out.

    python scripts/plot_comparison.py
    python scripts/plot_comparison.py --dataset coco
    python scripts/plot_comparison.py --out docs/figures/q1-q4-q7.png

The same command writes docs/figures/q1-q4-q7.md in the baseline-results columns. The table
lists all nine queries per dataset; the figure keeps queries 1, 4, and 7.
Each query has the ThalamusDB and Lotus rows, then three TACT rows.
A cost of $0 is an embedding-only TACT run. The cost panel uses a log scale, so that
bar is drawn at the axis floor and labeled 0.
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TACT_RESULTS = REPO_ROOT / "docs" / "run-results.md"
BASELINE_RESULTS = REPO_ROOT / "docs" / "baseline-results.md"
DEFAULT_OUT = REPO_ROOT / "docs" / "figures" / "q1-q4-q7.png"

QUERY_NUMBERS = (1, 4, 7)
# The table lists every query; the figure keeps one query per type.
TABLE_QUERY_NUMBERS = tuple(range(1, 10))

# (stored label, source file, approach prefix).
SERIES = (
    ("TACT precision", "tact", "precision = 1"),
    ("TACT recall", "tact", "recall = 1"),
    ("TACT cost", "tact", "cost = 1"),
    ("ThalamusDB", "baseline", "ThalamusDB"),
    ("Lotus exact", "baseline", "Lotus exact"),
)
# (column title, TACT series, metric, y-axis label, log scale).
PANELS = (
    ("Precision priority", "TACT precision", "precision", "Precision", False),
    ("Recall priority", "TACT recall", "recall", "Recall", False),
    ("Cost priority", "TACT cost", "cost", "Cost ($)", True),
)
BAR_LABELS = ("TACT", "ThalamusDB", "Lotus exact")
# One color per prioritized metric. Hatches tell the three systems apart.
METRIC_COLORS = ("#0072B2", "#E69F00", "#009E73")
# Light tints of those colors, so the table cells stay readable.
HIGHLIGHTS = {
    "precision": "#d4e6f7",
    "recall": "#f8e8c0",
    "cost": "#d3efe4",
}
HATCHES = ("", "///", "...")


@dataclass(frozen=True)
class ResultRow:
    predicate: str
    approach: str
    detail: str
    precision: float | None
    recall: float | None
    f1: float | None
    cost: float | None
    time_sec: float | None
    source: str
    dataset: str = "stl10"

    def value(self, metric: str) -> float | None:
        return getattr(self, "time_sec" if metric == "time" else metric)


_QUERY_CELL = re.compile(r"^(?:(?P<dataset>[a-z0-9]+)-)?Q\d+$")
_KNOWN_DATASETS = {"coco", "fsc147"}


def parse_results(text: str, source: str) -> list[ResultRow]:
    """Rows from one results table. Blank metric cells stay None.

    STL-10 baseline rows start with Q1. Other datasets start with coco-Q1. TACT rows
    for those datasets store the phrase as `coco: a dog`.
    """
    rows: list[ResultRow] = []
    for line in text.splitlines():
        if not line.startswith("| "):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) < 9 or _QUERY_CELL.match(cells[0]) is None:
            continue
        dataset, predicate = _split_row(source, cells[0], cells[1])
        rows.append(ResultRow(
            predicate=predicate,
            approach=cells[2],
            detail=cells[3],
            precision=_number(cells[4]),
            recall=_number(cells[5]),
            f1=_number(cells[6]),
            cost=_number(cells[7].lstrip("$")),
            time_sec=_number(cells[8]),
            source=source,
            dataset=dataset,
        ))
    return rows


def _split_row(source: str, query_cell: str, phrase: str) -> tuple[str, str]:
    if source == "baseline":
        match = _QUERY_CELL.match(query_cell)
        dataset = match.group("dataset") or "stl10"
        return dataset, phrase
    if ": " in phrase:
        head, tail = phrase.split(": ", 1)
        if head in _KNOWN_DATASETS:
            return head, tail
    return "stl10", phrase


def queries_by_number(
    numbers: tuple[int, ...] = QUERY_NUMBERS, dataset: str = "stl10",
) -> list[tuple[int, str]]:
    """(query number, predicate text) for one dataset, in the given order."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from baselines.queries import get_query
    return [(number, get_query(number, dataset).predicate) for number in numbers]


def select_rows(
    rows: list[ResultRow], predicate: str, dataset: str = "stl10",
) -> dict[str, ResultRow]:
    """One row per series label. A later row with the same approach replaces the earlier one."""
    chosen: dict[str, ResultRow] = {}
    for label, source, prefix in SERIES:
        for row in rows:
            if (
                row.dataset == dataset
                and row.source == source
                and row.predicate == predicate
                and row.approach.startswith(prefix)
            ):
                chosen[label] = row
    return chosen


def rows_for_priority(chosen: dict[str, ResultRow], tact_label: str) -> list[ResultRow]:
    """TACT's run for this priority, then ThalamusDB, then Lotus exact."""
    return [chosen[tact_label], chosen["ThalamusDB"], chosen["Lotus exact"]]


DATASET_TITLES = {"stl10": "STL-10", "coco": "COCO", "fsc147": "FSC147"}
_TABLE_HEADER = (
    "| Predicate | ID | Approach | Query | Precision | Recall | F1 | Cost ($) | Time (s) |",
    "|---|---|---|---|---:|---:|---:|---:|---:|",
)


def _result_line(number: int, predicate: str, approach: str, result: ResultRow, highlighted: tuple[str, ...]) -> str:
    values = {
        "precision": _metric(result.precision),
        "recall": _metric(result.recall),
        "f1": _metric(result.f1),
        "cost": _money(result.cost),
        "time": _seconds(result.time_sec),
    }
    for metric_name in highlighted:
        values[metric_name] = _shade(values[metric_name], metric_name)
    cells = [
        f"Q{number}",
        predicate.replace("|", "/"),
        approach.replace("|", "/"),
        result.detail.replace("|", "/"),
        values["precision"],
        values["recall"],
        values["f1"],
        values["cost"],
        values["time"],
    ]
    return "| " + " | ".join(cells) + " |"


def _legend() -> str:
    return (
        f'{_shade("Precision", "precision")} marks ThalamusDB, Lotus exact, and '
        f'TACT with precision = 1. {_shade("Recall", "recall")} marks those baselines '
        f'and TACT with recall = 1. {_shade("Cost", "cost")} marks those baselines '
        "and TACT with cost = 1."
    )


def comparison_table(
    rows: list[ResultRow], queries: list[tuple[int, str]], dataset: str = "stl10",
) -> str:
    """Same columns as docs/baseline-results.md, plus three TACT rows per query.

    Precision cells for ThalamusDB, Lotus exact, and the TACT precision run share one
    color. Recall and cost cells are marked the same way, each in its own color.
    """
    selected = _selected(rows, queries, dataset)
    lines = [_legend(), "", *_TABLE_HEADER]
    for (number, predicate), group in zip(queries, selected):
        ordered = [
            ("ThalamusDB", group["ThalamusDB"], ("precision", "recall", "cost")),
            ("Lotus exact", group["Lotus exact"], ("precision", "recall", "cost")),
        ]
        for _, tact_label, metric, _, _ in PANELS:
            ordered.append((f"TACT, {group[tact_label].approach}", group[tact_label], (metric,)))
        for approach, result, highlighted in ordered:
            lines.append(_result_line(number, predicate, approach, result, highlighted))
    return "\n".join(lines) + "\n"


def _tact_lines(rows: list[ResultRow], queries: list[tuple[int, str]], dataset: str) -> list[str]:
    """Three TACT rows per query. Used when ThalamusDB and Lotus have not been run."""
    tact_labels = [label for label, source, _ in SERIES if source == "tact"]
    selected = [select_rows(rows, predicate, dataset) for _, predicate in queries]
    missing = [
        f"{dataset} Q{number} {label}"
        for (number, _), group in zip(queries, selected)
        for label in tact_labels
        if label not in group
    ]
    if missing:
        raise SystemExit("Missing results for: " + ", ".join(missing))
    lines = []
    for (number, predicate), group in zip(queries, selected):
        for _, tact_label, metric, _, _ in PANELS:
            lines.append(_result_line(
                number, predicate, f"TACT, {group[tact_label].approach}", group[tact_label], (metric,),
            ))
    return lines


def datasets_table(
    rows: list[ResultRow],
    datasets: tuple[str, ...] = ("stl10", "coco", "fsc147"),
    numbers: tuple[int, ...] = TABLE_QUERY_NUMBERS,
) -> str:
    """One section per dataset. A dataset with no baselines lists TACT only."""
    parts = [_legend(), ""]
    for dataset in datasets:
        queries = queries_by_number(numbers, dataset=dataset)
        parts.append(f"## {DATASET_TITLES.get(dataset, dataset)}")
        parts.append("")
        parts.extend(_TABLE_HEADER)
        try:
            body = comparison_table(rows, queries, dataset).splitlines()[4:]
        except SystemExit:
            body = _tact_lines(rows, queries, dataset)
        parts.extend(body)
        parts.append("")
    return "\n".join(parts).rstrip() + "\n"


def _selected(
    rows: list[ResultRow], queries: list[tuple[int, str]], dataset: str = "stl10",
) -> list[dict[str, ResultRow]]:
    stored_labels = [label for label, _, _ in SERIES]
    selected = [select_rows(rows, predicate, dataset) for _, predicate in queries]
    missing = [
        f"Q{number} {label}"
        for (number, _), group in zip(queries, selected)
        for label in stored_labels
        if label not in group
    ]
    if missing:
        raise SystemExit("Missing results for: " + ", ".join(missing))
    return selected


def plot(
    rows: list[ResultRow], queries: list[tuple[int, str]], out_path: Path, dataset: str = "stl10",
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    query_labels = [f"Q{number}" for number, _ in queries]
    selected = _selected(rows, queries, dataset)

    def _positive(metric: str, tact_label: str) -> list[float]:
        values = []
        for group in selected:
            for key in (tact_label, "ThalamusDB", "Lotus exact"):
                value = group[key].value(metric)
                if value is not None and value > 0:
                    values.append(value)
        return values

    time_values = []
    for _, tact_label, _, _, _ in PANELS:
        time_values.extend(_positive("time", tact_label))
    time_scale = (min(time_values) / 3, max(time_values) * 3)

    x = np.arange(len(queries))
    width = 0.24
    fig, axes = plt.subplots(2, len(PANELS), figsize=(12.5, 6.4), layout="constrained", sharex="col")
    for col_index, (priority, tact_label, metric, ylabel, log_scale) in enumerate(PANELS):
        objective = axes[0, col_index]
        timing = axes[1, col_index]
        raw_by_series = [
            [group[key].value(metric) for group in selected]
            for key in (tact_label, "ThalamusDB", "Lotus exact")
        ]
        time_by_series = [
            [group[key].value("time") for group in selected]
            for key in (tact_label, "ThalamusDB", "Lotus exact")
        ]
        positive = _positive(metric, tact_label)
        floor, ceiling = (min(positive) / 3, max(positive) * 3) if log_scale else (0.0, 1.05)
        color = METRIC_COLORS[col_index]
        for index, (raw, times) in enumerate(zip(raw_by_series, time_by_series)):
            offset = (index - (len(BAR_LABELS) - 1) / 2) * width
            heights = [floor if log_scale and value == 0 else value for value in raw]
            objective.bar(
                x + offset, heights, width, color=color, edgecolor="black",
                linewidth=0.4, hatch=HATCHES[index],
            )
            timing.bar(
                x + offset, times, width, color="#D0D0D0", edgecolor="black",
                linewidth=0.4, hatch=HATCHES[index],
            )
            if log_scale:
                for position, value in zip(x + offset, raw):
                    if value == 0:
                        objective.text(position, floor, "0", ha="center", va="bottom", fontsize=8)
        objective.set_title(priority)
        objective.set_ylabel(ylabel)
        timing.set_ylabel("Time (s)")
        timing.set_xticks(x, query_labels)
        timing.set_yscale("log")
        timing.set_ylim(*time_scale)
        if log_scale:
            objective.set_yscale("log")
            objective.set_ylim(floor, ceiling)
        else:
            objective.set_ylim(0, 1.05)
        for axis in (objective, timing):
            axis.grid(axis="y", linestyle=":", linewidth=0.6)
            axis.set_axisbelow(True)
    handles = [
        Patch(facecolor="#D0D0D0", edgecolor="black", hatch=hatch, label=label)
        for label, hatch in zip(BAR_LABELS, HATCHES)
    ]
    names = "    ".join(f"Q{number}: {predicate}" for number, predicate in queries)
    fig.supxlabel(names, fontsize=9)
    fig.legend(handles, BAR_LABELS, loc="outside upper center", ncol=len(BAR_LABELS), frameon=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _shade(text: str, metric: str) -> str:
    color = HIGHLIGHTS[metric]
    return f'<span style="background-color: {color}; color: #000 !important">{text}</span>'


def _metric(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.4f}"


def _money(value: float | None) -> str:
    if value is None:
        return ""
    return f"${value:.4f}"


def _seconds(value: float | None) -> str:
    if value is None:
        return ""
    if value >= 10:
        return f"{value:.1f}"
    return f"{value:.3f}"


def _number(text: str) -> float | None:
    text = text.strip()
    if not text:
        return None
    return float(text)


def load_rows() -> list[ResultRow]:
    rows = parse_results(TACT_RESULTS.read_text(), "tact")
    rows.extend(parse_results(BASELINE_RESULTS.read_text(), "baseline"))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default="stl10", choices=["stl10", "coco", "fsc147"])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    out = args.out or (
        DEFAULT_OUT if args.dataset == "stl10"
        else REPO_ROOT / "docs" / "figures" / f"{args.dataset}-q1-q4-q7.png"
    )
    queries = queries_by_number(dataset=args.dataset)
    loaded = load_rows()
    plot(loaded, queries, out, args.dataset)
    table_path = out.with_suffix(".md")
    if args.dataset == "stl10" and out == DEFAULT_OUT:
        table_path.write_text(datasets_table(loaded))
    else:
        table_path.write_text(comparison_table(loaded, queries, args.dataset))
    print(f"Wrote {out}")
    print(f"Wrote {table_path}")


if __name__ == "__main__":
    main()
