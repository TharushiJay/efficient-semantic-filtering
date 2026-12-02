"""Records one markdown row each time a baseline filter finishes.

The columns match docs/run-results.md. Predicate is the query number from
docs/queries/<dataset>.md. STL-10 stays `Q1`. Another dataset is prefixed (`coco-Q1`)
so it does not replace an STL-10 row. Compare files by the ID column, the predicate text.
Running the same query, dataset, and approach again replaces that row.
"""
from __future__ import annotations

from pathlib import Path

from tact.config import REPO_ROOT

RESULTS_PATH = REPO_ROOT / "docs" / "baseline-results.md"

_HEADER = """# Baseline results

**Predicate** is the query number from `docs/queries/<dataset>.md`. STL-10 rows stay `Q1`.
Another dataset is prefixed (`coco-Q1`) so it does not replace an STL-10 row. **ID** is the
predicate text. **Approach** is the baseline, and for a Lotus cascade also the priority case.
**Query** is the model that ran. Precision, recall, and F1 are scored against that dataset's
labels. Running the same query, dataset, and approach again replaces that row.

`run-results.md` numbers predicates in the order they were run, so its Q2 is not this
file's Q2. Match rows by the ID column.

| Predicate | ID | Approach | Query | Precision | Recall | F1 | Cost ($) | Time (s) |
|---|---|---|---|---:|---:|---:|---:|---:|
"""


def approach_name(system: str, case: str | None = None) -> str:
    """`Lotus cascade, precision = 1, others 0` when a priority case is set."""
    if case is None:
        return system
    return f"{system}, {case} = 1, others 0"


def query_id_for(dataset: str, query_number: int) -> str:
    """`Q1` on STL-10, `coco-Q1` on any other dataset."""
    if dataset == "stl10":
        return f"Q{query_number}"
    return f"{dataset}-Q{query_number}"


def append_baseline(
    path: Path,
    query_number: int,
    predicate: str,
    approach: str,
    query: str,
    precision: float,
    recall: float,
    f1: float,
    cost_usd: float,
    time_sec: float,
    dataset: str = "stl10",
) -> None:
    """Replace the row for this dataset, query number, and approach, or insert it."""
    query_id = query_id_for(dataset, query_number)
    row = _row(query_id, predicate, approach, query, precision, recall, f1, cost_usd, time_sec)
    predicate_cell = _cell(query_id)
    approach_cell = _cell(approach)
    lines = _read_lines(path)
    last_same_query = None
    for index, line in enumerate(lines):
        cells = _cells(line)
        if cells is None or cells[0] != predicate_cell:
            continue
        last_same_query = index
        if cells[2] == approach_cell:
            lines[index] = row
            path.write_text("".join(lines))
            return
    if last_same_query is None:
        lines.append(row)
    else:
        lines.insert(last_same_query + 1, row)
    path.write_text("".join(lines))


def _read_lines(path: Path) -> list[str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size == 0:
        path.write_text(_HEADER)
    lines = path.read_text().splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    return lines


def _cells(line: str) -> list[str] | None:
    if not line.startswith("| ") or "Q" not in line.split("|", 2)[1]:
        return None
    cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
    if len(cells) < 3:
        return None
    return cells


def _row(
    query_id: str, predicate: str, approach: str, query: str,
    precision: float, recall: float, f1: float,
    cost_usd: float, time_sec: float,
) -> str:
    cells = [
        query_id,
        _cell(predicate),
        _cell(approach),
        _cell(query),
        f"{precision:.4f}",
        f"{recall:.4f}",
        f"{f1:.4f}",
        f"${cost_usd:.4f}",
        _seconds(time_sec),
    ]
    return "| " + " | ".join(cells) + " |\n"


def _cell(text: str) -> str:
    return text.replace("|", "/")


def _seconds(value: float) -> str:
    if value >= 10:
        return f"{value:.1f}"
    return f"{value:.3f}"
