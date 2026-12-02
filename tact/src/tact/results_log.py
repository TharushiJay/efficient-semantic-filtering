"""Records one markdown row each time profiling or execution finishes.

The table matches the run sheet: a query id (Q1, Q2, …), the predicate text, the weight
setting or a profiling marker, the schedule that ran, then precision, recall, F1, dollars,
and seconds. A predicate keeps the same Q id across later runs. Running the same predicate
text again replaces the matching row: execution replaces the row with the same weight setting,
and profiling replaces the Profiling row and removes that predicate's execution rows, since
those came from the earlier profiling run. A new phrase is added.
"""
from __future__ import annotations

from pathlib import Path

from tact.config import REPO_ROOT
from tact.execution.scoring import RealMetrics
from tact.operators.types import Schedule, operator_display_label
from tact.optimizer.ranking import Weights

RESULTS_PATH = REPO_ROOT / "docs" / "run-results.md"

_HEADER = """# Run results

**Predicate** is the query id for that phrase. **ID** is the predicate text. A profiling row
records that stage's dollar cost and wall-clock seconds, and leaves precision, recall, and F1
blank. An execution row records the weight setting, the schedule that ran, and that run's
precision, recall, F1, dollar cost, and wall-clock seconds. Running the same predicate text
again replaces the matching row. Re-profiling a predicate also removes its execution rows,
since those came from the earlier profiling run. A new phrase is added. STL-10 stores the
phrase alone. Another dataset prefixes it (`coco: a dog`) so the same words do not replace
an STL-10 row.

| Predicate | ID | Approach | Query | Precision | Recall | F1 | Cost ($) | Time (s) |
|---|---|---|---|---:|---:|---:|---:|---:|
"""


def approach_label(weights: Weights) -> str:
    """`precision = 1, others 0` when a single weight is set; otherwise all three values."""
    named = [("precision", weights.precision), ("recall", weights.recall), ("cost", weights.cost)]
    active = [(name, value) for name, value in named if value]
    if len(active) == 1:
        name, value = active[0]
        return f"{name} = {_num(value)}, others 0"
    return ", ".join(f"{name} = {_num(value)}" for name, value in named)


def schedule_label(schedule: Schedule) -> str:
    left = operator_display_label(schedule.op_a)
    if schedule.op_b is None:
        return left
    return f"{left} {schedule.mode} {operator_display_label(schedule.op_b)}"


def stored_predicate(dataset: str, predicate: str) -> str:
    """Phrase used as the ID cell. Non-STL-10 datasets are prefixed."""
    if dataset == "stl10":
        return predicate
    return f"{dataset}: {predicate}"


def append_profiling(
    path: Path, predicate: str, cost_usd: float, time_sec: float, dataset: str = "stl10",
) -> None:
    """One row for a finished profiling stage. Precision, recall, and F1 stay blank.

    The new profile replaces every row this predicate already has: the old Profiling row and
    any execution rows, which were scored against the earlier profiling run. The new row takes
    the place of the predicate's first row, or goes at the end when the phrase is new."""
    predicate = stored_predicate(dataset, predicate)
    query_id = _query_id(path, predicate)
    row = _row(query_id, predicate, "Profiling", "", None, None, None, cost_usd, time_sec)
    predicate_cell = _cell(predicate)
    lines = _read_lines(path)
    kept: list[str] = []
    placed = False
    for line in lines:
        cells = _cells(line)
        if cells is None or cells[1] != predicate_cell:
            kept.append(line)
        elif not placed:
            kept.append(row)
            placed = True
    if not placed:
        kept.append(row)
    path.write_text("".join(kept))


def append_execution(
    path: Path,
    predicate: str,
    weights: Weights,
    schedule: Schedule,
    metrics: RealMetrics | None,
    cost_usd: float,
    time_sec: float,
    dataset: str = "stl10",
) -> None:
    """One row for a finished execution. Metrics stay blank when the dataset has no ground truth."""
    predicate = stored_predicate(dataset, predicate)
    query_id = _query_id(path, predicate)
    precision = metrics.precision if metrics is not None else None
    recall = metrics.recall if metrics is not None else None
    f1 = metrics.f1 if metrics is not None else None
    approach = approach_label(weights)
    _upsert(path, predicate, approach, _row(
        query_id, predicate, approach, schedule_label(schedule),
        precision, recall, f1, cost_usd, time_sec,
    ))


def _upsert(path: Path, predicate: str, approach: str, row: str) -> None:
    """Replace the row with this predicate text and approach. Insert it after that predicate's
    other rows when the approach is new, or at the end when the phrase is new."""
    predicate_cell = _cell(predicate)
    approach_cell = _cell(approach)
    lines = _read_lines(path)
    last_same_predicate = None
    for index, line in enumerate(lines):
        cells = _cells(line)
        if cells is None or cells[1] != predicate_cell:
            continue
        last_same_predicate = index
        if cells[2] == approach_cell:
            lines[index] = row
            path.write_text("".join(lines))
            return
    if last_same_predicate is None:
        lines.append(row)
    else:
        lines.insert(last_same_predicate + 1, row)
    path.write_text("".join(lines))


def _read_lines(path: Path) -> list[str]:
    """The file's lines, each ending in a newline. Writes the header first when the file is
    missing or empty."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size == 0:
        path.write_text(_HEADER)
    lines = path.read_text().splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    return lines


def _query_id(path: Path, predicate: str) -> str:
    """Reuse the id already used for this phrase. A new phrase gets the next Q number."""
    if path.exists():
        assigned = _assigned_ids(path.read_text())
        if predicate in assigned:
            return assigned[predicate]
        numbers = [int(query_id[1:]) for query_id in assigned.values()]
        nxt = max(numbers, default=0) + 1
    else:
        nxt = 1
    return f"Q{nxt}"


def _assigned_ids(text: str) -> dict[str, str]:
    assigned: dict[str, str] = {}
    for line in text.splitlines():
        cells = _cells(line)
        if cells is not None and cells[1]:
            assigned.setdefault(cells[1], cells[0])
    return assigned


def _cells(line: str) -> list[str] | None:
    if not line.startswith("| Q"):
        return None
    cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
    if len(cells) < 3:
        return None
    return cells


def _row(
    query_id: str, predicate: str, approach: str, query: str,
    precision: float | None, recall: float | None, f1: float | None,
    cost_usd: float, time_sec: float,
) -> str:
    cells = [
        query_id,
        _cell(predicate),
        _cell(approach),
        _cell(query),
        _metric(precision),
        _metric(recall),
        _metric(f1),
        f"${cost_usd:.4f}",
        _seconds(time_sec),
    ]
    return "| " + " | ".join(cells) + " |\n"


def _cell(text: str) -> str:
    return text.replace("|", "/")


def _metric(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.4f}"


def _seconds(value: float) -> str:
    if value >= 10:
        return f"{value:.1f}"
    return f"{value:.3f}"


def _num(value: float) -> str:
    return f"{value:g}"
