"""Scatter TACT against ThalamusDB and Lotus exact on every query.

One block per dataset, one column per priority. In each block the top row places the
prioritized metric against dollar cost, and the bottom row places that same metric
against wall-clock time. A point toward the upper left is higher quality at lower cost
or time. On the cost column, lower on the plot is the cheaper run. A cost of $0 is
drawn at the left or bottom edge and labeled 0. Every block shares the same axis
ranges, so datasets can be compared by eye. Each query has its own marker shape; the legend
under each block lists them in three columns, one per query type (single object, "X or Y",
negation).

    python scripts/plot_tradeoff.py                  # STL-10, COCO, and FSC147
    python scripts/plot_tradeoff.py --dataset coco   # one dataset
    python scripts/plot_tradeoff.py --out docs/figures/q1-q4-q7-tradeoff.png

The runs are the same ones listed in docs/figures/q1-q4-q7.md.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import plot_comparison as results

DEFAULT_OUT = results.REPO_ROOT / "docs" / "figures" / "q1-q4-q7-tradeoff.png"

SYSTEM_COLORS = {
    "TACT": "#0072B2",
    "ThalamusDB": "#CC79A7",
    "Lotus exact": "#D55E00",
}
# One shape per query. Filled shapes only, so edge and fill read the same in every color.
QUERY_MARKERS = {1: "o", 2: "s", 3: "D", 4: "^", 5: "v", 6: "P", 7: "X", 8: "*", 9: "h"}
ALL_DATASETS = ("stl10", "coco", "fsc147")


def tradeoff_points(rows, queries, dataset: str = "stl10"):
    """(query number, system, cost, metric value, time) for each panel's runs."""
    selected = results._selected(rows, queries, dataset)
    panels = []
    for priority, tact_label, metric, ylabel, log_y in results.PANELS:
        points = []
        for (number, _), group in zip(queries, selected):
            for name, key in zip(
                SYSTEM_COLORS,
                (tact_label, "ThalamusDB", "Lotus exact"),
            ):
                row = group[key]
                points.append((number, name, row.cost, row.value(metric), row.time_sec))
        panels.append((priority, ylabel, log_y, points))
    return panels


def plot_tradeoff(rows, blocks, out_path: Path) -> None:
    """blocks: (dataset, queries) pairs, drawn top to bottom."""
    drawn = [
        (dataset, queries, tradeoff_points(rows, queries, dataset))
        for dataset, queries in blocks
    ]
    draw_blocks(drawn, out_path)


def draw_blocks(drawn, out_path: Path, tact_label: str = "TACT") -> None:
    """drawn: (dataset, queries, panels) triples, one block each, top to bottom. Each panel is
    (title, ylabel, log_y, points) with points (query number, system, cost, metric, time).
    A "TACT total" point is drawn hollow and joined to that query's TACT point by a dotted
    line, so the cost of profiling reads as the distance between the two."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    all_points = [
        point for _, _, panels in drawn for _, _, _, points in panels for point in points
    ]
    costs = [cost for _, _, cost, _, _ in all_points if cost and cost > 0]
    times = [time for _, _, _, _, time in all_points if time and time > 0]
    cost_floor, cost_ceil = min(costs) / 3, max(costs) * 3
    time_floor, time_ceil = min(times) / 3, max(times) * 3

    fig = plt.figure(figsize=(12.2, 7.4 * len(drawn)), layout="constrained")
    subfigs = fig.subfigures(len(drawn), 1, hspace=0.04) if len(drawn) > 1 else [fig]
    for subfig, (dataset, queries, panels) in zip(subfigs, drawn):
        axes = subfig.subplots(2, len(panels))
        for col, (priority, ylabel, log_y, points) in enumerate(panels):
            for row_index, (axis, x_name, x_floor, x_ceil) in enumerate((
                (axes[0, col], "cost", cost_floor, cost_ceil),
                (axes[1, col], "time", time_floor, time_ceil),
            )):
                labeled_zero = False
                tact_xy = {}
                for number, name, cost, metric, time_sec in points:
                    raw_x = cost if x_name == "cost" else time_sec
                    raw_y = metric
                    x = _spread_zero(raw_x, x_floor, number) if raw_x == 0 else raw_x
                    y = _spread_zero(raw_y, cost_floor, number) if log_y and raw_y == 0 else raw_y
                    if name == "TACT total":
                        axis.scatter(
                            x, y, marker=QUERY_MARKERS[number], s=52, facecolor="white",
                            edgecolor=SYSTEM_COLORS["TACT"], linewidth=1.3, zorder=3,
                        )
                        if number in tact_xy:
                            (x0, y0) = tact_xy[number]
                            axis.plot([x0, x], [y0, y], linestyle=":", linewidth=1.0,
                                      color=SYSTEM_COLORS["TACT"], zorder=2)
                    else:
                        axis.scatter(
                            x, y, marker=QUERY_MARKERS[number], s=52,
                            color=SYSTEM_COLORS[name], edgecolor="black", linewidth=0.4, zorder=3,
                        )
                        if name == "TACT":
                            tact_xy[number] = (x, y)
                    if not labeled_zero and (raw_x == 0 or (log_y and raw_y == 0)):
                        axis.annotate(
                            "$0", (x, y), textcoords="offset points", xytext=(0, 10),
                            ha="center", fontsize=8, color="black",
                            bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none"},
                        )
                        labeled_zero = True
                axis.set_xscale("log")
                left = min(x_floor, cost_floor) * 0.4
                axis.set_xlim(left if x_name == "cost" else time_floor / 1.8, x_ceil)
                if log_y:
                    axis.set_yscale("log")
                    axis.set_ylim(cost_floor * 0.4, cost_ceil)
                else:
                    axis.set_ylim(0, 1.05)
                axis.grid(True, linestyle=":", linewidth=0.6)
                axis.set_axisbelow(True)
                if row_index == 0:
                    axis.set_title(priority)
                axis.set_ylabel(ylabel)
                axis.set_xlabel("Cost ($)" if x_name == "cost" else "Time (s)")
        subfig.suptitle(results.DATASET_TITLES.get(dataset, dataset), fontweight="bold")
        subfig.legend(
            [
                Line2D([0], [0], marker=QUERY_MARKERS[number], linestyle="none",
                       markerfacecolor="#666666", markeredgecolor="black", markersize=8)
                for number, _ in queries
            ],
            [f"Q{number}: {predicate}" for number, predicate in queries],
            loc="outside lower center", ncol=3, frameon=False,
        )
    handles = [
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=color,
               markeredgecolor="black", markersize=8)
        for color in SYSTEM_COLORS.values()
    ]
    labels = [tact_label if name == "TACT" else name for name in SYSTEM_COLORS]
    if any(point[1] == "TACT total" for point in all_points):
        handles.append(Line2D([0], [0], marker="o", linestyle=":", color=SYSTEM_COLORS["TACT"],
                              markerfacecolor="white", markeredgewidth=1.3, markersize=8))
        labels.append("TACT including profiling")
    fig.legend(handles, labels, loc="outside upper center", ncol=len(handles), frameon=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _spread_zero(raw: float, floor: float, query_number: int) -> float:
    """Place a $0 run just left of the real costs, with queries side by side."""
    return floor * (0.45 + 0.06 * query_number)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default="all", choices=["all", *ALL_DATASETS])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    out = args.out or (
        DEFAULT_OUT if args.dataset == "all"
        else results.REPO_ROOT / "docs" / "figures" / f"{args.dataset}-q1-q4-q7-tradeoff.png"
    )
    datasets = ALL_DATASETS if args.dataset == "all" else (args.dataset,)
    loaded = results.load_rows()
    blocks = [
        (dataset, results.queries_by_number(results.TABLE_QUERY_NUMBERS, dataset=dataset))
        for dataset in datasets
    ]
    plot_tradeoff(loaded, blocks, out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
