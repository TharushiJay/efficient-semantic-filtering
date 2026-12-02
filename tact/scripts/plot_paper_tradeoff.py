"""Quality against execution cost for the paper's comparison with baselines.

One row per dataset, one column per weight setting:
  Precision priority: precision vs. execution cost (TACT-P, ThalamusDB, LOTUS, Proxy)
  Recall priority:    recall vs. execution cost    (TACT-R, ThalamusDB, LOTUS, Proxy)
  Cost priority:      F1 vs. execution cost        (TACT-C, ThalamusDB, LOTUS, Proxy, CLIP*)
Each point is one query: color is the system, shape is the query, and
each dataset row has a legend of its queries. Execution cost excludes TACT's profiling. A cost of $0 cannot
sit on a log axis, so every panel has a narrow "$0" strip to the left of the log axis.

TACT's points are the executions of the schedules ranked first in tact.db for weights
(1,0,0), (0,1,0), and (0,0,1), scored on all 1,000 images (included_profiling_sample = 1),
the same rows as Table "exp-summary" of the paper. Baselines come from baselines/*/results.

    python scripts/plot_paper_tradeoff.py                       # STL-10 and FSC-147
    python scripts/plot_paper_tradeoff.py --datasets stl10 coco fsc147
    python scripts/plot_paper_tradeoff.py --out ../TACT_paper/TACT_paper1/figures/tradeoff.pdf
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = REPO_ROOT / "tact.db"
BASELINES = REPO_ROOT / "baselines"
DEFAULT_OUT = REPO_ROOT.parent / "TACT_paper" / "TACT_paper1" / "figures" / "tradeoff.pdf"

DATASET_TITLES = {"stl10": "STL-10", "coco": "COCO", "fsc147": "FSC-147"}
BASELINE_FILES = {
    "ThalamusDB": "thalamusdb/results/{prefix}q{n}.json",
    "LOTUS": "lotus/results/{prefix}q{n}-exact.json",
    "Proxy": "proxy/results/{prefix}q{n}.json",
    "CLIP*": "embeddings/results/{prefix}q{n}.json",
}
# Okabe-Ito colors; distinct markers keep the systems apart in grayscale.
STYLE = {
    # TACT is saturated and drawn on top; the baselines are light tints so TACT stands out.
    "TACT": {"color": "#D7191C", "marker": "o", "filled": True, "edge": "black"},
    "ThalamusDB": {"color": "#9ECAE1", "marker": "s", "filled": True, "edge": "#4D4D4D"},
    "LOTUS": {"color": "#FDB863", "marker": "^", "filled": True, "edge": "#4D4D4D"},
    "Proxy": {"color": "#A6DBA0", "marker": "D", "filled": True, "edge": "#4D4D4D"},
    "CLIP*": {"color": "#4D4D4D", "marker": "v", "filled": False, "edge": "#4D4D4D"},
}
# (title, TACT weights, metric, y label, systems shown)
PANELS = (
    ("Precision priority", (1.0, 0.0, 0.0), "precision", "Precision",
     ("ThalamusDB", "LOTUS", "Proxy", "TACT")),
    ("Recall priority", (0.0, 1.0, 0.0), "recall", "Recall",
     ("ThalamusDB", "LOTUS", "Proxy", "TACT")),
    ("Cost priority", (0.0, 0.0, 1.0), "f1", "F1 score",
     ("ThalamusDB", "LOTUS", "Proxy", "CLIP*", "TACT")),
)


# One shape per query, shared by all systems; color tells the systems apart.
# Q1-Q3 are single objects, Q4-Q6 disjunctions, Q7-Q9 negations.
QUERY_MARKERS = {1: "o", 2: "s", 3: "D", 4: "^", 5: "v", 6: "P", 7: "X", 8: "*", 9: "h"}
QUERY_SIZE = {8: 1.6, 6: 1.15, 7: 1.15}  # thin shapes drawn a bit larger


def tact_points(dataset: str, weights: tuple[float, float, float]) -> list[dict]:
    """One row per query: the executed top-ranked schedule for these weights."""
    query = """
        SELECT p.predicate, x.precision, x.recall, x.f1, x.total_cost_usd
        FROM schedule_rankings r
        JOIN schedule_estimates e ON e.id = r.schedule_estimate_id
        JOIN profiling_runs p ON p.id = r.profiling_run_id
        JOIN execution_runs x ON x.profiling_run_id = r.profiling_run_id
             AND x.schedule_key = e.schedule_key AND x.included_profiling_sample = 1
        WHERE p.dataset = ? AND r.weight_precision = ? AND r.weight_recall = ?
              AND r.weight_cost = ?
    """
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(query, (dataset, *weights)).fetchall()
    if len(rows) != 9:
        raise RuntimeError(f"expected 9 TACT runs for {dataset} {weights}, found {len(rows)}")
    numbers = {p["predicate"]: p["n"] for p in baseline_points(dataset, "LOTUS")}
    return [
        {"n": numbers[p], "predicate": p, "precision": pr, "recall": rc, "f1": f1, "cost": cost}
        for p, pr, rc, f1, cost in rows
    ]


def baseline_points(dataset: str, system: str) -> list[dict]:
    prefix = "" if dataset == "stl10" else f"{dataset}/"
    points = []
    for n in range(1, 10):
        path = BASELINES / BASELINE_FILES[system].format(prefix=prefix, n=n)
        data = json.loads(path.read_text())
        points.append({
            "n": n, "predicate": data["predicate"], "precision": data["precision"],
            "recall": data["recall"], "f1": data["f1"], "cost": data["cost_usd"],
        })
    return points


def load(datasets: list[str]) -> dict:
    data = {}
    for dataset in datasets:
        for _, weights, _, _, systems in PANELS:
            for system in systems:
                key = (dataset, weights, system)
                data[key] = (
                    tact_points(dataset, weights) if system == "TACT"
                    else baseline_points(dataset, system)
                )
    return data


def plot(data: dict, datasets: list[str], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({
        "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })

    positive = [p["cost"] for pts in data.values() for p in pts if p["cost"] > 0]
    x_lo, x_hi = min(positive) / 2, max(positive) * 2

    # Layout in inches: system legend and titles on top, then per dataset a row of
    # panels, room for the x labels, and that dataset's query legend.
    width, top, panel_h, xlabel_h, legend_h, gap = 7.0, 0.42, 1.0, 0.33, 0.40, 0.12
    left, right, col_gap, strip_w, strip_gap = 0.74, 0.05, 0.55, 0.2, 0.03
    block_h = panel_h + xlabel_h + legend_h + gap
    height = top + block_h * len(datasets)
    group_w = (width - left - right - 2 * col_gap) / 3
    fig = plt.figure(figsize=(width, height))

    def frac(x, y, w, h):  # inches from the top-left corner -> figure fractions
        return [x / width, 1 - (y + h) / height, w / width, h / height]

    for row, dataset in enumerate(datasets):
        y_panel = top + row * block_h
        for col, (title, weights, metric, ylabel, systems) in enumerate(PANELS):
            x0 = left + col * (group_w + col_gap)
            ax0 = fig.add_axes(frac(x0, y_panel, strip_w, panel_h))
            ax = fig.add_axes(frac(x0 + strip_w + strip_gap, y_panel,
                                   group_w - strip_w - strip_gap, panel_h), sharey=ax0)

            for system in systems:
                style = STYLE[system]
                points = data[(dataset, weights, system)]
                zero = [p for p in points if p["cost"] == 0]
                offset = {"TACT": -0.35, "CLIP*": 0.35}.get(system, 0.0)
                zero_x = {p["n"]: offset + 0.06 * (i - (len(zero) - 1) / 2)
                          for i, p in enumerate(zero)}
                base = 17
                for p in points:
                    axis, x = (ax0, zero_x[p["n"]]) if p["cost"] == 0 else (ax, p["cost"])
                    axis.scatter(
                        [x], [p[metric]], marker=QUERY_MARKERS[p["n"]],
                        s=base * QUERY_SIZE.get(p["n"], 1.0),
                        facecolors=style["color"] if style["filled"] else "none",
                        edgecolors=style["edge"],
                        linewidths=0.7 if system == "TACT" else 0.55,
                        zorder=5 if system == "TACT" else 3,
                    )

            ax.set_xscale("log")
            ax.set_xlim(x_lo, x_hi)
            ax0.set_xlim(-0.8, 0.8)
            ax0.set_ylim(-0.03, 1.06)
            ax0.set_xticks([0])
            ax0.set_xticklabels(["$0"])
            for axis in (ax0, ax):
                axis.grid(True, linestyle=":", linewidth=0.5)
                axis.set_axisbelow(True)
                axis.tick_params(length=2, pad=1.5)
            ax.tick_params(labelleft=False, left=False)
            ax0.spines["right"].set_visible(False)
            ax.spines["left"].set_visible(False)
            # Break marks between the $0 strip and the log axis.
            ratio = (group_w - strip_w - strip_gap) / strip_w
            d = 0.025
            for axis, xpos, scale in ((ax0, 1, ratio), (ax, 0, 1)):
                kw = dict(transform=axis.transAxes, color="black", clip_on=False, linewidth=0.6)
                for ypos in (0, 1):
                    axis.plot((xpos - d * scale / 2, xpos + d * scale / 2),
                              (ypos - d * 2, ypos + d * 2), **kw)

            ax0.set_ylabel(ylabel)
            ax0.yaxis.set_label_coords(-0.42 / strip_w, 0.5)
            ax.set_xlabel("Execution cost per query ($)", labelpad=1)
            if row == 0:
                ax.set_title(title, x=0.43, pad=3)

        fig.text(0.04 / width, 1 - (y_panel + panel_h / 2) / height, DATASET_TITLES[dataset],
                 rotation=90, va="center", ha="left", fontweight="bold", fontsize=7.5)

        # Query legend for this dataset: one column per query type.
        predicates = {p["n"]: p["predicate"] for p in data[(dataset, PANELS[0][1], "LOTUS")]}
        handles = [
            Line2D([0], [0], marker=QUERY_MARKERS[n], linestyle="none",
                   markersize=4.2 * QUERY_SIZE.get(n, 1.0) ** 0.5,
                   markerfacecolor="#BDBDBD", markeredgecolor="black", markeredgewidth=0.5)
            for n in range(1, 10)
        ]
        labels = [f"Q{n}: {predicates[n]}" for n in range(1, 10)]
        fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
                   bbox_to_anchor=(0.5 + (left - right) / 2 / width,
                                   1 - (y_panel + panel_h + xlabel_h) / height),
                   handletextpad=0.3, columnspacing=2.0, labelspacing=0.25,
                   borderaxespad=0, borderpad=0)

    handles, labels = [], []
    for system, label in (("TACT", "TACT"), ("ThalamusDB", "ThalamusDB"), ("LOTUS", "LOTUS"),
                          ("Proxy", "Proxy"), ("CLIP*", "CLIP$^*$ (cost priority only)")):
        style = STYLE[system]
        handles.append(Line2D(
            [0], [0], marker="o", linestyle="none", markersize=5,
            markerfacecolor=style["color"] if style["filled"] else "none",
            markeredgecolor=style["edge"], markeredgewidth=0.6,
        ))
        labels.append(label)
    fig.legend(handles, labels, loc="upper center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, 1.0), handletextpad=0.3, columnspacing=1.4,
               fontsize=7, borderaxespad=0)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    if out.suffix == ".pdf":
        fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", default=["stl10", "fsc147"],
                        choices=list(DATASET_TITLES))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    data = load(args.datasets)
    plot(data, args.datasets, args.out)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
