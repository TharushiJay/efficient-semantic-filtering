"""Analysis for Ablation Experiment 2 (best single operator vs. pipeline).

Reads selections.csv (written by scripts/run_single_vs_pipeline.py) and produces Table C
(pipeline usage), Table D (pipeline vs. best single operator, measured), and Figure C.
Paper: Section 9; see README.md, "Reproducing the paper".

Usage:
    python analyze.py
"""
from __future__ import annotations

import csv
import statistics as st
from collections import Counter
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASETS = {"stl10": "STL-10", "coco": "COCO", "fsc147": "FSC-147"}
WEIGHTS = {"P": ("Precision", (1, 0, 0)), "R": ("Recall", (0, 1, 0)),
           "C": ("Cost", (0, 0, 1)), "B": ("Balanced", (0.5, 0.5, 0.2))}
TARGET = {"P": "precision", "R": "recall", "B": "f1"}
EPS = 1e-9


def score(w, p, r, cost, cost_max):
    t = sum(w)
    return (w[0] * p + w[1] * r + w[2] * (1 - min(1.0, max(0.0, cost / cost_max)))) / t


def sign_test_p(wins: int, n: int) -> float:
    """One-sided exact binomial P(X >= wins) under p = 0.5 (ties dropped beforehand)."""
    return sum(comb(n, k) for k in range(wins, n + 1)) / 2 ** n if n else float("nan")


def main() -> None:
    rows = list(csv.DictReader(open(HERE / "selections.csv")))
    for r in rows:
        for k in r:
            if k.startswith(("tact_", "single_", "cost_max")) and k not in (
                    "tact_key", "tact_label", "tact_type", "single_key", "single_label"):
                r[k] = float(r[k])
        r["is_pipeline"] = int(r["is_pipeline"])
        w = WEIGHTS[r["weights"]][1]
        r["s_tact"] = score(w, r["tact_precision"], r["tact_recall"], r["tact_cost"], r["cost_max_900"])
        r["s_single"] = score(w, r["single_precision"], r["single_recall"], r["single_cost"], r["cost_max_900"])

    out = ["# Experiment 2 results: best single operator vs. pipeline\n"]
    new_runs = {(r["dataset"], r["query"], r["single_key"]) for r in rows if not int(r["single_reused"])}
    out.append(f"{len(rows)} selections (3 datasets × 9 queries × 4 weight settings). "
               f"{len(new_runs)} distinct single-operator schedules were executed for this experiment.\n")
    out.append(f"Ranker reproduces {sum(int(r['ranker_agrees']) for r in rows)}/{len(rows)} stored selections "
               "(differences are exact ties on FSC-147 Q2; all are single embedding operators either way).\n")

    # --- Table C: pipeline usage ---------------------------------------------------------------
    n = len(rows)
    n_pipe = sum(r["is_pipeline"] for r in rows)
    n_pairs = sum("pair" in r["tact_type"] for r in rows)
    out.append("\n## Table C: pipeline usage\n")
    out.append(f"Pipelines (repeated operators or pairs): **{n_pipe}/{n} ({n_pipe / n:.0%})**. "
               f"Pairs of two different operators only: {n_pairs}/{n} ({n_pairs / n:.0%}).\n")
    out.append("| Selected schedule type | Count |")
    out.append("|---|---|")
    for t, c in Counter(r["tact_type"] for r in rows).most_common():
        out.append(f"| {t} | {c} |")
    out.append("\n| Dataset | Precision | Recall | Cost | Balanced | All |")
    out.append("|---|---|---|---|---|---|")
    for ds, dname in DATASETS.items():
        cells = [f"{sum(r['is_pipeline'] for r in rows if r['dataset'] == ds and r['weights'] == wk)}/9"
                 for wk in WEIGHTS]
        tot = sum(r["is_pipeline"] for r in rows if r["dataset"] == ds)
        out.append(f"| {dname} | " + " | ".join(cells) + f" | {tot}/36 |")
    cells = [f"{sum(r['is_pipeline'] for r in rows if r['weights'] == wk)}/27" for wk in WEIGHTS]
    out.append("| All | " + " | ".join(cells) + f" | {n_pipe}/108 |")

    # --- Table D: pipeline vs best single operator ---------------------------------------------
    out.append("\n## Table D: pipeline vs. best single operator (measured)\n")
    out.append("Only cases where TACT selected a pipeline (in the other cases both sides are the same "
               "schedule). P / R / F1 on all 1,000 images against the ground truth; $ is execution cost "
               "on 900 images. Score = measured weighted score (same definition as Experiment 1). "
               "Wins / losses count the score; ties are excluded from the sign test. Target gain is "
               "the pipeline minus single difference in precision (P), recall (R), or F1 (B).\n")
    out.append("| Dataset | Weights | Cases | Pipeline P / R / F1 / $ | Best single P / R / F1 / $ "
               "| Pipeline wins–ties–losses | Mean score gain | Target gain | Extra $ per query | Sign test p |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")

    def block(cases, label_ds, label_w, wk):
        if not cases:
            return
        m = lambda k: st.mean(c[k] for c in cases)  # noqa: E731
        wins = sum(c["s_tact"] > c["s_single"] + EPS for c in cases)
        losses = sum(c["s_tact"] < c["s_single"] - EPS for c in cases)
        ties = len(cases) - wins - losses
        gain = st.mean(c["s_tact"] - c["s_single"] for c in cases)
        tgt = TARGET.get(wk)
        tgain = st.mean(c[f"tact_{tgt}"] - c[f"single_{tgt}"] for c in cases) if tgt else float("nan")
        extra = st.mean(c["tact_cost"] - c["single_cost"] for c in cases)
        out.append(
            f"| {label_ds} | {label_w} | {len(cases)} "
            f"| {m('tact_precision'):.2f} / {m('tact_recall'):.2f} / {m('tact_f1'):.2f} / {m('tact_cost'):.3f} "
            f"| {m('single_precision'):.2f} / {m('single_recall'):.2f} / {m('single_f1'):.2f} / {m('single_cost'):.3f} "
            f"| {wins}–{ties}–{losses} | {gain:+.3f} | {f'{tgain:+.2f} ({tgt})' if tgt else '–'} | {extra:+.3f} "
            f"| {sign_test_p(wins, wins + losses):.3g} |")

    for ds, dname in list(DATASETS.items()) + [(None, "All")]:
        for wk in ("P", "R", "B"):
            cases = [r for r in rows if r["is_pipeline"] and r["weights"] == wk and (ds is None or r["dataset"] == ds)]
            block(cases, dname, WEIGHTS[wk][0], wk)
    allp = [r for r in rows if r["is_pipeline"]]
    block(allp, "All", "All", None)

    # --- Per-case detail -----------------------------------------------------------------------
    out.append("\n## Per-case detail (pipeline cases)\n")
    out.append("| Dataset | Q | Weights | Pipeline | Best single op | Pipeline P / R / F1 / $ | Single P / R / F1 / $ | Score pipe vs single |")
    out.append("|---|---|---|---|---|---|---|---|")
    for r in sorted(allp, key=lambda r: (list(DATASETS).index(r["dataset"]), int(r["query"]), "PRB".index(r["weights"]))):
        out.append(
            f"| {DATASETS[r['dataset']]} | Q{r['query']} | {r['weights']} | {r['tact_label']} | {r['single_label']} "
            f"| {r['tact_precision']:.2f} / {r['tact_recall']:.2f} / {r['tact_f1']:.2f} / {r['tact_cost']:.3f} "
            f"| {r['single_precision']:.2f} / {r['single_recall']:.2f} / {r['single_f1']:.2f} / {r['single_cost']:.3f} "
            f"| {r['s_tact']:.2f} vs {r['s_single']:.2f} |")

    (HERE / "results.md").write_text("\n".join(out) + "\n")
    print("\n".join(out[: out.index("\n## Per-case detail (pipeline cases)\n")]))
    make_figure(allp)


def make_figure(cases):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    COLORS = {"stl10": "#2a78d6", "coco": "#eb6834", "fsc147": "#1baf7a"}
    INK, MUTED = "#0b0b0b", "#52514e"
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), sharey=True)
    for ax, wk in zip(axes, ("P", "R", "B")):
        sub = [c for c in cases if c["weights"] == wk]
        for c in sub:
            col = COLORS[c["dataset"]]
            ax.plot([0, 1], [c["s_single"], c["s_tact"]], color=col, lw=1, alpha=0.45, zorder=2)
            ax.scatter([0, 1], [c["s_single"], c["s_tact"]], s=16, color=col, edgecolors="#fcfcfb",
                       linewidths=0.8, zorder=3)
        wins = sum(c["s_tact"] > c["s_single"] + EPS for c in sub)
        ax.set_title(f"{WEIGHTS[wk][0]}  (pipeline better: {wins}/{len(sub)})", fontsize=9, color=INK)
        ax.set_xticks([0, 1], ["Best single\noperator", "TACT\npipeline"], fontsize=8, color=MUTED)
        ax.set_xlim(-0.3, 1.3)
        ax.set_ylim(0, 1.02)
        ax.tick_params(axis="y", labelsize=7, colors=MUTED)
        ax.grid(axis="y", color="#e6e5e0", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#c9c8c2")
    axes[0].set_ylabel("Measured weighted score", fontsize=8, color=INK)
    handles = [Line2D([], [], color=COLORS[d], marker="o", lw=1, label=DATASETS[d]) for d in COLORS]
    fig.legend(handles=handles, fontsize=8, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"fig_single_vs_pipeline.{ext}", dpi=200)


if __name__ == "__main__":
    main()
