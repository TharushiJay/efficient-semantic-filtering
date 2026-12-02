"""Analysis for Ablation Experiment 1 (random schedule baseline, R-Uniform).

Reads results_<dataset>.csv (written by scripts/run_random_baseline.py) and TACT's selections
from tact.db, and produces Tables A and B of the plan (ablation-plan.md, Section 1) plus
Figure A. All scores use measured values against the ground truth, never TACT's estimates.

Usage:
    python analyze.py [--dataset coco]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
import statistics as st
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
DB = HERE.parents[1] / "tact-tunable-accuracy-cost-tradeoffs" / "tact.db"
WEIGHTS = {"Precision": (1, 0, 0), "Recall": (0, 1, 0), "Cost": (0, 0, 1), "Balanced": (0.5, 0.5, 0.2)}
SCALE_900 = 0.9


def score(w, p, r, cost, cost_max):
    t = sum(w)
    wp, wr, wc = (x / t for x in w)
    cost_term = 1 - min(1.0, max(0.0, cost / cost_max))
    return wp * p + wr * r + wc * cost_term


def sign_test_p(wins: int, n: int) -> float:
    """One-sided exact binomial P(X >= wins) under p = 0.5."""
    return sum(comb(n, k) for k in range(wins, n + 1)) / 2 ** n


def fmt(xs, d=2):
    return f"{st.mean(xs):.{d}f} ± {st.pstdev(xs):.{d}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="coco")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(HERE / f"results_{args.dataset}.csv")))
    for r in rows:
        for k in ("precision", "recall", "f1", "cost_usd"):
            r[k] = float(r[k])
        r["query"] = int(r["query"])
    queries = sorted({r["query"] for r in rows})
    by_q = {q: [r for r in rows if r["query"] == q] for q in queries}

    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    run_of = {q: int(by_q[q][0]["profiling_run_id"]) for q in queries}
    cost_max = {
        q: conn.execute("SELECT MAX(total_cost_usd) FROM schedule_estimates WHERE profiling_run_id = ?",
                        (run_of[q],)).fetchone()[0] * SCALE_900
        for q in queries
    }

    # TACT's executed selection for each query and weight setting.
    tact = {}
    for name, w in WEIGHTS.items():
        for q in queries:
            rec = conn.execute(
                """SELECT x.precision, x.recall, x.f1, x.total_cost_usd, e.schedule_key
                   FROM schedule_rankings r
                   JOIN schedule_estimates e ON e.id = r.schedule_estimate_id
                   JOIN execution_runs x ON x.profiling_run_id = r.profiling_run_id
                                        AND x.schedule_key = e.schedule_key
                                        AND x.included_profiling_sample = 1
                   WHERE r.profiling_run_id = ? AND r.weight_precision = ?
                     AND r.weight_recall = ? AND r.weight_cost = ?""",
                (run_of[q], *map(float, w)),
            ).fetchone()
            tact[(name, q)] = dict(rec)

    out = []
    k = len(by_q[queries[0]])
    out.append(f"# Experiment 1 results: random schedule baseline ({args.dataset.upper()})\n")
    out.append(f"{len(rows)} random draws ({len(queries)} queries × {k}); "
               f"{sum(int(r['reused']) for r in rows)} reused an existing execution.\n")
    out.append(f"Total execution cost of the random draws: ${sum(r['cost_usd'] for r in rows):.2f}\n")

    # --- Table A: averages (two-level: per query, then over queries) ----------------------------
    def qmeans(key):
        return [st.mean(r[key] for r in by_q[q]) for q in queries]

    allv = lambda key: [r[key] for r in rows]  # noqa: E731
    costs = allv("cost_usd")
    out.append("\n## Table A: average results (9 queries)\n")
    out.append("Random: mean of per-query means; ± is the standard deviation over all draws. "
               "TACT: mean over the 9 queries.\n")
    out.append("| System | Precision | Recall | F1 | Exec. cost mean / median ($) |")
    out.append("|---|---|---|---|---|")
    out.append(
        f"| Random (R-Uniform, {k} draws/query) | {st.mean(qmeans('precision')):.2f} ± {st.pstdev(allv('precision')):.2f} "
        f"| {st.mean(qmeans('recall')):.2f} ± {st.pstdev(allv('recall')):.2f} "
        f"| {st.mean(qmeans('f1')):.2f} ± {st.pstdev(allv('f1')):.2f} "
        f"| {st.mean(qmeans('cost_usd')):.3f} / {st.median(costs):.3f} |")
    first = [by_q[q][0] for q in queries if int(by_q[q][0]["draw_idx"]) == 0]
    out.append(
        f"| Random (K = 1 view, draw 0) | {fmt([r['precision'] for r in first])} | {fmt([r['recall'] for r in first])} "
        f"| {fmt([r['f1'] for r in first])} | {st.mean(r['cost_usd'] for r in first):.3f} / "
        f"{st.median(r['cost_usd'] for r in first):.3f} |")
    for name in WEIGHTS:
        t = [tact[(name, q)] for q in queries]
        out.append(
            f"| TACT-{name[0]} | {st.mean(x['precision'] for x in t):.2f} | {st.mean(x['recall'] for x in t):.2f} "
            f"| {st.mean(x['f1'] for x in t):.2f} | {st.mean(x['total_cost_usd'] for x in t):.3f} / "
            f"{st.median(x['total_cost_usd'] for x in t):.3f} |")

    # --- Table B: measured weighted score ---------------------------------------------------------
    out.append("\n## Table B: measured weighted score per weight setting\n")
    out.append("Score = w_p·Prec + w_r·Rec + w_c·(1 − Cost/Cost_max(q)), weights normalized; "
               "Cost_max(q) = max estimated candidate cost (900 images). Win rate = share of draws "
               "with score ≤ TACT's. Sign test: one-sided exact binomial over the 9 queries "
               "(TACT score > mean random score).\n")
    out.append("| Weights | TACT score | Random score (μ ± σ) | Gap | Mean win rate | Queries TACT > random mean | Sign test p | K = 1 view: TACT wins |")
    out.append("|---|---|---|---|---|---|---|---|")
    per_query = {}
    for name, w in WEIGHTS.items():
        ts, rm, wr, beats, k1 = [], [], [], 0, 0
        all_rand = []
        for q in queries:
            t = tact[(name, q)]
            tsc = score(w, t["precision"], t["recall"], t["total_cost_usd"], cost_max[q])
            rsc = [score(w, r["precision"], r["recall"], r["cost_usd"], cost_max[q]) for r in by_q[q]]
            ts.append(tsc)
            rm.append(st.mean(rsc))
            all_rand += rsc
            wr.append(sum(s <= tsc + 1e-12 for s in rsc) / len(rsc))
            beats += tsc > st.mean(rsc)
            d0 = [s for s, r in zip(rsc, by_q[q]) if int(r["draw_idx"]) == 0][0]
            k1 += tsc > d0
            per_query[(name, q)] = (tsc, rsc)
        gap = st.mean(ts) - st.mean(rm)
        out.append(
            f"| {name} {w} | {st.mean(ts):.3f} | {st.mean(rm):.3f} ± {st.pstdev(all_rand):.3f} | {gap:+.3f} "
            f"| {st.mean(wr):.0%} | {beats}/9 | {sign_test_p(beats, 9):.3f} | {k1}/9 |")

    # --- Per-query detail ------------------------------------------------------------------------
    out.append("\n## Per-query detail\n")
    out.append("| Query | Predicate | Random F1 (mean, min–max) | Random cost mean ($) | "
               + " | ".join(f"{n[0]}: TACT score / random mean / win rate" for n in WEIGHTS) + " |")
    out.append("|---|---|---|---|" + "---|" * len(WEIGHTS))
    for q in queries:
        f1s = [r["f1"] for r in by_q[q]]
        cells = []
        for name in WEIGHTS:
            tsc, rsc = per_query[(name, q)]
            cells.append(f"{tsc:.2f} / {st.mean(rsc):.2f} / {sum(s <= tsc + 1e-12 for s in rsc) / len(rsc):.0%}")
        out.append(f"| Q{q} | {by_q[q][0]['predicate']} | {st.mean(f1s):.2f} ({min(f1s):.2f}–{max(f1s):.2f}) "
                   f"| {st.mean(r['cost_usd'] for r in by_q[q]):.3f} | " + " | ".join(cells) + " |")

    # --- Draws by schedule type -----------------------------------------------------------------
    def stype(key):
        parts = key.split("|")
        if len(parts) > 1:
            kinds = {json.loads(parts[0])["kind"], json.loads(parts[2])["kind"]}
            return ("Emb–LLM" if "embedding" in kinds else "LLM–LLM") + f" pair ({parts[1]})"
        o = json.loads(key)
        rep = "Repeated" if o.get("repeats", 1) == 2 else "Single"
        return f"{rep} {'embedding' if o['kind'] == 'embedding' else 'LLM'}"
    out.append("\n## Random draws by schedule type\n")
    out.append("| Type | Draws | Precision | Recall | F1 | Cost mean ($) |")
    out.append("|---|---|---|---|---|---|")
    types = {}
    for r in rows:
        types.setdefault(stype(r["schedule_key"]), []).append(r)
    for t, rs in sorted(types.items(), key=lambda kv: -len(kv[1])):
        out.append(f"| {t} | {len(rs)} | {st.mean(r['precision'] for r in rs):.2f} | {st.mean(r['recall'] for r in rs):.2f} "
                   f"| {st.mean(r['f1'] for r in rs):.2f} | {st.mean(r['cost_usd'] for r in rs):.3f} |")

    # Estimated vs measured cost of the random draws (feeds Experiment 3).
    est = [float(r["est_cost_usd_900"]) for r in rows]
    nz = [(e, r["cost_usd"]) for e, r in zip(est, rows) if e > 0]
    out.append(f"\nCost estimate check: estimated total ${sum(est):.2f}, measured total ${sum(costs):.2f}; "
               f"median measured/estimated ratio over {len(nz)} LLM draws: {st.median(m / e for e, m in nz):.2f}.\n")

    (HERE / f"results_{args.dataset}.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))
    make_figure(per_query, queries, args.dataset)


def make_figure(per_query, queries, dataset):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    TACT_C, RAND_C, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.9), sharey=True)
    for ax, name in zip(axes, WEIGHTS):
        for i, q in enumerate(queries):
            tsc, rsc = per_query[(name, q)]
            ax.scatter([i + 1] * len(rsc), rsc, s=14, color=RAND_C, alpha=0.55, linewidths=0,
                       label="Random draw" if i == 0 else None, zorder=2)
            ax.plot([i + 0.7, i + 1.3], [st.mean(rsc)] * 2, color=RAND_C, lw=2,
                    label="Random mean" if i == 0 else None, zorder=3)
            ax.scatter([i + 1], [tsc], s=46, marker="D", color=TACT_C, edgecolors="#fcfcfb", linewidths=1.5,
                       label="TACT" if i == 0 else None, zorder=4)
        ax.set_title(name, fontsize=10, color=INK)
        ax.set_xticks(range(1, len(queries) + 1), [f"Q{q}" for q in queries], fontsize=7, color=MUTED)
        ax.tick_params(axis="y", labelsize=7, colors=MUTED)
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", color="#e6e5e0", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#c9c8c2")
    axes[0].set_ylabel("Measured weighted score", fontsize=8, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, frameon=False, loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"fig_random_baseline_{dataset}.{ext}", dpi=200)


if __name__ == "__main__":
    main()
