"""Analysis for Ablation Experiment 3: estimated vs. measured metrics of the selected schedules.

Offline: reads tact.db only, makes no LLM calls. For every selected schedule (108 selections,
deduplicated to distinct schedules), compares the optimizer's estimated precision, recall, and
cost with the values measured on the schedule's own output for the images outside the profiling
sample, and breaks the gap down by recomputing the estimate step by step:

    E0  upper bounds, reference labels, estimated selectivity   (what the optimizer used)
    E1  point estimates, reference labels, estimated selectivity (removes the confidence bounds)
    E2  point estimates, ground-truth labels on the sample       (removes reference-label noise)

Optional group: the Experiment 1 random draws (COCO), as schedules the optimizer did not pick.
Paper: Section 9; see README.md, "Reproducing the paper".

Usage:
    python analyze.py
"""
from __future__ import annotations

import csv
import json
import math
import sqlite3
import statistics as st
import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from scipy.stats import spearmanr  # noqa: E402

from baselines.queries import dataset_queries, positive_ids  # noqa: E402
from tact.datasets.catalog import scan_dataset  # noqa: E402
from tact.datasets.registry import DatasetRegistry  # noqa: E402
from tact.operators.types import operator_cache_key  # noqa: E402
from tact.optimizer.estimator import estimate_pair  # noqa: E402
from tact.persistence import repository  # noqa: E402
from tact.pipeline import _profile_lookup, load_profiling_result  # noqa: E402
from tact.stats import HoeffdingCI  # noqa: E402
from tact.operators.types import operator_from_dict, Schedule  # noqa: E402

DATASETS = {"stl10": "STL-10", "coco": "COCO", "fsc147": "FSC-147"}
QTYPE = {1: "Atomic", 2: "Atomic", 3: "Atomic", 4: "Disjunction", 5: "Disjunction", 6: "Disjunction",
         7: "Negation", 8: "Negation", 9: "Negation"}
EPS = 1e-9


def schedule_from_key(key: str) -> Schedule:
    parts = key.split("|")
    a = operator_from_dict(json.loads(parts[0]))
    if len(parts) == 1:
        return Schedule(op_a=a)
    return Schedule(op_a=a, op_b=operator_from_dict(json.loads(parts[2])), mode=parts[1])


def schedule_type(s: Schedule) -> str:
    if s.op_b is not None:
        n_llm = sum(op.kind == "grid_llm" for op in (s.op_a, s.op_b))
        return f"{'LLM–LLM' if n_llm == 2 else 'Emb–LLM'} pair ({s.mode})"
    kind = "LLM" if s.op_a.kind == "grid_llm" else "embedding"
    return f"{'Repeated' if s.op_a.repeats > 1 else 'Single'} {kind}"


def point(ci: HoeffdingCI | None) -> HoeffdingCI | None:
    return None if ci is None else replace(ci, lo=ci.mean, hi=ci.mean, eps=0.0)


def rate_ci(values: list[int]) -> HoeffdingCI | None:
    if not values:
        return None
    m = sum(values) / len(values)
    return HoeffdingCI(n=len(values), mean=m, eps=0.0, lo=m, hi=m)


class QueryContext:
    """Profiles, sample, and ground truth for one query, plus the E0/E1/E2 estimators."""

    def __init__(self, conn, ds: str, query):
        self.dataset = DatasetRegistry.load().get(ds)
        self.records = scan_dataset(self.dataset)
        self.run_id = conn.execute(
            "SELECT id FROM profiling_runs WHERE dataset = ? AND predicate = ?", (ds, query.predicate)
        ).fetchone()[0]
        self.prof = load_profiling_result(conn, self.dataset, self.run_id)
        self.sample_ids = {r.image_id for r in self.prof.sample}
        self.gt_pos = positive_ids(self.dataset, query)
        self.n_ref_pos = sum(self.prof.gt_labels.values())
        self.scale = (len(self.records) - len(self.prof.sample)) / len(self.records)

        labelled = [i for i in self.sample_ids if i in self.prof.gt_labels]
        self.true_pi_sample = sum(i in self.gt_pos for i in labelled) / len(labelled)
        rest = [r.image_id for r in self.records if r.image_id not in self.sample_ids]
        self.true_pi_rest = sum(i in self.gt_pos for i in rest) / len(rest)

        # E2 profiles: point rates recomputed against the ground truth on the sample.
        ids = {row["operator_key"]: row["id"] for row in conn.execute(
            "SELECT id, operator_key FROM operator_profiles WHERE profiling_run_id = ?", (self.run_id,))}
        gt_profiles = []
        for p in self.prof.profiles:
            obs = conn.execute(
                "SELECT image_id, predicted FROM operator_image_observations "
                "WHERE operator_profile_id = ? AND predicted IS NOT NULL",
                (ids[operator_cache_key(p.operator)],),
            ).fetchall()
            fp = [o["predicted"] for o in obs if o["image_id"] not in self.gt_pos]
            fn = [1 - o["predicted"] for o in obs if o["image_id"] in self.gt_pos]
            gt_profiles.append(replace(p, fpr=rate_ci(fp), fnr=rate_ci(fn)))

        self.lookups = {
            "E0": _profile_lookup(self.prof.profiles),
            "E1": _profile_lookup([replace(p, fpr=point(p.fpr), fnr=point(p.fnr)) for p in self.prof.profiles]),
            "E2": _profile_lookup(gt_profiles),
        }
        self.pis = {"E0": self.prof.positive_ratio, "E1": self.prof.positive_ratio, "E2": self.true_pi_sample}

    def estimate(self, step: str, s: Schedule):
        lk = self.lookups[step]
        a = lk[operator_cache_key(s.op_a)]
        b = lk[operator_cache_key(s.op_b)] if s.op_b is not None else None
        e = estimate_pair(a, b, s.mode, len(self.records), self.pis[step], len(self.prof.sample))
        return e.precision, e.recall, e.total_cost_usd * self.scale

    def measured(self, conn, ds: str, predicate: str, key: str, s: Schedule):
        rec = repository.find_execution_run(conn, ds, predicate, self.run_id, key)
        stages = {}
        for row in conn.execute(
            "SELECT stage_index, image_id FROM execution_image_results "
            "WHERE execution_run_id = ? AND outcome = 'survived'", (rec["id"],)):
            stages.setdefault(row["stage_index"], set()).add(row["image_id"])
        if s.op_b is None:
            out = stages.get(0, set())
        elif s.mode == "AND":
            out = stages.get(1, set())
        else:
            out = stages.get(0, set()) | stages.get(1, set())
        assert not (out & self.sample_ids)
        rest_pos = {r.image_id for r in self.records if r.image_id not in self.sample_ids} & self.gt_pos
        tp = len(out & rest_pos)
        prec = tp / len(out) if out else 0.0
        rec_ = tp / len(rest_pos) if rest_pos else 0.0
        return prec, rec_, rec["total_cost_usd"], rec["id"]


def summarize(items, label, out):
    """items: dicts with est_*, meas_* for precision, recall, cost."""
    out.append(f"| {label} | {len(items)} | " + " | ".join(
        cell(items, m) for m in ("precision", "recall", "cost")) + " |")


def cell(items, m):
    est = [i[f"E0_{m}"] for i in items]
    meas = [i[f"meas_{m}"] for i in items]
    if m == "cost":
        llm = [i for i in items if i["E0_cost"] > 0]
        cons = sum(i["meas_cost"] <= i["E0_cost"] * (1 + 1e-6) for i in llm)
        ratios = [i["meas_cost"] / i["E0_cost"] for i in llm]
        if not llm:
            return "– (all free)"
        return (f"{st.mean(est):.3f} → {st.mean(meas):.3f}; ratio {st.median(ratios):.2f} "
                f"[{min(ratios):.2f}–{max(ratios):.2f}]; ≤ est {cons}/{len(llm)}")
    cons = sum(b >= a - EPS for a, b in zip(est, meas))
    mae = st.mean(abs(b - a) for a, b in zip(est, meas))
    return f"{st.mean(est):.2f} → {st.mean(meas):.2f}; MAE {mae:.2f}; ≥ est {cons}/{len(items)}"


def main() -> None:
    conn = sqlite3.connect(REPO / "tact.db")
    conn.row_factory = sqlite3.Row

    items, contexts = [], {}
    for ds in DATASETS:
        for q in dataset_queries(ds):
            ctx = QueryContext(conn, ds, q)
            contexts[(ds, q.number)] = ctx
            sel = conn.execute(
                """SELECT DISTINCT e.schedule_key FROM schedule_rankings r
                   JOIN schedule_estimates e ON e.id = r.schedule_estimate_id
                   WHERE r.profiling_run_id = ?""", (ctx.run_id,)).fetchall()
            weights_of = {}
            for row in conn.execute(
                    """SELECT e.schedule_key, r.weight_precision wp, r.weight_recall wr, r.weight_cost wc
                       FROM schedule_rankings r JOIN schedule_estimates e ON e.id = r.schedule_estimate_id
                       WHERE r.profiling_run_id = ?""", (ctx.run_id,)):
                w = (row["wp"], row["wr"], row["wc"])
                name = {(1, 0, 0): "P", (0, 1, 0): "R", (0, 0, 1): "C"}.get(w, "B")
                weights_of.setdefault(row["schedule_key"], []).append(name)
            for (key,) in sel:
                items.append(make_item(conn, ctx, ds, q, key, "selected", weights_of[key]))

    # E0 must reproduce the stored estimates.
    for i in items:
        stored = conn.execute(
            "SELECT precision, recall, total_cost_usd FROM schedule_estimates WHERE profiling_run_id = ? AND schedule_key = ?",
            (i["run_id"], i["key"])).fetchone()
        assert math.isclose(stored["precision"], i["E0_precision"], abs_tol=1e-9)
        assert math.isclose(stored["recall"], i["E0_recall"], abs_tol=1e-9)
        assert math.isclose(stored["total_cost_usd"] * contexts[(i["ds"], i["q"])].scale, i["E0_cost"], rel_tol=1e-9)

    # Optional group: Experiment 1 random draws (COCO).
    rand = []
    draws_path = HERE.parent / "random_baseline" / "results_coco.csv"
    if draws_path.exists():
        seen = set()
        for r in csv.DictReader(open(draws_path)):
            q = int(r["query"])
            if (q, r["schedule_key"]) in seen:
                continue
            seen.add((q, r["schedule_key"]))
            query = next(x for x in dataset_queries("coco") if x.number == q)
            rand.append(make_item(conn, contexts[("coco", q)], "coco", query, r["schedule_key"], "random", []))

    write_report(items, rand, contexts)
    with open(HERE / "estimates_vs_measured.csv", "w", newline="") as f:
        keys = [k for k in items[0] if k != "weights"] + ["weights"]
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for i in items + rand:
            w.writerow({**i, "weights": ",".join(i["weights"])})
    make_figure(items, rand)


def make_item(conn, ctx, ds, q, key, group, weights):
    s = schedule_from_key(key)
    item = {"group": group, "ds": ds, "q": q.number, "qtype": QTYPE[q.number], "run_id": ctx.run_id,
            "key": key, "type": schedule_type(s), "weights": weights, "n_ref_pos": ctx.n_ref_pos,
            "pi_hat": ctx.prof.positive_ratio, "pi_true_rest": ctx.true_pi_rest}
    for step in ("E0", "E1", "E2"):
        p, r, c = ctx.estimate(step, s)
        item.update({f"{step}_precision": p, f"{step}_recall": r, f"{step}_cost": c})
    p, r, c, rid = ctx.measured(conn, ds, q.predicate, key, s)
    item.update({"meas_precision": p, "meas_recall": r, "meas_cost": c, "exec_run_id": rid})
    return item


def write_report(items, rand, contexts):
    out = ["# Experiment 3 results: estimated vs. measured metrics of the selected schedules\n"]
    out.append(f"{len(items)} distinct selected schedules (from 108 selections), all three datasets. "
               "Measured precision and recall are computed on each schedule's own output for the 900 "
               "images outside the profiling sample (without the sample's reference positives), against "
               "the ground truth. Costs are for those 900 images. E0 reproduces the stored estimates "
               "exactly for every schedule.\n")
    out.append("Cell format: mean estimated → mean measured; MAE; number of schedules where the "
               "estimate is conservative (measured ≥ estimated for precision/recall). For cost: median "
               "measured/estimated ratio [min–max] and number with measured ≤ estimated, over "
               "schedules that call an LLM.\n")

    def table(title, groups):
        out.append(f"\n## {title}\n")
        out.append("| Group | n | Precision | Recall | Cost ($, 900 images) |")
        out.append("|---|---|---|---|---|")
        for label, its in groups:
            if its:
                summarize(its, label, out)

    table("Table F: overall and per dataset",
          [("All selected", items)] + [(DATASETS[d], [i for i in items if i["ds"] == d]) for d in DATASETS]
          + [("Random draws (Exp. 1, COCO)", rand)])
    table("By weight setting (a schedule counts once per setting that selected it)",
          [(n, [i for i in items if w in i["weights"]]) for w, n in
           (("P", "Precision"), ("R", "Recall"), ("C", "Cost"), ("B", "Balanced"))])
    types = sorted({i["type"] for i in items})
    table("By schedule type", [(t, [i for i in items if i["type"] == t]) for t in types])
    table("By query type", [(t, [i for i in items if i["qtype"] == t]) for t in ("Atomic", "Disjunction", "Negation")])
    table("By reference positives in the profiling sample",
          [("< 15", [i for i in items if i["n_ref_pos"] < 15]),
           ("15–50", [i for i in items if 15 <= i["n_ref_pos"] <= 50]),
           ("> 50", [i for i in items if i["n_ref_pos"] > 50])])

    out.append("\n## Rank correlation (Spearman) between estimated and measured, per breakdown step\n")
    out.append("The optimizer only needs the order of candidates to be right, so this shows whether the "
               "estimates rank schedules correctly. Cells: E0 / E1 / E2.\n")
    out.append("| Group | Precision | Recall | Cost |")
    out.append("|---|---|---|---|")
    for label, its in [("All selected", items)] + [(DATASETS[d], [i for i in items if i["ds"] == d]) for d in DATASETS] \
            + [("Random draws (COCO)", rand)]:
        if len(its) < 3:
            continue
        cells = []
        for m in ("precision", "recall", "cost"):
            rhos = [spearmanr([i[f"{s}_{m}"] for i in its], [i[f"meas_{m}"] for i in its]).statistic
                    for s in ("E0", "E1", "E2")]
            cells.append(" / ".join(f"{r:.2f}" for r in rhos))
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    if rand:
        near0 = sum(i["E0_precision"] < 0.01 for i in rand)
        out.append(f"\nWith upper bounds (E0), {near0}/{len(rand)} random schedules have an estimated "
                   f"precision below 0.01, which removes the precision ranking among them.\n")

    out.append("\n## Table G: breakdown of the gap (mean measured − estimated)\n")
    out.append("E0: upper bounds + reference labels (optimizer). E1: point estimates + reference labels. "
               "E2: point estimates + ground-truth labels on the sample. Positive = measured above the "
               "estimate. The drop from one row to the next is the part of the gap explained by that step.\n")
    out.append("| Step | Group | Precision gap | Recall gap | Cost ratio (median meas/est, LLM schedules) | Precision MAE | Recall MAE |")
    out.append("|---|---|---|---|---|---|---|")
    for label, its in [("All selected", items)] + [(DATASETS[d], [i for i in items if i["ds"] == d]) for d in DATASETS] \
            + [("Random (COCO)", rand)]:
        if not its:
            continue
        for step in ("E0", "E1", "E2"):
            pg = st.mean(i["meas_precision"] - i[f"{step}_precision"] for i in its)
            rg = st.mean(i["meas_recall"] - i[f"{step}_recall"] for i in its)
            pm = st.mean(abs(i["meas_precision"] - i[f"{step}_precision"]) for i in its)
            rm = st.mean(abs(i["meas_recall"] - i[f"{step}_recall"]) for i in its)
            llm = [i for i in its if i[f"{step}_cost"] > 0]
            cr = st.median(i["meas_cost"] / i[f"{step}_cost"] for i in llm) if llm else float("nan")
            out.append(f"| {step} | {label} | {pg:+.3f} | {rg:+.3f} | {cr:.2f} | {pm:.3f} | {rm:.3f} |")

    over = sum(c.prof.positive_ratio > c.true_pi_rest + EPS for c in contexts.values())
    out.append(f"\nSelectivity: the reference-label estimate π̂ exceeds the true selectivity of the 900 "
               f"unprofiled images on {over}/27 queries (mean π̂ {st.mean(c.prof.positive_ratio for c in contexts.values()):.3f} "
               f"vs. mean true π {st.mean(c.true_pi_rest for c in contexts.values()):.3f}).\n")
    viol = [i for i in items if i["meas_precision"] < i["E0_precision"] - EPS]
    viol_over = sum(i["pi_hat"] > i["pi_true_rest"] + EPS for i in viol)
    out.append(f"Precision violations (measured < estimated): {len(viol)}; on queries with π̂ > π: {viol_over}.\n")
    rviol = [i for i in items if i["meas_recall"] < i["E0_recall"] - EPS]
    out.append("Recall violations: " + (", ".join(f"{DATASETS[i['ds']]} Q{i['q']}" for i in rviol) or "none") + ".\n")

    out.append("\n## Appendix: all selected schedules\n")
    out.append("| Dataset | Q | Selected by | Schedule type | Est. P / R / $ | Meas. P / R / $ |")
    out.append("|---|---|---|---|---|---|")
    for i in sorted(items, key=lambda i: (list(DATASETS).index(i["ds"]), i["q"], i["weights"])):
        out.append(f"| {DATASETS[i['ds']]} | Q{i['q']} | {','.join(i['weights'])} | {i['type']} "
                   f"| {i['E0_precision']:.2f} / {i['E0_recall']:.2f} / {i['E0_cost']:.3f} "
                   f"| {i['meas_precision']:.2f} / {i['meas_recall']:.2f} / {i['meas_cost']:.3f} |")

    (HERE / "results.md").write_text("\n".join(out) + "\n")
    print("\n".join(out[: out.index("\n## Appendix: all selected schedules\n")]))


def make_figure(items, rand):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    COLORS = {"stl10": "#2a78d6", "coco": "#eb6834", "fsc147": "#1baf7a"}
    INK, MUTED = "#0b0b0b", "#52514e"
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    for ax, m, title in zip(axes, ("precision", "recall", "cost"), ("Precision", "Recall", "Execution cost ($)")):
        pts = items if m != "cost" else [i for i in items if i["E0_cost"] > 0]
        for i in pts:
            ax.scatter(i[f"E0_{m}"], i[f"meas_{m}"], s=18, color=COLORS[i["ds"]], alpha=0.8,
                       edgecolors="#fcfcfb", linewidths=0.6, zorder=3)
        if m == "cost":
            vals = [v for i in pts for v in (i["E0_cost"], i["meas_cost"])]
            lo, hi = min(vals) * 0.7, max(vals) * 1.4
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"{title}  (LLM schedules, n={len(pts)})", fontsize=9, color=INK)
        else:
            lo, hi = 0, 1.02
            ax.set_title(f"{title}  (n={len(pts)})", fontsize=9, color=INK)
        ax.plot([lo, hi], [lo, hi], color="#9c9b95", lw=1, ls="--", zorder=2)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("Estimated", fontsize=8, color=MUTED)
        ax.tick_params(labelsize=7, colors=MUTED)
        ax.grid(color="#e6e5e0", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#c9c8c2")
    axes[0].set_ylabel("Measured", fontsize=8, color=INK)
    handles = [Line2D([], [], color=COLORS[d], marker="o", lw=0, label=DATASETS[d]) for d in COLORS]
    handles.append(Line2D([], [], color="#9c9b95", ls="--", lw=1, label="measured = estimated"))
    fig.legend(handles=handles, fontsize=8, frameon=False, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"fig_estimated_vs_measured.{ext}", dpi=200)


if __name__ == "__main__":
    main()
