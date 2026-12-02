"""Typed read/write functions — the ONE shared surface every module uses to touch the DB.
Grows one function group per phase, as each phase's tables come into use; nothing outside this
module writes raw SQL against tact.db."""
from __future__ import annotations

import json
import sqlite3

from tact.datasets.catalog import ImageRecord
from tact.datasets.registry import Dataset
from tact.execution.engine import ExecutionResult, StageResult
from tact.operators.types import (
    GridLLMOperator, Operator, operator_cache_key, operator_from_dict, operator_to_dict,
    schedule_to_dict,
)
from tact.optimizer.estimator import ScheduleEstimate
from tact.optimizer.ranking import Weights
from tact.profiling.engine import ImageObservation, OperatorProfile
from tact.profiling.reference_model import PseudoGroundTruthLabel
from tact.stats import HoeffdingCI

# --- datasets / dataset_images (Phase 0) ------------------------------------------------------


def upsert_dataset(conn: sqlite3.Connection, dataset: Dataset) -> None:
    conn.execute(
        "INSERT INTO datasets (name, root_path, description) VALUES (?, ?, ?) "
        "ON CONFLICT(name) DO UPDATE SET root_path=excluded.root_path, description=excluded.description",
        (dataset.name, str(dataset.root_path), dataset.description),
    )
    conn.commit()


def upsert_dataset_images(conn: sqlite3.Connection, records: list[ImageRecord]) -> None:
    conn.executemany(
        "INSERT INTO dataset_images (dataset, image_id, category) VALUES (?, ?, ?) "
        "ON CONFLICT(dataset, image_id) DO UPDATE SET category=excluded.category",
        [(r.dataset, r.image_id, r.category) for r in records],
    )
    conn.commit()


def count_dataset_images(conn: sqlite3.Connection, dataset_name: str) -> int:
    row = conn.execute(
        "SELECT COUNT(*) AS n FROM dataset_images WHERE dataset = ?", (dataset_name,)
    ).fetchone()
    return row["n"]


# --- reference_runs / pseudo_gt_labels / profiling_runs / operator_profiles (Phase 4) ---------


def insert_reference_run(
    conn: sqlite3.Connection, *, dataset: str, predicate: str, reference_model: str,
    sample_percent: float, sample_seed: int | None, n_images: int,
    total_cost_usd: float, total_time_sec: float,
) -> int:
    cur = conn.execute(
        "INSERT INTO reference_runs "
        "(dataset, predicate, reference_model, sample_percent, sample_seed, n_images, "
        " total_cost_usd, total_time_sec, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))",
        (dataset, predicate, reference_model, sample_percent, sample_seed, n_images,
         total_cost_usd, total_time_sec),
    )
    conn.commit()
    return cur.lastrowid


def insert_pseudo_gt_labels(
    conn: sqlite3.Connection, reference_run_id: int, labels: list[PseudoGroundTruthLabel]
) -> None:
    conn.executemany(
        "INSERT INTO pseudo_gt_labels "
        "(reference_run_id, image_id, response_text, contains_predicate, cost_usd, time_sec, error) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            (
                reference_run_id, label.image_id, label.response_text,
                None if label.contains_predicate is None else int(label.contains_predicate),
                label.cost_usd, label.time_sec, label.error,
            )
            for label in labels
        ],
    )
    conn.commit()


def insert_profiling_run(
    conn: sqlite3.Connection, *, dataset: str, predicate: str, reference_run_id: int
) -> int:
    cur = conn.execute(
        "INSERT INTO profiling_runs (dataset, predicate, reference_run_id, created_at) "
        "VALUES (?, ?, ?, datetime('now'))",
        (dataset, predicate, reference_run_id),
    )
    conn.commit()
    return cur.lastrowid


def insert_operator_profile(conn: sqlite3.Connection, profile: OperatorProfile) -> int:
    fpr, fnr = profile.fpr, profile.fnr
    conn.execute(
        "INSERT INTO operator_profiles "
        "(profiling_run_id, operator_key, operator_json, n_samples, "
        " fpr_mean, fpr_eps, fpr_lo, fpr_hi, fnr_mean, fnr_eps, fnr_lo, fnr_hi, "
        " cost_usd_total, cost_usd_per_image, time_sec_total, score_cutoff, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now')) "
        "ON CONFLICT(profiling_run_id, operator_key) DO UPDATE SET "
        "n_samples=excluded.n_samples, "
        "fpr_mean=excluded.fpr_mean, fpr_eps=excluded.fpr_eps, fpr_lo=excluded.fpr_lo, fpr_hi=excluded.fpr_hi, "
        "fnr_mean=excluded.fnr_mean, fnr_eps=excluded.fnr_eps, fnr_lo=excluded.fnr_lo, fnr_hi=excluded.fnr_hi, "
        "cost_usd_total=excluded.cost_usd_total, cost_usd_per_image=excluded.cost_usd_per_image, "
        "time_sec_total=excluded.time_sec_total, score_cutoff=excluded.score_cutoff",
        (
            profile.profiling_run_id,
            operator_cache_key(profile.operator),
            json.dumps(operator_to_dict(profile.operator), sort_keys=True),
            profile.n_samples,
            fpr.mean if fpr else None, fpr.eps if fpr else None, fpr.lo if fpr else None, fpr.hi if fpr else None,
            fnr.mean if fnr else None, fnr.eps if fnr else None, fnr.lo if fnr else None, fnr.hi if fnr else None,
            profile.cost_usd_total, profile.cost_usd_per_image, profile.time_sec_total,
            profile.score_cutoff,
        ),
    )
    profile_id = conn.execute(
        "SELECT id FROM operator_profiles WHERE profiling_run_id = ? AND operator_key = ?",
        (profile.profiling_run_id, operator_cache_key(profile.operator)),
    ).fetchone()["id"]

    # Re-profiling the same operator in the same run replaces its observations wholesale.
    conn.execute("DELETE FROM operator_image_observations WHERE operator_profile_id = ?", (profile_id,))
    conn.executemany(
        "INSERT INTO operator_image_observations "
        "(operator_profile_id, image_id, reference_label, predicted, call_index, cell_index, score) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            (
                profile_id, o.image_id, int(o.reference_label),
                None if o.predicted is None else int(o.predicted),
                o.call_index, o.cell_index, o.score,
            )
            for o in profile.observations
        ],
    )
    conn.commit()
    return profile_id


def get_operator_profile_row(conn: sqlite3.Connection, profiling_run_id: int, operator: Operator) -> sqlite3.Row:
    return conn.execute(
        "SELECT * FROM operator_profiles WHERE profiling_run_id = ? AND operator_key = ?",
        (profiling_run_id, operator_cache_key(operator)),
    ).fetchone()


def get_image_observations(
    conn: sqlite3.Connection, profiling_run_id: int, operator: Operator
) -> list[ImageObservation]:
    rows = conn.execute(
        "SELECT o.* FROM operator_image_observations o "
        "JOIN operator_profiles p ON p.id = o.operator_profile_id "
        "WHERE p.profiling_run_id = ? AND p.operator_key = ? "
        "ORDER BY o.call_index, o.cell_index, o.image_id",
        (profiling_run_id, operator_cache_key(operator)),
    ).fetchall()
    return [
        ImageObservation(
            image_id=r["image_id"], reference_label=bool(r["reference_label"]),
            predicted=None if r["predicted"] is None else bool(r["predicted"]),
            call_index=r["call_index"], cell_index=r["cell_index"], score=r["score"],
        )
        for r in rows
    ]


# --- reusing a finished profiling run ----------------------------------------------------------


def find_profiling_run(
    conn: sqlite3.Connection, *, dataset: str, predicate: str, reference_model: str,
    operators: list[Operator], sample_percent: float, sample_seed: int | None,
) -> int | None:
    """The newest profiling run that can stand in for profiling `operators` again, or None.

    A run matches when its dataset, predicate, reference model, sample percent, and sample seed
    are the same, and it profiled exactly this operator set: no operator missing (a run that
    stopped partway), none extra. It must also have succeeded: every language-model operator
    has at least one FPR or FNR sample, so a run whose calls for some operator all failed is
    skipped. Operator keys are rebuilt from the stored operator JSON rather than read from
    `operator_key`, so runs recorded before a field was added still compare equal."""
    wanted = {operator_cache_key(op) for op in operators}
    candidates = conn.execute(
        "SELECT p.id FROM profiling_runs p JOIN reference_runs r ON r.id = p.reference_run_id "
        "WHERE p.dataset = ? AND p.predicate = ? AND r.reference_model = ? "
        "AND r.sample_percent = ? AND r.sample_seed IS ? "
        "ORDER BY p.id DESC",
        (dataset, predicate, reference_model, sample_percent, sample_seed),
    ).fetchall()
    for candidate in candidates:
        rows = conn.execute(
            "SELECT operator_json, fpr_mean, fnr_mean FROM operator_profiles WHERE profiling_run_id = ?",
            (candidate["id"],),
        ).fetchall()
        found = {}
        for row in rows:
            operator = operator_from_dict(json.loads(row["operator_json"]))
            found[operator_cache_key(operator)] = (operator, row)
        if set(found) != wanted:
            continue
        failed = any(
            isinstance(operator, GridLLMOperator)
            and row["fpr_mean"] is None and row["fnr_mean"] is None
            for operator, row in found.values()
        )
        if not failed:
            return candidate["id"]
    return None


def get_operator_profiles(conn: sqlite3.Connection, profiling_run_id: int) -> list[OperatorProfile]:
    """The run's profiles in the order they were profiled. Observations are not loaded; the
    optimizer and execution need only the rates, cost, and score cutoff. A rate's sample count
    is recounted from the stored observations, since operator_profiles does not keep it."""
    profiles = []
    for row in conn.execute(
        "SELECT * FROM operator_profiles WHERE profiling_run_id = ? ORDER BY id", (profiling_run_id,)
    ).fetchall():
        counts = conn.execute(
            "SELECT SUM(reference_label = 0) AS n_neg, SUM(reference_label = 1) AS n_pos "
            "FROM operator_image_observations WHERE operator_profile_id = ? AND predicted IS NOT NULL",
            (row["id"],),
        ).fetchone()
        profiles.append(OperatorProfile(
            operator=operator_from_dict(json.loads(row["operator_json"])),
            profiling_run_id=profiling_run_id,
            n_samples=row["n_samples"],
            fpr=_ci_from_row(row, "fpr", counts["n_neg"] or 0),
            fnr=_ci_from_row(row, "fnr", counts["n_pos"] or 0),
            cost_usd_total=row["cost_usd_total"],
            cost_usd_per_image=row["cost_usd_per_image"],
            time_sec_total=row["time_sec_total"],
            score_cutoff=row["score_cutoff"],
        ))
    return profiles


def _ci_from_row(row: sqlite3.Row, prefix: str, n: int) -> HoeffdingCI | None:
    if row[f"{prefix}_mean"] is None:
        return None
    return HoeffdingCI(
        n=n, mean=row[f"{prefix}_mean"], eps=row[f"{prefix}_eps"],
        lo=row[f"{prefix}_lo"], hi=row[f"{prefix}_hi"],
    )


def get_profiling_run(conn: sqlite3.Connection, profiling_run_id: int) -> sqlite3.Row:
    """The profiling run joined with its reference run's settings."""
    row = conn.execute(
        "SELECT p.id, p.dataset, p.predicate, p.reference_run_id, p.created_at, "
        "r.reference_model, r.sample_percent, r.sample_seed "
        "FROM profiling_runs p JOIN reference_runs r ON r.id = p.reference_run_id WHERE p.id = ?",
        (profiling_run_id,),
    ).fetchone()
    if row is None:
        raise ValueError(f"No profiling run with id {profiling_run_id}")
    return row


def get_pseudo_gt_labels(conn: sqlite3.Connection, reference_run_id: int) -> dict[str, bool | None]:
    """image_id -> reference label, None where the reference call failed."""
    return {
        row["image_id"]: None if row["contains_predicate"] is None else bool(row["contains_predicate"])
        for row in conn.execute(
            "SELECT image_id, contains_predicate FROM pseudo_gt_labels WHERE reference_run_id = ?",
            (reference_run_id,),
        )
    }


# --- schedule_estimates / schedule_rankings (Phase 5) ------------------------------------------


def insert_schedule_estimates(
    conn: sqlite3.Connection, profiling_run_id: int, estimates: list[ScheduleEstimate]
) -> dict[str, int]:
    """Every candidate's raw estimate is weight-independent, so all of them get persisted here
    regardless of which weights will later be used to rank them. Returns {schedule_key: id}."""
    ids: dict[str, int] = {}
    for estimate in estimates:
        key = estimate.schedule.cache_key()
        conn.execute(
            "INSERT INTO schedule_estimates "
            "(profiling_run_id, schedule_key, schedule_json, precision, recall, f1, total_cost_usd, fpr, fnr, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now')) "
            "ON CONFLICT(profiling_run_id, schedule_key) DO UPDATE SET "
            "precision=excluded.precision, recall=excluded.recall, f1=excluded.f1, "
            "total_cost_usd=excluded.total_cost_usd, fpr=excluded.fpr, fnr=excluded.fnr",
            (
                profiling_run_id, key, json.dumps(schedule_to_dict(estimate.schedule), sort_keys=True),
                estimate.precision, estimate.recall, estimate.f1, estimate.total_cost_usd,
                estimate.fpr, estimate.fnr,
            ),
        )
        row = conn.execute(
            "SELECT id FROM schedule_estimates WHERE profiling_run_id = ? AND schedule_key = ?",
            (profiling_run_id, key),
        ).fetchone()
        ids[key] = row["id"]
    conn.commit()
    return ids


def insert_top_ranking(
    conn: sqlite3.Connection, profiling_run_id: int, weights: Weights,
    schedule_estimate_id: int, score: float,
) -> None:
    """schedule_rankings caches only the WINNING schedule per (profiling_run, weights) -- see
    its UNIQUE constraint, which doesn't include schedule_estimate_id. The full candidate pool
    with raw metrics already lives in schedule_estimates; this table just memoizes "which one
    won under these weights" so re-asking with the same preferences doesn't repeat the
    minmax-normalize-and-rank pass."""
    conn.execute(
        "INSERT INTO schedule_rankings "
        "(profiling_run_id, weight_precision, weight_recall, weight_cost, schedule_estimate_id, score, ranked_at) "
        "VALUES (?, ?, ?, ?, ?, ?, datetime('now')) "
        "ON CONFLICT(profiling_run_id, weight_precision, weight_recall, weight_cost) DO UPDATE SET "
        "schedule_estimate_id=excluded.schedule_estimate_id, score=excluded.score, ranked_at=datetime('now')",
        (profiling_run_id, weights.precision, weights.recall, weights.cost, schedule_estimate_id, score),
    )
    conn.commit()


def get_cached_top_ranking(
    conn: sqlite3.Connection, profiling_run_id: int, weights: Weights
) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT sr.score AS ranked_score, se.* FROM schedule_rankings sr "
        "JOIN schedule_estimates se ON se.id = sr.schedule_estimate_id "
        "WHERE sr.profiling_run_id = ? AND sr.weight_precision = ? "
        "AND sr.weight_recall = ? AND sr.weight_cost = ?",
        (profiling_run_id, weights.precision, weights.recall, weights.cost),
    ).fetchone()


# --- execution_runs / execution_stage_results / execution_image_results (Phase 6) --------------


def find_execution_run(
    conn: sqlite3.Connection, dataset: str, predicate: str, profiling_run_id: int,
    schedule_key: str, included_profiling_sample: bool = True,
) -> sqlite3.Row | None:
    """The stored execution of this schedule for this profiling run, if there is one. The
    lookup columns are execution_runs' UNIQUE key, so at most one row matches."""
    return conn.execute(
        "SELECT * FROM execution_runs WHERE dataset = ? AND predicate = ? "
        "AND profiling_run_id = ? AND schedule_key = ? AND included_profiling_sample = ?",
        (dataset, predicate, profiling_run_id, schedule_key, int(included_profiling_sample)),
    ).fetchone()


def insert_execution_run(conn: sqlite3.Connection, result: ExecutionResult) -> int:
    m = result.metrics
    images_processed = len(result.stage_results[0].input_ids) if result.stage_results else 0
    cur = conn.execute(
        "INSERT INTO execution_runs "
        "(dataset, predicate, profiling_run_id, schedule_key, schedule_json, "
        " total_cost_usd, elapsed_sec, elapsed_is_approximate, images_processed, "
        " included_profiling_sample, n_from_schedule, n_from_trusted_profiling_labels, "
        " precision, recall, f1, true_positives, false_positives, false_negatives, "
        " total_real_positives, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))",
        (
            result.dataset, result.predicate, result.profiling_run_id,
            result.schedule.cache_key(), json.dumps(schedule_to_dict(result.schedule), sort_keys=True),
            result.total_cost_usd, result.elapsed_sec, images_processed,
            int(result.included_profiling_sample), result.n_from_schedule, result.n_from_trusted_profiling_labels,
            m.precision if m else None, m.recall if m else None, m.f1 if m else None,
            m.true_positives if m else None, m.false_positives if m else None,
            m.false_negatives if m else None, m.total_real_positives if m else None,
        ),
    )
    conn.commit()
    return cur.lastrowid


def insert_execution_stage_results(
    conn: sqlite3.Connection, execution_run_id: int, stage_results: tuple[StageResult, ...]
) -> None:
    conn.executemany(
        "INSERT INTO execution_stage_results "
        "(execution_run_id, stage_index, operator_key, operator_json, cost_usd, time_sec, "
        " n_input, n_survivors, n_failed) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                execution_run_id, stage_index, operator_cache_key(stage.operator),
                json.dumps(operator_to_dict(stage.operator), sort_keys=True),
                stage.cost_usd, stage.time_sec,
                len(stage.input_ids), len(stage.survivor_ids), len(stage.failed_ids),
            )
            for stage_index, stage in enumerate(stage_results)
        ],
    )
    conn.commit()


def insert_execution_image_results(
    conn: sqlite3.Connection, execution_run_id: int, stage_results: tuple[StageResult, ...]
) -> None:
    rows = []
    for stage_index, stage in enumerate(stage_results):
        rows += [(execution_run_id, stage_index, i, "survived") for i in stage.survivor_ids]
        rows += [(execution_run_id, stage_index, i, "rejected") for i in stage.rejected_ids]
        rows += [(execution_run_id, stage_index, i, "failed") for i in stage.failed_ids]
    conn.executemany(
        "INSERT INTO execution_image_results (execution_run_id, stage_index, image_id, outcome) "
        "VALUES (?, ?, ?, ?)",
        rows,
    )
    conn.commit()
