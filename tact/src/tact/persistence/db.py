"""SQLite bootstrap: DDL, WAL pragma, connection helper. One file, no ORM — the schema is small
and fixed (see docs/architecture-plan.md for the full design rationale); hand-written SQL keeps
persistence/repository.py the single auditable read/write surface every other module goes
through. Binary artifacts (grid .jpg composites, CLIP .pt tensors) stay on disk in a run-scoped
directory tree referenced by path columns here; SQLite holds only structured/tabular data."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from tact.config import db_path

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    name TEXT PRIMARY KEY, root_path TEXT NOT NULL, description TEXT
);

CREATE TABLE IF NOT EXISTS predicates (
    id INTEGER PRIMARY KEY,
    dataset TEXT NOT NULL REFERENCES datasets(name),
    predicate TEXT NOT NULL,
    positive_categories TEXT,
    UNIQUE(dataset, predicate)
);

CREATE TABLE IF NOT EXISTS dataset_images (
    dataset TEXT NOT NULL REFERENCES datasets(name),
    image_id TEXT NOT NULL,
    category TEXT,
    PRIMARY KEY (dataset, image_id)
);

CREATE TABLE IF NOT EXISTS clip_embedding_caches (
    dataset TEXT NOT NULL, clip_model TEXT NOT NULL, pretrained TEXT NOT NULL,
    features_path TEXT NOT NULL, paths_path TEXT NOT NULL, built_at TEXT NOT NULL,
    PRIMARY KEY (dataset, clip_model, pretrained)
);

CREATE TABLE IF NOT EXISTS reference_runs (
    id INTEGER PRIMARY KEY, dataset TEXT NOT NULL, predicate TEXT NOT NULL,
    reference_model TEXT NOT NULL, sample_percent REAL NOT NULL, sample_seed INTEGER,
    n_images INTEGER NOT NULL, total_cost_usd REAL NOT NULL, total_time_sec REAL NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pseudo_gt_labels (
    reference_run_id INTEGER NOT NULL REFERENCES reference_runs(id),
    image_id TEXT NOT NULL, response_text TEXT,
    contains_predicate INTEGER,
    cost_usd REAL NOT NULL, time_sec REAL NOT NULL,
    error TEXT,
    PRIMARY KEY (reference_run_id, image_id)
);

CREATE TABLE IF NOT EXISTS profiling_runs (
    id INTEGER PRIMARY KEY, dataset TEXT NOT NULL, predicate TEXT NOT NULL,
    reference_run_id INTEGER NOT NULL REFERENCES reference_runs(id), created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS operator_profiles (
    id INTEGER PRIMARY KEY,
    profiling_run_id INTEGER NOT NULL REFERENCES profiling_runs(id),
    operator_key TEXT NOT NULL, operator_json TEXT NOT NULL, n_samples INTEGER NOT NULL,
    fpr_mean REAL, fpr_eps REAL, fpr_lo REAL, fpr_hi REAL,
    fnr_mean REAL, fnr_eps REAL, fnr_lo REAL, fnr_hi REAL,
    cost_usd_total REAL NOT NULL, cost_usd_per_image REAL NOT NULL, time_sec_total REAL NOT NULL,
    score_cutoff REAL,
    created_at TEXT NOT NULL,
    UNIQUE (profiling_run_id, operator_key)
);

CREATE TABLE IF NOT EXISTS operator_image_observations (
    operator_profile_id INTEGER NOT NULL REFERENCES operator_profiles(id),
    image_id TEXT NOT NULL,
    reference_label INTEGER NOT NULL,
    predicted INTEGER,
    call_index INTEGER,
    cell_index INTEGER,
    score REAL,
    PRIMARY KEY (operator_profile_id, image_id)
);

CREATE TABLE IF NOT EXISTS schedule_estimates (
    id INTEGER PRIMARY KEY,
    profiling_run_id INTEGER NOT NULL REFERENCES profiling_runs(id),
    schedule_key TEXT NOT NULL, schedule_json TEXT NOT NULL,
    precision REAL, recall REAL, f1 REAL, total_cost_usd REAL, fpr REAL, fnr REAL,
    created_at TEXT NOT NULL,
    UNIQUE (profiling_run_id, schedule_key)
);

CREATE TABLE IF NOT EXISTS schedule_rankings (
    id INTEGER PRIMARY KEY,
    profiling_run_id INTEGER NOT NULL REFERENCES profiling_runs(id),
    weight_precision REAL NOT NULL, weight_recall REAL NOT NULL, weight_cost REAL NOT NULL,
    schedule_estimate_id INTEGER NOT NULL REFERENCES schedule_estimates(id),
    score REAL NOT NULL, ranked_at TEXT NOT NULL,
    UNIQUE (profiling_run_id, weight_precision, weight_recall, weight_cost)
);

CREATE TABLE IF NOT EXISTS execution_runs (
    id INTEGER PRIMARY KEY, dataset TEXT NOT NULL, predicate TEXT NOT NULL,
    profiling_run_id INTEGER NOT NULL REFERENCES profiling_runs(id),
    schedule_key TEXT NOT NULL, schedule_json TEXT NOT NULL,
    total_cost_usd REAL NOT NULL, elapsed_sec REAL, elapsed_is_approximate INTEGER NOT NULL DEFAULT 0,
    images_processed INTEGER NOT NULL,
    included_profiling_sample INTEGER NOT NULL,
    n_from_schedule INTEGER NOT NULL, n_from_trusted_profiling_labels INTEGER NOT NULL,
    precision REAL, recall REAL, f1 REAL,
    true_positives INTEGER, false_positives INTEGER, false_negatives INTEGER, total_real_positives INTEGER,
    created_at TEXT NOT NULL,
    UNIQUE (dataset, predicate, profiling_run_id, schedule_key, included_profiling_sample)
);

CREATE TABLE IF NOT EXISTS execution_stage_results (
    id INTEGER PRIMARY KEY,
    execution_run_id INTEGER NOT NULL REFERENCES execution_runs(id),
    stage_index INTEGER NOT NULL, operator_key TEXT NOT NULL, operator_json TEXT NOT NULL,
    cost_usd REAL, time_sec REAL, n_input INTEGER, n_survivors INTEGER, n_failed INTEGER
);

CREATE TABLE IF NOT EXISTS execution_image_results (
    execution_run_id INTEGER NOT NULL REFERENCES execution_runs(id),
    stage_index INTEGER NOT NULL, image_id TEXT NOT NULL,
    outcome TEXT NOT NULL CHECK (outcome IN ('survived','rejected','failed')),
    PRIMARY KEY (execution_run_id, stage_index, image_id)
);
"""


def connect(path: Path | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(path or db_path())
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.row_factory = sqlite3.Row
    return conn


def init(path: Path | None = None) -> sqlite3.Connection:
    """Creates every table if missing and returns an open connection. Idempotent — safe to call
    on an existing database."""
    conn = connect(path)
    conn.executescript(SCHEMA)
    _add_missing_columns(conn)
    conn.commit()
    return conn


# Columns added after a database may already exist; CREATE TABLE IF NOT EXISTS won't add them.
_ADDED_COLUMNS: list[tuple[str, str, str]] = [
    ("operator_profiles", "score_cutoff", "REAL"),
]


def _add_missing_columns(conn: sqlite3.Connection) -> None:
    for table, column, decl in _ADDED_COLUMNS:
        existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
        if column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
