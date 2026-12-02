"""Phase 4 tests. LLM calls are mocked (no real OpenAI cost, per this build pass's confirmed
scope); embedding scoring runs real local CLIP inference against known STL-10 images, same as
test_embeddings.py."""
from __future__ import annotations

import sqlite3

import numpy as np
import pytest
from PIL import Image

from tact.datasets.catalog import ImageRecord
from tact.datasets.registry import DatasetRegistry
from tact.embeddings.index import EmbeddingIndex
from tact.llm.client import LLMResult
from tact.operators.types import EmbeddingOperator, GridLLMOperator
from tact.persistence import db, repository
from tact.profiling.engine import OperatorProfile, profile_operator
from tact.profiling.reference_model import PseudoGroundTruthLabel, ReferenceRunResult, run_reference_labeling

CELL_SIZE = (96, 96)


class _FakeLLMClient:
    """Returns pre-programmed parsed responses in call order -- deterministic, so the resulting
    TP/FP/FN/TN split (and therefore the Hoeffding bits) can be hand-verified."""

    def __init__(self, responses: list[dict]):
        self._responses = iter(responses)
        self.calls: list[tuple] = []

    def complete_with_image(self, model, image, prompt, schema, **kwargs):
        parsed = next(self._responses)
        self.calls.append((model, prompt, schema))
        return LLMResult(
            parsed=parsed, usage_prompt_tokens=100, usage_completion_tokens=10,
            cost_usd=0.0001, latency_sec=0.01, error=None,
        )


def _solid_color_records(tmp_path, n=4) -> list[ImageRecord]:
    colors = ["red", "green", "blue", "yellow", "purple", "orange"][:n]
    records = []
    for i, color in enumerate(colors):
        path = tmp_path / f"img{i}.jpg"
        Image.new("RGB", CELL_SIZE, color).save(path)
        records.append(ImageRecord(dataset="fixture", image_id=f"img{i}.jpg", abs_path=path))
    return records


# --- reference_model.py --------------------------------------------------------------------


def test_run_reference_labeling_preserves_order_and_aggregates_cost(tmp_path):
    records = _solid_color_records(tmp_path, 4)
    client = _FakeLLMClient([
        {"contains_target": True}, {"contains_target": False},
        {"contains_target": True}, {"contains_target": False},
    ])
    result = run_reference_labeling(client, "gpt-5.6-luna", "an airplane", records, max_workers=1)

    assert [l.image_id for l in result.labels] == [r.image_id for r in records]
    assert [l.contains_predicate for l in result.labels] == [True, False, True, False]
    assert result.total_cost_usd == pytest.approx(0.0004)
    gt = result.as_gt_labels()
    assert gt == {"img0.jpg": True, "img1.jpg": False, "img2.jpg": True, "img3.jpg": False}


def test_as_gt_labels_excludes_errored_calls():
    labels = [
        PseudoGroundTruthLabel("a", True, None, 0.0, 0.0, None),
        PseudoGroundTruthLabel("b", None, None, 0.0, 0.0, "boom"),
    ]
    result = ReferenceRunResult("m", labels, 0.0, 0.0)
    assert result.as_gt_labels() == {"a": True}


# --- profiling/engine.py: grid_llm, grid_size=1 --------------------------------------------


def test_profile_grid_size_1_hand_verified_rates(tmp_path):
    records = _solid_color_records(tmp_path, 4)
    gt_labels = {"img0.jpg": True, "img1.jpg": True, "img2.jpg": False, "img3.jpg": False}
    # img0 predicted True (TP), img1 predicted False (FN), img2 predicted True (FP), img3 predicted False (TN)
    client = _FakeLLMClient([
        {"contains_target": True}, {"contains_target": False},
        {"contains_target": True}, {"contains_target": False},
    ])
    operator = GridLLMOperator(model="gpt-5-mini", grid_size=1)

    # max_workers=1: _FakeLLMClient serves responses in call order via a plain iterator, which
    # only lines up with `records` order when calls are dispatched sequentially -- real clients
    # don't care about call order (each response is for whatever image was actually sent), but
    # this fake's hand-verified rates below depend on it.
    profile = profile_operator(
        operator, profiling_run_id=1, records=records, gt_labels=gt_labels,
        predicate="an airplane", llm_client=client, max_workers=1,
    )

    assert profile.n_samples == 4
    assert profile.fnr.mean == pytest.approx(0.5)  # 1 of 2 positives missed
    assert profile.fpr.mean == pytest.approx(0.5)  # 1 of 2 negatives falsely flagged
    assert profile.cost_usd_total == pytest.approx(0.0004)
    assert profile.cost_usd_per_image == pytest.approx(0.0001)


# --- profiling/engine.py: grid_llm, grid_size>1 ---------------------------------------------


def test_profile_grid_size_2_hand_verified_rates(tmp_path):
    records = _solid_color_records(tmp_path, 4)
    # cell 1 (img0)=True, cell2 (img1)=False, cell3 (img2)=False, cell4 (img3)=True
    gt_labels = {"img0.jpg": True, "img1.jpg": False, "img2.jpg": False, "img3.jpg": True}
    # model predicts cells 1 and 3 positive -> cell1 TP, cell2 TN, cell3 FP, cell4 FN
    client = _FakeLLMClient([{"positive_indices": [1, 3]}])
    operator = GridLLMOperator(model="gpt-5-mini", grid_size=2)

    profile = profile_operator(
        operator, profiling_run_id=1, records=records, gt_labels=gt_labels,
        predicate="an airplane", llm_client=client,
    )

    assert profile.n_samples == 4  # 4 cells, 1 grid call
    assert profile.fnr.mean == pytest.approx(0.5)  # cell4 was a false negative
    assert profile.fpr.mean == pytest.approx(0.5)  # cell3 was a false positive
    assert profile.cost_usd_total == pytest.approx(0.0001)  # exactly one LLM call

    obs = {o.image_id: o for o in profile.observations}
    assert [(obs[i].cell_index, obs[i].reference_label, obs[i].predicted) for i in
            ("img0.jpg", "img1.jpg", "img2.jpg", "img3.jpg")] == [
        (1, True, True), (2, False, False), (3, False, True), (4, True, False),
    ]
    assert all(o.call_index == 0 and o.score is None for o in profile.observations)


def test_profile_grid_size_2_drops_remainder_but_still_scores_complete_grids(tmp_path):
    records = _solid_color_records(tmp_path, 5)  # 4+1 remainder at grid_size=2
    gt_labels = {r.image_id: True for r in records}
    client = _FakeLLMClient([{"positive_indices": [1, 2, 3, 4]}])  # perfect grid on the 4 complete
    operator = GridLLMOperator(model="gpt-5-mini", grid_size=2)

    profile = profile_operator(
        operator, profiling_run_id=1, records=records, gt_labels=gt_labels,
        predicate="an airplane", llm_client=client,
    )
    assert profile.n_samples == 4  # the 5th record was dropped, not silently scored as anything
    assert profile.fnr.mean == pytest.approx(0.0)
    assert len(client.calls) == 1


def test_profile_grid_llm_failed_call_contributes_cost_not_a_rate_sample(tmp_path):
    records = _solid_color_records(tmp_path, 2)
    gt_labels = {"img0.jpg": True, "img1.jpg": False}
    client = _FakeLLMClient([{"contains_target": True}])  # only one response queued
    # monkeypatch-free: make the second call fail by exhausting the iterator -> StopIteration
    # would raise, so instead build a client that errors explicitly for the second call.
    class _OneOkOneFails(_FakeLLMClient):
        def __init__(self):
            super().__init__([{"contains_target": True}])
            self._n = 0

        def complete_with_image(self, *a, **kw):
            self._n += 1
            if self._n == 1:
                return super().complete_with_image(*a, **kw)
            return LLMResult(parsed=None, usage_prompt_tokens=None, usage_completion_tokens=None,
                              cost_usd=0.0001, latency_sec=0.01, error="TimeoutError: boom")

    operator = GridLLMOperator(model="gpt-5-mini", grid_size=1)
    # max_workers=1: _OneOkOneFails' pass/fail branch is decided by a plain call counter, which
    # is only deterministic under sequential dispatch.
    profile = profile_operator(
        operator, profiling_run_id=1, records=records, gt_labels=gt_labels,
        predicate="an airplane", llm_client=_OneOkOneFails(), max_workers=1,
    )
    assert profile.n_samples == 2  # both calls counted toward n_samples/cost
    assert profile.cost_usd_total == pytest.approx(0.0002)
    obs = {o.image_id: o for o in profile.observations}
    assert obs["img0.jpg"].predicted is True and obs["img0.jpg"].call_index == 0
    assert obs["img1.jpg"].predicted is None and obs["img1.jpg"].call_index == 1  # failed call recorded
    assert profile.fnr.n == 1  # only the successful positive-gt call produced a rate sample
    assert profile.fpr is None  # the negative-gt image's call failed -> no fpr sample at all


# --- profiling/engine.py: embedding -----------------------------------------------------------


def test_profile_embedding_operator_real_clip(tmp_path):
    ds = DatasetRegistry.load().get("stl10")
    ids = ["img7.jpg", "img8.jpg", "img9.jpg", "img0.jpg", "img1.jpg", "img2.jpg"]
    records = [ImageRecord(dataset="stl10", image_id=i, abs_path=ds.root_path / i) for i in ids]
    gt_labels = {"img7.jpg": True, "img8.jpg": True, "img9.jpg": True,
                 "img0.jpg": False, "img1.jpg": False, "img2.jpg": False}

    index = EmbeddingIndex.build_or_load("stl10", records, tmp_path)
    operator = EmbeddingOperator(threshold=50)  # top-50% passes -> should cleanly separate 3v3

    profile = profile_operator(
        operator, profiling_run_id=1, records=records, gt_labels=gt_labels,
        predicate="an airplane", embedding_index=index,
    )
    assert profile.n_samples == 6
    assert profile.cost_usd_total == 0.0  # no LLM calls
    assert profile.fnr.mean == pytest.approx(0.0)  # airplanes should rank in the top half
    assert profile.fpr.mean == pytest.approx(0.0)

    scores = index.score("an airplane", subset=ids)
    assert profile.score_cutoff == pytest.approx(float(np.percentile(list(scores.values()), 50)))

    assert len(profile.observations) == 6
    for o in profile.observations:
        assert o.score == pytest.approx(scores[o.image_id])
        assert o.predicted == (o.score >= profile.score_cutoff)
        assert o.call_index is None and o.cell_index is None


# --- persistence round-trip --------------------------------------------------------------------


def test_operator_profile_persists_and_reads_back_exactly(tmp_path):
    records = _solid_color_records(tmp_path, 4)
    gt_labels = {"img0.jpg": True, "img1.jpg": True, "img2.jpg": False, "img3.jpg": False}
    client = _FakeLLMClient([
        {"contains_target": True}, {"contains_target": False},
        {"contains_target": True}, {"contains_target": False},
    ])
    operator = GridLLMOperator(model="gpt-5-mini", grid_size=1)

    conn = db.init(tmp_path / "test.db")
    ref_run_id = repository.insert_reference_run(
        conn, dataset="fixture", predicate="an airplane", reference_model="gpt-5.6-luna",
        sample_percent=100.0, sample_seed=42, n_images=4, total_cost_usd=0.0, total_time_sec=0.0,
    )
    profiling_run_id = repository.insert_profiling_run(
        conn, dataset="fixture", predicate="an airplane", reference_run_id=ref_run_id
    )

    # max_workers=1: see test_profile_grid_size_1_hand_verified_rates for why this fake needs
    # sequential dispatch.
    profile = profile_operator(
        operator, profiling_run_id=profiling_run_id, records=records, gt_labels=gt_labels,
        predicate="an airplane", llm_client=client, max_workers=1,
    )
    repository.insert_operator_profile(conn, profile)

    row = repository.get_operator_profile_row(conn, profiling_run_id, operator)
    assert row["fpr_mean"] == pytest.approx(profile.fpr.mean)
    assert row["fpr_hi"] == pytest.approx(profile.fpr.hi)
    assert row["fnr_mean"] == pytest.approx(profile.fnr.mean)
    assert row["fnr_lo"] == pytest.approx(profile.fnr.lo)
    assert row["n_samples"] == profile.n_samples
    assert row["cost_usd_total"] == pytest.approx(profile.cost_usd_total)
    assert row["score_cutoff"] is None  # LLM operators have no score cutoff
    assert repository.get_image_observations(conn, profiling_run_id, operator) == list(profile.observations)

    # Re-saving the same operator replaces its observations rather than duplicating them.
    repository.insert_operator_profile(conn, profile)
    assert len(repository.get_image_observations(conn, profiling_run_id, operator)) == 4
    conn.close()


def test_embedding_score_cutoff_persists_and_reads_back(tmp_path):
    conn = db.init(tmp_path / "test.db")
    ref_run_id = repository.insert_reference_run(
        conn, dataset="fixture", predicate="p", reference_model="m",
        sample_percent=100.0, sample_seed=1, n_images=10, total_cost_usd=0.0, total_time_sec=0.0,
    )
    profiling_run_id = repository.insert_profiling_run(
        conn, dataset="fixture", predicate="p", reference_run_id=ref_run_id
    )
    operator = EmbeddingOperator(threshold=10)
    profile = OperatorProfile(
        operator=operator, profiling_run_id=profiling_run_id, n_samples=10, fpr=None, fnr=None,
        cost_usd_total=0.0, cost_usd_per_image=0.0, time_sec_total=0.0, score_cutoff=0.2734,
    )
    repository.insert_operator_profile(conn, profile)

    row = repository.get_operator_profile_row(conn, profiling_run_id, operator)
    assert row["score_cutoff"] == pytest.approx(0.2734)
    conn.close()


def test_init_adds_score_cutoff_column_to_existing_database(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE operator_profiles (id INTEGER PRIMARY KEY, profiling_run_id INTEGER NOT NULL, "
        "operator_key TEXT NOT NULL, created_at TEXT NOT NULL)"
    )
    conn.commit()
    conn.close()

    conn = db.init(path)
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(operator_profiles)")}
    assert "score_cutoff" in columns
    conn.close()
