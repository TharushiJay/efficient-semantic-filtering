"""Phase 7: one pytest running profile -> optimize -> execute against fixtures with a mocked
LLMClient (zero real API cost). Asserts DB rows exist at every stage and ExecutionResult's shape
is correct -- the main correctness gate for this build pass."""
from __future__ import annotations

import threading

import pytest
from PIL import Image

from tact.datasets.catalog import ImageRecord
from tact.datasets.registry import Dataset
from tact.llm.client import LLMResult
from tact.llm.cost import UnknownModelError
from tact.operators.types import (
    EmbeddingOperator, GridLLMOperator, operator_cache_key, operator_from_dict, operator_to_dict,
)
from tact.persistence import db, repository
from tact.pipeline import load_profiling_result, run_execution, run_optimization, run_profiling
from tact.optimizer.ranking import Weights

CELL_SIZE = (96, 96)


def _color_matches(rgb, name) -> bool:
    reference = Image.new("RGB", (1, 1), name).getpixel((0, 0))
    return all(abs(a - b) <= 3 for a, b in zip(rgb, reference))


class _PerfectColorLLMClient:
    """Every model (reference, cheap, expensive) answers correctly: red -> positive, blue ->
    negative. All operators are grid_size=1, so every call uses SCHEMA_SINGLE regardless of
    which model is asked."""

    def __init__(self):
        self.calls_by_model: dict[str, int] = {}
        self._lock = threading.Lock()  # labeling, profiling, and execution call from worker threads

    def complete_with_image(self, model, image, prompt, schema, **kwargs):
        with self._lock:
            self.calls_by_model[model] = self.calls_by_model.get(model, 0) + 1
        color = image.getpixel((image.width // 2, image.height // 2))
        is_red = _color_matches(color, "red")
        return LLMResult(
            parsed={"contains_target": is_red}, usage_prompt_tokens=100,
            usage_completion_tokens=5, cost_usd=0.0001, latency_sec=0.001, error=None,
        )


def _build_fixture_dataset(tmp_path) -> tuple[Dataset, set[str]]:
    root = tmp_path / "images"
    root.mkdir()
    red_ids = set()
    for i in range(30):
        color = "red" if i % 2 == 0 else "blue"
        image_id = f"img{i}.jpg"
        Image.new("RGB", CELL_SIZE, color).save(root / image_id)
        if color == "red":
            red_ids.add(image_id)
    dataset = Dataset(name="e2e_fixture", root_path=root, ground_truth_path=None, description="e2e test fixture")
    return dataset, red_ids


def test_profile_optimize_execute_end_to_end(tmp_path):
    dataset, red_ids = _build_fixture_dataset(tmp_path)
    client = _PerfectColorLLMClient()
    # Real model names: run_profiling refuses any model without a configured price. The fake
    # client answers identically whatever the model.
    operators = [
        GridLLMOperator(model="gpt-4.1-nano", grid_size=1),
        GridLLMOperator(model="gpt-4o-mini", grid_size=1),
    ]

    conn = db.init(tmp_path / "test.db")

    profiling_result = run_profiling(
        conn, dataset, predicate="a red image", reference_model="gpt-4.1-mini",
        operators=operators, sample_percent=50.0, sample_seed=1, llm_client=client,
    )
    assert profiling_result.profiling_run_id > 0
    assert len(profiling_result.profiles) == 2
    for profile in profiling_result.profiles:
        row = repository.get_operator_profile_row(conn, profiling_result.profiling_run_id, profile.operator)
        assert row is not None
        assert row["fpr_mean"] == 0.0  # both operators are perfect on this synthetic task
        assert row["fnr_mean"] == 0.0

    dataset_size = 30
    ranked = run_optimization(
        conn, profiling_result.profiling_run_id, profiling_result.profiles,
        dataset_size=dataset_size, positive_ratio=profiling_result.positive_ratio,
        profiling_sample_size=len(profiling_result.sample),
        weights=Weights(precision=0.5, recall=0.5, cost=0.0),
    )
    assert len(ranked) > 0
    cached = repository.get_cached_top_ranking(
        conn, profiling_result.profiling_run_id, Weights(precision=0.5, recall=0.5, cost=0.0)
    )
    assert cached is not None

    result = run_execution(
        conn, dataset, predicate="a red image", profiling_run_id=profiling_result.profiling_run_id,
        ranked_estimate=ranked[0], profiles=profiling_result.profiles, profiling_result=profiling_result,
        real_positive_ids=red_ids, llm_client=client,
    )

    # Both operators are perfect -> every red image ends up a survivor, regardless of which
    # schedule (single/AND/OR) the optimizer happened to rank first.
    assert result.final_survivor_ids == red_ids
    assert result.run_id > 0
    assert result.metrics is not None
    assert result.metrics.precision == 1.0
    assert result.metrics.recall == 1.0

    # DB rows exist at every stage.
    exec_row = conn.execute(
        "SELECT * FROM execution_runs WHERE id = ?", (result.run_id,)
    ).fetchone()
    assert exec_row is not None
    stage_rows = conn.execute(
        "SELECT * FROM execution_stage_results WHERE execution_run_id = ?", (result.run_id,)
    ).fetchall()
    assert len(stage_rows) == len(result.stage_results)
    image_rows = conn.execute(
        "SELECT * FROM execution_image_results WHERE execution_run_id = ?", (result.run_id,)
    ).fetchall()
    assert len(image_rows) > 0
    assert all(r["outcome"] in ("survived", "rejected", "failed") for r in image_rows)

    conn.close()


def test_profiling_with_an_unpriced_model_stops_before_any_llm_call(tmp_path):
    dataset, _ = _build_fixture_dataset(tmp_path)
    client = _PerfectColorLLMClient()
    conn = db.init(tmp_path / "test.db")

    with pytest.raises(UnknownModelError):
        run_profiling(
            conn, dataset, predicate="a red image", reference_model="gpt-4.1-mini",
            operators=[GridLLMOperator(model="not-a-real-model", grid_size=1)],
            sample_percent=50.0, sample_seed=1, llm_client=client,
        )

    assert client.calls_by_model == {}
    assert conn.execute("SELECT COUNT(*) FROM reference_runs").fetchone()[0] == 0
    conn.close()


# --- reusing a finished profiling run ----------------------------------------------------------


class _RedScoresHigherIndex:
    """Fake CLIP index: red images score above blue ones, so an embedding operator is profiled
    without loading CLIP."""

    def __init__(self, red_ids: set[str]):
        self._red_ids = red_ids

    def score(self, query, subset=None):
        return {i: (0.9 if i in self._red_ids else 0.1) + len(i) * 1e-4 for i in subset}


class _FailingModelClient(_PerfectColorLLMClient):
    """Like _PerfectColorLLMClient, but every call to `failing_model` comes back failed."""

    def __init__(self, failing_model: str):
        super().__init__()
        self._failing_model = failing_model

    def complete_with_image(self, model, image, prompt, schema, **kwargs):
        if model == self._failing_model:
            return LLMResult(
                parsed=None, usage_prompt_tokens=None, usage_completion_tokens=None,
                cost_usd=None, latency_sec=0.001, error="APIError: boom",
            )
        return super().complete_with_image(model, image, prompt, schema, **kwargs)


_REUSE_OPERATORS = [
    EmbeddingOperator(threshold=50),
    GridLLMOperator(model="gpt-4.1-nano", grid_size=1),
    GridLLMOperator(model="gpt-4o-mini", grid_size=1),
]


def _profile(conn, dataset, red_ids, client, operators=_REUSE_OPERATORS, reference_model="gpt-4.1-mini"):
    return run_profiling(
        conn, dataset, predicate="a red image", reference_model=reference_model,
        operators=operators, sample_percent=50.0, sample_seed=1, llm_client=client,
        embedding_index=_RedScoresHigherIndex(red_ids),
    )


def _find(conn, operators=_REUSE_OPERATORS, **overrides):
    settings = dict(
        dataset="e2e_fixture", predicate="a red image", reference_model="gpt-4.1-mini",
        operators=operators, sample_percent=50.0, sample_seed=1,
    )
    settings.update(overrides)
    return repository.find_profiling_run(conn, **settings)


def test_operator_from_dict_round_trips_and_accepts_json_without_repeat_mode():
    for operator in [*_REUSE_OPERATORS, GridLLMOperator(model="m", grid_size=3, repeats=2, repeat_mode="AND")]:
        assert operator_from_dict(operator_to_dict(operator)) == operator
    legacy = {"kind": "grid_llm", "model": "m", "grid_size": 2, "repeats": 1}
    assert operator_from_dict(legacy) == GridLLMOperator(model="m", grid_size=2)


def test_loaded_profiling_run_matches_the_original_and_ranks_the_same(tmp_path):
    dataset, red_ids = _build_fixture_dataset(tmp_path)
    conn = db.init(tmp_path / "test.db")
    original = _profile(conn, dataset, red_ids, _PerfectColorLLMClient())

    run_id = _find(conn)
    loaded = load_profiling_result(conn, dataset, run_id)

    assert run_id == original.profiling_run_id
    assert loaded.reference_run_id == original.reference_run_id
    assert [r.image_id for r in loaded.sample] == [r.image_id for r in original.sample]
    assert loaded.gt_labels == original.gt_labels
    assert loaded.positive_ratio == original.positive_ratio
    for got, want in zip(loaded.profiles, original.profiles, strict=True):
        assert got.operator == want.operator
        assert got.fpr == want.fpr and got.fnr == want.fnr
        assert got.cost_usd_total == want.cost_usd_total
        assert got.cost_usd_per_image == want.cost_usd_per_image
        assert got.score_cutoff == want.score_cutoff

    def top(result):
        ranked = run_optimization(
            conn, result.profiling_run_id, result.profiles, dataset_size=30,
            positive_ratio=result.positive_ratio, profiling_sample_size=len(result.sample),
            weights=Weights(precision=1, recall=0, cost=0),
        )
        return ranked[0].estimate.schedule.cache_key(), ranked[0].score

    assert top(loaded) == top(original)
    conn.close()


def test_find_profiling_run_matches_only_the_same_settings_and_prefers_the_newest(tmp_path):
    dataset, red_ids = _build_fixture_dataset(tmp_path)
    conn = db.init(tmp_path / "test.db")
    first = _profile(conn, dataset, red_ids, _PerfectColorLLMClient())
    other_reference = _profile(conn, dataset, red_ids, _PerfectColorLLMClient(), reference_model="gpt-5-mini")

    assert _find(conn) == first.profiling_run_id
    assert _find(conn, reference_model="gpt-5-mini") == other_reference.profiling_run_id
    assert _find(conn, operators=_REUSE_OPERATORS[:2]) is None  # fewer operators than profiled
    assert _find(conn, operators=[*_REUSE_OPERATORS, GridLLMOperator(model="gpt-4.1-nano", grid_size=2)]) is None
    assert _find(conn, sample_seed=2) is None
    assert _find(conn, sample_percent=20.0) is None
    assert _find(conn, predicate="a blue image") is None
    assert _find(conn, operators=list(reversed(_REUSE_OPERATORS))) == first.profiling_run_id  # order-free

    newer = _profile(conn, dataset, red_ids, _PerfectColorLLMClient())
    assert _find(conn) == newer.profiling_run_id
    conn.close()


def test_find_profiling_run_skips_a_run_where_an_llm_operators_calls_all_failed(tmp_path):
    dataset, red_ids = _build_fixture_dataset(tmp_path)
    conn = db.init(tmp_path / "test.db")
    good = _profile(conn, dataset, red_ids, _PerfectColorLLMClient())
    _profile(conn, dataset, red_ids, _FailingModelClient("gpt-4o-mini"))

    assert _find(conn) == good.profiling_run_id
    conn.close()


def test_loading_refuses_a_run_whose_sample_no_longer_matches_the_dataset(tmp_path):
    dataset, red_ids = _build_fixture_dataset(tmp_path)
    conn = db.init(tmp_path / "test.db")
    run = _profile(conn, dataset, red_ids, _PerfectColorLLMClient())
    (dataset.root_path / "img0.jpg").unlink()

    with pytest.raises(ValueError, match="no longer matches"):
        load_profiling_result(conn, dataset, run.profiling_run_id)
    conn.close()
