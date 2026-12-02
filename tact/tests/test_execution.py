"""Phase 6 tests. LLM calls mocked (no real API cost); a FakeLLMClient looks up its canned
response by which image is passed in (comparing pixel content), not by call order, since
execution's subset-selection is set-based internally and call order across stages isn't
something a test should need to predict."""
from __future__ import annotations

import threading
from dataclasses import replace

import pytest
from PIL import Image

from tact.datasets.catalog import ImageRecord
from tact.execution.engine import execute_schedule
from tact.llm.client import LLMResult
from tact.operators.types import EmbeddingOperator, GridLLMOperator
from tact.persistence import db, repository
from tact.profiling.engine import OperatorProfile
from tact.stats import HoeffdingCI

CELL_SIZE = (96, 96)


def _profile(operator, cost_per_image) -> OperatorProfile:
    return OperatorProfile(
        operator=operator, profiling_run_id=1, n_samples=100,
        fpr=HoeffdingCI(100, 0.1, 0.02, 0.08, 0.12),
        fnr=HoeffdingCI(100, 0.1, 0.02, 0.08, 0.12),
        cost_usd_total=cost_per_image * 100, cost_usd_per_image=cost_per_image, time_sec_total=1.0,
    )


def _records(tmp_path, color_to_id: dict[str, str]) -> list[ImageRecord]:
    records = []
    for color, image_id in color_to_id.items():
        path = tmp_path / f"{image_id}"
        Image.new("RGB", CELL_SIZE, color).save(path)
        records.append(ImageRecord(dataset="fixture", image_id=image_id, abs_path=path))
    return records


class _ByColorLLMClient:
    """Looks up its canned answer by the dominant color of the image it's asked about -- robust
    to whatever order execution happens to submit records in."""

    def __init__(self, color_to_answer: dict[str, bool]):
        self._color_to_answer = color_to_answer
        self.call_count = 0
        self._lock = threading.Lock()  # execution calls this from several worker threads

    def complete_with_image(self, model, image, prompt, schema, **kwargs):
        with self._lock:
            self.call_count += 1
        color = image.getpixel((image.width // 2, image.height // 2))
        answer = None
        for name, ans in self._color_to_answer.items():
            if _color_matches(color, name):
                answer = ans
                break
        return LLMResult(
            parsed={"contains_target": bool(answer)}, usage_prompt_tokens=100,
            usage_completion_tokens=5, cost_usd=0.0001, latency_sec=0.01, error=None,
        )


def _color_matches(rgb, name) -> bool:
    reference = Image.new("RGB", (1, 1), name).getpixel((0, 0))
    return all(abs(a - b) <= 3 for a, b in zip(rgb, reference))


# --- single operator -------------------------------------------------------------------------


def test_execute_single_operator_schedule(tmp_path):
    records = _records(tmp_path, {"red": "pos1.jpg", "green": "pos2.jpg", "blue": "neg1.jpg", "yellow": "neg2.jpg"})
    client = _ByColorLLMClient({"red": True, "green": True, "blue": False, "yellow": False})
    profile = _profile(GridLLMOperator(model="m", grid_size=1), cost_per_image=0.001)

    result = execute_schedule(
        profile, None, "AND", records, dataset="fixture", predicate="p", profiling_run_id=1, llm_client=client,
    )

    assert result.final_survivor_ids == {"pos1.jpg", "pos2.jpg"}
    assert len(result.stage_results) == 1
    assert set(result.stage_results[0].survivor_ids) == {"pos1.jpg", "pos2.jpg"}
    assert set(result.stage_results[0].rejected_ids) == {"neg1.jpg", "neg2.jpg"}
    assert result.n_from_schedule == 2
    assert result.n_from_trusted_profiling_labels == 0


class _SequenceLLMClient:
    """Returns a scripted sequence of answers for each image color, one per call. Used to show
    that two calls to the same filter can disagree."""

    def __init__(self, color_to_answers: dict[str, list[bool]]):
        self._color_to_answers = color_to_answers
        self._seen: dict[str, int] = {}
        self.call_count = 0
        self._lock = threading.Lock()

    def complete_with_image(self, model, image, prompt, schema, **kwargs):
        color = image.getpixel((image.width // 2, image.height // 2))
        name = next(n for n in self._color_to_answers if _color_matches(color, n))
        answers = self._color_to_answers[name]
        with self._lock:
            self.call_count += 1
            idx = self._seen.get(name, 0)
            self._seen[name] = idx + 1
        return LLMResult(
            parsed={"contains_target": answers[idx]}, usage_prompt_tokens=100,
            usage_completion_tokens=5, cost_usd=0.0001, latency_sec=0.01, error=None,
        )


class _ScriptedGridLLMClient:
    """Returns a fixed positive-index list per grid call, in call order. Single-image calls
    record the schema name so a test can tell a 1x1 fallback from a grid call."""

    def __init__(self, grid_responses: list[list[int]], single_answer: bool = True):
        self._grid_responses = grid_responses
        self._single_answer = single_answer
        self.grid_calls = 0
        self.single_calls = 0
        self._lock = threading.Lock()

    def complete_with_image(self, model, image, prompt, schema, **kwargs):
        with self._lock:
            if schema["name"] == "single_image_result":
                self.single_calls += 1
                parsed = {"contains_target": self._single_answer}
            else:
                parsed = {"positive_indices": self._grid_responses[self.grid_calls]}
                self.grid_calls += 1
        return LLMResult(
            parsed=parsed, usage_prompt_tokens=100, usage_completion_tokens=5,
            cost_usd=0.0001, latency_sec=0.01, error=None,
        )


def test_grid_tail_is_judged_in_a_padded_grid_and_filler_answers_are_ignored(tmp_path):
    # 2x2 needs 4. Five images: one full grid, then a tail of 1 padded with the first 3 images
    # of that grid. Call 1 marks only the first cell positive. Call 2 marks every cell positive;
    # only the tail cell may count.
    records = _records(tmp_path, {
        "red": "A.jpg", "green": "B.jpg", "blue": "C.jpg", "yellow": "D.jpg", "white": "E.jpg",
    })
    client = _ScriptedGridLLMClient(grid_responses=[[1], [1, 2, 3, 4]])
    profile = _profile(GridLLMOperator(model="m", grid_size=2), cost_per_image=0.001)

    # max_workers=1: _ScriptedGridLLMClient serves grid responses in call order, which is only
    # well-defined when calls go out one at a time.
    result = execute_schedule(
        profile, None, "AND", records, dataset="fixture", predicate="p", profiling_run_id=1,
        llm_client=client, max_workers=1,
    )

    assert result.final_survivor_ids == {"A.jpg", "E.jpg"}
    assert set(result.stage_results[0].rejected_ids) == {"B.jpg", "C.jpg", "D.jpg"}
    assert result.stage_results[0].failed_ids == ()
    assert client.grid_calls == 2
    assert client.single_calls == 0


class _BarrierLLMClient:
    """Every call waits at a barrier sized to the number of calls expected, so the test only
    passes if those calls are in flight at the same time -- a serial loop would time out."""

    def __init__(self, parties: int):
        self._barrier = threading.Barrier(parties, timeout=5)

    def complete_with_image(self, model, image, prompt, schema, **kwargs):
        self._barrier.wait()
        parsed = (
            {"contains_target": True} if schema["name"] == "single_image_result"
            else {"positive_indices": [1]}
        )
        return LLMResult(
            parsed=parsed, usage_prompt_tokens=100, usage_completion_tokens=5,
            cost_usd=0.0001, latency_sec=0.01, error=None,
        )


@pytest.mark.parametrize("grid_size, n_calls", [(1, 4), (2, 3)])
def test_llm_calls_within_a_pass_run_concurrently(tmp_path, grid_size, n_calls):
    # grid_size=2 over 9 images: two full grids plus a padded tail grid, all dispatched together.
    colors = ["red", "green", "blue", "yellow", "white", "black", "orange", "purple", "pink"]
    n_images = 4 if grid_size == 1 else 9
    records = _records(tmp_path, {c: f"{c}.jpg" for c in colors[:n_images]})
    profile = _profile(GridLLMOperator(model="m", grid_size=grid_size), cost_per_image=0.001)

    result = execute_schedule(
        profile, None, "AND", records, dataset="fixture", predicate="p", profiling_run_id=1,
        llm_client=_BarrierLLMClient(n_calls), max_workers=n_calls,
    )

    assert result.stage_results[0].failed_ids == ()
    assert result.total_cost_usd == pytest.approx(0.0001 * n_calls)


def test_grid_tail_without_a_completed_grid_uses_single_image_calls(tmp_path):
    records = _records(tmp_path, {"red": "A.jpg", "green": "B.jpg", "blue": "C.jpg"})
    client = _ScriptedGridLLMClient(grid_responses=[], single_answer=True)
    profile = _profile(GridLLMOperator(model="m", grid_size=2), cost_per_image=0.001)

    result = execute_schedule(
        profile, None, "AND", records, dataset="fixture", predicate="p", profiling_run_id=1,
        llm_client=client,
    )

    assert result.final_survivor_ids == {"A.jpg", "B.jpg", "C.jpg"}
    assert client.grid_calls == 0
    assert client.single_calls == 3


def test_repeated_llm_and_keeps_only_images_both_calls_accept(tmp_path):
    records = _records(tmp_path, {"red": "both.jpg", "green": "first.jpg", "blue": "second.jpg", "yellow": "neither.jpg"})
    answers = {
        "red": [True, True],
        "green": [True, False],
        "blue": [False, True],
        "yellow": [False, False],
    }
    and_client = _SequenceLLMClient(answers)
    or_client = _SequenceLLMClient(answers)
    and_profile = _profile(GridLLMOperator(model="m", grid_size=1, repeats=2, repeat_mode="AND"), cost_per_image=0.001)
    or_profile = _profile(GridLLMOperator(model="m", grid_size=1, repeats=2, repeat_mode="OR"), cost_per_image=0.001)

    and_result = execute_schedule(
        and_profile, None, "AND", records, dataset="fixture", predicate="p", profiling_run_id=1,
        llm_client=and_client,
    )
    or_result = execute_schedule(
        or_profile, None, "AND", records, dataset="fixture", predicate="p", profiling_run_id=1,
        llm_client=or_client,
    )

    assert and_result.final_survivor_ids == {"both.jpg"}
    assert or_result.final_survivor_ids == {"both.jpg", "first.jpg", "second.jpg"}
    assert and_client.call_count == 8
    assert or_client.call_count == 8


# --- AND / OR pair, cheap-first ordering --------------------------------------------------


def _and_or_fixture(tmp_path):
    records = _records(tmp_path, {
        "red": "A.jpg", "green": "B.jpg", "blue": "C.jpg", "yellow": "D.jpg",
    })
    # cheap operator (evaluates everyone): A,C -> True; B,D -> False
    cheap_client_answers = {"red": True, "green": False, "blue": True, "yellow": False}
    # expensive operator's answers, used on whatever subset it actually receives
    expensive_client_answers = {"red": True, "green": True, "blue": False, "yellow": False}
    return records, cheap_client_answers, expensive_client_answers


class _StageAwareLLMClient:
    """Routes to a different canned-answer set depending on which model name is requested --
    lets one client instance serve both the cheap and expensive stage of a pair."""

    def __init__(self, answers_by_model: dict[str, dict[str, bool]]):
        self._answers_by_model = answers_by_model
        self.calls_by_model: dict[str, int] = {}
        self._lock = threading.Lock()

    def complete_with_image(self, model, image, prompt, schema, **kwargs):
        with self._lock:
            self.calls_by_model[model] = self.calls_by_model.get(model, 0) + 1
        color = image.getpixel((image.width // 2, image.height // 2))
        answers = self._answers_by_model[model]
        answer = next(ans for name, ans in answers.items() if _color_matches(color, name))
        return LLMResult(
            parsed={"contains_target": bool(answer)}, usage_prompt_tokens=100,
            usage_completion_tokens=5, cost_usd=0.0001, latency_sec=0.01, error=None,
        )


def test_execute_and_pair_only_runs_expensive_on_cheap_survivors(tmp_path):
    records, cheap_answers, expensive_answers = _and_or_fixture(tmp_path)
    client = _StageAwareLLMClient({"cheap": cheap_answers, "expensive": expensive_answers})
    cheap = _profile(GridLLMOperator(model="cheap", grid_size=1), cost_per_image=0.001)
    expensive = _profile(GridLLMOperator(model="expensive", grid_size=1), cost_per_image=0.01)

    result = execute_schedule(cheap, expensive, "AND", records, "fixture", "p", 1, llm_client=client)

    # cheap survivors = {A,C}; expensive only sees those 2, of which A=True, C=False -> final={A}
    assert client.calls_by_model["cheap"] == 4
    assert client.calls_by_model["expensive"] == 2
    assert result.final_survivor_ids == {"A.jpg"}
    assert set(result.stage_results[1].input_ids) == {"A.jpg", "C.jpg"}


def test_execute_and_pair_is_order_independent(tmp_path):
    records, cheap_answers, expensive_answers = _and_or_fixture(tmp_path)
    cheap = _profile(GridLLMOperator(model="cheap", grid_size=1), cost_per_image=0.001)
    expensive = _profile(GridLLMOperator(model="expensive", grid_size=1), cost_per_image=0.01)

    client1 = _StageAwareLLMClient({"cheap": cheap_answers, "expensive": expensive_answers})
    result_normal = execute_schedule(cheap, expensive, "AND", records, "fixture", "p", 1, llm_client=client1)

    client2 = _StageAwareLLMClient({"cheap": cheap_answers, "expensive": expensive_answers})
    result_swapped = execute_schedule(expensive, cheap, "AND", records, "fixture", "p", 1, llm_client=client2)

    assert result_normal.final_survivor_ids == result_swapped.final_survivor_ids
    assert client1.calls_by_model["expensive"] == client2.calls_by_model["expensive"] == 2


def test_execute_or_pair_only_runs_expensive_on_cheap_rejects(tmp_path):
    records, cheap_answers, expensive_answers = _and_or_fixture(tmp_path)
    client = _StageAwareLLMClient({"cheap": cheap_answers, "expensive": expensive_answers})
    cheap = _profile(GridLLMOperator(model="cheap", grid_size=1), cost_per_image=0.001)
    expensive = _profile(GridLLMOperator(model="expensive", grid_size=1), cost_per_image=0.01)

    result = execute_schedule(cheap, expensive, "OR", records, "fixture", "p", 1, llm_client=client)

    # cheap survivors {A,C} are final regardless; cheap rejects {B,D} go to expensive -> B=True, D=False
    assert client.calls_by_model["expensive"] == 2
    assert set(result.stage_results[1].input_ids) == {"B.jpg", "D.jpg"}
    assert result.final_survivor_ids == {"A.jpg", "C.jpg", "B.jpg"}


# --- trusted profiling-sample folding + real metrics ----------------------------------------


def test_trusted_profiling_labels_folded_in_only_when_flagged(tmp_path):
    records = _records(tmp_path, {"red": "A.jpg", "blue": "B.jpg"})
    client = _ByColorLLMClient({"red": False, "blue": False})  # schedule finds nothing
    profile = _profile(GridLLMOperator(model="m", grid_size=1), cost_per_image=0.001)
    trusted = frozenset({"trusted1.jpg"})

    included = execute_schedule(
        profile, None, "AND", records, "fixture", "p", 1, llm_client=client,
        trusted_positive_ids=trusted, included_profiling_sample=True,
    )
    excluded = execute_schedule(
        profile, None, "AND", records, "fixture", "p", 1, llm_client=client,
        trusted_positive_ids=trusted, included_profiling_sample=False,
    )

    assert included.final_survivor_ids == {"trusted1.jpg"}
    assert included.n_from_trusted_profiling_labels == 1
    assert excluded.final_survivor_ids == set()
    assert excluded.n_from_trusted_profiling_labels == 0


def test_real_metrics_computed_when_ground_truth_given_none_otherwise(tmp_path):
    records = _records(tmp_path, {"red": "A.jpg", "green": "B.jpg", "blue": "C.jpg"})
    client = _ByColorLLMClient({"red": True, "green": True, "blue": False})
    profile = _profile(GridLLMOperator(model="m", grid_size=1), cost_per_image=0.001)

    no_gt = execute_schedule(profile, None, "AND", records, "fixture", "p", 1, llm_client=client)
    assert no_gt.metrics is None

    with_gt = execute_schedule(
        profile, None, "AND", records, "fixture", "p", 1, llm_client=client,
        real_positive_ids={"A.jpg", "C.jpg"},  # A correctly found, B is a false positive, C missed
    )
    assert with_gt.metrics is not None
    assert with_gt.metrics.true_positives == 1
    assert with_gt.metrics.false_positives == 1
    assert with_gt.metrics.false_negatives == 1


# --- persistence: one execution_image_results row per image per stage -----------------------


def test_execution_persists_one_image_result_row_per_stage(tmp_path):
    records, cheap_answers, expensive_answers = _and_or_fixture(tmp_path)
    client = _StageAwareLLMClient({"cheap": cheap_answers, "expensive": expensive_answers})
    cheap = _profile(GridLLMOperator(model="cheap", grid_size=1), cost_per_image=0.001)
    expensive = _profile(GridLLMOperator(model="expensive", grid_size=1), cost_per_image=0.01)

    conn = db.init(tmp_path / "test.db")
    ref_run_id = repository.insert_reference_run(
        conn, dataset="fixture", predicate="p", reference_model="gpt-5.6-luna",
        sample_percent=100.0, sample_seed=1, n_images=4, total_cost_usd=0.0, total_time_sec=0.0,
    )
    profiling_run_id = repository.insert_profiling_run(conn, dataset="fixture", predicate="p", reference_run_id=ref_run_id)

    result = execute_schedule(cheap, expensive, "AND", records, "fixture", "p", profiling_run_id, llm_client=client)

    run_id = repository.insert_execution_run(conn, result)
    repository.insert_execution_stage_results(conn, run_id, result.stage_results)
    repository.insert_execution_image_results(conn, run_id, result.stage_results)

    rows = conn.execute(
        "SELECT stage_index, image_id, outcome FROM execution_image_results WHERE execution_run_id = ?",
        (run_id,),
    ).fetchall()

    # stage 0 (cheap) evaluated all 4 images; stage 1 (expensive) only the 2 it received
    stage0_rows = [r for r in rows if r["stage_index"] == 0]
    stage1_rows = [r for r in rows if r["stage_index"] == 1]
    assert len(stage0_rows) == 4
    assert len(stage1_rows) == 2
    assert {r["image_id"] for r in stage0_rows} == {"A.jpg", "B.jpg", "C.jpg", "D.jpg"}
    assert all(r["outcome"] in ("survived", "rejected", "failed") for r in rows)
    conn.close()


# --- embedding operator: profiled score cutoff ---------------------------------------------


class _FixedScoreIndex:
    def __init__(self, scores: dict[str, float]):
        self._scores = scores

    def score(self, query, subset=None):
        ids = subset if subset is not None else list(self._scores)
        return {i: self._scores[i] for i in ids}


def test_embedding_applies_profiled_cutoff_not_a_recomputed_percentile(tmp_path):
    # Every image scores above the profiled cutoff. Recomputing top-50% over these four would
    # keep only two; applying the profiled cutoff keeps all four.
    records = _records(tmp_path, {"red": "A.jpg", "green": "B.jpg", "blue": "C.jpg", "yellow": "D.jpg"})
    index = _FixedScoreIndex({"A.jpg": 0.30, "B.jpg": 0.31, "C.jpg": 0.32, "D.jpg": 0.33})
    profile = replace(_profile(EmbeddingOperator(threshold=50), cost_per_image=0.0), score_cutoff=0.25)

    result = execute_schedule(
        profile, None, "AND", records, dataset="fixture", predicate="p", profiling_run_id=1,
        embedding_index=index,
    )
    assert result.final_survivor_ids == {"A.jpg", "B.jpg", "C.jpg", "D.jpg"}


def test_embedding_without_profiled_cutoff_raises(tmp_path):
    records = _records(tmp_path, {"red": "A.jpg"})
    index = _FixedScoreIndex({"A.jpg": 0.30})
    profile = _profile(EmbeddingOperator(threshold=50), cost_per_image=0.0)  # score_cutoff=None

    with pytest.raises(ValueError, match="score_cutoff"):
        execute_schedule(
            profile, None, "AND", records, dataset="fixture", predicate="p", profiling_run_id=1,
            embedding_index=index,
        )
