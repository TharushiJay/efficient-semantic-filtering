"""scripts/_llm_response_cache.py: append-only JSON Lines storage, read-through of the older
full-dict .json format, and tolerance of a torn final line."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image

from tact.config import REPO_ROOT
from tact.llm.client import LLMResult

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from _llm_response_cache import CachingLLMClient, _cache_key  # noqa: E402

SCHEMA = {"name": "single_image_result"}


class _CountingClient:
    def __init__(self):
        self.calls = 0

    def complete_with_image(self, model, image, prompt, schema, *, temperature=None, detail="low"):
        self.calls += 1
        return LLMResult(
            parsed={"contains_target": True}, usage_prompt_tokens=10, usage_completion_tokens=1,
            cost_usd=0.001, latency_sec=0.5, error=None,
        )


def _image(color: str) -> Image.Image:
    return Image.new("RGB", (8, 8), color)


def test_new_responses_are_appended_one_line_each_and_reloaded(tmp_path):
    cache_file = tmp_path / "c.jsonl"
    inner = _CountingClient()
    client = CachingLLMClient(inner, cache_file)
    client.complete_with_image("m", _image("red"), "p", SCHEMA)
    client.complete_with_image("m", _image("blue"), "p", SCHEMA)

    assert len(cache_file.read_text().splitlines()) == 2

    reloaded_inner = _CountingClient()
    reloaded = CachingLLMClient(reloaded_inner, cache_file)
    result = reloaded.complete_with_image("m", _image("red"), "p", SCHEMA)
    assert result.parsed == {"contains_target": True}
    assert reloaded_inner.calls == 0
    assert (reloaded.hits, reloaded.misses) == (1, 0)


def test_legacy_json_cache_is_read_but_never_rewritten(tmp_path):
    legacy = tmp_path / "c.json"
    key = _cache_key("m", _image("red"), "p", SCHEMA, None, "low")
    legacy_result = {
        "parsed": {"contains_target": False}, "usage_prompt_tokens": 1,
        "usage_completion_tokens": 1, "cost_usd": 0.0, "latency_sec": 0.1, "error": None,
    }
    legacy.write_text(json.dumps({key: {"result": legacy_result}}))
    before = legacy.read_text()

    inner = _CountingClient()
    client = CachingLLMClient(inner, tmp_path / "c.jsonl")
    hit = client.complete_with_image("m", _image("red"), "p", SCHEMA)
    client.complete_with_image("m", _image("blue"), "p", SCHEMA)

    assert hit.parsed == {"contains_target": False}
    assert inner.calls == 1
    assert legacy.read_text() == before


def test_torn_final_line_is_skipped_and_next_append_stays_readable(tmp_path):
    cache_file = tmp_path / "c.jsonl"
    client = CachingLLMClient(_CountingClient(), cache_file)
    client.complete_with_image("m", _image("red"), "p", SCHEMA)
    with cache_file.open("a") as f:
        f.write('{"key": "torn", "entr')  # interrupted append, no newline

    client = CachingLLMClient(_CountingClient(), cache_file)
    client.complete_with_image("m", _image("blue"), "p", SCHEMA)

    inner = _CountingClient()
    reloaded = CachingLLMClient(inner, cache_file)
    reloaded.complete_with_image("m", _image("red"), "p", SCHEMA)
    reloaded.complete_with_image("m", _image("blue"), "p", SCHEMA)
    assert inner.calls == 0


def test_fresh_mode_calls_the_api_every_time_and_still_appends(tmp_path):
    cache_file = tmp_path / "c.jsonl"
    CachingLLMClient(_CountingClient(), cache_file).complete_with_image("m", _image("red"), "p", SCHEMA)

    fresh_inner = _CountingClient()
    fresh = CachingLLMClient(fresh_inner, cache_file, use_cached=False)
    fresh.complete_with_image("m", _image("red"), "p", SCHEMA)
    fresh.complete_with_image("m", _image("red"), "p", SCHEMA)

    assert fresh_inner.calls == 2
    assert (fresh.hits, fresh.misses) == (0, 2)
    assert len(cache_file.read_text().splitlines()) == 3  # appended, earlier line kept

    reloaded_inner = _CountingClient()
    reloaded = CachingLLMClient(reloaded_inner, cache_file)
    reloaded.complete_with_image("m", _image("red"), "p", SCHEMA)
    assert reloaded_inner.calls == 0
