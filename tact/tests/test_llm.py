"""Phase 1 tests. Per the confirmed scope for this build pass, no real OpenAI calls are made —
the retry/backoff path is verified against a mocked client instead of a live 1x1 completion."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from PIL import Image

from tact.llm.client import LLMClient
from tact.llm.cost import UsageNormalized, UnknownModelError, compute_cost
from tact.llm.prompts import SCHEMA_SINGLE, prompt_single


def _fake_response(content: dict, prompt_tokens: int = 100, completion_tokens: int = 10):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(content)))],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


def _client_with_stub(monkeypatch, create_fn) -> LLMClient:
    client = LLMClient(api_key="test-key", max_retries=3, base_delay_sec=0.001)
    monkeypatch.setattr(client._client.chat.completions, "create", create_fn)
    return client


# --- cost.py -----------------------------------------------------------------------------------


def test_compute_cost_known_model():
    usage = UsageNormalized(prompt_tokens=1_000_000, completion_tokens=1_000_000)
    cost = compute_cost("gpt-5-mini", usage)
    assert cost == pytest.approx(0.25 + 2.00)


def test_compute_cost_unknown_model_raises():
    usage = UsageNormalized(prompt_tokens=100, completion_tokens=10)
    with pytest.raises(UnknownModelError):
        compute_cost("not-a-real-model", usage)


# --- client.py -----------------------------------------------------------------------------------


def test_client_retries_then_succeeds(monkeypatch):
    calls = {"n": 0}

    def flaky_create(**kwargs):
        calls["n"] += 1
        if calls["n"] < 3:
            raise ConnectionError("transient network failure")
        return _fake_response({"contains_target": True})

    client = _client_with_stub(monkeypatch, flaky_create)
    image = Image.new("RGB", (10, 10))
    result = client.complete_with_image("gpt-5-mini", image, prompt_single("an airplane"), SCHEMA_SINGLE)

    assert calls["n"] == 3
    assert result.error is None
    assert result.parsed == {"contains_target": True}
    assert result.cost_usd is not None and result.cost_usd > 0


def test_client_exhausts_retries_returns_error_result(monkeypatch):
    def always_fails(**kwargs):
        raise TimeoutError("still down")

    client = _client_with_stub(monkeypatch, always_fails)
    image = Image.new("RGB", (10, 10))
    result = client.complete_with_image("gpt-5-mini", image, prompt_single("an airplane"), SCHEMA_SINGLE)

    assert result.parsed is None
    assert result.error is not None and "TimeoutError" in result.error
    assert result.cost_usd is None


def test_client_omits_temperature_when_not_given(monkeypatch):
    seen_kwargs = {}

    def capture_create(**kwargs):
        seen_kwargs.update(kwargs)
        return _fake_response({"contains_target": False})

    client = _client_with_stub(monkeypatch, capture_create)
    image = Image.new("RGB", (10, 10))
    client.complete_with_image("gpt-5-mini", image, prompt_single("a cat"), SCHEMA_SINGLE)
    assert "temperature" not in seen_kwargs


def test_client_passes_temperature_when_given(monkeypatch):
    seen_kwargs = {}

    def capture_create(**kwargs):
        seen_kwargs.update(kwargs)
        return _fake_response({"contains_target": False})

    client = _client_with_stub(monkeypatch, capture_create)
    image = Image.new("RGB", (10, 10))
    client.complete_with_image(
        "gpt-5-mini", image, prompt_single("a cat"), SCHEMA_SINGLE, temperature=0.25
    )
    assert seen_kwargs["temperature"] == 0.25


def test_client_raises_for_unpriced_model_without_sending_a_request(monkeypatch):
    calls = {"n": 0}

    def create(**kwargs):
        calls["n"] += 1
        return _fake_response({"contains_target": True})

    client = _client_with_stub(monkeypatch, create)
    image = Image.new("RGB", (10, 10))
    with pytest.raises(UnknownModelError):
        client.complete_with_image("not-a-real-model", image, prompt_single("an airplane"), SCHEMA_SINGLE)
    assert calls["n"] == 0


@pytest.mark.parametrize("model", ["gpt-4o-mini", "gpt-4.1-nano"])
def test_non_reasoning_models_are_priced(model):
    usage = UsageNormalized(prompt_tokens=1_000, completion_tokens=100)
    assert compute_cost(model, usage) > 0


# --- rate limits (HTTP 429) ----------------------------------------------------------------------


def _rate_limit_error(headers: dict | None = None, code: str | None = "rate_limit_exceeded"):
    import httpx
    from openai import RateLimitError

    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    response = httpx.Response(429, headers=headers or {}, request=request)
    return RateLimitError("Rate limit reached", response=response, body={"code": code})


def _record_sleeps(monkeypatch) -> list[float]:
    sleeps: list[float] = []
    monkeypatch.setattr("tact.llm.client.time.sleep", sleeps.append)
    return sleeps


def test_rate_limits_get_their_own_longer_retry_budget(monkeypatch):
    sleeps = _record_sleeps(monkeypatch)
    calls = {"n": 0}

    def create(**kwargs):
        calls["n"] += 1
        if calls["n"] <= 6:  # more 429s than the 3 retries allowed for other errors
            raise _rate_limit_error()
        return _fake_response({"contains_target": True})

    client = _client_with_stub(monkeypatch, create)
    result = client.complete_with_image("gpt-5-mini", Image.new("RGB", (10, 10)), prompt_single("an airplane"), SCHEMA_SINGLE)

    assert result.error is None
    assert calls["n"] == 7
    assert len(sleeps) == 6
    # Without Retry-After: 2, 4, 8, 16, 30 (capped), 30 s, each plus up to 2 s of jitter.
    for slept, expected in zip(sleeps, [2, 4, 8, 16, 30, 30]):
        assert expected <= slept < expected + 2


def test_rate_limit_waits_for_retry_after(monkeypatch):
    sleeps = _record_sleeps(monkeypatch)
    responses = iter([_rate_limit_error({"retry-after-ms": "1500"}), None])

    def create(**kwargs):
        error = next(responses)
        if error is not None:
            raise error
        return _fake_response({"contains_target": True})

    client = _client_with_stub(monkeypatch, create)
    result = client.complete_with_image("gpt-5-mini", Image.new("RGB", (10, 10)), prompt_single("an airplane"), SCHEMA_SINGLE)

    assert result.error is None
    assert len(sleeps) == 1 and 1.5 <= sleeps[0] < 3.5


def test_rate_limit_retries_are_bounded(monkeypatch):
    sleeps = _record_sleeps(monkeypatch)

    def create(**kwargs):
        raise _rate_limit_error({"retry-after": "1"})

    client = _client_with_stub(monkeypatch, create)
    result = client.complete_with_image("gpt-5-mini", Image.new("RGB", (10, 10)), prompt_single("an airplane"), SCHEMA_SINGLE)

    assert result.parsed is None and "RateLimitError" in result.error
    assert len(sleeps) == 8


def test_exhausted_quota_is_not_retried(monkeypatch):
    sleeps = _record_sleeps(monkeypatch)
    calls = {"n": 0}

    def create(**kwargs):
        calls["n"] += 1
        raise _rate_limit_error(code="insufficient_quota")

    client = _client_with_stub(monkeypatch, create)
    result = client.complete_with_image("gpt-5-mini", Image.new("RGB", (10, 10)), prompt_single("an airplane"), SCHEMA_SINGLE)

    assert result.parsed is None and "RateLimitError" in result.error
    assert calls["n"] == 1
    assert sleeps == []


def test_sdk_retries_are_disabled_so_the_client_is_the_only_retry_layer():
    client = LLMClient(api_key="test-key")
    assert client._client.max_retries == 0
