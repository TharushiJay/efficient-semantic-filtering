"""Shared LLM client: the one place retry/backoff+jitter is implemented, used uniformly by
reference-model labeling, profiling, and execution alike (never reimplemented per call site).
A failed call — after retries are exhausted — is returned as an explicit LLMResult with `error`
set, never raised and never silently dropped; the caller decides how to score/count it.

A model with no configured price is a setup error, not a failed call: it raises
UnknownModelError before any request is sent. Retrying cannot fix it, and letting the retry
loop catch it would pay for every attempt and then discard the answers.

Rate limits (HTTP 429) get their own, longer retry budget. A 429 means the account's
requests- or tokens-per-minute window is full, and a few quick 1-2-4 s retries land in that same
window and give up, losing the answer. So a 429 waits for the server's Retry-After when given,
otherwise backs off exponentially up to a cap, with jitter so parallel workers don't all retry
at once. A 429 for an exhausted quota (`insufficient_quota`) is not retried, since waiting cannot
fix it. The SDK's own retries are turned off so this is the only retry layer."""
from __future__ import annotations

import base64
import json
import random
import time
from dataclasses import dataclass
from io import BytesIO

from openai import OpenAI, RateLimitError
from PIL import Image

from tact.config import get_openai_api_key
from tact.llm.cost import compute_cost, get_model_capability, normalize_usage


@dataclass(frozen=True)
class LLMResult:
    parsed: dict | None
    usage_prompt_tokens: int | None
    usage_completion_tokens: int | None
    cost_usd: float | None
    latency_sec: float
    error: str | None


def _encode_image(image: Image.Image) -> str:
    buf = BytesIO()
    image.convert("RGB").save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _retry_after_sec(error: RateLimitError) -> float | None:
    """The wait the server asked for, from `retry-after-ms` or `retry-after` (seconds)."""
    headers = getattr(getattr(error, "response", None), "headers", None) or {}
    for name, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        value = headers.get(name)
        if value is None:
            continue
        try:
            return max(0.0, float(value) * scale)
        except ValueError:
            continue  # e.g. an HTTP-date Retry-After; fall back to backoff
    return None


class LLMClient:
    def __init__(
        self,
        api_key: str | None = None,
        max_retries: int = 3,
        base_delay_sec: float = 1.0,
        max_rate_limit_retries: int = 8,
        rate_limit_base_delay_sec: float = 2.0,
        rate_limit_max_delay_sec: float = 30.0,
    ):
        self._client = OpenAI(api_key=api_key or get_openai_api_key(), max_retries=0)
        self._max_retries = max_retries
        self._base_delay_sec = base_delay_sec
        self._max_rate_limit_retries = max_rate_limit_retries
        self._rate_limit_base_delay_sec = rate_limit_base_delay_sec
        self._rate_limit_max_delay_sec = rate_limit_max_delay_sec

    def complete_with_image(
        self,
        model: str,
        image: Image.Image,
        prompt: str,
        schema: dict,
        *,
        temperature: float | None = None,
        detail: str = "low",
    ) -> LLMResult:
        """temperature is omitted from the request entirely when None, rather than defaulted to
        0.0 — gpt-5-mini and gpt-5-nano reject any explicit temperature other than the default
        1.0 (confirmed via tests/check_temperature_support.py), so no caller in this codebase
        passes an explicit value; the parameter is kept for models that do support it."""
        get_model_capability(model)  # raises UnknownModelError before anything is sent or paid for
        b64 = _encode_image(image)
        t0 = time.time()
        last_error: str | None = None

        kwargs = dict(
            model=model,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": detail},
                    },
                ],
            }],
            response_format={"type": "json_schema", "json_schema": schema},
        )
        if temperature is not None:
            kwargs["temperature"] = temperature

        failures = 0
        rate_limited = 0
        while True:
            try:
                resp = self._client.chat.completions.create(**kwargs)
                latency = time.time() - t0
                raw = resp.choices[0].message.content
                parsed = json.loads(raw) if raw else None
                usage = normalize_usage(resp.usage)
                cost = compute_cost(model, usage)
                return LLMResult(
                    parsed=parsed,
                    usage_prompt_tokens=usage.prompt_tokens,
                    usage_completion_tokens=usage.completion_tokens,
                    cost_usd=cost,
                    latency_sec=round(latency, 3),
                    error=None,
                )
            except RateLimitError as e:
                last_error = f"{type(e).__name__}: {e}"
                if getattr(e, "code", None) == "insufficient_quota":
                    break
                if rate_limited >= self._max_rate_limit_retries:
                    break
                delay = _retry_after_sec(e)
                if delay is None:
                    delay = min(
                        self._rate_limit_base_delay_sec * (2 ** rate_limited),
                        self._rate_limit_max_delay_sec,
                    )
                rate_limited += 1
                time.sleep(delay + random.uniform(0, self._rate_limit_base_delay_sec))
            except Exception as e:  # noqa: BLE001 - retried; a final failure is a result, not a raise
                last_error = f"{type(e).__name__}: {e}"
                if failures >= self._max_retries:
                    break
                delay = self._base_delay_sec * (2 ** failures) + random.uniform(0, self._base_delay_sec)
                failures += 1
                time.sleep(delay)

        return LLMResult(
            parsed=None,
            usage_prompt_tokens=None,
            usage_completion_tokens=None,
            cost_usd=None,
            latency_sec=round(time.time() - t0, 3),
            error=last_error,
        )
