"""Shared LLM-response cache for the profiling scripts under scripts/. `CachingLLMClient` wraps
any client duck-typed like tact.llm.client.LLMClient (a
`.complete_with_image(model, image, prompt, schema, *, temperature=None, detail="low") ->
LLMResult` method) and caches every SUCCESSFUL response to disk, keyed by the exact
(model, image content, prompt, schema, temperature, detail) that was sent -- so re-running a
profiling script never re-invokes the LLM for a call it's already made, and any individual raw
response (parsed answer, cost, latency) can be retrieved later without spending on the LLM
again, e.g. if a later step turns out to need something profiling didn't surface.

Only responses with `error is None` are cached -- a failed call always retries against the real
API on the next run rather than permanently freezing in a failure.

The cache key hashes actual image pixel content (not a filename or ImageId), so it's correct
for both a single-image (grid_size=1) call and a composited NxN grid call alike, without needing
to know which image(s) or manifest produced the bytes being sent.

On disk the cache is an append-only JSON Lines file (`<dataset>_<predicate hash>.jsonl`): each
new response appends one `{"key": ..., "entry": ...}` line, so a write costs O(1) rather than
re-serializing the whole cache on every call. An older full-dict `.json` file at the same stem,
from before this format, is still read as a read-only snapshot, so no previously paid-for
response is lost. A torn final line (e.g. a crash mid-append) is skipped on load.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import asdict
from pathlib import Path

from PIL import Image

from tact.config import REPO_ROOT
from tact.llm.client import LLMResult


def llm_response_cache_path(dataset_name: str, predicate: str) -> Path:
    key = hashlib.sha1(predicate.encode()).hexdigest()[:12]
    return REPO_ROOT / "cache" / "llm_responses" / f"{dataset_name}_{key}.jsonl"


def _cache_key(model: str, image: Image.Image, prompt: str, schema: dict, temperature, detail: str) -> str:
    image_hash = hashlib.sha1(image.convert("RGB").tobytes()).hexdigest()
    schema_hash = hashlib.sha1(json.dumps(schema, sort_keys=True).encode()).hexdigest()[:12]
    raw = f"{model}::{image_hash}::{prompt}::{schema_hash}::{temperature}::{detail}"
    return hashlib.sha1(raw.encode()).hexdigest()


def _load(cache_file: Path) -> dict:
    cache: dict = {}
    legacy = cache_file.with_suffix(".json")
    if legacy.exists():
        cache.update(json.loads(legacy.read_text()))
    if cache_file.exists():
        with cache_file.open() as f:
            for line in f:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue  # torn final line from an interrupted append
                cache[record["key"]] = record["entry"]
    return cache


def _terminate_last_line(cache_file: Path) -> None:
    """A torn final line has no trailing newline; without one, the next append would be glued
    onto it and lost along with it."""
    if not cache_file.exists() or cache_file.stat().st_size == 0:
        return
    with cache_file.open("rb") as f:
        f.seek(-1, 2)
        ends_with_newline = f.read(1) == b"\n"
    if not ends_with_newline:
        with cache_file.open("a") as f:
            f.write("\n")


class CachingLLMClient:
    """Drop-in for LLMClient: identical complete_with_image signature, transparent caching.
    Thread-safe (reference labeling, profiling, and execution call this from up to
    LLM_MAX_WORKERS threads at once) -- the real API call happens outside the lock so
    concurrency is preserved; only the cache check/append is serialized.

    use_cached=False skips every lookup, so each call goes to the API and reports what it
    actually cost and how long it took. Responses are still appended, so the latest one for a
    key wins on the next cached run and earlier lines stay in the file."""

    def __init__(self, inner, cache_file: Path, *, use_cached: bool = True):
        self._inner = inner
        self._use_cached = use_cached
        self._cache_file = cache_file
        self._cache_file.parent.mkdir(parents=True, exist_ok=True)
        self._cache: dict = _load(cache_file)
        _terminate_last_line(cache_file)
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def complete_with_image(
        self, model: str, image: Image.Image, prompt: str, schema: dict,
        *, temperature: float | None = None, detail: str = "low",
    ) -> LLMResult:
        key = _cache_key(model, image, prompt, schema, temperature, detail)

        with self._lock:
            entry = self._cache.get(key) if self._use_cached else None
            if entry is not None:
                self.hits += 1
            else:
                self.misses += 1
        if entry is not None:
            return LLMResult(**entry["result"])

        result = self._inner.complete_with_image(
            model, image, prompt, schema, temperature=temperature, detail=detail
        )

        if result.error is None:  # never permanently cache a failure -- always retry those
            entry = {
                "model": model,
                "prompt": prompt,
                "detail": detail,
                "cached_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "result": asdict(result),
            }
            line = json.dumps({"key": key, "entry": entry}) + "\n"
            with self._lock:
                self._cache[key] = entry
                with self._cache_file.open("a") as f:
                    f.write(line)
        return result
