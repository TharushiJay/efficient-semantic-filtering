"""Repo-relative config loading. Every path resolved here is relative to the repo root, never
the caller's working directory — so tact works the same whether invoked from a notebook, a
test, or a script in experiments/."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

# src/tact/config.py -> src/tact -> src -> repo root
REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / "configs"

# Concurrent LLM calls, shared by reference labeling, profiling, and execution. The reference
# implementation used 20; 16 leaves headroom under OpenAI rate limits (LLMClient retries 429s
# with backoff either way).
LLM_MAX_WORKERS = 16


@lru_cache(maxsize=1)
def load_datasets_config() -> dict:
    with open(CONFIGS_DIR / "datasets.yaml") as f:
        return yaml.safe_load(f)["datasets"]


@lru_cache(maxsize=1)
def load_models_config() -> dict:
    with open(CONFIGS_DIR / "models.yaml") as f:
        return yaml.safe_load(f)["models"]


def get_openai_api_key() -> str:
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    return key


def db_path() -> Path:
    return REPO_ROOT / "tact.db"
