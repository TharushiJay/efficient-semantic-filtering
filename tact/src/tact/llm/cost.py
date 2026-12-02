"""Model pricing registry and cost computation — the ONE place any operator's dollar cost gets
computed. An unrecognized model raises UnknownModelError rather than silently degrading to zero
cost (the bug this fixes: the prior implementation returned a literal error string like
"Add token price for model" on a pricing miss, and callers coerced that string to $0.0)."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from tact.config import load_models_config


class UnknownModelError(Exception):
    pass


@dataclass(frozen=True)
class ModelCapability:
    name: str
    input_price_per_1m: float
    output_price_per_1m: float


@dataclass(frozen=True)
class UsageNormalized:
    """Normalizes whatever shape the SDK's usage object has into one consistent form, so
    downstream code never branches on which model returned the response."""
    prompt_tokens: int
    completion_tokens: int


@lru_cache(maxsize=1)
def _registry() -> dict[str, ModelCapability]:
    raw = load_models_config()
    return {
        name: ModelCapability(
            name=name,
            input_price_per_1m=cfg["input_price_per_1m"],
            output_price_per_1m=cfg["output_price_per_1m"],
        )
        for name, cfg in raw.items()
    }


def get_model_capability(model: str) -> ModelCapability:
    try:
        return _registry()[model]
    except KeyError:
        raise UnknownModelError(
            f"No pricing configured for model {model!r}; add it to configs/models.yaml"
        ) from None


def normalize_usage(usage) -> UsageNormalized:
    """usage is an OpenAI SDK CompletionUsage object (or any object/duck-type exposing
    prompt_tokens/completion_tokens attributes, e.g. a test fixture)."""
    return UsageNormalized(
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
    )


def compute_cost(model: str, usage: UsageNormalized) -> float:
    cap = get_model_capability(model)
    cost = (
        cap.input_price_per_1m * usage.prompt_tokens
        + cap.output_price_per_1m * usage.completion_tokens
    ) / 1_000_000
    return round(cost, 8)
