"""Standalone check (not a pytest test): does each production model accept an explicit
temperature=0 on chat.completions.create? Some reasoning-tuned models only accept the default
temperature and 400 on any explicit value. Makes real, billed OpenAI calls with a 1x1 test image
and the smallest schema in the repo, so it is run manually, never collected by pytest.

Usage: python tests/check_temperature_support.py
"""
from __future__ import annotations

from PIL import Image

from tact.llm.client import LLMClient
from tact.llm.prompts import SCHEMA_SINGLE, prompt_single

MODELS = ["gpt-5-mini", "gpt-5-nano", "gpt-4.1-mini"]


def main() -> None:
    client = LLMClient(max_retries=0)
    image = Image.new("RGB", (1, 1))
    prompt = prompt_single("an airplane")

    results = []
    for model in MODELS:
        result = client.complete_with_image(model, image, prompt, SCHEMA_SINGLE, temperature=0)
        accepted = result.error is None
        results.append((model, accepted, result.error))

    print(f"\n{'model':<16} {'accepts temperature=0':<24} error")
    print("-" * 70)
    for model, accepted, error in results:
        print(f"{model:<16} {str(accepted):<24} {error or ''}")


if __name__ == "__main__":
    main()
