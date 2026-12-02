"""Process-wide cached CLIP model instance. Loading CLIP is expensive; get_clip_bundle()'s
lru_cache ensures it happens once per (model_name, pretrained) pair per process, never per call
(the bug this fixes: the prior implementation called open_clip.create_model_and_transforms
fresh on every single scoring invocation).

Default model name is "ViT-B-32-quickgelu", not the reference implementation's "ViT-B-32" —
open_clip warns that plain "ViT-B-32" with pretrained="openai" has a QuickGELU activation
mismatch against the weights it was actually trained with; "-quickgelu" is the correctly
matched variant. Silently using the mismatched activation isn't a stylistic choice worth
carrying over, it's a correctness bug in the original."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import open_clip
import torch


def resolve_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass(frozen=True)
class ClipBundle:
    model: object
    preprocess: object
    tokenizer: object
    device: str


@lru_cache(maxsize=4)
def get_clip_bundle(model_name: str = "ViT-B-32-quickgelu", pretrained: str = "openai") -> ClipBundle:
    device = resolve_device()
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer(model_name)
    return ClipBundle(model=model, preprocess=preprocess, tokenizer=tokenizer, device=device)
