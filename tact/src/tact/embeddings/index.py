"""EmbeddingIndex: build-or-load a per-dataset CLIP embedding cache, and score a text query
against it. Image features are computed once and cached to disk; at query time only the text
predicate needs encoding, then cosine similarity (a plain dot product, since both sides are
L2-normalized) against every cached image vector produces a ranking. No LLM calls involved.

One `score()` method handles both the full-set and subset case (an optional `subset` filter),
unlike the reference implementation's two ~95%-duplicate functions for the same thing."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from tact.datasets.catalog import ImageId, ImageRecord
from tact.embeddings.clip_model import get_clip_bundle

BATCH_SIZE = 25
DEFAULT_PERCENTILES: list[float] = [1, 2, 3, 4, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95]


def _cache_key(clip_model: str, pretrained: str) -> str:
    return hashlib.sha1(f"{clip_model}::{pretrained}".encode()).hexdigest()[:12]


@dataclass(frozen=True)
class EmbeddingIndex:
    image_ids: list[ImageId]
    features: torch.Tensor  # [N, D], L2-normalized, on `device`
    clip_model: str
    pretrained: str
    device: str

    @classmethod
    def build_or_load(
        cls,
        dataset_name: str,
        records: list[ImageRecord],
        cache_dir: Path,
        clip_model: str = "ViT-B-32-quickgelu",
        pretrained: str = "openai",
    ) -> "EmbeddingIndex":
        cache_dir.mkdir(parents=True, exist_ok=True)
        key = _cache_key(clip_model, pretrained)
        features_path = cache_dir / f"{dataset_name}_{key}.pt"
        paths_path = cache_dir / f"{dataset_name}_{key}.paths.txt"
        meta_path = cache_dir / f"{dataset_name}_{key}.meta.json"

        expected_ids = [r.image_id for r in records]
        bundle = get_clip_bundle(clip_model, pretrained)

        if features_path.exists() and paths_path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text())
            cached_ids = paths_path.read_text().splitlines()
            # Staleness check: same model/pretrained AND same exact image set, in the same
            # order (image_ids are catalog.scan_dataset's stable, sorted order).
            if (
                meta.get("clip_model") == clip_model
                and meta.get("pretrained") == pretrained
                and cached_ids == expected_ids
            ):
                features = torch.load(features_path, map_location=bundle.device)
                return cls(
                    image_ids=cached_ids, features=features,
                    clip_model=clip_model, pretrained=pretrained, device=bundle.device,
                )

        features = cls._encode_images(records, bundle)

        torch.save(features.cpu(), features_path)
        paths_path.write_text("\n".join(expected_ids))
        meta_path.write_text(json.dumps({
            "clip_model": clip_model,
            "pretrained": pretrained,
            "dataset": dataset_name,
            "n_images": len(expected_ids),
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }))

        return cls(
            image_ids=expected_ids, features=features,
            clip_model=clip_model, pretrained=pretrained, device=bundle.device,
        )

    @staticmethod
    def _encode_images(records: list[ImageRecord], bundle) -> torch.Tensor:
        all_features = []
        for i in range(0, len(records), BATCH_SIZE):
            batch = records[i:i + BATCH_SIZE]
            images = [bundle.preprocess(Image.open(r.abs_path).convert("RGB")) for r in batch]
            tensor = torch.stack(images).to(bundle.device)
            with torch.no_grad():
                feats = bundle.model.encode_image(tensor)
            all_features.append(F.normalize(feats, dim=-1))
        return torch.cat(all_features, dim=0)

    def score(self, query: str, subset: list[ImageId] | None = None) -> dict[ImageId, float]:
        """Cosine similarity of `query` against every (or a `subset` of) cached image vectors."""
        bundle = get_clip_bundle(self.clip_model, self.pretrained)
        tokens = bundle.tokenizer([query]).to(bundle.device)
        with torch.no_grad():
            text_feat = F.normalize(bundle.model.encode_text(tokens), dim=-1)

        sims = (self.features.to(bundle.device) @ text_feat.T).squeeze(-1).cpu().numpy()
        scored = dict(zip(self.image_ids, sims.tolist()))
        if subset is not None:
            subset_set = set(subset)
            scored = {k: v for k, v in scored.items() if k in subset_set}
        return scored


def percentile_cutoff(scores: dict[ImageId, float] | list[float], percentile: float) -> float:
    """score_cutoff = the (100-p)th percentile of the score distribution: top-p% of the ranking
    passes. A percentile is scale-invariant across predicates/datasets, unlike a fixed absolute
    similarity score (raw CLIP similarity isn't directly comparable across different text
    queries — a fixed threshold silently assumes it is)."""
    values = list(scores.values()) if isinstance(scores, dict) else list(scores)
    return float(np.percentile(values, 100 - percentile))
