"""Phase 2 tests. CLIP inference is local (no OpenAI API involved), so these run against the
real model — already cached locally, no network download needed — rather than mocked."""
from __future__ import annotations

from tact.datasets.catalog import ImageRecord
from tact.datasets.registry import DatasetRegistry
from tact.embeddings.clip_model import get_clip_bundle
from tact.embeddings.index import EmbeddingIndex, percentile_cutoff

# Known STL-10 categories (from ground_truth.csv): img7/8/9 = airplane, img0/1/2 = cat/truck/etc.
AIRPLANE_IDS = ["img7.jpg", "img8.jpg", "img9.jpg"]
OTHER_IDS = ["img0.jpg", "img1.jpg", "img2.jpg"]


def _fixture_records() -> list[ImageRecord]:
    ds = DatasetRegistry.load().get("stl10")
    ids = sorted(AIRPLANE_IDS + OTHER_IDS)
    return [ImageRecord(dataset="stl10", image_id=i, abs_path=ds.root_path / i) for i in ids]


def test_build_or_load_encodes_once_then_reuses_cache(tmp_path, monkeypatch):
    records = _fixture_records()
    encode_calls = {"n": 0}
    real_encode = EmbeddingIndex._encode_images

    def counting_encode(records_, bundle):
        encode_calls["n"] += 1
        return real_encode(records_, bundle)

    monkeypatch.setattr(EmbeddingIndex, "_encode_images", staticmethod(counting_encode))

    idx1 = EmbeddingIndex.build_or_load("stl10", records, tmp_path)
    idx2 = EmbeddingIndex.build_or_load("stl10", records, tmp_path)

    assert encode_calls["n"] == 1  # second call loaded from disk, didn't re-encode
    assert idx1.image_ids == idx2.image_ids == sorted(AIRPLANE_IDS + OTHER_IDS)


def test_get_clip_bundle_is_cached_across_calls():
    get_clip_bundle.cache_clear()
    b1 = get_clip_bundle("ViT-B-32-quickgelu", "openai")
    b2 = get_clip_bundle("ViT-B-32-quickgelu", "openai")
    assert b1 is b2  # same object -> model was not reloaded
    info = get_clip_bundle.cache_info()
    assert info.misses == 1


def test_score_ranks_airplanes_above_non_airplanes(tmp_path):
    records = _fixture_records()
    idx = EmbeddingIndex.build_or_load("stl10", records, tmp_path)
    scores = idx.score("an airplane")

    airplane_scores = [scores[i] for i in AIRPLANE_IDS]
    other_scores = [scores[i] for i in OTHER_IDS]
    assert min(airplane_scores) > max(other_scores)


def test_score_subset_filters_results(tmp_path):
    records = _fixture_records()
    idx = EmbeddingIndex.build_or_load("stl10", records, tmp_path)
    scores = idx.score("an airplane", subset=AIRPLANE_IDS)
    assert set(scores.keys()) == set(AIRPLANE_IDS)


def test_percentile_cutoff_top_p_semantics():
    scores = {"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0, "e": 5.0}
    # top-40% (2 of 5) should pass -> cutoff is the 60th percentile
    cutoff = percentile_cutoff(scores, percentile=40)
    passing = [k for k, v in scores.items() if v >= cutoff]
    assert set(passing) == {"d", "e"}
