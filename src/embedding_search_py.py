#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# 1. Load the cached CLIP embeddings for STL-10 dataset images


# In[2]:


# get_ipython().system('pip install torch torchvision pillow faiss-cpu ftfy regex tqdm open_clip_torch')


# In[15]:


from pathlib import Path
import os, shutil
from typing import List, Tuple

import torch
import torch.nn.functional as F
import pandas as pd
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm
import open_clip
from natsort import natsorted
import os
import base64
import openai
import pandas as pd
from PIL import Image
import re
from typing import Set, Tuple, Iterable, List
import numpy as np
import random
import time

# # # Accepted image extensions
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tiff"}
REPO_DIR = Path("")
model = ''
preprocess = ''
device = ''
BATCH_SIZE = 25
MODEL = ''
PRETRAINED = ''



# In[11]:


def resolve_device(dev: str) -> str:
    if dev == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return dev

def load_image_paths(repo_dir: Path) -> List[Path]:
    paths = []
    for p in repo_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            paths.append(p)
    return sorted(paths)

def pil_open_rgb(path: Path) -> Image.Image:
    img = Image.open(path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img

def batched(iterable, n):
    batch = []
    for x in iterable:
        batch.append(x)
        if len(batch) == n:
            yield batch
            batch = []
    if batch:
        yield batch




# In[26]:


from pathlib import Path
import json, hashlib
import torch, torch.nn.functional as F
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

CACHE_DIR = Path("./clip_cache/results/.clip_cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

def _model_key(model_name: str, pretrained: str) -> str:
    raw = f"{model_name}::{pretrained}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]

def _cache_paths(model_name: str, pretrained: str):
    key = _model_key(model_name, pretrained)
    base = CACHE_DIR / key
    return {
        "features": base.with_suffix(".pt"),
        "paths": base.with_suffix(".paths.txt"),
        "meta": base.with_suffix(".meta.json"),
    }

def _gather_images(repo_dir: Path, exts):
    return sorted([p for p in repo_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts])

def _open_rgb(p: Path):
    img = Image.open(p)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img

# def build_or_load_cache(REPO_DIR, IMAGE_EXTS, model, preprocess, device, BATCH_SIZE, MODEL, PRETRAINED):
#     cp = _cache_paths(MODEL, PRETRAINED)
#     # If cache exists, try to reuse it (quick path)
#     if all(Path(cp[k]).exists() for k in ["features", "paths", "meta"]):
#         with open(cp["meta"], "r") as f:
#             meta = json.load(f)
#         # If repo or model differs, rebuild
#         if meta.get("model") == MODEL and meta.get("pretrained") == PRETRAINED and meta.get("repo") == str(REPO_DIR):
#             paths = [Path(x) for x in Path(cp["paths"]).read_text().splitlines()]
#             feats = torch.load(cp["features"], map_location="cpu")  # [N, D], L2-normalized
#             # If any path is missing now, rebuild
#             if all(p.exists() for p in paths):
#                 print(f"Loaded cached embeddings for {len(paths)} images.")
#                 return paths, feats
#             else:
#                 print("Some cached image paths no longer exist. Rebuilding cache…")
#         else:
#             print("Cache model/repo mismatch. Rebuilding cache…")

#     # Build cache
#     paths = _gather_images(REPO_DIR, IMAGE_EXTS)
#     if not paths:
#         raise RuntimeError(f"No images found in {REPO_DIR}")

#     all_feats = []
#     model.eval()
#     with torch.no_grad():
#         for i in tqdm(range(0, len(paths), BATCH_SIZE), desc="Encoding images"):
#             batch = paths[i:i+BATCH_SIZE]
#             imgs = []
#             keep = []
#             for p in batch:
#                 try:
#                     imgs.append(preprocess(_open_rgb(p)))
#                     keep.append(p)
#                 except (UnidentifiedImageError, OSError):
#                     print(f"Skipping unreadable image: {p}")
#             if not imgs:
#                 continue
#             im = torch.stack(imgs).to(device)
#             f = model.encode_image(im)
#             f = F.normalize(f, dim=-1).to("cpu")
#             all_feats.append(f)

#     feats = torch.cat(all_feats, dim=0) if all_feats else torch.empty(0, model.text_projection.shape[1])
#     # Save cache
#     torch.save(feats, cp["features"])
#     Path(cp["paths"]).write_text("\n".join(str(p) for p in paths))
#     with open(cp["meta"], "w") as f:
#         json.dump({"model": MODEL, "pretrained": PRETRAINED, "repo": str(REPO_DIR)}, f)
#     print(f"Cached embeddings for {len(paths)} images.")
#     return paths, feats


# paths, img_feats = build_or_load_cache(REPO_DIR, IMAGE_EXTS, model, preprocess, device, BATCH_SIZE, MODEL, PRETRAINED)

# def search_and_export(
#     QUERY,
#     img_paths,
#     img_feats,            # [N, D], L2-normalized
#     OUT_DIR,
#     TOP_K=None,
#     THRESHOLD=None,
#     CSV_NAME="selected_images.csv",
#     include_score_in_name=True,     # adds __0.4321 to filenames
#     clean_out=False                 # delete existing files in OUT_DIR first
#   ):
#     import shutil, os
#     from pathlib import Path
#     import pandas as pd
#     import torch
#     import torch.nn.functional as F

#     OUT_DIR.mkdir(parents=True, exist_ok=True)
#     if clean_out:
#         for p in OUT_DIR.iterdir():
#             if p.is_file():
#                 p.unlink()

#     # Encode the text query (cheap)
#     with torch.no_grad():
#         tok = tokenizer([QUERY]).to(device)
#         t = F.normalize(model.encode_text(tok), dim=-1).to("cpu")  # [1, D]

#     # Rank by cosine similarity (descending)
#     sims = (img_feats @ t.T).squeeze(1)  # [N]
#     ranked = sorted(zip(img_paths, sims.tolist()), key=lambda x: x[1], reverse=True)

#     # Filter by threshold and/or cap by TOP_K
#     if THRESHOLD is not None:
#         ranked = [(p, s) for p, s in ranked if s >= THRESHOLD]
#     if TOP_K is not None and TOP_K > 0:
#         ranked = ranked[:TOP_K]

#     # Copy with rank-prefixed names for stable ordering
#     copied = []
#     for rank, (src, score) in enumerate(ranked, 1):
#         stem, suf = src.stem, src.suffix
#         if include_score_in_name:
#             new_name = f"{rank:04d}__{stem}__{score:.4f}{suf}"
#         else:
#             new_name = f"{rank:04d}__{stem}{suf}"

#         dest = OUT_DIR / new_name
#         # shutil.copy2(src, dest)
#         copied.append((rank, dest.name, float(score), str(src)))

#     # CSV manifest
#     df = pd.DataFrame(copied, columns=["rank","filename","score","source_path"])
#     df.to_csv(OUT_DIR/CSV_NAME, index=False)

#     print(f"Query: {QUERY}")
#     print(f"Exported {len(copied)} images to {OUT_DIR.resolve()} in similarity order.")
#     print(f"CSV: {OUT_DIR/CSV_NAME}")
#     return df


# In[ ]:





# In[13]:


def rank_by_predicate_from_cache(
    predicate: str,
    out_dir,
    out_csv_name: str,
    cached_embeddings_path: str,
    model_name: str = "ViT-B-32",
    pretrained: str = "openai",
    device_name: str = "auto",
    top_k: int = None,
    threshold: float = None,
    include_score_in_name: bool = True,
    clean_out: bool = False
) -> pd.DataFrame:
    """
    Generate a ranking of images based on a text predicate using pre-cached embeddings.
    
    Args:
        predicate: Text query for filtering images (e.g., "airplanes")
        out_dir: Output directory for results and CSV
        out_csv_name: Name of output CSV file (e.g., "results.csv")
        cached_embeddings_path: Path to cached embeddings directory (containing .pt and .paths.txt files)
        model_name: CLIP model name (e.g., "ViT-B-32")
        pretrained: Pretrained model source (e.g., "openai", "laion2b_s34b_b79k")
        device_name: Device to use for encoding ("auto", "cuda", "cpu", or "mps")
        top_k: Keep top-K matches by similarity (None = keep all)
        threshold: Keep all matches >= threshold score (None = no threshold)
        include_score_in_name: Add similarity score to filenames
        clean_out: Delete existing files in OUT_DIR first
    
    Returns:
        DataFrame with ranking results (rank, filename, score, source_path)
    """
    import torch
    import torch.nn.functional as F
    import pandas as pd
    from pathlib import Path
    import hashlib
    
    out_dir = Path(out_dir)
    cached_embeddings_path = Path(cached_embeddings_path)
    
    # Resolve device
    device_actual = resolve_device(device_name)
    
    # Compute cache key from model name and pretrained source (same as _model_key)
    raw = f"{model_name}::{pretrained}"
    cache_key = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
    
    # Construct cache file paths
    features_file = cached_embeddings_path / f"{cache_key}.pt"
    paths_file = cached_embeddings_path / f"{cache_key}.paths.txt"
    
    # Load cached embeddings and paths
    if not features_file.exists():
        raise FileNotFoundError(f"Cached embeddings not found at {features_file}")
    if not paths_file.exists():
        raise FileNotFoundError(f"Cached image paths not found at {paths_file}")
    
    img_feats = torch.load(features_file, map_location="cpu")  # [N, D], L2-normalized
    img_paths = [Path(x) for x in paths_file.read_text().splitlines()]
    
    print(f"Loaded cached embeddings: {len(img_paths)} images, dim={img_feats.shape[1]}")
    
    # Load CLIP model for text encoding
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained, device=device_actual
    )
    tokenizer = open_clip.get_tokenizer(model_name)
    model.eval()
    
    # Encode the text predicate
    with torch.no_grad():
        tok = tokenizer([predicate]).to(device_actual)
        text_feat = F.normalize(model.encode_text(tok), dim=-1).to("cpu")  # [1, D]
    
    # Rank by cosine similarity (descending)
    sims = (img_feats @ text_feat.T).squeeze(1)  # [N]
    ranked = sorted(zip(img_paths, sims.tolist()), key=lambda x: x[1], reverse=True)
    
    # Filter by threshold and/or cap by TOP_K
    if threshold is not None:
        ranked = [(p, s) for p, s in ranked if s >= threshold]
    if top_k is not None and top_k > 0:
        ranked = ranked[:top_k]
    
    # Create results DataFrame
    out_dir.mkdir(parents=True, exist_ok=True)
    if clean_out:
        for p in out_dir.iterdir():
            if p.is_file():
                p.unlink()
    
    results = []
    for rank, (src, score) in enumerate(ranked, 1):
        stem, suf = src.stem, src.suffix
        if include_score_in_name:
            new_name = f"{rank:04d}__{stem}__{score:.4f}{suf}"
        else:
            new_name = f"{rank:04d}__{stem}{suf}"
        
        results.append((rank, new_name, float(score), str(src)))
    
    # Save to CSV
    df = pd.DataFrame(results, columns=["rank", "filename", "score", "source_path"])
    csv_path = out_dir / out_csv_name
    df.to_csv(csv_path, index=False)
    
    print(f"Predicate: {predicate}")
    print(f"Ranked {len(results)} images to {out_dir.resolve()}")
    print(f"CSV saved to: {csv_path}")
    
    return df

def rank_subset_by_predicate_from_cache(
    predicate: str,
    out_dir,
    out_csv_name: str,
    cached_embeddings_path: str,
    model_name: str = "ViT-B-32",
    pretrained: str = "openai",
    device_name: str = "auto",
    top_k: int = None,
    threshold: float = None,
    include_score_in_name: bool = True,
    clean_out: bool = False,
    subset_paths: List[str|Path] = None,
) -> pd.DataFrame:
    """
    Generate a ranking of images based on a text predicate using pre-cached embeddings.
    
    Args:
        predicate: Text query for filtering images (e.g., "airplanes")
        out_dir: Output directory for results and CSV
        out_csv_name: Name of output CSV file (e.g., "results.csv")
        cached_embeddings_path: Path to cached embeddings directory (containing .pt and .paths.txt files)
        model_name: CLIP model name (e.g., "ViT-B-32")
        pretrained: Pretrained model source (e.g., "openai", "laion2b_s34b_b79k")
        device_name: Device to use for encoding ("auto", "cuda", "cpu", or "mps")
        top_k: Keep top-K matches by similarity (None = keep all)
        threshold: Keep all matches >= threshold score (None = no threshold)
        include_score_in_name: Add similarity score to filenames
        clean_out: Delete existing files in OUT_DIR first
        subset_paths: List of specific image paths to consider (None = all)
    Returns:
        DataFrame with ranking results (rank, filename, score, source_path)
    """
    import torch
    import torch.nn.functional as F
    import pandas as pd
    from pathlib import Path
    import hashlib
    
    out_dir = Path(out_dir)
    cached_embeddings_path = Path(cached_embeddings_path)
    
    # Resolve device
    device_actual = resolve_device(device_name)
    
    # Compute cache key from model name and pretrained source (same as _model_key)
    raw = f"{model_name}::{pretrained}"
    cache_key = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
    
    # Construct cache file paths
    features_file = cached_embeddings_path / f"{cache_key}.pt"
    paths_file = cached_embeddings_path / f"{cache_key}.paths.txt"
    
    # Load cached embeddings and paths
    if not features_file.exists():
        raise FileNotFoundError(f"Cached embeddings not found at {features_file}")
    if not paths_file.exists():
        raise FileNotFoundError(f"Cached image paths not found at {paths_file}")
    
    img_feats = torch.load(features_file, map_location="cpu")  # [N, D], L2-normalized
    img_paths = [Path(x) for x in paths_file.read_text().splitlines()]

    # Apply subset filtering if provided
    if subset_paths is not None:
        subset_set = set(Path(p) for p in subset_paths)
        filtered = [(p, f) for p, f in zip(img_paths, img_feats) if p in subset_set]
        if not filtered:
            raise ValueError("No images found in the provided subset paths.")
        img_paths, img_feats = zip(*filtered)
        img_paths = list(img_paths)
        img_feats = torch.stack(img_feats)
    
    
    print(f"Loaded cached embeddings: {len(img_paths)} images, dim={img_feats.shape[1]}")
    
    # Load CLIP model for text encoding
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained, device=device_actual
    )
    tokenizer = open_clip.get_tokenizer(model_name)
    model.eval()
    
    # Encode the text predicate
    with torch.no_grad():
        tok = tokenizer([predicate]).to(device_actual)
        text_feat = F.normalize(model.encode_text(tok), dim=-1).to("cpu")  # [1, D]
    
    # Rank by cosine similarity (descending)
    sims = (img_feats @ text_feat.T).squeeze(1)  # [N]
    ranked = sorted(zip(img_paths, sims.tolist()), key=lambda x: x[1], reverse=True)
    
    # Filter by threshold and/or cap by TOP_K
    if threshold is not None:
        ranked = [(p, s) for p, s in ranked if s >= threshold]
    if top_k is not None and top_k > 0:
        ranked = ranked[:top_k]
    
    # Create results DataFrame
    out_dir.mkdir(parents=True, exist_ok=True)
    if clean_out:
        for p in out_dir.iterdir():
            if p.is_file():
                p.unlink()
    
    results = []
    for rank, (src, score) in enumerate(ranked, 1):
        stem, suf = src.stem, src.suffix
        if include_score_in_name:
            new_name = f"{rank:04d}__{stem}__{score:.4f}{suf}"
        else:
            new_name = f"{rank:04d}__{stem}{suf}"
        
        results.append((rank, new_name, float(score), str(src)))
    
    # Save to CSV
    df = pd.DataFrame(results, columns=["rank", "filename", "score", "source_path"])
    csv_path = out_dir / out_csv_name
    df.to_csv(csv_path, index=False)
    
    print(f"Predicate: {predicate}")
    print(f"Ranked {len(results)} images to {out_dir.resolve()}")
    print(f"CSV saved to: {csv_path}")
    
    return df

# In[14]:


# df = rank_by_predicate_from_cache(
#     predicate="airplanes",
#     out_dir=Path("embeddding_search"),
#     out_csv_name="embedding_ranking_airplanes.csv",
#     cached_embeddings_path="../Benchmarks/STL10/clip_cache/results/.clip_cache/",
#     model_name="ViT-B-32",
#     pretrained="openai",
# )


# In[ ]:


# Binary Search


# Check results within window
# If precision drops below target, decide on k


# In[54]:


# Return the cost of using a particular LLM
def get_cost(usage, model):

    input_price = 0
    output_price = 0
    input_tokens = 0
    output_tokens = 0

    if model == "gpt-4o":
        input_price = 2.5/1000000
        output_price = 10/1000000
        input_tokens = usage['input_tokens']
        output_tokens = usage['output_tokens']
    elif model =="gpt-4.1":
        input_price = 2/1000000
        output_price = 8/1000000
        input_tokens = usage.prompt_tokens
        output_tokens = usage.completion_tokens
    elif model =="gpt-4.1-mini":
        input_price = 0.4/1000000
        output_price = 1.6/1000000
        input_tokens = usage.prompt_tokens
        output_tokens = usage.completion_tokens
    elif model == "o3":
        input_price = 2/1000000
        output_price = 8/1000000
        input_tokens = usage.prompt_tokens
        output_tokens = usage.completion_tokens
    elif model == "o4-mini":
        input_price = 1.1/1000000
        output_price = 4.4/1000000
        input_tokens = usage.prompt_tokens
        output_tokens = usage.completion_tokens
    elif model =="gpt-4o-mini":
        input_price = 0.15/1000000
        output_price = 0.6/1000000
        input_tokens = usage.prompt_tokens
        output_tokens = usage.completion_tokens
    elif model == "gpt-4.1-nano":
        input_price = 0.1/1000000
        output_price = 0.4/1000000
        input_tokens = usage.prompt_tokens
        output_tokens = usage.completion_tokens
    elif model == "gpt-5-mini":
        input_price = 0.25/1000000
        output_price = 2/1000000
        input_tokens = usage.prompt_tokens
        output_tokens = usage.completion_tokens
    elif model == "gpt-5-nano":
        input_price = 0.05/1000000
        output_price = 0.4/1000000
        input_tokens = usage.prompt_tokens
        output_tokens = usage.completion_tokens

    else:
        return "Add token price for model"

    cost = input_price*input_tokens + output_price*output_tokens
    print("Total cost:",cost)
    return cost

# Evaluate predicate on image using LLM
def evaluate_predicate(image_path, predicate, model="gpt-4o-mini"):
    prompt = f"Does the following image satisfy the predicate: {predicate}? Answer 'Yes' or 'No'. If you are unsure, answer 'Yes'."
    with open(image_path, "rb") as f:
        image_bytes = f.read()
    
    base64_image = base64.b64encode(image_bytes).decode("utf-8")
    
    response = openai.chat.completions.create(
        model=model,
        messages=[
            {"role": "user", "content": [
                {"type": "text", "text": f"{prompt}"},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}", "detail": "low"}}
            ]}
        ],
    )
    
    return response


# In[ ]:


total_search_cost = 0.0

def query_neighbor_window(image_arr, mid, predicate, cached_responses):
    """Query images in neighbor window (±2 positions, excluding mid) and count affirmative responses."""
    global total_search_cost
    affirmative_count = 0
    neighbor_indices = [i for i in range(mid - 2, mid + 3) if 0 <= i < len(image_arr) and i != mid]
    
    for i in neighbor_indices:
        img_path = image_arr[i]
        if img_path in cached_responses:
            response_text = cached_responses[img_path]
        else:
            response = evaluate_predicate(img_path, predicate)
            response_text = response.choices[0].message.content
            cached_responses[img_path] = response_text
            total_search_cost += get_cost(response.usage, model="gpt-4o-mini")
        
        if 'yes' in response_text.lower() or 'maybe' in response_text.lower():
            affirmative_count += 1
    
    return affirmative_count, neighbor_indices

def find_best_yes_in_neighbors(image_arr, neighbor_indices, cached_responses, last_index):
    """Find the rightmost neighbor index that is YES/MAYBE."""
    best_yes = max(
        [i for i in neighbor_indices
         if image_arr[i] in cached_responses and
         ('yes' in cached_responses[image_arr[i]].lower() or
          'maybe' in cached_responses[image_arr[i]].lower())],
        default=last_index
    )
    return best_yes

def decide_search_direction(image_arr, mid, mid_result, predicate, cached_responses, last_index):
    """
    Determine search direction (left, right, or boundary).
    Returns: (search_direction, new_last_index) where search_direction is 'left', 'right', or 'boundary'
    """
    is_mid_affirmative = 'yes' in mid_result.lower() or 'maybe' in mid_result.lower()
    affirmative_count, neighbor_indices = query_neighbor_window(image_arr, mid, predicate, cached_responses)
    negative_count = len(neighbor_indices) - affirmative_count
    
    if is_mid_affirmative:
        # Mid says YES
        if negative_count == 0:
            # All neighbors affirm YES → definitely YES-region
            print(f"Image at index {mid} and surrounding satisfy the predicate.")
            return 'right', mid
            # return 'right', max(neighbor_indices)
        elif negative_count < 3:
            # Few negatives → still YES-region
            print(f"Image at index {mid} and surrounding satisfy the predicate.")
            return 'right', mid
            # return 'right', find_best_yes_in_neighbors(image_arr, neighbor_indices, cached_responses, last_index)
        else:
            # Many negatives → at BOUNDARY
            print(f"Image at index {mid} is in boundary region.")
            best_yes = find_best_yes_in_neighbors(image_arr, neighbor_indices, cached_responses, last_index)
            return 'boundary', max(last_index, best_yes)
    else:
        # Mid says NO
        if affirmative_count == 0:
            # No affirmative neighbors → definitely NO-region
            print(f"Image at index {mid} and surrounding do not satisfy the predicate.")
            return 'left', last_index
        elif affirmative_count >= 3:
            # Many affirmatives → at BOUNDARY
            print(f"Image at index {mid} is in boundary region.")
            best_yes = find_best_yes_in_neighbors(image_arr, neighbor_indices, cached_responses, last_index)
            return 'boundary', max(last_index, best_yes)
        else:
            # Mixed votes → at BOUNDARY
            print(f"Image at index {mid} is in boundary region.")
            best_yes = find_best_yes_in_neighbors(image_arr, neighbor_indices, cached_responses, last_index)
            return 'boundary', max(last_index, best_yes)

def binary_search(image_arr, predicate):
    """
    Find the last image index that satisfies the predicate using binary search.
    Assumes mostly monotonic ranking: [YES...YES, NO...NO]
    Uses LLM verifier with neighbor voting to handle noise.
    Returns: last satisfying index, or -1 if none found.
    """
    low = 0
    high = len(image_arr) - 1
    last_index = -1
    cached_responses = {}
    global total_search_cost

    while low <= high:
        mid = (low + high) // 2

        # Evaluate middle element
        response = evaluate_predicate(image_arr[mid], predicate)
        mid_result = response.choices[0].message.content
        cached_responses[image_arr[mid]] = mid_result
        total_search_cost += get_cost(response.usage, model="gpt-4o-mini")

        # Determine search direction based on mid result and neighbor votes
        direction, updated_last_index = decide_search_direction(
            image_arr, mid, mid_result, predicate, cached_responses, last_index
        )

        if direction == 'left':
            high = mid - 1
        elif direction == 'right':
            last_index = updated_last_index
            low = mid + 1
        else:  # 'boundary'
            return updated_last_index

    return last_index



# In[ ]:





# In[67]:


# Simple binary search: return first index that the verifier says NO (leftmost NO)
def binary_search_first_no(image_arr, predicate):
    """Return the first index i where image_arr[i] is NO according to evaluate_predicate.
    Returns -1 if no image is classified as NO.
    Uses cache and updates global total_search_cost.
    Assumes monotonic YES...YES NO...NO ordering.
    """
    n = len(image_arr)
    low = 0
    high = n - 1
    first_no = -1
    cached_responses = {}
    global total_search_cost

    # if first image is NO, return 0 immediately
    response = evaluate_predicate(image_arr[low], predicate)
    res = response.choices[0].message.content
    cached_responses[image_arr[low]] = res
    total_search_cost += get_cost(response.usage, model="gpt-4o-mini")
    if 'no' in res.lower():
        return 0, total_search_cost
    
    # if last image is YES, return -1 immediately
    response = evaluate_predicate(image_arr[high], predicate)
    res = response.choices[0].message.content
    cached_responses[image_arr[high]] = res
    total_search_cost += get_cost(response.usage, model="gpt-4o-mini")
    if 'yes' in res.lower():
        return -1, total_search_cost
    
    while low <= high:
        mid = (low + high) // 2

        # Check cache or call verifier
        if image_arr[mid] in cached_responses:
            res = cached_responses[image_arr[mid]]
        else:
            response = evaluate_predicate(image_arr[mid], predicate)
            res = response.choices[0].message.content
            cached_responses[image_arr[mid]] = res
            total_search_cost += get_cost(response.usage, model="gpt-4o-mini")

        # Treat 'maybe' as YES
        is_no = 'no' in res.lower()

        if is_no:
            first_no = mid
            high = mid - 1
        else:
            low = mid + 1

    return first_no, total_search_cost




# In[ ]:


def binary_search(arr, x):
    low = 0
    high = len(arr) - 1

    while low <= high:
        mid = low + (high - low) // 2

        if arr[mid] < x:
            low = mid + 1
        elif arr[mid] > x:
            high = mid - 1
        else:
            return mid
    return -1





