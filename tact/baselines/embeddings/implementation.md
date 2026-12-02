# Embeddings baseline

The embeddings baseline is an oracle over a CLIP ranking. It uses the same image index as TACT's embedding operators, with no language-model stage. Ground-truth labels choose the cutoff, so the result is the best F1 any prefix of this ranking can reach. It is not a cutoff that could be set without the labels.

The runner is `baselines/embeddings/run_filter.py`. The prefix scan is `select_prefix` in `baselines/embeddings/oracle.py`.

```bash
export OPENAI_API_KEY=...   # not used; CLIP runs locally
python baselines/embeddings/run_filter.py --query 1
python baselines/embeddings/run_filter.py --dataset coco --query 1
```

`--dataset` defaults to `stl10`. `--query` is 1 through 9, matching `docs/queries/<dataset>.md`.

## Ranking

Load the dataset through `DatasetRegistry` and `scan_dataset`. Build or load `EmbeddingIndex` (`src/tact/embeddings/index.py`) with the model TACT already uses: `ViT-B-32-quickgelu`, pretrained `openai`. The cache is `cache/clip/`. Image vectors are L2-normalized and reused when the cache matches the dataset.

Encode the predicate text alone, the same string TACT's embedding operators pass to `EmbeddingIndex.score`. Do not encode the full "Does this image contain …?" question. The score of an image is the cosine similarity of the two vectors, which is a dot product because both sides are normalized.

Sort image ids by score descending. When two scores are equal, sort by image id so the order is stable.

## Cutoff

Walk the ranked list from the empty prefix through the full list. After each added image, update the counts:

- a ground-truth positive increments true positives
- any other image increments false positives
- false negatives are the query's positives that are not yet in the prefix

Positives come from `positive_ids` in `baselines/queries.py`: a `q1`–`q9` column on COCO and FSC147, category membership on STL-10.

Precision, recall, and F1 use the same formulas as `score_against_ground_truth`. Keep the shortest prefix whose F1 is strictly greater than every prefix before it. The empty prefix has F1 0, so a ranking that never beats that keeps no images.

The cutoff is the cosine similarity of the last image in the winning prefix. Every image at or above that similarity is kept. The filter cannot drop an image in the middle of the ranking and still keep a later one.

Score the winning prefix once with `score_against_ground_truth` and record those metrics. Dollar cost is $0. Time is the wall clock of text encoding and the scan.

## Example

Predicate `"a dog"`. Three of the six images are dogs. The scores are illustrative.

| Image | Label | Score |
|---|---|---:|
| img0 | dog | 0.31 |
| img1 | cat | 0.28 |
| img2 | dog | 0.27 |
| img3 | car | 0.22 |
| img4 | dog | 0.19 |
| img5 | truck | 0.15 |

Ranked order: img0, img1, img2, img3, img4, img5.

| Prefix | Kept through | TP | FP | FN | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 | none | 0 | 0 | 3 | 0 | 0 | 0 |
| 1 | img0 | 1 | 0 | 2 | 1.000 | 0.333 | 0.500 |
| 2 | img1 | 1 | 1 | 2 | 0.500 | 0.333 | 0.400 |
| 3 | img2 | 2 | 1 | 1 | 0.667 | 0.667 | 0.667 |
| 4 | img3 | 2 | 2 | 1 | 0.500 | 0.667 | 0.571 |
| 5 | img4 | 3 | 2 | 0 | 0.600 | 1.000 | 0.750 |
| 6 | img5 | 3 | 3 | 0 | 0.500 | 1.000 | 0.667 |

F1 peaks at 0.750 on the prefix that ends at img4. The cutoff is 0.19. The kept set is img0, img1, img2, img3, img4. Precision is 0.600, recall is 1.000, F1 is 0.750. img1 and img3 stay, because the filter can only cut the list.

## Results

One JSON summary per run, and one row in `docs/baseline-results.md`. Running the same dataset and query again replaces that row.

| Dataset | JSON path |
|---|---|
| STL-10 | `baselines/embeddings/results/qN.json` |
| any other | `baselines/embeddings/results/<dataset>/qN.json` |

The markdown row uses approach `Embeddings oracle`. The Query column is `ViT-B-32-quickgelu`. Precision, recall, F1, cost, and time follow the other baselines.

The JSON also stores:

- `kept_ids`, in rank order
- `prefix_length`
- `cutoff_score`, the cosine similarity of the last kept image, or null when the prefix is empty
- `n_images`, `n_kept`
- `cost_usd` (`0`) and `time_sec`
