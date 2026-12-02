# Proxy baseline

The proxy baseline follows the semantic-filter path in Chung et al., *100× Cost & Latency Reduction: Performance Analysis of AI Query Approximation using Lightweight Proxy Models* (SIGMOD 2026, arXiv:2603.15970). A cheap classifier stands in for the language model. The language model labels a small sample. A logistic regression is fit on the cached image embeddings of that sample. If the classifier stays close to those labels, it judges the rest of the dataset. Otherwise the language model judges the rest.

This is the paper's online AI.IF path (Section 4 and Section 5.2). Ranking, multi-class classification, joins, active-learning sampling, SMOTE, and offline pretraining are not part of this baseline.

The runner is `baselines/proxy/run_filter.py`. Fitting and the accept-or-fall-back decision are `fit_proxy` in `baselines/proxy/model.py`, which does not import CLIP or an API client, so a unit test can load it on its own.

```bash
python baselines/proxy/run_filter.py --query 1
python baselines/proxy/run_filter.py --dataset coco --query 1
```

`--dataset` defaults to `stl10`. `--query` is 1 through 9, matching `docs/queries/<dataset>.md`.

## What is being approximated

The model being replaced is `gpt-4.1-mini`, the same model ThalamusDB and Lotus exact use. Each training label is that model's yes or no on one image, sent with detail `low`, using `filter_question` from `baselines/queries.py`. Dataset labels are not training labels. TACT's reference model is not the labeler either. The proxy is learning the filter model, not the ground truth and not `gpt-5.6-luna`.

Reported precision, recall, and F1 are still scored against the dataset labels, the same way the other baselines are, through `score_against_ground_truth`.

## Features

Load the dataset through `DatasetRegistry` and `scan_dataset`. Load the cached CLIP index TACT already built: `EmbeddingIndex.build_or_load` with `ViT-B-32-quickgelu`, pretrained `openai`, cache `cache/clip/`. The feature of an image is its cached L2-normalized image vector. The predicate text is not a feature. One classifier is trained per query, so the predicate is fixed for that fit.

Do not re-encode images. The paper's pre-computed-embedding setting is the one these caches already match. Embedding cost is $0.

## Sample

Draw the training images with `sample_for_profiling` at 10 percent and seed 42. On these 1,000-image datasets that is 100 images, the same sample TACT profiles.

The paper's filter experiments label 1,000 rows, and that budget does not grow with the table. Labeling 1,000 rows here would judge every image and leave the classifier with nothing to predict, which is Lotus exact plus a fit that is never used. One hundred labels is the fixed budget for these datasets. It is also the sample this repo already uses, so the proxy and TACT see the same images. The labels still differ, because TACT's sample is labeled by the reference model.

Sampling is uniform, which the paper uses as the default for semantic filtering. Active learning is an alternative they study, not this baseline.

## Fit

Fit `sklearn.linear_model.LogisticRegression` with `class_weight="balanced"` and every other argument left at the sklearn default. The paper uses that weighted logistic regression as the online classifier and finds that a hyperparameter search does not change F1 (Section 5.7). Do not tune `C`, and do not try SVM, random forest, or gradient boosting.

The positive class is the labeler's yes. Prediction uses the default decision threshold of 0.5.

If the sample has fewer than two yes labels or fewer than two no labels, do not fit a model and do not synthesize points. Fall back to the language model for every image outside the sample. The paper's next step in that situation is SMOTE. A hundred-image sample of a rare class can have only a handful of real positives, and synthetic vectors in that regime are not what their filter results rely on. Record `skipped_fit` and the yes/no counts instead.

## Accept or fall back

Score the fitted classifier on the same 100 images, against the language-model labels. This is the paper's online check (Section 4.3): the training labels are the ground truth for the check. The language model's agreement with its own labels is perfect, so the check is a floor on the proxy.

Accept the proxy when its F1 on that sample is at least 0.9. The paper's example threshold is an absolute drop of 0.1 (`t = 0.1` in Section 4). F1 is the quality metric they use for imbalanced filters. Accuracy is the wrong one here: a sample with five positives can score well by saying no to everything.

On accept, the 100 sampled images keep the language-model label. Every other image is labeled by `predict`. On reject, the language model labels every remaining image too. The sample labels are kept either way. A rejected run is a full-table language-model filter that also spent the fit. Record `accepted` so that case stays visible. Do not rename the row to Lotus exact.

The in-sample check can pass because the classifier was fit on those same points. Record the in-sample F1 next to the dataset-label metrics. If accepted runs are weak on the held-out images, that number shows the gate was the paper's gate and not a held-out test.

## Cost and time

Dollar cost is the language-model calls only, priced from token counts with `configs/models.yaml`, the same way Lotus prices `gpt-4.1-mini`. An accepted run pays for 100 images. A rejected run, or a run that skipped the fit, pays for all 1,000. CLIP cache loads and the logistic-regression fit are $0.

Time is the wall clock from the first label call through the last prediction, including a fallback labeling pass. It does not include rebuilding the CLIP cache.

## Results

One JSON summary per run, and one row in `docs/baseline-results.md`. Running the same dataset and query again replaces that row. Use `append_baseline` with approach `Proxy` and dataset set so STL-10 stays `Q1` and the others become `coco-Q1` and `fsc147-Q1`. The Query column is `gpt-4.1-mini`.

| Dataset | JSON path |
|---|---|
| STL-10 | `baselines/proxy/results/qN.json` |
| any other | `baselines/proxy/results/<dataset>/qN.json` |

The JSON stores:

- `baseline`: `proxy`
- `dataset`, `query`, `predicate`
- `label_model`: `gpt-4.1-mini`
- `embedding_model`: `ViT-B-32-quickgelu`
- `classifier`: `logistic_regression`
- `sample_percent`: `10`, `sample_seed`: `42`, `n_labeled`
- `n_positive_labels`, `n_negative_labels`
- `skipped_fit`, `insample_f1`, `f1_floor` (`0.9`), `accepted`
- `n_images`, `n_kept`
- `precision`, `recall`, `f1` against the dataset labels
- `cost_usd`, `time_sec`
- `kept_ids`

`kept_ids` is every image whose final label is yes, whether that yes came from the language model or from the classifier.

## What this is not

The embeddings oracle ranks by cosine similarity to the predicate text and cuts the list where F1 against the dataset labels is best. This proxy learns a linear boundary in the image-embedding space from language-model labels, then applies that boundary to the other images. A cosine cutoff is not the decision.

TACT's embedding operator is also a different filter. It freezes one cosine cutoff from a profiling percentile. The proxy is not one of those percentiles, and it is not chosen by TACT's optimizer.

## Worked gate

Four images, two features, labels from the language model. The numbers are illustrative.

| Image | In sample | LLM label | Vector |
|---|---|---|---|
| a | yes | yes | (1.0, 0.0) |
| b | yes | no | (0.0, 1.0) |
| c | no | — | (0.9, 0.1) |
| d | no | — | (0.1, 0.9) |

The sample has two yes/no classes, so the regression is fit. It separates `a` from `b`, in-sample F1 is 1.0, and 1.0 ≥ 0.9, so the proxy is accepted. `c` is predicted yes and `d` is predicted no. The kept set is `a` and `c`. Image `a` is kept because the labeler said yes. Image `c` is kept because the classifier said yes. Cost is the two label calls.

If the in-sample F1 were 0.5, the proxy would be rejected. The labeler would then be called on `c` and `d` as well, and those answers would replace the classifier.

## Tests

`model.py` should be testable without CLIP, sklearn's estimator can be used directly:

- the four-image case above: accepted, kept ids `a` and `c`
- a sample with one yes and several noes: no fit, `skipped_fit` true
- a fit whose in-sample F1 is below 0.9: `accepted` false, and the caller is responsible for labeling the rest

## Running it

Each accepted query is about 100 `gpt-4.1-mini` image calls. Each rejected query is about 1,000, the same order as Lotus exact. Do not start those calls until asked. When they are run, all nine queries on STL-10, COCO, and FSC147 can go through one process so the CLIP cache is loaded once per dataset. STL-10 airplane schedules that have already been paid for stay as they are. This baseline does not rerun them.
