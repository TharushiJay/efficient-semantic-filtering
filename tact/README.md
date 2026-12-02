# TACT: Tunable Accuracy-Cost Trade-offs for Semantic Image Filtering

TACT filters an image collection with a natural-language predicate (for example,
"a vehicle that is not a car") and lets the user choose how to trade precision,
recall, and monetary cost. It combines cheap CLIP embedding operators with grid-based
LLM operators, which judge several images in one call, and composes them into
two-stage schedules. TACT profiles every operator on a small labeled sample, bounds
its error rates with Hoeffding's inequality, estimates the quality and cost of each
candidate schedule, and executes the schedule that best matches the user's weights.

This folder contains the implementation, the baselines, and all data needed to
reproduce the experiments in the paper.

## Repository layout

```
tact/
├── src/tact/              TACT engine
│   ├── operators/         embedding and grid-LLM operators
│   ├── grids/             grid composition of images
│   ├── embeddings/        CLIP index
│   ├── llm/               OpenAI client, prompts, cost model
│   ├── profiling/         operator profiling and Hoeffding bounds
│   ├── optimizer/         schedule estimation and ranking
│   ├── execution/         staged execution and scoring
│   ├── persistence/       SQLite storage (tact.db)
│   └── pipeline.py        profile → optimize → execute
├── baselines/             ThalamusDB, LOTUS, Proxy, CLIP* (+ results/)
├── scripts/               experiment drivers, plots, data preparation
├── experiments/ablations/ ablation analyses with their outputs
├── configs/               model prices, dataset registry
├── data/                  labels and checksums for STL-10, COCO, FSC-147
├── docs/                  query definitions and result tables
├── tests/
└── tact.db                all profiles, estimates, and executions from the paper
```

## Installation

TACT needs Python 3.10 or newer.

```bash
cd tact
pip install -e ".[dev,experiments]"
export OPENAI_API_KEY=...   # only for runs that call an LLM
```

The ThalamusDB and LOTUS baselines need Python 3.12 or newer. We ran them in a
separate environment:

```bash
python3.12 -m venv .venv-baselines
source .venv-baselines/bin/activate
pip install -e ".[baselines,experiments]"
```

Run the tests with `pytest`. They make no API calls.

## Datasets

Each dataset is a 1,000-image subset. Labels (`ground_truth.csv`, `labels.csv`) and
the nine queries per dataset (`docs/queries/<dataset>.md`) ship with the repository.

| Dataset | Source | Images |
|---|---|---|
| STL-10 | 96×96 images, 10 classes | Included in `data/stl10/` |
| COCO | val2017, multi-label | `python scripts/prepare_data.py coco` downloads them from images.cocodataset.org |
| FSC-147 | object counting, 147 classes | Download [FSC147_384_V2](https://github.com/cvlab-stonybrook/LearningToCountEverything), then `python scripts/prepare_data.py fsc147 --source <path>/images_384_VarV2` |

`prepare_data.py` verifies every image against `data/<dataset>/images.sha256`.
COCO images are licensed under the
[COCO terms of use](https://cocodataset.org/#termsofuse), and FSC-147 under the
terms of its authors.

## Quick start

Profile, optimize, and execute one query:

```bash
python scripts/run_pipeline.py --dataset coco --query 1 --weights 1 0 0 --execute
```

`--weights` sets the precision, recall, and cost weights. Profiling runs once per
query and is stored in `tact.db`, so a different weight setting reuses the profiles:

```bash
python scripts/run_pipeline.py --dataset coco --query 1 --weights 0 0 1     # re-rank only, no LLM calls
```

To run your own images, add an entry to `configs/datasets.yaml`. A
`ground_truth_path` is only needed to score the result.

## Reproducing the paper

All numbers in the paper come from `tact.db` and `baselines/*/results/`, which are
included. The analyses and figures below therefore run **offline, without an API
key**. Rerunning the experiments themselves calls OpenAI models and costs money.

### Offline: tables and figures from the shipped results

| Paper | Command | Output |
|---|---|---|
| Fig. "Quality against execution cost" (Comparison with Baselines) | `python scripts/plot_paper_tradeoff.py --datasets stl10 fsc147` | `figures/tradeoff.pdf` |
| Estimation Accuracy | `python experiments/ablations/estimation_accuracy/analyze.py` | `results.md`, `fig_estimated_vs_measured.pdf` |
| Ablation: value of the optimizer (random schedules) | `python experiments/ablations/random_baseline/analyze.py --dataset coco` | `results_coco.md`, `fig_random_baseline_coco.pdf` |
| Ablation: pipelines vs. single operators | `python experiments/ablations/single_vs_pipeline/analyze.py` | `results.md`, `fig_single_vs_pipeline.pdf` |
| Per-query results of TACT and the baselines | — | `docs/run-results.md`, `docs/baseline-results.md` |

Profiling cost, grid-size statistics, and reference-label agreement (Profiling
Overhead and Reference Labels) are read from the `profiling_runs`,
`operator_profiles`, `operator_image_observations`, and `pseudo_gt_labels` tables in
`tact.db`.

### Online: rerunning the experiments

These commands repeat the runs behind the shipped results. LLM answers are sampled,
so new runs differ slightly from the stored ones.

**TACT** (27 queries × 4 weight settings). Profiling uses a 100-image sample per
query, labeled by `gpt-5.6-luna`, and costs about $0.09 per query.

```bash
for ds in stl10 coco fsc147; do
  for q in 1 2 3 4 5 6 7 8 9; do
    python scripts/run_pipeline.py --dataset $ds --query $q --weights 1 0 0     --execute  # TACT-P
    python scripts/run_pipeline.py --dataset $ds --query $q --weights 0 1 0     --execute  # TACT-R
    python scripts/run_pipeline.py --dataset $ds --query $q --weights 0 0 1     --execute  # TACT-C
    python scripts/run_pipeline.py --dataset $ds --query $q --weights 0.5 0.5 0.2 --execute  # TACT-B
  done
done
```

**Baselines** (same `--dataset` and `--query` arguments):

```bash
python baselines/thalamusdb/run_filter.py --dataset coco --query 1                 # ThalamusDB
python baselines/lotus/run_filter.py --dataset coco --query 1 --variant exact     # LOTUS
python baselines/lotus/run_filter.py --dataset coco --query 1 --variant cascade --case precision
python baselines/proxy/run_filter.py --dataset coco --query 1                      # Proxy
python baselines/embeddings/run_filter.py --dataset coco --query 1                 # CLIP* (no API calls)
```

All baselines use `gpt-4.1-mini`. Each run writes JSON to `baselines/<system>/results/`
and a row to `docs/baseline-results.md`. `baselines/proxy/implementation.md` and
`baselines/embeddings/implementation.md` describe those two baselines in detail.

**Ablations** (reuse the stored profiles; `--dry-run` shows the selections and the
estimated cost without calling an LLM):

```bash
python scripts/run_random_baseline.py --dataset coco --k 10
python scripts/run_single_vs_pipeline.py
```

## Configuration

- `configs/models.yaml`: per-model token prices used by the cost model. Every model
  must be listed, so unknown models fail instead of being counted as free.
- `configs/datasets.yaml`: dataset names, image folders, and ground-truth files.
- `scripts/run_pipeline.py`: the operator set used in the paper (15 embedding
  percentiles; `gpt-4o-mini` and `gpt-4.1-mini` with grid sizes 1 to 5), the reference
  model, and the profiling sample.

## Citation

The full paper is under submission. Until it appears, please cite the demonstration:

```bibtex
@article{jayasekara2026tact,
  author  = {Tharushi Jayasekara and Immanuel Trummer},
  title   = {{TACT}: Tunable Accuracy-Cost Trade-offs for Semantic Image Filtering},
  journal = {Proc. VLDB Endow.},
  volume  = {19},
  number  = {12},
  pages   = {4722--4725},
  year    = {2026},
  doi     = {10.14778/3827998.3828106}
}
```

## License

MIT; see [LICENSE](../LICENSE).
