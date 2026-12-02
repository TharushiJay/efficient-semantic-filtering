# Evaluation Queries — COCO

Nine predicates for the `coco` 1,000-image subset (COCO val2017). Three per type:
**atomic**, **compositional (disjunctive)**, **negation**. Labels are multi-label COCO
categories rebuilt from `instances_val2017.json` into `data/coco/labels.csv`. Per-query
0/1 columns live in `data/coco/ground_truth.csv` (`q1`…`q9`).

Supercategories used below:

- **vehicle:** bicycle, car, motorcycle, airplane, bus, train, truck, boat
- **animal:** bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe

## Type 1 — Atomic

| # | predicate | Ground truth | prevalence |
|---|---|---|---|
| 1 | "a dog" | `dog` present | 34 / 1000 (3.4%) |
| 2 | "a car" | `car` present | 110 / 1000 (11.0%) |
| 3 | "a pizza" | `pizza` present | 37 / 1000 (3.7%) |

## Type 2 — Compositional (disjunctive)

| # | predicate | Ground truth | prevalence |
|---|---|---|---|
| 4 | "a cat or a dog" | `cat` or `dog` present | 68 / 1000 (6.8%) |
| 5 | "a car or a truck" | `car` or `truck` present | 128 / 1000 (12.8%) |
| 6 | "a dining table or a sports ball" | `dining table` or `sports ball` present | 136 / 1000 (13.6%) |

## Type 3 — Negation

On multi-label images, negation uses "X and no Y" so the prompt matches the positive set.

| # | predicate | Ground truth | prevalence |
|---|---|---|---|
| 7 | "a vehicle and no motorcycle" | any vehicle present, and `motorcycle` absent | 217 / 1000 (21.7%) |
| 8 | "an animal and no person" | any animal present, and `person` absent | 130 / 1000 (13.0%) |
| 9 | "no person" | `person` absent | 459 / 1000 (45.9%) |

Fetch the images with `python scripts/prepare_data.py coco`.
