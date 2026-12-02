# Evaluation Queries — STL-10

Nine predicates for exercising the semantic filtering pipeline on the `stl10` dataset
(1,000 images, 10 categories: airplane, bird, car, cat, deer, dog, horse, monkey, ship, truck —
counts below). Three per type: **atomic**, **compositional (disjunctive)**, **negation**.

Each dataset gets its own file under `docs/queries/` (`stl10.md`, then one per additional
dataset), since query design is dataset-specific — category sets, prevalence, and what's
visually confusable all differ per dataset. This file is the template for that convention.

`positive_categories` is written as the JSON list the `predicates` table (see
`architecture-plan.md`'s SQLite schema) expects directly — every query here resolves to a plain
set-membership predicate over STL-10's existing category labels, no new scoping mechanism
required. Prevalence is against the full 1,000-image dataset. Category counts (from
`ground_truth.csv`): airplane=101, bird=93, car=99, cat=104, deer=105, dog=96, horse=102,
monkey=102, ship=99, truck=99.

## Type 1 — Atomic (single-category)

Baseline difficulty spread; each isolates one category with no compositional structure.

| # | predicate | `positive_categories` | prevalence | note |
|---|---|---|---|---|
| 1 | "an airplane" | `["airplane"]` | 101 / 1000 (10.1%) | visually distinctive, clear shape |
| 2 | "a monkey" | `["monkey"]` | 102 / 1000 (10.2%) | texture-heavy, fine-grained — expected hardest of the three |
| 3 | "a horse" | `["horse"]` | 102 / 1000 (10.2%) | medium difficulty; plausible confusion with deer/dog at low res |

## Type 2 — Compositional (disjunctive)

OR across two categories. Picked to cover both visually-similar and visually-dissimilar pairs.

| # | predicate | `positive_categories` | prevalence | note |
|---|---|---|---|---|
| 4 | "a cat or a dog" | `["cat", "dog"]` | 200 / 1000 (20.0%) | visually similar pair — tests whether the operator generalizes the compound concept rather than doing literal per-keyword OR |
| 5 | "a car or a truck" | `["car", "truck"]` | 198 / 1000 (19.8%) | visually similar pair, different domain (vehicles vs. animals) from #4 |
| 6 | "a ship or an airplane" | `["ship", "airplane"]` | 200 / 1000 (20.0%) | visually dissimilar pair — opposite stress case from #4/#5 |

## Type 3 — Negation

Set-difference predicates. All three resolve to plain global set membership: an image outside
the named reference class (e.g. a cat image, for "a vehicle that is not a car") is correctly
negative because the predicate is trivially false for it, not because of any special scoping —
no reference-class restriction needs to be built into sampling.

| # | predicate | `positive_categories` | prevalence | note |
|---|---|---|---|---|
| 7 | "a vehicle that is not a car" | `["airplane", "truck", "ship"]` | 299 / 1000 (29.9%) | negation scoped to a reference class (vehicles); "car" and every non-vehicle category are both correctly negative |
| 8 | "an animal that is not a dog" | `["bird", "cat", "deer", "horse", "monkey"]` | 506 / 1000 (50.6%) | negation nested inside a supercategory (animal); "dog" and every non-animal category are both correctly negative |
| 9 | "not an airplane" | everything except `["airplane"]` | 899 / 1000 (89.9%) | pure global negation, deliberately extreme-selectivity as a contrast point to #7/#8 |

Note on #9: `positive_categories` for "not an airplane" is the complement of `["airplane"]`
against the dataset's actual category set (`bird, car, cat, deer, dog, horse, monkey, ship,
truck`), not a literal `NOT` operator in the schema — the `predicates` table only stores an
explicit positive set.
