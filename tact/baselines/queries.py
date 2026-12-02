"""Evaluation predicates, one set of nine per dataset.

STL-10 (docs/queries/stl10.md) resolves by category membership. COCO and FSC147
(docs/queries/coco.md, docs/queries/fsc147.md) resolve by a 0/1 column in
ground_truth.csv. Query 9 on STL-10 stores an explicit positive set, the complement
of airplane, because that file's labels are a single category per image.
"""
from __future__ import annotations

from dataclasses import dataclass

from tact.datasets.ground_truth import (
    load_categories,
    positive_ids_from_column,
    resolve_positive_ids,
)
from tact.datasets.registry import Dataset

ALL_CATEGORIES = frozenset({
    "airplane", "bird", "car", "cat", "deer", "dog", "horse", "monkey", "ship", "truck",
})


@dataclass(frozen=True)
class EvalQuery:
    number: int
    predicate: str
    positive_categories: frozenset[str] = frozenset()
    ground_truth_column: str | None = None


QUERIES: tuple[EvalQuery, ...] = (
    EvalQuery(1, "an airplane", frozenset({"airplane"})),
    EvalQuery(2, "a monkey", frozenset({"monkey"})),
    EvalQuery(3, "a horse", frozenset({"horse"})),
    EvalQuery(4, "a cat or a dog", frozenset({"cat", "dog"})),
    EvalQuery(5, "a car or a truck", frozenset({"car", "truck"})),
    EvalQuery(6, "a ship or an airplane", frozenset({"ship", "airplane"})),
    EvalQuery(7, "a vehicle that is not a car", frozenset({"airplane", "truck", "ship"})),
    EvalQuery(8, "an animal that is not a dog", frozenset({"bird", "cat", "deer", "horse", "monkey"})),
    EvalQuery(9, "not an airplane", ALL_CATEGORIES - frozenset({"airplane"})),
)

COCO_QUERIES: tuple[EvalQuery, ...] = (
    EvalQuery(1, "a dog", ground_truth_column="q1"),
    EvalQuery(2, "a car", ground_truth_column="q2"),
    EvalQuery(3, "a pizza", ground_truth_column="q3"),
    EvalQuery(4, "a cat or a dog", ground_truth_column="q4"),
    EvalQuery(5, "a car or a truck", ground_truth_column="q5"),
    EvalQuery(6, "a dining table or a sports ball", ground_truth_column="q6"),
    EvalQuery(7, "a vehicle and no motorcycle", ground_truth_column="q7"),
    EvalQuery(8, "an animal and no person", ground_truth_column="q8"),
    EvalQuery(9, "no person", ground_truth_column="q9"),
)

FSC147_QUERIES: tuple[EvalQuery, ...] = (
    EvalQuery(1, "geese", ground_truth_column="q1"),
    EvalQuery(2, "apples", ground_truth_column="q2"),
    EvalQuery(3, "candles", ground_truth_column="q3"),
    EvalQuery(4, "geese or pigeons", ground_truth_column="q4"),
    EvalQuery(5, "apples or tomatoes", ground_truth_column="q5"),
    EvalQuery(6, "beads or geese", ground_truth_column="q6"),
    EvalQuery(7, "birds that are not geese", ground_truth_column="q7"),
    EvalQuery(8, "geese, but no more than 10 of them", ground_truth_column="q8"),
    EvalQuery(9, "no birds", ground_truth_column="q9"),
)

QUERIES_BY_DATASET: dict[str, tuple[EvalQuery, ...]] = {
    "stl10": QUERIES,
    "coco": COCO_QUERIES,
    "fsc147": FSC147_QUERIES,
}


def dataset_queries(dataset: str) -> tuple[EvalQuery, ...]:
    try:
        return QUERIES_BY_DATASET[dataset]
    except KeyError:
        known = ", ".join(sorted(QUERIES_BY_DATASET))
        raise KeyError(f"Unknown dataset {dataset!r}. Known datasets: {known}") from None


def get_query(number: int, dataset: str = "stl10") -> EvalQuery:
    queries = dataset_queries(dataset)
    for query in queries:
        if query.number == number:
            return query
    known = ", ".join(str(query.number) for query in queries)
    raise KeyError(f"Unknown query {number} for {dataset}. Known queries: {known}")


def positive_ids(dataset: Dataset, query: EvalQuery) -> set[str]:
    """Positives for one query: a ground-truth column when set, otherwise category membership."""
    if query.ground_truth_column:
        return positive_ids_from_column(dataset, query.ground_truth_column)
    return resolve_positive_ids(load_categories(dataset), set(query.positive_categories))


def filter_question(predicate: str) -> str:
    """The same question TACT asks a single-image filter, without naming a column."""
    return (
        f"Does this image contain {predicate}? Evaluate the predicate carefully using "
        "visual cues, then answer."
    )
