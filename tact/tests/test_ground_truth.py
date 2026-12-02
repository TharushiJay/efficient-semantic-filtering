from tact.datasets.ground_truth import load_categories, positive_ids_from_column, resolve_positive_ids
from tact.datasets.registry import DatasetRegistry


def test_load_categories_matches_known_stl10_counts():
    ds = DatasetRegistry.load().get("stl10")
    categories = load_categories(ds)
    assert len(categories) == 1000
    assert categories["img7.jpg"] == "airplane"


def test_resolve_positive_ids_single_category():
    ds = DatasetRegistry.load().get("stl10")
    categories = load_categories(ds)
    positives = resolve_positive_ids(categories, {"airplane"})
    assert len(positives) == 101  # known STL-10 airplane count


def test_resolve_positive_ids_compound_predicate():
    ds = DatasetRegistry.load().get("stl10")
    categories = load_categories(ds)
    # "vehicle" per docs/queries/stl10.md -- airplane/car/truck/ship, 299/1000
    positives = resolve_positive_ids(categories, {"airplane", "car", "truck", "ship"})
    assert len(positives) == 101 + 99 + 99 + 99


def test_column_ground_truth_has_no_single_category():
    registry = DatasetRegistry.load()
    assert load_categories(registry.get("coco")) == {}
    assert load_categories(registry.get("fsc147")) == {}


def test_coco_and_fsc147_query_columns_match_the_plan():
    registry = DatasetRegistry.load()
    coco = positive_ids_from_column(registry.get("coco"), "q1")
    assert len(coco) == 34
    assert len(positive_ids_from_column(registry.get("coco"), "q7")) == 217
    fsc = registry.get("fsc147")
    assert len(positive_ids_from_column(fsc, "q8")) == 19
    assert len(positive_ids_from_column(fsc, "q9")) == 852


def test_resolve_positive_ids_unknown_category_is_empty():
    ds = DatasetRegistry.load().get("stl10")
    categories = load_categories(ds)
    assert resolve_positive_ids(categories, {"spaceship"}) == set()
