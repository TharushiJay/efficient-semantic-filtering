import importlib.util
from pathlib import Path

from baselines.embeddings.oracle import select_prefix
from baselines.queries import QUERIES, filter_question, get_query, positive_ids
from baselines.results_log import append_baseline, approach_name, query_id_for
from tact.datasets.registry import DatasetRegistry

REPO = Path(__file__).resolve().parents[1]


def _load(relative: str, name: str):
    path = REPO / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_nine_queries_match_the_stl10_list():
    assert [query.number for query in QUERIES] == list(range(1, 10))
    assert get_query(1).predicate == "an airplane"
    assert get_query(1).positive_categories == frozenset({"airplane"})
    assert get_query(7).positive_categories == frozenset({"airplane", "truck", "ship"})
    assert "airplane" not in get_query(9).positive_categories
    assert len(get_query(9).positive_categories) == 9


def test_coco_and_fsc147_queries_use_ground_truth_columns():
    coco = get_query(1, "coco")
    assert coco.predicate == "a dog"
    assert coco.ground_truth_column == "q1"
    assert get_query(8, "fsc147").predicate == "geese, but no more than 10 of them"
    registry = DatasetRegistry.load()
    assert len(positive_ids(registry.get("coco"), get_query(4, "coco"))) == 68
    assert len(positive_ids(registry.get("stl10"), get_query(1))) == 101


def test_embeddings_oracle_keeps_the_shortest_best_f1_prefix():
    ranked = ["img0", "img1", "img2", "img3", "img4", "img5"]
    positives = {"img0", "img2", "img4"}
    kept, f1 = select_prefix(ranked, positives)
    assert kept == ["img0", "img1", "img2", "img3", "img4"]
    assert abs(f1 - 0.75) < 1e-12
    assert select_prefix(ranked, set()) == ([], 0.0)


def test_filter_question_uses_the_predicate_text():
    assert filter_question("an airplane").startswith("Does this image contain an airplane?")


def test_thalamus_sql_quotes_the_predicate():
    module = _load("baselines/thalamusdb/run_filter.py", "thalamus_run_filter")
    sql = module.sql_for("an airplane")
    assert "nlfilter(image_path," in sql
    assert "an airplane" in sql
    assert "''" in module.sql_for("a dog's toy")


def test_lotus_cases_match_the_three_priorities():
    module = _load("baselines/lotus/run_filter.py", "lotus_run_filter")
    assert module.CASES == {
        "precision": (1.0, 0.0),
        "recall": (0.0, 1.0),
        "cost": (0.0, 0.0),
    }
    assert module.lotus_instruction("a monkey") == (
        "Does {image} contain a monkey? Evaluate the predicate carefully using "
        "visual cues, then answer."
    )


def test_baseline_table_replaces_the_same_approach_and_keeps_the_others(tmp_path):
    path = tmp_path / "baseline-results.md"
    append_baseline(
        path, 1, "an airplane", approach_name("ThalamusDB"), "gpt-4.1-mini",
        0.9, 0.8, 0.8471, 0.01234, 12.34,
    )
    append_baseline(
        path, 1, "an airplane", approach_name("Lotus exact"), "gpt-4.1-mini",
        0.95, 0.91, 0.9296, 0.02, 3,
    )
    append_baseline(
        path, 1, "an airplane", approach_name("Lotus cascade", "precision"),
        "gpt-4o-mini helper, gpt-4.1-mini",
        0.5, 0.4, 0.4444, 0.001, 1.2,
    )
    append_baseline(
        path, 7, "a vehicle that is not a car", approach_name("ThalamusDB"), "gpt-4.1-mini",
        0.8, 0.7, 0.7467, 0.05, 40,
    )
    append_baseline(
        path, 1, "an airplane", approach_name("ThalamusDB"), "gpt-4.1-mini",
        0.96, 0.99, 0.9748, 0.03, 163.5,
    )

    text = path.read_text()
    assert approach_name("Lotus cascade", "precision") == "Lotus cascade, precision = 1, others 0"
    assert text.count("| Q1 | an airplane | ThalamusDB |") == 1
    assert (
        "| Q1 | an airplane | ThalamusDB | gpt-4.1-mini | 0.9600 | 0.9900 | 0.9748 | $0.0300 | 163.5 |"
    ) in text
    assert (
        "| Q1 | an airplane | Lotus exact | gpt-4.1-mini | 0.9500 | 0.9100 | 0.9296 | $0.0200 | 3.000 |"
    ) in text
    assert (
        "| Q1 | an airplane | Lotus cascade, precision = 1, others 0 | "
        "gpt-4o-mini helper, gpt-4.1-mini | 0.5000 | 0.4000 | 0.4444 | $0.0010 | 1.200 |"
    ) in text
    assert "| Q7 | a vehicle that is not a car | ThalamusDB |" in text
    rows = [line for line in text.splitlines() if line.startswith("| Q")]
    assert rows[0].startswith("| Q1 | an airplane | ThalamusDB |")
    assert rows[1].startswith("| Q1 | an airplane | Lotus exact |")
    assert rows[2].startswith("| Q1 | an airplane | Lotus cascade, precision = 1, others 0 |")
    assert rows[3].startswith("| Q7 | a vehicle that is not a car | ThalamusDB |")


def test_another_dataset_does_not_replace_an_stl10_row(tmp_path):
    path = tmp_path / "baseline-results.md"
    append_baseline(
        path, 1, "an airplane", approach_name("ThalamusDB"), "gpt-4.1-mini",
        0.9, 0.8, 0.8471, 0.01, 10,
    )
    append_baseline(
        path, 1, "a dog", approach_name("ThalamusDB"), "gpt-4.1-mini",
        0.5, 0.4, 0.4444, 0.02, 11, dataset="coco",
    )
    text = path.read_text()
    assert query_id_for("coco", 1) == "coco-Q1"
    assert "| Q1 | an airplane | ThalamusDB |" in text
    assert "| coco-Q1 | a dog | ThalamusDB |" in text
