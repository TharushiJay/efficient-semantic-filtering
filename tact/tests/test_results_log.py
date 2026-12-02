from tact.execution.scoring import RealMetrics
from tact.operators.types import EmbeddingOperator, GridLLMOperator, Schedule
from tact.optimizer.ranking import Weights
from tact.results_log import append_execution, append_profiling, approach_label


def test_approach_label_names_the_single_nonzero_weight():
    assert approach_label(Weights(precision=1, recall=0, cost=0)) == "precision = 1, others 0"
    assert approach_label(Weights(precision=0, recall=1, cost=0)) == "recall = 1, others 0"
    assert approach_label(Weights(precision=0.9, recall=0.9, cost=0.2)) == (
        "precision = 0.9, recall = 0.9, cost = 0.2"
    )


def test_profiling_row_leaves_metrics_blank_and_reuses_the_query_id(tmp_path):
    path = tmp_path / "run-results.md"
    append_profiling(path, "an airplane", cost_usd=0.078746, time_sec=12.34)
    append_profiling(path, "a monkey", cost_usd=0.05, time_sec=40)
    append_profiling(path, "an airplane", cost_usd=0.01, time_sec=3)

    text = path.read_text()
    assert "| Q1 | an airplane | Profiling |  |  |  |  | $0.0787 | 12.3 |" not in text
    assert "| Q1 | an airplane | Profiling |  |  |  |  | $0.0100 | 3.000 |" in text
    assert "| Q2 | a monkey | Profiling |  |  |  |  | $0.0500 | 40.0 |" in text
    assert text.count("| Q1 | an airplane | Profiling |") == 1


def test_execution_row_records_the_schedule_and_metrics(tmp_path):
    path = tmp_path / "run-results.md"
    append_profiling(path, "a horse", cost_usd=0.02, time_sec=5)
    schedule = Schedule(
        op_a=GridLLMOperator(model="gpt-5-mini", grid_size=5, repeats=2, repeat_mode="AND"),
    )
    metrics = RealMetrics(
        precision=0.9615, recall=0.9901, f1=0.9756,
        true_positives=100, false_positives=4, false_negatives=1, total_real_positives=101,
    )
    append_execution(
        path, "a horse", Weights(precision=1, recall=0, cost=0), schedule, metrics,
        cost_usd=0.06522, time_sec=163.5,
    )

    text = path.read_text()
    assert (
        "| Q1 | a horse | precision = 1, others 0 | gpt-5-mini@5x5 (x2 AND) "
        "| 0.9615 | 0.9901 | 0.9756 | $0.0652 | 163.5 |"
    ) in text


def test_same_weight_replaces_the_execution_row_and_keeps_other_weights(tmp_path):
    path = tmp_path / "run-results.md"
    first = Schedule(op_a=EmbeddingOperator(threshold=10))
    second = Schedule(op_a=EmbeddingOperator(threshold=20))
    recall = Schedule(op_a=GridLLMOperator(model="gpt-4.1-mini", grid_size=2))
    metrics = RealMetrics(
        precision=0.5, recall=0.5, f1=0.5,
        true_positives=1, false_positives=1, false_negatives=1, total_real_positives=2,
    )
    append_execution(path, "an airplane", Weights(1, 0, 0), first, metrics, cost_usd=0.01, time_sec=1)
    append_execution(path, "an airplane", Weights(0, 1, 0), recall, metrics, cost_usd=0.02, time_sec=2)
    append_execution(path, "an airplane", Weights(1, 0, 0), second, metrics, cost_usd=0.03, time_sec=4)

    text = path.read_text()
    assert "embedding@p10" not in text
    assert "| Q1 | an airplane | precision = 1, others 0 | embedding@p20 | 0.5000 | 0.5000 | 0.5000 | $0.0300 | 4.000 |" in text
    assert "| Q1 | an airplane | recall = 1, others 0 | gpt-4.1-mini@2x2 |" in text
    assert text.index("precision = 1, others 0") < text.index("recall = 1, others 0")


def test_execution_without_ground_truth_leaves_metrics_blank(tmp_path):
    path = tmp_path / "run-results.md"
    schedule = Schedule(op_a=EmbeddingOperator(threshold=10), op_b=None, mode="OR")
    append_execution(
        path, "something new", Weights(precision=0, recall=0, cost=1), schedule, None,
        cost_usd=0, time_sec=0.066,
    )
    assert "| Q1 | something new | cost = 1, others 0 | embedding@p10 |  |  |  | $0.0000 | 0.066 |" in path.read_text()


def test_header_and_delimiter_rows_have_the_same_column_count(tmp_path):
    path = tmp_path / "run-results.md"
    append_profiling(path, "an airplane", cost_usd=0.01, time_sec=1)
    lines = path.read_text().splitlines()
    header = lines.index("| Predicate | ID | Approach | Query | Precision | Recall | F1 | Cost ($) | Time (s) |")
    delimiter = lines[header + 1]
    assert delimiter.count("|") == lines[header].count("|")
    assert delimiter == "|---|---|---|---|---:|---:|---:|---:|---:|"


def test_reprofiling_removes_that_predicates_execution_rows_only(tmp_path):
    path = tmp_path / "run-results.md"
    metrics = RealMetrics(
        precision=0.5, recall=0.5, f1=0.5,
        true_positives=1, false_positives=1, false_negatives=1, total_real_positives=2,
    )
    schedule = Schedule(op_a=EmbeddingOperator(threshold=10))
    append_profiling(path, "an airplane", cost_usd=0.01, time_sec=1)
    append_execution(path, "an airplane", Weights(1, 0, 0), schedule, metrics, cost_usd=0.02, time_sec=2)
    append_execution(path, "an airplane", Weights(0, 1, 0), schedule, metrics, cost_usd=0.03, time_sec=3)
    append_profiling(path, "a monkey", cost_usd=0.04, time_sec=4)
    append_execution(path, "a monkey", Weights(1, 0, 0), schedule, metrics, cost_usd=0.05, time_sec=5)

    append_profiling(path, "an airplane", cost_usd=0.06, time_sec=6)

    rows = [line for line in path.read_text().splitlines() if line.startswith("| Q")]
    assert rows == [
        "| Q1 | an airplane | Profiling |  |  |  |  | $0.0600 | 6.000 |",
        "| Q2 | a monkey | Profiling |  |  |  |  | $0.0400 | 4.000 |",
        "| Q2 | a monkey | precision = 1, others 0 | embedding@p10 | 0.5000 | 0.5000 | 0.5000 | $0.0500 | 5.000 |",
    ]


def test_reprofiling_replaces_execution_rows_that_had_no_profiling_row(tmp_path):
    path = tmp_path / "run-results.md"
    metrics = RealMetrics(
        precision=0.5, recall=0.5, f1=0.5,
        true_positives=1, false_positives=1, false_negatives=1, total_real_positives=2,
    )
    schedule = Schedule(op_a=EmbeddingOperator(threshold=10))
    append_execution(path, "an airplane", Weights(1, 0, 0), schedule, metrics, cost_usd=0.02, time_sec=2)
    append_profiling(path, "a monkey", cost_usd=0.04, time_sec=4)

    append_profiling(path, "an airplane", cost_usd=0.06, time_sec=6)

    rows = [line for line in path.read_text().splitlines() if line.startswith("| Q")]
    assert rows == [
        "| Q1 | an airplane | Profiling |  |  |  |  | $0.0600 | 6.000 |",
        "| Q2 | a monkey | Profiling |  |  |  |  | $0.0400 | 4.000 |",
    ]
