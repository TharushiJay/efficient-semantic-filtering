import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _load():
    path = REPO / "scripts" / "plot_comparison.py"
    spec = importlib.util.spec_from_file_location("plot_comparison", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["plot_comparison"] = module
    spec.loader.exec_module(module)
    return module


def test_parser_skips_blank_metrics_and_reads_cost():
    module = _load()
    text = """
| Predicate | ID | Approach | Query | Precision | Recall | F1 | Cost ($) | Time (s) |
|---|---|---|---|---:|---:|---:|---:|---:|
| Q1 | an airplane | Profiling |  |  |  |  | $0.0736 | 70.7 |
| Q1 | an airplane | precision = 1, others 0 | gpt-4.1-mini@5x5 (x2 AND) | 0.9583 | 0.9109 | 0.9340 | $0.0158 | 5.060 |
| Q1 | an airplane | ThalamusDB | gpt-4.1-mini | 0.8661 | 0.9604 | 0.9108 | $0.0256 | 70.3 |
"""
    rows = module.parse_results(text, "tact")
    assert len(rows) == 3
    assert rows[0].precision is None
    assert rows[0].cost == 0.0736
    assert rows[1].f1 == 0.9340
    assert rows[1].detail.startswith("gpt-4.1-mini")


def test_selection_matches_predicate_text_not_query_number():
    module = _load()
    tact = module.parse_results(Path(REPO / "docs" / "run-results.md").read_text(), "tact")
    baseline = module.parse_results(Path(REPO / "docs" / "baseline-results.md").read_text(), "baseline")
    rows = tact + baseline
    chosen = module.select_rows(rows, "a cat or a dog")
    assert set(chosen) == {
        "TACT precision", "TACT recall", "TACT cost", "ThalamusDB", "Lotus exact",
    }
    assert chosen["TACT precision"].precision == 0.8415
    assert chosen["Lotus exact"].f1 == 0.8895
    assert chosen["TACT cost"].cost == 0.0
    precision_rows = module.rows_for_priority(chosen, "TACT precision")
    assert [row.approach for row in precision_rows] == [
        "precision = 1, others 0", "ThalamusDB", "Lotus exact",
    ]
    text = module.comparison_table(rows, module.queries_by_number())
    assert (
        "| Q1 | an airplane | TACT, precision = 1, others 0 | gpt-4.1-mini@5x5 (x2 AND) "
        '| <span style="background-color: #d4e6f7; color: #000 !important">0.9583</span> | 0.9109 | 0.9340 | $0.0158 | 5.060 |'
    ) in text
    assert (
        "| Q1 | an airplane | TACT, recall = 1, others 0 | embedding@p90 OR gpt-4.1-mini@5x5 "
        '| 0.1205 | <span style="background-color: #f8e8c0; color: #000 !important">1.0000</span> |'
    ) in text
    assert (
        "| Q1 | an airplane | TACT, cost = 1, others 0 | embedding@p10 "
        '| 0.7710 | 1.0000 | 0.8707 | <span style="background-color: #d3efe4; color: #000 !important">$0.0000</span> | 0.029 |'
    ) in text
    thalamus = next(line for line in text.splitlines() if line.startswith("| Q1 | an airplane | ThalamusDB |"))
    assert 'color: #000 !important">0.8661' in thalamus
    assert 'color: #000 !important">0.9604' in thalamus
    assert 'color: #000 !important">$0.0256' in thalamus
    assert "Profiling" not in text
