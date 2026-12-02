import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _load():
    path = REPO / "scripts" / "plot_tradeoff.py"
    spec = importlib.util.spec_from_file_location("plot_tradeoff", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["plot_tradeoff"] = module
    spec.loader.exec_module(module)
    return module


def test_precision_panel_uses_the_precision_tact_run():
    module = _load()
    results = module.results
    panels = module.tradeoff_points(results.load_rows(), results.queries_by_number())
    precision, recall, cost = panels
    assert precision[0] == "Precision priority"
    assert precision[1] == "Precision"
    tact = next(point for point in precision[3] if point[0] == 1 and point[1] == "TACT")
    assert tact[2:] == (0.0158, 0.9583, 5.06)
    lotus = next(point for point in recall[3] if point[0] == 1 and point[1] == "Lotus exact")
    assert lotus[3] == 1.0
    tact_cost = next(point for point in cost[3] if point[0] == 4 and point[1] == "TACT")
    assert tact_cost[2] == 0.0
    assert tact_cost[3] == 0.0
