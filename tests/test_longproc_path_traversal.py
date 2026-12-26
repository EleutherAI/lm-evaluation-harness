from pathlib import Path
from runpy import run_path

import pytest


score_route = run_path(Path(__file__).parents[1] / "lm_eval/tasks/longproc/metrics.py")[
    "process_results_path_traversal"
]


@pytest.mark.parametrize(
    ("route", "partial_accuracy"),
    [
        ("Paris", 1 / 3),
        ("Paris\nLyon", 2 / 3),
        # LongProc counts a compared but mismatching line, not a missing one.
        ("Paris\nDijon", 2 / 3),
        ("Paris\nLyon\nNice", 1.0),
    ],
)
def test_partial_accuracy_only_counts_compared_route_lines(route, partial_accuracy):
    doc = {"reference_output": "Paris\nLyon\nMarseille"}
    assert score_route(doc, [f"<Route>{route}</Route>"]) == {
        "score": 0.0,
        "accuracy": 0.0,
        "partial_accuracy": partial_accuracy,
        "extraction_rate": 1.0,
    }


def test_route_extraction_and_exact_match():
    doc = {"reference_output": "Paris\nLyon"}
    assert score_route(doc, ["<Route>Paris\nLyon</Route>"]) == {
        "score": 1.0,
        "accuracy": 1.0,
        "partial_accuracy": 1.0,
        "extraction_rate": 1.0,
    }
    assert score_route(doc, ["Paris\nLyon"]) == {
        "score": 0.0,
        "accuracy": 0.0,
        "partial_accuracy": 0.0,
        "extraction_rate": 0.0,
    }
