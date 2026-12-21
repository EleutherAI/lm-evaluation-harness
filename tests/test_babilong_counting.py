from pathlib import Path

import pytest

from lm_eval.tasks._yaml_loader import load_yaml


QA7 = Path(__file__).parents[1] / "lm_eval/tasks/babilong/babilong_qa7.yaml"


@pytest.mark.parametrize(
    ("target", "answer", "expected"),
    [
        ("one", "none", 0.0),
        ("none", "one", 0.0),
        ("one", "none or one", 0.0),
        ("one", " One.\n", 1.0),
        ("none", "none", 1.0),
        ("two", "two", 1.0),
    ],
)
def test_babilong_counting(target, answer, expected):
    score = load_yaml(QA7)["process_results"]
    assert score({"target": target}, [answer]) == {"acc": expected}
