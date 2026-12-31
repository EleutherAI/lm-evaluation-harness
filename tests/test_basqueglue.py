from pathlib import Path
from unittest.mock import patch

import pytest

from lm_eval.tasks._yaml_loader import load_yaml


@pytest.mark.parametrize(
    "task, items, expected",
    [
        ("bec", [(0, 0), (1, 0), (1, 1), (2, 2)], 3 / 4),
        ("bhtc", [(0, 0), (11, 0), (11, 11)], 2 / 3),
        # Average the F1s of labels 0 and 2 (2/3 and 1), excluding neutral.
        ("vaxx", [(0, 0), (1, 0), (1, 1), (2, 2)], 5 / 6),
        # An absent stance still contributes zero to the two-label mean.
        ("vaxx", [(0, 0), (1, 1)], 1 / 2),
    ],
)
def test_basqueglue_f1_offline(task, items, expected):
    task_dir = Path(__file__).resolve().parents[1] / "lm_eval" / "tasks" / "basqueglue"
    with patch("evaluate.load", side_effect=AssertionError("unexpected metric load")):
        config = load_yaml(task_dir / f"{task}.yaml")
        aggregate = config["metric_list"][0]["aggregation"]
        assert aggregate(items) == pytest.approx(expected)
