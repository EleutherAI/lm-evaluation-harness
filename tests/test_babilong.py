from pathlib import Path

import pytest

from lm_eval.tasks._yaml_loader import load_yaml


BABILONG = Path(__file__).parents[1] / "lm_eval" / "tasks" / "babilong"


@pytest.mark.parametrize(
    "target, prediction, expected",
    [
        ("apple,milk", "milk, apple", 1.0),
        ("apple,milk", "Apple, milk.", 1.0),
        ("apple,milk", "apple", 0.0),
        ("apple,milk", "apple,milk,football", 0.0),
        ("milk", "apple,milk", 0.0),
        ("nothing", "Nothing.", 1.0),
        ("nothing", "nothing, football", 0.0),
        ("milk", "", 0.0),
        ("milk", "Milk. John has the football.", 1.0),
        ("milk", "milk <example> apple", 1.0),
    ],
)
def test_qa8_scores_the_set_of_objects(target, prediction, expected):
    config = load_yaml(BABILONG / "babilong_qa8.yaml")
    doc = {"question": "What is Daniel carrying?", "target": target}
    assert config["process_results"](doc, [prediction]) == {"acc": expected}


def test_qa8_ignores_labels_repeated_from_the_question():
    config = load_yaml(BABILONG / "babilong_qa8.yaml")
    doc = {"question": "What besides milk is Daniel carrying?", "target": "apple"}
    assert config["process_results"](doc, ["Besides milk, an apple."]) == {"acc": 1.0}


def test_qa19_directions_remain_ordered():
    config = load_yaml(BABILONG / "babilong_qa19.yaml")
    assert config["process_results"]({"target": "n,w"}, ["w,n"]) == {"acc": 0.0}
