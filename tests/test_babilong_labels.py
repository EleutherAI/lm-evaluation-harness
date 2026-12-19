from pathlib import Path

import pytest

from lm_eval.tasks._yaml_loader import load_yaml


BABILONG = Path(__file__).parents[1] / "lm_eval" / "tasks" / "babilong"


@pytest.mark.parametrize("task", ["qa6", "qa9", "qa10", "qa17", "qa18"])
def test_babilong_conflicting_labels(task):
    config = load_yaml(BABILONG / f"babilong_{task}.yaml")
    score = config["process_results"]
    for doc in config["fewshot_config"]["samples"]:
        assert score(doc, ["yes, no, maybe"]) == {"acc": 0.0}
        assert score(doc, [doc["target"].upper() + "."]) == {"acc": 1.0}


@pytest.mark.parametrize(
    "prediction, expected",
    [
        ("maybe", 1.0),
        ("maybe, yes", 0.0),
        ("yes. Maybe.", 0.0),
        ("maybe <context> no", 1.0),
        ("maybe <example> yes", 1.0),
        ("", 0.0),
    ],
)
def test_babilong_indefinite_answer(prediction, expected):
    config = load_yaml(BABILONG / "babilong_qa10.yaml")
    doc = {"question": "Is Mary in the school?", "target": "maybe"}
    assert config["process_results"](doc, [prediction]) == {"acc": expected}
