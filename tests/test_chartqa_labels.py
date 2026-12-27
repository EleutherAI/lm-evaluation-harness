from pathlib import Path

import datasets
import pytest

from lm_eval.tasks import TaskManager
from lm_eval.tasks.chartqa.utils import anywhere_accuracy, exact_match, relaxed_accuracy


def test_chartqa_preserves_list_shaped_label(monkeypatch):
    row = {"query": "Which years?", "label": ["[2003,2009]"]}
    data = datasets.DatasetDict(test=datasets.Dataset.from_list([row]))
    monkeypatch.setattr(datasets, "load_dataset", lambda *args, **kwargs: data)
    path = Path(__file__).resolve().parents[1] / "lm_eval" / "tasks" / "chartqa"
    manager = TaskManager(include_path=path, include_defaults=False)
    task = manager.load(["chartqa"])["tasks"]["chartqa"]
    assert task.doc_to_target(row) == "[2003,2009]"


@pytest.mark.parametrize("metric", [exact_match, relaxed_accuracy, anywhere_accuracy])
@pytest.mark.parametrize(
    ("label", "answer", "expected"),
    [
        ("U.S.", "U.S.", 1.0),
        ("Medium car (petrol)", "Medium car (petrol)", 1.0),
        ("Medium car (petrol)", "Medium car (petrol).", 1.0),
        ("[2014, 2016]", "[2014, 2016]", 1.0),
        ("Yes", "yes.", 1.0),
        ("Medium car (petrol)", "Medium car (diesel)", 0.0),
        ("[2014, 2016]", "[2014, 2017]", 0.0),
    ],
)
def test_chartqa_final_answer_labels(metric, label, answer, expected):
    prediction = f"Final Answer: {answer}"
    assert metric([label], [prediction]) == {metric.__name__: expected}


def test_chartqa_anywhere_fallback_only_without_final_answer():
    assert anywhere_accuracy(["Yes"], ["It was yes."]) == {"anywhere_accuracy": 1.0}
    assert anywhere_accuracy(["Yes"], ["It was yes.\nFinal Answer: No"]) == {
        "anywhere_accuracy": 0.0
    }
