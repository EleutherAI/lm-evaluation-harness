from pathlib import Path

import datasets
import pytest

from lm_eval.api.task import ConfigurableTask
from lm_eval.tasks._yaml_loader import load_yaml


@pytest.fixture(scope="module")
def qasper_bool():
    config = load_yaml(
        Path(__file__).parents[1] / "lm_eval" / "tasks" / "qasper" / "bool.yaml"
    )
    config.pop("tag", None)
    config["fewshot_split"] = "train"
    paper = {
        "title": "Example",
        "abstract": "The study uses English data only.",
        "qas": {
            "question": ["Is the data multilingual?", "Is the data in English?"],
            "answers": [
                {
                    "answer": [
                        {
                            "unanswerable": False,
                            "yes_no": label,
                            "free_form_answer": "",
                            "extractive_spans": [],
                        }
                    ]
                }
                for label in (False, True)
            ],
        },
    }
    split = datasets.Dataset.from_list([paper])
    config["custom_dataset"] = lambda **kwargs: datasets.DatasetDict(
        train=split, validation=split
    )
    return ConfigurableTask(config=config)


@pytest.mark.parametrize(
    ("predictions", "expected_f1"),
    [(("no", "yes"), 1.0), (("yes", "yes"), 2 / 3)],
)
def test_qasper_bool_f1(qasper_bool, predictions, expected_f1):
    pairs = []
    for doc, prediction in zip(qasper_bool.eval_docs, predictions, strict=True):
        scores = [
            (-1.0 if choice == prediction else -5.0, False)
            for choice in qasper_bool.doc_to_choice(doc)
        ]
        pairs.append(qasper_bool.process_results(doc, scores)["f1"])
    assert qasper_bool.aggregation()["f1"](pairs) == pytest.approx(expected_f1)


def test_qasper_bool_fewshot_answers(qasper_bool):
    negative, positive = qasper_bool.eval_docs
    context = qasper_bool.fewshot_context(doc=negative, num_fewshot=2)
    assert f"{qasper_bool.doc_to_text(negative)} no" in context
    assert f"{qasper_bool.doc_to_text(positive)} yes" in context
