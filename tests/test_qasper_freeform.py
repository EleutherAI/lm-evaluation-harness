from pathlib import Path

import datasets
import pytest

from lm_eval.api.task import ConfigurableTask
from lm_eval.tasks._yaml_loader import load_yaml


def _answer(text="", yes_no=None, unanswerable=False):
    return {
        "unanswerable": unanswerable,
        "yes_no": yes_no,
        "free_form_answer": text,
        "extractive_spans": [],
    }


@pytest.fixture(scope="module")
def task():
    papers = datasets.Dataset.from_list(
        [
            {
                "title": title,
                "abstract": "Abstract",
                "qas": {
                    "question": ["What data?", "Is it public?"],
                    "answers": [
                        {"answer": answers},
                        {"answer": [_answer(yes_no=True)]},
                    ],
                },
            }
            for title, answers in [
                (
                    "First",
                    [
                        _answer("news"),
                        _answer(yes_no=False),
                        _answer("web text"),
                        _answer(unanswerable=True),
                    ],
                ),
                ("Second", [_answer("books")]),
            ]
        ]
    )
    config = load_yaml(
        Path(__file__).parents[1] / "lm_eval/tasks/qasper/freeform.yaml",
        resolve_func=True,
    )
    config["custom_dataset"] = lambda **kwargs: datasets.DatasetDict(
        train=papers, validation=papers
    )
    return ConfigurableTask(config=config)


def test_one_example_per_question_in_each_paper(task):
    docs = task.validation_docs()
    assert len(docs) == 2
    assert task.doc_to_target(docs[0]) == ["news", "web text"]
    assert task.doc_to_target(docs[1]) == ["books"]
    assert task.process_results(docs[1], ["books"]) == {"f1_abstractive": 1.0}


@pytest.mark.parametrize(
    ("prediction", "expected"),
    [("web text", 1.0), ("web", 2 / 3), ("no", 0.0), ("", 0.0)],
)
def test_best_freeform_f1_preserves_partial_credit(task, prediction, expected):
    doc = task.validation_docs()[0]
    result = task.process_results(doc, [prediction])
    assert result["f1_abstractive"] == pytest.approx(expected)


def test_fewshot_examples_still_use_individual_annotations(task):
    assert [task.doc_to_target(doc) for doc in task.fewshot_docs()] == [
        "news",
        "web text",
        "books",
    ]
