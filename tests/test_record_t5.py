from pathlib import Path

import datasets
import pytest

from lm_eval.api.task import ConfigurableTask
from lm_eval.tasks._yaml_loader import load_yaml


@pytest.fixture
def record_task():
    config = load_yaml(
        Path(__file__).parents[1] / "lm_eval/tasks/super_glue/record/t5-prompt.yaml"
    )
    config.pop("tag", None)
    docs = datasets.Dataset.from_list(
        [
            {
                "idx": {"passage": 0, "query": i},
                "passage": "The flight left New York City (NYC) for Paris.",
                "query": query,
                "entities": ["New York City", "NYC", "Paris"],
                "answers": answers,
            }
            for i, (query, answers) in enumerate(
                [
                    ("The flight left @placeholder.", ["NYC", "New York City"]),
                    ("The flight landed in @placeholder.", ["Paris"]),
                ]
            )
        ]
    )
    config["custom_dataset"] = lambda **kwargs: datasets.DatasetDict(validation=docs)
    return ConfigurableTask(config=config)


@pytest.mark.parametrize("prediction", ["NYC", "Paris"])
def test_record_weights_questions_equally(record_task, prediction):
    # The same prediction for both questions gets exactly one right, regardless
    # of whether it is the question with one or two accepted answers.
    scores = [
        record_task.process_results(doc, [prediction]) for doc in record_task.eval_docs
    ]
    for metric, aggregate in record_task.aggregation().items():
        assert aggregate([s[metric] for s in scores]) == 0.5


def test_record_builds_one_request_per_question(record_task):
    record_task.build_all_requests()
    assert [req.doc["idx"]["query"] for req in record_task.instances] == [0, 1]


def test_record_limit_keeps_all_answers(record_task):
    record_task.build_all_requests(limit=1)
    (request,) = record_task.instances
    doc = request.doc
    assert record_task.doc_to_target(doc) == ["NYC", "New York City"]
    assert record_task.process_results(doc, ["new york city!"]) == {"em": 1, "f1": 1}
    assert record_task.process_results(doc, ["York City"]) == {"em": 0, "f1": 0.8}
