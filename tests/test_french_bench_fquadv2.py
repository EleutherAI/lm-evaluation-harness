from pathlib import Path

import datasets
import pytest

from lm_eval.api.task import ConfigurableTask
from lm_eval.tasks._yaml_loader import load_yaml


FRENCH_BENCH = Path(__file__).parents[1] / "lm_eval" / "tasks" / "french_bench"
ANSWERED = {
    "context": "La ville de Paris est en France.",
    "question": "Quelle ville est en France ?",
    "answers": {"text": ["Paris", "la ville de Paris"]},
}
UNANSWERED = {
    "context": ANSWERED["context"],
    "question": "En quelle année ?",
    "answers": {"text": []},
}


def _task(name, docs):
    config = load_yaml(FRENCH_BENCH / f"{name}.yaml")
    data = datasets.Dataset.from_list(docs)
    config["custom_dataset"] = lambda **kwargs: datasets.DatasetDict(
        {config["test_split"]: data, config["validation_split"]: data}
    )
    return ConfigurableTask(config=config)


@pytest.mark.parametrize(
    "name", ["french_bench_fquadv2", "french_bench_fquadv2_hasAns"]
)
def test_score_all_references_without_changing_the_example_answer(name):
    task = _task(name, [ANSWERED])
    doc = task.eval_docs[0]
    assert task.doc_to_target(doc) == "Paris"
    scores = task.process_results(doc, ["la ville de Paris"])
    assert scores["exact"] == scores["f1"] == 1
    assert scores.keys() == task.aggregation().keys()
    if name.endswith("_hasAns"):
        assert scores["rouge1"] == ["Paris", "la ville de Paris"]

    partial = task.process_results(doc, ["ville de"])
    assert partial["exact"] == 0
    assert partial["f1"] == pytest.approx(4 / 5)


@pytest.mark.parametrize("docs", [[ANSWERED, UNANSWERED], [UNANSWERED, ANSWERED]])
def test_unanswerable_questions_do_not_change_scoring_with_row_order(docs):
    task = _task("french_bench_fquadv2", docs)
    for doc in task.eval_docs:
        target = "Paris" if doc["answers"]["text"] else "Impossible"
        assert task.doc_to_target(doc) == target
        assert task.process_results(doc, [target]) == {"exact": 1, "f1": 1}
        assert task.process_results(doc, ["Lyon"]) == {"exact": 0, "f1": 0}
