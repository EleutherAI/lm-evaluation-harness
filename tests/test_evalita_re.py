from pathlib import Path

import datasets
import pytest

from lm_eval.api.task import ConfigurableTask
from lm_eval.tasks._yaml_loader import load_yaml


RE_CONFIG = (
    Path(__file__).parents[1]
    / "lm_eval"
    / "tasks"
    / "evalita_llm"
    / "_evalita-mp_re_p1.yaml"
)

WITH_RELATION = {
    "text": "Glicemia 126 mg/dl.",
    "relations": [["126 mg/dl", "glicemia"]],
}
WITHOUT_RELATION = {"text": "Nessun esame.", "relations": []}
DOCS = [WITH_RELATION, WITHOUT_RELATION]


@pytest.fixture(scope="module")
def re_task():
    config = load_yaml(RE_CONFIG)
    config.pop("tag", None)
    config["custom_dataset"] = lambda **kwargs: datasets.DatasetDict(
        {
            "dev": datasets.Dataset.from_list(DOCS),
            "test": datasets.Dataset.from_list(DOCS),
        }
    )
    return ConfigurableTask(config=config)


def _f1(task, responses):
    items = [
        task.process_results(doc, [response])["f1"]
        for doc, response in zip(DOCS, responses, strict=True)
    ]
    return task.aggregation()["f1"](items)


def test_target_without_relations_is_the_prompted_string(re_task):
    # the prompt asks for &&NOREL&&, so the few-shot target must show it too
    assert re_task.doc_to_target(WITHOUT_RELATION) == "&&NOREL&&"


def test_reference_answers_score_one(re_task):
    assert _f1(re_task, [re_task.doc_to_target(doc) for doc in DOCS]) == 1.0


@pytest.mark.parametrize(
    "response",
    [
        "126 mg/dl$glicemia%5 g/dl$emoglobina",
        "5 g/dl$emoglobina%126 mg/dl$glicemia",
    ],
    ids=["extra_relation_last", "extra_relation_first"],
)
def test_extra_relation_is_a_false_positive_in_any_position(re_task, response):
    predicted, reference = re_task.process_results(WITH_RELATION, [response])["f1"]
    assert predicted == [1, 1]
    assert reference == [1, 0]
