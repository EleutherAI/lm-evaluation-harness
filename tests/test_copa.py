from pathlib import Path

import datasets
import pytest

from lm_eval.api.task import ConfigurableTask
from lm_eval.tasks._yaml_loader import load_yaml


CAUSE = {
    "premise": "The sidewalk was wet.",
    "question": "cause",
    "choice1": "It had rained.",
    "choice2": "The sun came out.",
    "label": 0,
}
EFFECT = {
    "premise": "The doorbell rang.",
    "question": "effect",
    "choice1": "The dog fell asleep.",
    "choice2": "The dog barked.",
    "label": 1,
}


@pytest.fixture(scope="module")
def copa_task():
    config = load_yaml(
        Path(__file__).parents[1] / "lm_eval/tasks/super_glue/copa/default.yaml"
    )
    docs = datasets.Dataset.from_list([CAUSE, EFFECT])
    config["custom_dataset"] = lambda **kwargs: datasets.DatasetDict(
        train=docs, validation=docs
    )
    return ConfigurableTask(config=config)


def test_copa_continuations(copa_task):
    ctx = copa_task.fewshot_context(doc=CAUSE, num_fewshot=0)
    requests = copa_task.construct_requests(CAUSE, ctx)

    assert ctx == "The sidewalk was wet because"
    assert [req.args[1] for req in requests] == [
        " it had rained.",
        " the sun came out.",
    ]


def test_copa_fewshot_answer(copa_task):
    ctx = copa_task.fewshot_context(doc=CAUSE, num_fewshot=1)

    assert ctx == (
        "The doorbell rang therefore the dog barked.\n\nThe sidewalk was wet because"
    )


def test_copa_chat_template_controls_spacing(copa_task):
    requests = copa_task.construct_requests(
        EFFECT, "<assistant>", apply_chat_template=True
    )

    assert [req.args[1] for req in requests] == [
        "the dog fell asleep.",
        "the dog barked.",
    ]
