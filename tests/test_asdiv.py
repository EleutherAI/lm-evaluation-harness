from pathlib import Path

import datasets
import pytest

from lm_eval.api.task import ConfigurableTask
from lm_eval.tasks._yaml_loader import load_yaml


ASDIV_CONFIG = (
    Path(__file__).parents[1] / "lm_eval" / "tasks" / "asdiv" / "default.yaml"
)

DOCS = [
    {
        "body": "Two red and three green.",
        "question": "How many?",
        "answer": "5 (apples)",
    },
    {
        "body": "Ann had 9 and lost 1.",
        "question": "How many left?",
        "answer": "8 (pens)",
    },
]


@pytest.fixture(scope="module")
def asdiv_task():
    config = load_yaml(ASDIV_CONFIG, resolve_func=False)
    config["custom_dataset"] = lambda **kwargs: datasets.DatasetDict(
        {"validation": datasets.Dataset.from_list(DOCS)}
    )
    task = ConfigurableTask(config=config)
    task.set_fewshot_seed(0)
    return task


def test_asdiv_scores_answer_as_written_in_fewshot_examples(asdiv_task):
    scored, example = DOCS
    ctx = asdiv_task.fewshot_context(scored, num_fewshot=1)
    request = asdiv_task.construct_requests(doc=scored, ctx=ctx)

    # The few-shot example shows the model "Answer: 8" ...
    assert ctx.startswith(asdiv_task.doc_to_text(example) + " 8\n\n")
    # ... so the scored answer needs the same single space after "Answer:".
    assert "".join(request.args).endswith("\nAnswer: 5")
    assert request.args[1] == " 5"
