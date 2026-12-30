"""Offline regression tests for ARC's standard multiple-choice tasks."""

from pathlib import Path

import datasets
import pytest

from lm_eval.api.task import ConfigurableTask
from lm_eval.tasks._yaml_loader import load_yaml


ARC_DIR = Path(__file__).parents[1] / "lm_eval" / "tasks" / "arc"


@pytest.fixture(scope="module", params=["arc_easy", "arc_challenge"])
def arc_task(request: pytest.FixtureRequest) -> ConfigurableTask:
    config = load_yaml(ARC_DIR / f"{request.param}.yaml")
    choices = ["ice", "liquid water", "steam", "air"]
    rows = datasets.Dataset.from_list(
        [
            {
                "question": "Which is a solid?",
                "choices": {"label": ["A", "B", "C", "D"], "text": choices},
                "answerKey": "A",
            },
            {
                "question": "Which is a liquid?",
                "choices": {"label": ["1", "2", "3", "4"], "text": choices},
                "answerKey": "2",
            },
        ]
    )
    config["custom_dataset"] = lambda **kwargs: datasets.DatasetDict(
        train=rows, validation=rows, test=rows
    )
    return ConfigurableTask(config=config)


def test_arc_zero_shot_requests(arc_task: ConfigurableTask) -> None:
    doc = arc_task.test_docs()[0]
    ctx = arc_task.fewshot_context(doc, num_fewshot=0)
    requests = arc_task.construct_requests(doc, ctx)

    prompt = "Question: Which is a solid?\nAnswer:"
    assert [req.args for req in requests] == [
        (prompt, " ice"),
        (prompt, " liquid water"),
        (prompt, " steam"),
        (prompt, " air"),
    ]


@pytest.mark.parametrize(
    "row, gold, acc, acc_norm",
    [(0, 0, 1.0, 0.0), (1, 1, 0.0, 1.0)],
    ids=["letter_key", "numeric_key"],
)
def test_arc_scoring(
    arc_task: ConfigurableTask, row: int, gold: int, acc: float, acc_norm: float
) -> None:
    doc = arc_task.test_docs()[row]
    assert arc_task.doc_to_target(doc) == gold

    # "ice" wins on raw likelihood, "liquid water" per character (-2/12 > -1/3).
    results = [(-1.0, False), (-2.0, False), (-5.0, False), (-6.0, False)]
    scores = arc_task.process_results(doc, results)
    assert scores["acc"] == acc
    assert scores["acc_norm"] == acc_norm
