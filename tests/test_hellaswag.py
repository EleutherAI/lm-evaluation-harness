"""Offline regression tests for the HellaSwag task."""

from pathlib import Path

import datasets
import pytest

from lm_eval.api.task import ConfigurableTask
from lm_eval.tasks._yaml_loader import load_yaml


@pytest.fixture(scope="module")
def hellaswag():
    config = load_yaml(
        Path(__file__).parents[1] / "lm_eval" / "tasks" / "hellaswag" / "hellaswag.yaml"
    )
    train = {
        "activity_label": "Playing tennis",
        "ctx_a": "A player tosses the ball.",
        "ctx_b": "she",
        "endings": ["serves.", "sits down.", "jumps.", "misses."],
        "label": "0",
    }
    validation = {
        "activity_label": "Making tea",
        "ctx_a": "Boil water [title] The kettle whistles.",
        "ctx_b": "the cook",
        "endings": [
            "waits.",
            "looks around.",
            "pours [step] water into a cup.",
            "leaves.",
        ],
        "label": "2",
    }
    # Include the evaluation row in the sampling pool to catch prompt leakage.
    config["custom_dataset"] = lambda **kwargs: datasets.DatasetDict(
        train=datasets.Dataset.from_list([validation, train]),
        validation=datasets.Dataset.from_list([validation]),
    )
    return ConfigurableTask(config=config)


def test_hellaswag_requests(hellaswag):
    doc = hellaswag.eval_docs[0]
    context = hellaswag.fewshot_context(doc, num_fewshot=0)
    assert context == "Making tea: Boil water. The kettle whistles. The cook"
    requests = hellaswag.construct_requests(doc, context)
    assert [request.args for request in requests] == [
        (context, " waits."),
        (context, " looks around."),
        (context, " pours water into a cup."),
        (context, " leaves."),
    ]


def test_hellaswag_fewshot_prompt(hellaswag):
    hellaswag.set_fewshot_seed(42)
    context = hellaswag.fewshot_context(hellaswag.eval_docs[0], num_fewshot=1)
    assert context == (
        "Playing tennis: A player tosses the ball. She serves.\n\n"
        "Making tea: Boil water. The kettle whistles. The cook"
    )


@pytest.mark.parametrize(
    "loglikelihoods, acc, acc_norm",
    [
        ([-5.0, -5.0, -1.0, -5.0], 1.0, 1.0),
        # "waits." wins on raw likelihood, but the longer gold ending wins per character.
        ([-1.0, -5.0, -2.0, -4.0], 0.0, 1.0),
        ([-1.0, -5.0, -6.0, -4.0], 0.0, 0.0),
    ],
)
def test_hellaswag_scoring(hellaswag, loglikelihoods, acc, acc_norm):
    results = [(score, False) for score in loglikelihoods]
    scores = hellaswag.process_results(hellaswag.eval_docs[0], results)
    assert scores["acc"] == acc
    assert scores["acc_norm"] == acc_norm
