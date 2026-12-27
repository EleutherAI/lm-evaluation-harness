"""Offline regression tests for WinoGrande's partial sentence scoring."""

from pathlib import Path

import datasets
import pytest

from lm_eval.api.task import ConfigurableTask
from lm_eval.tasks._yaml_loader import load_yaml


CONFIG = Path(__file__).parents[1] / "lm_eval" / "tasks" / "winogrande" / "default.yaml"
DEMO = {
    "sentence": "Emma gave Liam a gift, so _ thanked her.",
    "option1": "Emma",
    "option2": "Liam",
    "answer": "2",
}
# Only the ending changes, reversing which option fits the blank.
DOCS = [
    {
        "sentence": f"The poster did not fit in the frame because the _ was too {size}.",
        "option1": "poster",
        "option2": "frame",
        "answer": answer,
    }
    for size, answer in [("large", "1"), ("small", "2")]
]


@pytest.fixture
def winogrande():
    config = load_yaml(CONFIG)
    config["fewshot_split"] = "train"
    config["custom_dataset"] = lambda **kwargs: datasets.DatasetDict(
        {
            "train": datasets.Dataset.from_list([DEMO]),
            "validation": datasets.Dataset.from_list(DOCS),
        }
    )
    return ConfigurableTask(config=config)


@pytest.mark.parametrize(
    ("num_fewshot", "prefix"),
    [(0, ""), (1, "Emma gave Liam a gift, so Liam thanked her.\n\n")],
)
def test_winogrande_scores_only_the_shared_ending(winogrande, num_fewshot, prefix):
    winogrande.config.num_fewshot = num_fewshot
    winogrande.build_all_requests()

    prompt = f"{prefix}The poster did not fit in the frame because the"
    assert all(req.request_type == "loglikelihood" for req in winogrande.instances)
    assert [(req.idx, req.args) for req in winogrande.instances] == [
        (0, (f"{prompt} poster", " was too large.")),
        (1, (f"{prompt} frame", " was too large.")),
        (0, (f"{prompt} poster", " was too small.")),
        (1, (f"{prompt} frame", " was too small.")),
    ]


@pytest.mark.parametrize(
    ("results", "expected"),
    [
        ([(-1.0, False), (-3.0, True)], [1.0, 0.0]),
        ([(-3.0, True), (-1.0, False)], [0.0, 1.0]),
    ],
)
def test_winogrande_accuracy_uses_context_likelihood(winogrande, results, expected):
    scores = [winogrande.process_results(doc, results)["acc"] for doc in DOCS]
    assert scores == expected
