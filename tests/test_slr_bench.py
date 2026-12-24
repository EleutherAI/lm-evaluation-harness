from pathlib import Path

import datasets
import pytest

from lm_eval.api.task import ConfigurableTask
from lm_eval.tasks._yaml_loader import load_yaml


SLR_BENCH_CONFIG = (
    Path(__file__).parents[1]
    / "lm_eval"
    / "tasks"
    / "slr_bench"
    / "slr_bench_common_yaml"
)

DOCS = [
    {
        "prompt": f"Find a rule for train {i}.",
        "ground-truth rule": f"eastbound(T) :- has_car(T, C{i}).",
    }
    for i in range(3)
]


@pytest.fixture(scope="module")
def slr_bench_task():
    config = load_yaml(SLR_BENCH_CONFIG, resolve_func=False)
    # The scorer needs SWI-Prolog at import time and is not used here.
    del config["process_results"]
    del config["metric_list"]
    config["task"] = "slr_bench_test"
    config["custom_dataset"] = lambda **kwargs: datasets.DatasetDict(
        dict.fromkeys(("train", "validation", "test"), datasets.Dataset.from_list(DOCS))
    )
    return ConfigurableTask(config=config)


@pytest.mark.parametrize("doc", DOCS)
def test_target_is_the_ground_truth_rule(slr_bench_task, doc):
    assert slr_bench_task.doc_to_target(doc) == doc["ground-truth rule"]
