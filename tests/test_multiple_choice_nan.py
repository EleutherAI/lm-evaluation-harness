import math

import datasets
import pytest

from lm_eval.api.task import ConfigurableTask


def _task(gold=0, *, mutual_info=False):
    metrics = ["acc", "acc_norm", "acc_bytes"]
    if mutual_info:
        metrics.append("acc_mutual_info")
    return ConfigurableTask(
        config={
            "task": "test_mc",
            "output_type": "multiple_choice",
            "custom_dataset": lambda **kwargs: {
                "test": datasets.Dataset.from_list([{"gold": gold}])
            },
            "test_split": "test",
            "doc_to_text": "Question?",
            "doc_to_choice": ["A", "BB", "猫"],
            "doc_to_target": "gold",
            "metric_list": [
                {"metric": m, "aggregation": "mean", "higher_is_better": True}
                for m in metrics
            ],
        }
    )


@pytest.mark.parametrize(
    "lls", [[math.nan] * 3, [-1.0, math.nan, -2.0]], ids=["all", "partial"]
)
def test_nan_loglikelihoods(lls, caplog):
    task = _task()
    caplog.clear()
    for _ in range(2):
        scores = task.process_results({"gold": 0}, [(ll, False) for ll in lls])
        assert math.isnan(scores["acc"])
        assert math.isnan(scores["acc_norm"])
        assert math.isnan(scores["acc_bytes"])
    assert len(caplog.messages) == 1
    assert all(word in caplog.messages[0] for word in ("test_mc", "NaN", "dtype"))


@pytest.mark.parametrize(
    "gold, lls, expected",
    [
        (0, [-1.0, -1.5, -1.75], (1.0, 0.0, 0.0)),
        (0, [-1.0, -math.inf, -4.0], (1.0, 1.0, 1.0)),
        ([1, 2], [-1.0, -1.5, -1.75], (0.0, 1.0, 1.0)),
        (3, [-1.0, -1.5, -1.75], (0.0, 0.0, 0.0)),
    ],
)
def test_valid_loglikelihoods(gold, lls, expected):
    task = _task(gold if isinstance(gold, list) else 0)
    scores = task.process_results({"gold": gold}, [(ll, False) for ll in lls])
    assert (scores["acc"], scores["acc_norm"], scores["acc_bytes"]) == expected


@pytest.mark.parametrize("nan_index", [1, 4], ids=["conditional", "unconditional"])
def test_nan_mutual_info(nan_index):
    task = _task(mutual_info=True)
    results = [(-1.0, False), (-3.0, False), (-4.0, False)] * 2
    results[nan_index] = (math.nan, False)
    scores = task.process_results({"gold": 0}, results)
    assert math.isnan(scores["acc_mutual_info"])
    for metric in ("acc", "acc_norm", "acc_bytes"):
        if nan_index == 1:
            assert math.isnan(scores[metric])
        else:
            assert scores[metric] == 1.0
