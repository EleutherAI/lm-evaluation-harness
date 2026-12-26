"""MetaBench combines multiple-choice accuracy with two GSM8K extractions."""

import math
from copy import deepcopy
from pathlib import Path

import pytest

from lm_eval.api.group import ConfigurableGroup, Group
from lm_eval.tasks._yaml_loader import load_yaml
from tests.test_group import MockTask


TASK_DIR = Path(__file__).parents[1] / "lm_eval" / "tasks" / "metabench"


@pytest.mark.parametrize("suffix", ["", "_secondary"], ids=["primary", "secondary"])
def test_metabench_group_means(suffix, caplog):
    config = load_yaml(TASK_DIR / f"metabench{suffix}.yaml")
    group = Group.from_config(config)
    gsm8k = f"metabench_gsm8k{suffix}"
    metrics = {}
    for name in config["task"]:
        group.add(MockTask(name))
        metrics[name] = {"acc,none": 1.0, "acc_stderr,none": 0.1, "sample_len": 2}
    metrics[gsm8k] = {
        "exact_match,strict-match": 0.0,
        "exact_match_stderr,strict-match": 0.0,
        "exact_match,flexible-extract": 0.5,
        "exact_match_stderr,flexible-extract": 0.2,
        "sample_len": 6,
    }
    original = deepcopy(metrics)

    result = group.aggregate(metrics)

    assert result["acc,strict-match"] == pytest.approx(5 / 6)
    assert result["acc,flexible-extract"] == pytest.approx(5.5 / 6)
    assert result["acc,none"] == 1.0  # Historical five-task mean
    assert result["sample_len"] == 16
    assert result["sample_count"] == {
        "acc,none": 10,
        "acc,strict-match": 16,
        "acc,flexible-extract": 16,
    }
    assert result["acc_stderr,strict-match"] == pytest.approx(math.sqrt(0.05) / 6)
    assert result["acc_stderr,flexible-extract"] == pytest.approx(0.3 / 6)
    assert result["acc_stderr,none"] == pytest.approx(math.sqrt(0.05) / 5)
    assert ConfigurableGroup.from_group(group).aggregate(metrics) == result
    assert metrics == original
    assert "missing" not in caplog.text

    # A missing extraction should never be reported as a six-task mean.
    del metrics[gsm8k]["exact_match,strict-match"]
    del metrics[gsm8k]["exact_match_stderr,flexible-extract"]
    partial = group.aggregate(metrics)
    assert "acc,strict-match" not in partial
    assert partial["acc,flexible-extract"] == result["acc,flexible-extract"]
    assert partial["acc_stderr,flexible-extract"] == "N/A"

    del metrics[f"metabench_arc{suffix}"]
    incomplete = group.aggregate(metrics)
    assert "acc,flexible-extract" not in incomplete
    assert "acc,strict-match" not in incomplete
