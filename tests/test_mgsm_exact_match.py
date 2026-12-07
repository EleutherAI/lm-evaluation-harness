from pathlib import Path

import pytest
import yaml

from lm_eval.api.metrics import exact_match_hf_evaluate


TASKS = Path(__file__).parents[1] / "lm_eval" / "tasks"
CONFIGS = sorted(
    p
    for p in TASKS.rglob("*")
    if "mgsm" in str(p.relative_to(TASKS))
    and p.is_file()
    and "exact_match" in (text := p.read_text())
    and "ignore_case" in text
)


def score(config: Path, pred: str, gold: str) -> float:
    (metric,) = yaml.safe_load(config.read_text())["metric_list"]
    kwargs = {
        k: v
        for k, v in metric.items()
        if k not in ("metric", "aggregation", "higher_is_better")
    }
    return exact_match_hf_evaluate([pred], [gold], **kwargs)["exact_match"]


def test_configs_found():
    assert len(CONFIGS) >= 27


@pytest.mark.parametrize("config", CONFIGS, ids=lambda p: str(p.relative_to(TASKS)))
@pytest.mark.parametrize(
    "gold, pred",
    [
        ("3", "-3"),
        ("3", "\u22123"),
        ("3", "\u20133"),
        ("18", "1.8"),
        ("18", "1,8"),
        ("70000", "7.0000"),
        ("18", "180"),
    ],
)
def test_wrong_sign_or_decimal_point_is_wrong(config, gold, pred):
    assert score(config, pred, gold) == 0.0


@pytest.mark.parametrize("config", CONFIGS, ids=lambda p: str(p.relative_to(TASKS)))
@pytest.mark.parametrize(
    "gold, pred",
    [
        ("18", "18"),
        ("18", "18."),
        ("18", "$18"),
        ("1000", "1,000"),
        ("70000", "70.000"),
        ("1000000", "1.000.000"),
        ("1000000", "1,000,000"),
        ("1000", "$1,000."),
        ("18", "18,"),
        ("18", "**18**."),
        ("18", "**18**"),
        ("18", "(18)"),
        ("-3", "-3"),
    ],
)
def test_formatted_correct_answer_is_right(config, gold, pred):
    assert score(config, pred, gold) == 1.0
