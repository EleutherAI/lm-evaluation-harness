"""Regression coverage for the GSM8K CoT strict answer extraction."""

from pathlib import Path

import pytest
import yaml

from lm_eval.api.metrics import exact_match_fn
from lm_eval.filters.extraction import RegexFilter


GSM8K_DIR = Path(__file__).parent.parent / "lm_eval" / "tasks" / "gsm8k"


@pytest.mark.parametrize("filename", ["gsm8k-cot.yaml", "gsm8k-cot-zeroshot.yaml"])
@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("The answer is 42", "42"),
        ("The answer is 8", "8"),
        ("The answer is -1,234.5", "-1,234.5"),
        ("The answer is 42.", "42"),
        ("The answer is -1,234.5.", "-1,234.5"),
        ("The answer is 42\n", "42"),
        ("The answer is unavailable.", "[invalid]"),
        ("42", "[invalid]"),
    ],
)
def test_gsm8k_cot_strict_match(filename, response, expected):
    """Extract complete numbers at EOS as well as before punctuation."""
    config = yaml.safe_load((GSM8K_DIR / filename).read_text(encoding="utf-8"))
    strict = next(f for f in config["filter_list"] if f["name"] == "strict-match")
    regex = RegexFilter(regex_pattern=strict["filter"][0]["regex_pattern"])
    assert regex.apply([[response]], [{}]) == [[expected]]


@pytest.mark.parametrize("filename", ["gsm8k-cot.yaml", "gsm8k-cot-zeroshot.yaml"])
@pytest.mark.parametrize(
    ("response", "expected_score"),
    [
        ("The answer is 39", 1.0),
        ("The answer is 390", 0.0),
        ("The answer is 39.", 1.0),
        ("The answer is 390.", 0.0),
    ],
)
def test_gsm8k_cot_strict_exact_match(filename, response, expected_score):
    """Score correct and incorrect numeric answers independently."""
    config = yaml.safe_load((GSM8K_DIR / filename).read_text(encoding="utf-8"))
    strict = next(f for f in config["filter_list"] if f["name"] == "strict-match")
    regex = RegexFilter(regex_pattern=strict["filter"][0]["regex_pattern"])
    prediction = regex.apply([[response]], [{}])[0][0]
    metric = next(m for m in config["metric_list"] if m["metric"] == "exact_match")
    metric_kwargs = {
        k: v
        for k, v in metric.items()
        if k not in {"metric", "aggregation", "higher_is_better"}
    }
    result = exact_match_fn(
        predictions=[prediction], references=["Reasoning.\n#### 39"], **metric_kwargs
    )
    assert result["exact_match"] == expected_score
