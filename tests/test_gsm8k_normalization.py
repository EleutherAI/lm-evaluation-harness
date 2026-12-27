from pathlib import Path

import pytest
import yaml

from lm_eval.api.metrics import exact_match_hf_evaluate


GSM8K_DIR = Path(__file__).resolve().parents[1] / "lm_eval" / "tasks" / "gsm8k"


@pytest.mark.parametrize(
    "filename",
    [
        "gsm8k.yaml",
        "gsm8k-cot.yaml",
        "gsm8k-cot-llama.yaml",
        "gsm8k-cot-zeroshot.yaml",
    ],
)
@pytest.mark.parametrize(
    "prediction, reference, expected",
    [
        ("20", "20", 1.0),
        ("20.", "20", 1.0),
        ("$20.0", "20", 1.0),
        ("$20.00", "20", 1.0),
        ("$20.00.", "20", 1.0),
        ("-20.00.", "-20", 1.0),
        ("$1,000.00.", "1000", 1.0),
        ("0.00", "0", 1.0),
        ("20.00.", "Some reasoning.\n#### 20", 1.0),
        ("20.01", "20", 0.0),
        ("2.00", "20", 0.0),
        ("-20.00", "20", 0.0),
        ("20.10", "2010", 0.0),
        ("[invalid]", "20", 0.0),
    ],
)
def test_gsm8k_exact_match_normalization(
    filename, prediction, reference, expected
):
    config = yaml.safe_load((GSM8K_DIR / filename).read_text(encoding="utf-8"))
    metric = next(m for m in config["metric_list"] if m["metric"] == "exact_match")
    result = exact_match_hf_evaluate(
        predictions=[prediction],
        references=[reference],
        regexes_to_ignore=metric["regexes_to_ignore"],
        ignore_case=metric["ignore_case"],
        ignore_punctuation=metric["ignore_punctuation"],
    )
    assert result["exact_match"] == expected
