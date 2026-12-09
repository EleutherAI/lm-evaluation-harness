from pathlib import Path

import pytest
import yaml

from lm_eval.api.metrics import exact_match_hf_evaluate
from lm_eval.filters.extraction import RegexFilter


CONFIG = yaml.safe_load(
    (Path(__file__).parents[1] / "lm_eval/tasks/asdiv/asdiv-cot-llama.yaml").read_text()
)


def strict_match_score(response: str, gold: str) -> float:
    (strict,) = [f for f in CONFIG["filter_list"] if f["name"] == "strict-match"]
    regex = next(s for s in strict["filter"] if s["function"] == "regex")
    (pred,) = RegexFilter(
        regex_pattern=regex["regex_pattern"], group_select=regex["group_select"]
    ).apply([[response]], None)[0]
    (metric,) = CONFIG["metric_list"]
    kwargs = {
        k: metric[k] for k in ("regexes_to_ignore", "ignore_case", "ignore_punctuation")
    }
    return exact_match_hf_evaluate([pred], [gold], **kwargs)["exact_match"]


@pytest.mark.parametrize(
    "gold, response",
    [
        ("Mrs. Hilt", "So Mrs. Hilt read more. The final answer is Mrs. Hilt."),
        ("Yes", "15 > 12, so she has enough. The final answer is yes"),
        ("3:30 p.m.", "Two hours after 1:30 p.m. The final answer is 3:30 p.m."),
        ("8", "23 - 15 is 8. The final answer is 8"),
        ("1000", "The final answer is $1,000."),
        ("8", "The final answer is 8 apples"),
        ("1/2", "The final answer is 1/2"),
        ("12:50", "The final answer is 12:50"),
        ("6th", "The final answer is 6th"),
        ("8; 40", "The final answer is 8; 40"),
        ("8", "The final answer is 8km"),
        ("8", f"The final answer is 8\n\n{CONFIG['doc_to_text']}"),
    ],
)
def test_strict_match_reaches_the_gold(gold, response):
    assert strict_match_score(response, gold) == 1.0


@pytest.mark.parametrize(
    "gold, response",
    [
        ("Mrs. Hilt", "The final answer is Mr. Hilt"),
        ("8", "The final answer is 9"),
        ("12", "The final answer is 12.34th"),
    ],
)
def test_strict_match_rejects_a_wrong_answer(gold, response):
    assert strict_match_score(response, gold) == 0.0
