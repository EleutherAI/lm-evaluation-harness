"""GSM-Plus has two kinds of reference answer the old extraction patterns could not produce:
"None" (the whole "critical thinking" perturbation, 1319 of 10552 test rows) and
fractions such as "3/5" (28 rows). These tests pin the scoring of those references.
"""

from pathlib import Path

import pytest
import yaml

from lm_eval.api.metrics import exact_match_hf_evaluate
from lm_eval.filters.extraction import RegexFilter


TASK_DIR = Path(__file__).parent.parent / "lm_eval" / "tasks" / "gsm_plus"
CONFIGS = ["gsm_plus.yaml", "gsm_plus_mini.yaml"]


def _load(name):
    cfg = yaml.safe_load((TASK_DIR / name).read_text())
    metric = next(m for m in cfg["metric_list"] if m["metric"] == "exact_match")
    kwargs = {
        k: metric[k]
        for k in ("ignore_case", "ignore_punctuation", "regexes_to_ignore")
        if k in metric
    }
    filters = {}
    for fl in cfg["filter_list"]:
        spec = next(f for f in fl["filter"] if f["function"] == "regex")
        filters[fl["name"]] = RegexFilter(
            regex_pattern=spec["regex_pattern"],
            group_select=spec.get("group_select", 0),
        )
    return kwargs, filters


def _score(name, filter_name, response, reference):
    kwargs, filters = _load(name)
    extracted = filters[filter_name].apply([[response]], [{}])[0][0]
    return exact_match_hf_evaluate([extracted], [reference], **kwargs)["exact_match"]


@pytest.mark.parametrize("name", CONFIGS)
@pytest.mark.parametrize("filter_name", ["strict-match", "flexible-extract"])
@pytest.mark.parametrize(
    "response, reference",
    [
        # unanswerable "critical thinking" rows: the reference ends with "#### None"
        (
            "We don't know how many eggs the ducks lay.\n#### None",
            "We don't know.\n#### None",
        ),
        # fraction references
        ("9/15 = 3/5\n#### 3/5", "The fraction is 9/15 = 3/5.\n#### 3/5"),
        ("so 1 foot / 10 feet = 1/10\n#### 1/10", "ratio 0.1 or 1/10.\n#### 1/10"),
        # plain numbers keep working
        ("16 - 3 - 4 = 9, 9 * 2 = 18\n#### 18", "Janet makes 18.\n#### 18"),
        ("the total is 1,234 dollars\n#### 1,234", "total\n#### 1234"),
        ("it costs $5.50\n#### 5.50", "cost\n#### 5.50"),
    ],
)
def test_reference_style_answers_are_reachable(name, filter_name, response, reference):
    assert _score(name, filter_name, response, reference) == 1.0


@pytest.mark.parametrize("name", CONFIGS)
@pytest.mark.parametrize("filter_name", ["strict-match", "flexible-extract"])
def test_numeric_answer_to_unanswerable_question_stays_wrong(name, filter_name):
    # answering the original question when the problem is missing information is incorrect
    assert (
        _score(name, filter_name, "9 + 9 = 18\n#### 18", "missing info\n#### None")
        == 0.0
    )


@pytest.mark.parametrize("name", CONFIGS)
def test_flexible_extract_prefers_the_last_answer_over_an_earlier_none(name):
    # the word "None" in earlier reasoning must not override a later numeric answer
    response = "None of the 5 boxes are empty, so there are 5 * 3 = 15 items.\n#### 15"
    assert _score(name, "flexible-extract", response, "x\n#### 15") == 1.0


@pytest.mark.parametrize("name", CONFIGS)
def test_none_requires_a_word_boundary(name):
    # "Nonexistent" and "Nonetheless" are not the answer None
    _, filters = _load(name)
    out = filters["flexible-extract"].apply([["Nonetheless the answer is 7"]], [{}])[0][
        0
    ]
    assert out == "7"
