import importlib.util
from pathlib import Path

import pytest
import yaml

from lm_eval.api.registry import get_filter
from lm_eval.filters.extraction import MultiChoiceRegexFilter
from lm_eval.filters.transformation import SPANFilter


def test_multi_choice_regex_all_empty_capture_groups_falls_back_to_choice_text():
    filt = MultiChoiceRegexFilter(
        regex_pattern=r"()()",
        ignore_case=True,
        ignore_punctuation=True,
    )

    resps = [["alpha"]]
    docs = [{"choices": ["alpha", "beta"]}]

    assert filt.apply(resps, docs) == [["(A)"]]


def test_multi_choice_regex_all_empty_capture_groups_falls_back_to_bare_letter():
    filt = MultiChoiceRegexFilter(regex_pattern=r"()()")

    resps = [[": B"]]
    docs = [{"choices": ["alpha", "beta"]}]

    assert filt.apply(resps, docs) == [["(B)"]]


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("B", "B"),
        ("d", "d"),
        ("b. 4", "b"),
        ("B. 4", "B"),
        ("Answer: B", "B"),
        ("ANSWER: d", "d"),
        ("The answer is B", "B"),
        ("The answer is B because a car moves.", "B"),
        ("Answer: B. A is not correct", "B"),
        ("The answer is C, not A.", "C"),
        ("I considered A, but Answer: D. A is a distractor.", "D"),
        ("ANSWER: d; B is wrong.", "d"),
        ("My answer is B because option D was misleading.", "B"),
        ("Answer: B. Answer: C. D is a distractor.", "C"),
        ("Answer: B. To answer a question like this, check the assumptions.", "B"),
        ("Answer: (B). A is wrong.", "B"),
        ("The answer is (d). B is wrong.", "d"),
        ("Answer: B. The answer is a complex number.", "B"),
        ("Answer: C because the answer is a function of x.", "C"),
        ("Answer: B. The answer is a single value; D is incorrect.", "B"),
        ("Answer: a.", "a"),
        ("The answer is a because it is obvious.", "a"),
        ("Answer: (a) because it is obvious.", "a"),
        ("Answer: D. Answer: a.", "a"),
        ("answer d", "d"),
        ("I would pick B — a safe choice.", "B"),
        ("C. This is a common answer in a longer explanation.", "C"),
    ],
)
def test_mmlu_generative_filter_extracts_answer_letters(response, expected):
    config_path = (
        Path(__file__).parent.parent
        / "lm_eval/tasks/mmlu/generative/_default_template_yaml"
    )
    config = yaml.safe_load(config_path.read_text())
    filter_config = config["filter_list"][0]["filter"][0]
    filter_args = {
        key: value for key, value in filter_config.items() if key != "function"
    }

    filt = get_filter(filter_config["function"])(**filter_args)

    assert filt.apply([[response]], [{"choices": ["one", "two", "three", "four"]}]) == [
        [expected]
    ]


def test_format_span_normalizes_label_only():
    # Labels are normalized, but entity text containing label-words as
    # substrings (e.g. "Company", "Country", "George") must be left intact.
    filt = SPANFilter()
    resps = [["ORGANIZATION: Shell Company $ LOCATION: Country Club $ PERSON: George"]]

    assert filt.apply(resps, [{}]) == [
        ["org: shell company $ loc: country club $ per: george"]
    ]


def test_multi_choice_regex_prefix_choice_does_not_shadow_longer_choice():
    # When one choice's text is a prefix of another, naming the longer choice in the
    # response must map to the longer choice's letter. Regression: the fallback regex
    # joined choices in list order, and leftmost-alternation let the shorter prefix
    # ("Guilty") shadow "Guilty of Romance", returning (A) instead of (B).
    filt = MultiChoiceRegexFilter(
        regex_pattern=r"()()",
        ignore_case=True,
        ignore_punctuation=True,
    )

    resps = [["the answer is Guilty of Romance"]]
    docs = [{"choices": ["Guilty", "Guilty of Romance"]}]

    assert filt.apply(resps, docs) == [["(B)"]]


def test_multi_choice_regex_prefix_fix_holds_under_task_config():
    # Every task that uses this filter passes group_select=-1 and a "(\\([A-Z]\\))"
    # pattern, not the defaults; the shorter choice named alone must still win.
    filt = MultiChoiceRegexFilter(
        regex_pattern=r"(\([A-Z]\))",
        group_select=-1,
        ignore_case=True,
        ignore_punctuation=True,
    )
    docs = [{"choices": ["Guilty", "Guilty of Romance"]}]

    assert filt.apply([["the answer is Guilty of Romance"]], docs) == [["(B)"]]
    assert filt.apply([["the answer is Guilty"]], docs) == [["(A)"]]


@pytest.mark.parametrize("variant", ["zeroshot", "cot_zeroshot"])
def test_bbh_multi_choice_regex_prefix_choice_does_not_shadow_longer_choice(variant):
    # bbh keeps its own copy of MultiChoiceRegexFilter, wired via
    # `!function utils.MultiChoiceRegexFilter`, so it needs the same longest-first
    # ordering. Mirrors the bbh_zeroshot_movie_recommendation filter config.
    path = Path(__file__).parent.parent / f"lm_eval/tasks/bbh/{variant}/utils.py"
    spec = importlib.util.spec_from_file_location(f"bbh_{variant}_utils", path)
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)

    filt = utils.MultiChoiceRegexFilter(
        regex_pattern=r"(\([A-Z]\))",
        group_select=0,
        ignore_case=True,
        ignore_punctuation=True,
    )
    docs = [
        {
            "input": "Find a movie similar to Batman Begins:\nOptions:\n"
            "(A) Batman\n(B) Batman Returns\n(C) Alien\n(D) Titanic"
        }
    ]

    assert filt.apply([["The answer is Batman Returns"]], docs) == [["(B)"]]
    assert filt.apply([["The answer is Batman"]], docs) == [["(A)"]]
