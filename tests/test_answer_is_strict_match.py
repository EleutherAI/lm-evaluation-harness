"""The "answer is" strict-match regexes must not eat the last character of the answer.

These tasks used ``(?<=The answer is )(.*)(?=.)``: the ``(?=.)`` lookahead was meant to
drop a trailing period, but when the answer is not followed by another character on
the same line it backtracks one character instead, so ``(A)`` became ``(A``, ``24``
became ``2`` and ``Yes`` became ``Ye``.
"""

from pathlib import Path

import pytest

from lm_eval.filters.extraction import RegexFilter
from lm_eval.tasks._yaml_loader import load_yaml


TASKS_DIR = Path(__file__).parents[1] / "lm_eval" / "tasks"
CONFIGS = sorted(
    [
        *(TASKS_DIR / "bbh" / "cot_zeroshot").glob("[!_]*.yaml"),
        TASKS_DIR / "gpqa" / "cot_zeroshot" / "_gpqa_cot_zeroshot_yaml",
        TASKS_DIR / "gpqa" / "cot_n_shot" / "_gpqa_cot_n_shot_yaml",
        TASKS_DIR / "gpqa" / "generative" / "_gpqa_generative_n_shot_yaml",
        TASKS_DIR
        / "mmlu"
        / "flan_cot_zeroshot"
        / "_mmlu_flan_cot_zeroshot_template_yaml",
    ]
)


def strict_match_filter(path: Path) -> RegexFilter:
    config = load_yaml(path, resolve_func=False, recursive=False)
    pipeline = next(f for f in config["filter_list"] if f["name"] == "strict-match")
    regex = next(step for step in pipeline["filter"] if step["function"] == "regex")
    return RegexFilter(regex_pattern=regex["regex_pattern"])


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("Let's think. The answer is (A).", "(A)"),
        ("Let's think. The answer is (A)", "(A)"),
        ("Let's think. The answer is (A)\n\n", "(A)"),
        ("Let's think.\nThe answer is (B).\nThat is all.", "(B)"),
        ("Step 1: 3 + 21. The answer is 24", "24"),
        ("The answer is Yes", "Yes"),
        ("The answer is valid.\n", "valid"),
        # a cue with nothing after it on its line must not match an empty answer
        ("The answer is \nThe answer is (B).", "(B)"),
        ("The answer is .\nThe answer is (C)", "(C)"),
    ],
)
def test_strict_match_keeps_the_whole_answer(path, response, expected):
    [[filtered]] = strict_match_filter(path).apply([[response]], [{}])
    assert filtered == expected
