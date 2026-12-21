import pytest

from lm_eval.tasks.infinitebench.utils import (
    process_results_choice,
    process_results_code_debug,
)


CHOICE_DOC = {
    "answer": ["opt two"],
    "options": ["opt one", "opt two", "opt three", "opt four"],
}
DEBUG_DOC = {"answer": ["baz"], "options": ["foo", "baz", "qux", "quux"]}


@pytest.mark.parametrize(
    "pred, expected",
    [
        ("B", 1.0),
        ("C", 0.0),
        # The last standalone letter is wrong, but the official scorer falls
        # through and accepts the leading "B".
        ("B. Option A is wrong because it ignores the ending.", 1.0),
        ("The answer is: B, not A", 1.0),
        ("The answer is: C, not A", 0.0),
        ("", 0.0),
    ],
)
def test_choice_matches_official(pred, expected):
    assert process_results_choice(CHOICE_DOC, [pred])["score"] == expected


@pytest.mark.parametrize(
    "pred, expected",
    [
        ("B", 1.0),
        ("A", 0.0),
        # Last standalone letter is A (wrong); the official scorer falls
        # through and accepts the leading function name.
        ("baz has the bug, not A", 1.0),
        ("The answer is: baz, not option A", 1.0),
        ("The answer is: qux, not option A", 0.0),
    ],
)
def test_code_debug_matches_official(pred, expected):
    assert process_results_code_debug(DEBUG_DOC, [pred])["score"] == expected
