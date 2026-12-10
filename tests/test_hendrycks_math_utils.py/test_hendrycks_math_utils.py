"""Tests for Hendrycks Math answer extraction (utils.py).

Regression tests for #2552: process_results only looked for inline $...$
delimiters, so a model answer written in display math, for example
"Thus the answer is \\[ \\boxed{42} \\]", was never extracted. The whole
response was compared with the gold answer and scored 0 even though the
model had the right answer.
"""

import pytest

from lm_eval.tasks.hendrycks_math.utils import _extract_answer, process_results


def _doc(solution):
    return {"solution": solution}


# ----------------------------------------------------------------------
# _extract_answer: inline $...$ behaviour is unchanged
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "prediction, expected",
    [
        ("$42$", "42"),
        ("The answer is $x = 5$.", "x = 5"),
        # Several $ pairs: span from the first to the last, as before.
        ("We have $a$ and $b = 3$", "a$ and $b = 3"),
        # One $ only: no pair, so the full string is kept.
        ("answer is $42 dollars", "answer is $42 dollars"),
    ],
)
def test_extract_answer_inline_math_unchanged(prediction, expected):
    assert _extract_answer(prediction) == expected


# ----------------------------------------------------------------------
# _extract_answer: display math \[...\] (#2552)
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "prediction, expected",
    [
        ("\\[42\\]", "42"),
        # The exact example from the issue.
        ("Thus the answer is \\[ \\boxed{42} \\]", "\\boxed{42}"),
        ("We get \\[ \\frac{1}{2} \\]", "\\frac{1}{2}"),
        # A newline inside the display block still matches.
        ("We get\n\\[ \\frac{1}{2} \\]", "\\frac{1}{2}"),
        # No delimiter at all: the full string is kept.
        ("42", "42"),
        ("", ""),
    ],
)
def test_extract_answer_display_math(prediction, expected):
    assert _extract_answer(prediction) == expected


def test_extract_answer_display_math_wins_over_inline():
    # Inline $...$ in the working, display math for the final answer:
    # the final answer is the one that should be scored.
    result = _extract_answer("So $x=1$ but the final answer is \\[ 2 \\]")
    assert result == "2"


def test_extract_answer_last_display_block_wins():
    # Two display blocks: the last one holds the final answer.
    result = _extract_answer("First \\[ 1 \\] and then \\[ 2 \\]")
    assert result == "2"


# ----------------------------------------------------------------------
# process_results: end to end scoring
# ----------------------------------------------------------------------


def test_process_results_inline_math_correct():
    assert process_results(_doc("... $\\boxed{42}$"), ["The answer is $42$."]) == {
        "exact_match": 1
    }


def test_process_results_display_math_correct():
    """Regression test for #2552: display math used to score 0."""
    assert process_results(
        _doc("... $\\boxed{42}$"), ["Thus the answer is \\[ \\boxed{42} \\]"]
    ) == {"exact_match": 1}


def test_process_results_display_math_fraction_correct():
    assert process_results(
        _doc("... $\\boxed{\\frac{1}{2}}$"), ["\\[ \\boxed{\\frac{1}{2}} \\]"]
    ) == {"exact_match": 1}


def test_process_results_inline_boxed_correct():
    # A boxed answer inside $...$ also failed before the fix, because
    # is_equiv("\\boxed{42}", "42") is False.
    assert process_results(
        _doc("... $\\boxed{42}$"), ["The answer is $\\boxed{42}$."]
    ) == {"exact_match": 1}


@pytest.mark.parametrize(
    "response",
    [
        "The answer is $7$.",
        "\\[ \\boxed{7} \\]",
        "Thus the answer is \\[ 7 \\]",
    ],
)
def test_process_results_wrong_answer_scores_zero(response):
    assert process_results(_doc("... $\\boxed{42}$"), [response]) == {
        "exact_match": 0
    }
