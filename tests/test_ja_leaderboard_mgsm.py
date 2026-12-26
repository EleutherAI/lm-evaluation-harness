import pytest

from lm_eval.tasks.japanese_leaderboard.ja_leaderboard_mgsm import (
    _INVALID_ANSWER,
    _extract_answer,
    process_results,
)


@pytest.mark.parametrize(
    ("completion", "expected"),
    [
        ("答えは42です。", 42),
        ("答えは42です.", 42),
        ("The answer is 42 (total).", 42),
        ("1,000円です.", 1000),
        ("答えは-15です.", -15),
        ("合計は42,500円, 以上.", 42500),
        ("42.0", 42),
        ("1,234.00", 1234),
        ("42.", 42),
        ("42.5", _INVALID_ANSWER),
        ("答えはありません.", _INVALID_ANSWER),
        ("", _INVALID_ANSWER),
    ],
)
def test_extract_answer(completion, expected):
    assert _extract_answer(completion) == expected


def test_process_results_with_trailing_period():
    doc = {"answer_number": 42}
    assert process_results(doc, ["答えは42です."]) == {"acc": True}
    assert process_results(doc, ["答えは41です."]) == {"acc": False}
