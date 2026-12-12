import pytest

from lm_eval.tasks.lingoly.script import exact_match


@pytest.mark.parametrize(
    "response",
    [
        '{"1.a": "rain", "1.b": "sn',
        "{'1.a': 'rain', '1.b': 'sn",
        '{"1.a":"rain",\n"1.b":',
    ],
)
def test_truncated_response_scores_only_complete_answers(response):
    assert exact_match(['{"1.a": "rain", "1.b": "snow"}'], [response]) == [1.0, 0.0]


def test_truncated_response_does_not_match_a_suffix_of_another_key():
    assert exact_match(['{"a": "rain"}'], ['{"ba": "rain", "c":']) == [0.0]


def test_lingoly_scores_last_answer_when_stop_sequence_removes_brace():
    reference = '{"a": "rain", "b": "snow"}'
    response = '{"a": "fog", "b": "snow"'
    assert exact_match([reference], [response]) == [0.0, 1.0]
