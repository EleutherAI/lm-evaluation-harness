import pytest

from lm_eval.tasks.xquad.utils import process_results_hi, process_results_qa


def xquad_doc(answer):
    # Same shape as a google/xquad row.
    return {"answers": {"text": [answer], "answer_start": [0]}}


@pytest.mark.parametrize(
    "gold, prediction",
    [
        ("1947", "1947।"),
        ("मुंबई", "मुंबई॥"),
        ("नई दिल्ली", "नई दिल्ली।"),
        ("नई दिल्ली", " नई दिल्ली "),
    ],
)
def test_xquad_hi_ignores_danda(gold, prediction):
    assert process_results_hi(xquad_doc(gold), [prediction]) == {
        "f1": 1.0,
        "exact_match": 1,
    }


def test_xquad_hi_still_penalises_wrong_answers():
    result = process_results_hi(xquad_doc("महात्मा गांधी"), ["नेहरू।"])
    assert result == {"f1": 0, "exact_match": 0}


def test_xquad_hi_partial_credit():
    result = process_results_hi(xquad_doc("महात्मा गांधी"), ["गांधी"])
    assert result["exact_match"] == 0
    assert 0 < result["f1"] < 1


def test_default_squad_scoring_unchanged_for_other_languages():
    assert process_results_qa(xquad_doc("Delhi"), ["Delhi."]) == {
        "f1": 1.0,
        "exact_match": 1,
    }
