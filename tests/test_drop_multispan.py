import pytest

from lm_eval.tasks.drop import utils


def _doc(*answers):
    """A doc in the shape `drop.utils.process_docs` produces: a list of tuples."""
    return {"answers": [tuple(a) for a in answers]}


@pytest.mark.parametrize(
    "prediction",
    [
        "Italian, Guyanese",
        "Italian,Guyanese",
        "Italian and Guyanese",
        "Italian, and Guyanese",
        "Italian; Guyanese",
        "Italian\nGuyanese",
    ],
)
def test_multispan_gold_matches_listed_prediction(prediction):
    out = utils.process_results(_doc(["Italian", "Guyanese"]), [prediction])
    assert out == {"em": 1.0, "f1": 1.0}


def test_multispan_gold_spans_must_all_be_present():
    doc = _doc(["Italian", "Guyanese"])
    assert utils.process_results(doc, ["Italian"])["em"] == 0.0
    assert utils.process_results(doc, ["Italian, German"])["em"] == 0.0
    assert utils.process_results(doc, ["Italian, German"])["f1"] == 0.5


def test_multispan_three_spans():
    doc = _doc(["Tom", "Dick", "Harry"])
    assert utils.process_results(doc, ["Tom, Dick, and Harry"])["em"] == 1.0
    assert utils.process_results(doc, ["Tom, Dick"])["em"] == 0.0


def test_any_validated_answer_can_match():
    doc = _doc(["Italian", "Guyanese"], ["Italian"])
    assert utils.process_results(doc, ["Italian"])["em"] == 1.0
    assert utils.process_results(doc, ["Italian, Guyanese"])["em"] == 1.0


def test_single_span_scoring_is_unchanged():
    # Splitting only applies to multi-span golds, so a single-span gold keeps
    # being compared with the whole generated string, commas and all.
    doc = _doc(["Washington, D.C."])
    assert utils.process_results(doc, ["Washington, D.C."])["em"] == 1.0
    assert utils.process_results(doc, ["Washington"])["em"] == 0.0
    doc = _doc(["Tom and Jerry"])
    assert utils.process_results(doc, ["Tom and Jerry"])["em"] == 1.0


def test_thousands_separator_is_not_a_list_separator():
    doc = _doc(["1,000", "2,500"])
    assert utils.process_results(doc, ["1,000, 2,500"])["em"] == 1.0
    assert utils.process_results(doc, ["1,000 and 2,500"])["em"] == 1.0


def test_split_helper_leaves_non_multispan_inputs_alone():
    assert utils._split_prediction_spans(["a, b"], ("a",)) == ["a, b"]
    assert utils._split_prediction_spans(["a, b"], ("a", "b")) == ["a", "b"]
    assert utils._split_prediction_spans([""], ("a", "b")) == [""]
