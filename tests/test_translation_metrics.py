import pytest
import sacrebleu

from lm_eval.api.metrics import bleu, chrf, chrfpp, ter


@pytest.mark.parametrize(
    ("metric", "perfect"),
    [(bleu, 100.0), (chrf, 100.0), (chrfpp, 100.0), (ter, 0.0)],
)
def test_corpus_metric_keeps_alternative_references(metric, perfect):
    """A singleton reference on one row must not erase other rows' alternatives."""
    items = [
        (
            ["The proposal was rejected", "The motion was formally passed"],
            "The motion was formally passed",
        ),
        (["Please send the signed documents"], "Please send the signed documents"),
    ]

    assert metric(items) == pytest.approx(perfect)
    assert metric(items[::-1]) == pytest.approx(perfect)


def test_ter_ignores_missing_references_without_duplicating_them():
    predictions = ["The motion passed", "One document arrived"]
    items = [
        (["The motion was formally passed", "The motion did not pass"], predictions[0]),
        ("One important new document arrived", predictions[1]),
    ]
    reference_streams = [
        ["The motion was formally passed", "One important new document arrived"],
        ["The motion did not pass", None],
    ]

    expected = sacrebleu.corpus_ter(predictions, reference_streams).score
    assert expected > 0
    assert ter(items) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("metric", "perfect"),
    [(bleu, 100.0), (chrf, 100.0), (chrfpp, 100.0), (ter, 0.0)],
)
def test_corpus_metric_preserves_single_string_references(metric, perfect):
    items = [
        ("The motion was formally passed", "The motion was formally passed"),
        ("Please send the signed documents", "Please send the signed documents"),
    ]

    assert metric(items) == pytest.approx(perfect)
