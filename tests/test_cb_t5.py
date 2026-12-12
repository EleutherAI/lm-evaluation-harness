import pytest

from lm_eval.tasks.super_glue.cb.t5_utils import agg_mean_3class_f1, mean_3class_f1


LABELS = ["entailment", "contradiction", "neutral"]


@pytest.mark.parametrize("prediction", ["", "not sure"])
def test_cb_invalid_predictions_score_zero(prediction):
    items = [mean_3class_f1([prediction], [gold]) for gold in LABELS]
    assert agg_mean_3class_f1(items) == 0.0


def test_cb_invalid_prediction_only_counts_as_a_miss_for_its_gold_class():
    items = [mean_3class_f1([label], [label]) for label in LABELS]
    assert items == [(0, 0), (1, 1), (2, 2)]
    assert agg_mean_3class_f1(items) == 1.0

    items.append(mean_3class_f1(["unknown"], ["contradiction"]))
    # Contradiction has one true positive and one false negative. The other
    # classes still have perfect precision and recall.
    assert agg_mean_3class_f1(items) == pytest.approx((1 + 2 / 3 + 1) / 3)
