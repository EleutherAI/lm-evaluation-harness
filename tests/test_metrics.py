import unittest.mock as mock

import numpy as np
import pytest

from lm_eval.api.metrics import (
    _bootstrap_internal_no_mp,
    ece,
    exact_match_hf_evaluate,
    mean,
)
from lm_eval.api.registry import get_aggregation
from lm_eval.api.task import ConfigurableTask
from lm_eval.config.task import TaskConfig
from lm_eval.utils import softmax


class MockConfigurableTask(ConfigurableTask):
    """Mock task for testing metrics"""

    def __init__(self):
        # Create a minimal config
        config = {
            "task": "test_acc_mutual_info",
            "output_type": "multiple_choice",
            "metric_list": [{"metric": "acc"}, {"metric": "acc_mutual_info"}],
            "doc_to_choice": ["A", "B", "C"],
            "doc_to_target": 1,  # Correct answer is index 1 (choice "B")
            "target_delimiter": " ",
        }

        # Initialize with minimal setup
        self._config = TaskConfig(**config)
        self.OUTPUT_TYPE = "multiple_choice"

        # Set up required attributes
        self.multiple_input = 0
        self.multiple_target = 0

        # Set up metrics
        self._metric_fn_list = {"acc": None, "acc_mutual_info": None}
        self._metric_fn_kwargs = {"acc": {}, "acc_mutual_info": {}}
        self._aggregation_list = {}
        self._higher_is_better = {}

    def doc_to_choice(self, doc):
        return ["A", "B", "C"]

    def doc_to_target(self, doc):
        return 1  # Choice "B" is correct

    # Required abstract methods (minimal implementations)
    def has_training_docs(self):
        return False

    def has_validation_docs(self):
        return False

    def has_test_docs(self):
        return True

    def download(self, **kwargs):
        pass


def test_acc_mutual_info_slicing():
    """Test that acc_mutual_info correctly slices conditional and unconditional loglikelihoods"""

    task = MockConfigurableTask()

    # Simulate loglikelihood results for 3 choices
    # Format: [(loglikelihood, is_greedy), ...]
    # First 3 are conditional P(choice|context), next 3 are unconditional P(choice)

    # Combined results as they would come from the model
    # Order: conditional_1, conditional_2, conditional_3, unconditional_1, unconditional_2, unconditional_3
    # Conditional: [-2.0, -1.0, -3.0] - Choice B (index 1) has highest prob
    # Unconditional: [-2.5, -2.0, -2.5] - Choice B has higher unconditional prob too
    results = [
        (-2.0, False),
        (-1.0, True),
        (-3.0, False),  # Conditional
        (-2.5, False),
        (-2.0, False),
        (-2.5, False),
    ]  # Unconditional

    # Test the process_results method
    doc = {}  # Mock document
    result_dict = task.process_results(doc, results)

    # Verify that both acc and acc_mutual_info are calculated
    assert "acc" in result_dict
    assert "acc_mutual_info" in result_dict

    # Both should be 1.0 since choice B (index 1) is correct and has highest probability
    assert result_dict["acc"] == 1.0, f"Expected acc=1.0, got {result_dict['acc']}"
    assert result_dict["acc_mutual_info"] == 1.0, (
        f"Expected acc_mutual_info=1.0, got {result_dict['acc_mutual_info']}"
    )


def test_acc_mutual_info_different_predictions():
    """Test case where conditional and mutual info predictions differ"""

    task = MockConfigurableTask()

    # Mutual info calculation:
    # Conditional:   A=-1.0, B=-2.0, C=-3.0 (A wins conditionally)
    # Unconditional: A=-0.5, B=-2.0, C=-3.0 (A has much higher unconditional prob)
    # Mutual info = conditional - unconditional:
    # A: -1.0 - (-0.5) = -0.5
    # B: -2.0 - (-2.0) = 0.0    <- B wins with mutual info!
    # C: -3.0 - (-3.0) = 0.0

    results = [
        (-1.0, True),
        (-2.0, False),
        (-3.0, False),  # Conditional (A wins)
        (-0.5, False),
        (-2.0, False),
        (-3.0, False),
    ]  # Unconditional

    doc = {}
    result_dict = task.process_results(doc, results)

    # Regular acc should be 0.0 (A predicted, but B is correct)
    assert result_dict["acc"] == 0.0, f"Expected acc=0.0, got {result_dict['acc']}"

    # Mutual info should be 1.0 (B predicted with mutual info, and B is correct)
    assert result_dict["acc_mutual_info"] == 1.0, (
        f"Expected acc_mutual_info=1.0, got {result_dict['acc_mutual_info']}"
    )


def test_acc_mutual_info_without_metric():
    """Test that normal behavior works when acc_mutual_info is not in metric list"""

    # Create task without acc_mutual_info
    config = {
        "task": "test_normal",
        "output_type": "multiple_choice",
        "metric_list": [{"metric": "acc"}],  # Only acc, no acc_mutual_info
        "doc_to_choice": ["A", "B", "C"],
        "doc_to_target": 1,
        "target_delimiter": " ",
    }

    task = MockConfigurableTask()
    task._config = TaskConfig(**config)
    task._metric_fn_list = {"acc": None}  # Only acc

    # Only conditional loglikelihoods (no unconditional since acc_mutual_info not requested)
    results = [(-2.0, False), (-1.0, True), (-3.0, False)]  # 3 choices, B wins

    doc = {}
    result_dict = task.process_results(doc, results)

    # Should only have acc, not acc_mutual_info
    assert "acc" in result_dict
    assert "acc_mutual_info" not in result_dict
    assert result_dict["acc"] == 1.0


# Items are (gold, probability vector) pairs, as fed to the aggregation by
# Task.process_results for multiple choice tasks.
ECE_ITEMS = [
    (0, [0.9, 0.05, 0.05]),  # conf 0.9, pred 0, correct
    (1, [0.9, 0.05, 0.05]),  # conf 0.9, pred 0, incorrect
    (2, [0.1, 0.2, 0.7]),  # conf 0.7, pred 2, correct
    (0, [0.4, 0.35, 0.25]),  # conf 0.4, pred 0, correct
]


def test_ece_hand_computed():
    """ECE over ECE_ITEMS with the default 10 bins of equal width, by hand:

    - bin [0.9, 1.0]: items 1-2, acc 1/2, mean conf 0.9
      -> (2/4) * |0.5 - 0.9| = 0.2
    - bin [0.7, 0.8): item 3, acc 1, conf 0.7 -> (1/4) * 0.3 = 0.075
    - bin [0.4, 0.5): item 4, acc 1, conf 0.4 -> (1/4) * 0.6 = 0.15
    ECE = 0.2 + 0.075 + 0.15 = 0.425

    """
    assert ece(ECE_ITEMS) == pytest.approx(0.425)


def test_ece_configurable_bins():
    """Same items with n_bins=2, by hand:

    - bin [0.5, 1.0]: items 1-3, acc 2/3, mean conf 2.5/3
      -> (3/4) * |2/3 - 5/6| = (3/4) * (1/6) = 0.125
    - bin [0.0, 0.5): item 4, acc 1, conf 0.4 -> (1/4) * 0.6 = 0.15
    ECE = 0.125 + 0.15 = 0.275

    """
    assert ece(ECE_ITEMS, n_bins=2) == pytest.approx(0.275)


@pytest.mark.parametrize("n_bins", [0, -1])
def test_ece_nonpositive_bins_rejected(n_bins):
    # A nonpositive bin count has no bins to average over; it must raise
    # rather than silently return a perfect looking 0.0.
    with pytest.raises(ValueError, match="n_bins must be positive"):
        ece([(0, [0.8, 0.2])], n_bins=n_bins)


def test_ece_nonpositive_bins_rejected_with_no_items():
    # The bin count check runs before the empty items return, so an
    # invalid bin count raises even when there is nothing to score.
    with pytest.raises(ValueError, match="n_bins must be positive"):
        ece([], n_bins=0)


def test_ece_nonfinite_probabilities_excluded():
    # Softmax over choice scores that are all negative infinity gives
    # NaN probabilities, with no predicted class or confidence. The
    # row is excluded, exactly as an invalid gold row is: alone it
    # returns NaN rather than a perfect looking 0.0, and beside a
    # valid row it changes nothing.
    nan_row = (0, [float("nan"), float("nan")])
    assert np.isnan(ece([nan_row]))
    assert ece([(0, [0.8, 0.2]), nan_row]) == pytest.approx(0.2)
    # Any nonfinite entry excludes the row, not only an all NaN one.
    assert np.isnan(ece([(0, [float("inf"), 0.0])]))
    assert np.isnan(ece([(0, [0.8, float("nan")])]))
    assert np.isnan(ece([(0, [])]))
    assert np.isnan(ece([(0, [0.8, -float("inf")])]))
    # The all negative infinity scores reach ece as NaN probabilities.
    assert np.isnan(ece([(0, softmax([-float("inf"), -float("inf")]))]))


def test_ece_one_finite_score_beside_negative_infinity():
    # A row with one finite choice score and one at negative infinity
    # has softmax probabilities [1.0, 0.0], which are finite and stay
    # in the aggregation: prediction 0 at confidence 1.0, correct, so
    # ECE is 0.0 for a real reason.
    assert ece([(0, [1.0, 0.0])]) == pytest.approx(0.0)
    assert ece([(0, softmax([0.0, -float("inf")]))]) == pytest.approx(0.0)
    items = [(0, [0.8, 0.2]), (0, [1.0, 0.0])]
    assert ece(items) == pytest.approx(0.1)


def test_ece_perfect_calibration():
    # Two items at confidence 0.5, one correct and one incorrect:
    # bin accuracy (0.5) equals bin mean confidence (0.5), so ECE is 0.
    items = [(0, [0.5, 0.5]), (1, [0.5, 0.5])]
    assert ece(items) == pytest.approx(0.0)


def test_ece_single_choice():
    # A single choice item has confidence 1.0 and is trivially correct,
    # so its bin gap is |1 - 1| = 0.
    assert ece([(0, [1.0])]) == pytest.approx(0.0)


def test_ece_invalid_gold_excluded():
    # Gold -100 is the out of range sentinel from process_results; the
    # item is excluded, leaving one item with acc 1 at conf 0.9.
    items = [(-100, [0.9, 0.1]), (0, [0.9, 0.1])]
    assert ece(items) == pytest.approx(0.1)
    # No valid items at all -> NaN, not a fabricated 0.
    assert np.isnan(ece([(-100, [0.9, 0.1])]))
    assert np.isnan(ece([]))


def test_ece_multiple_gold():
    # Predicted class 2 is among the acceptable golds {0, 2}: correct,
    # at confidence 0.7, so ECE = |1 - 0.7| = 0.3.
    assert ece([([0, 2], [0.1, 0.2, 0.7])]) == pytest.approx(0.3)


def test_ece_list_gold_without_valid_index_excluded():
    # A list gold holding no valid class index is excluded, exactly as
    # a scalar gold outside the classes is: alone it returns NaN, and
    # beside a valid item it changes nothing.
    assert np.isnan(ece([([-100], [0.9, 0.1])]))
    assert np.isnan(ece([([-100, -100], [0.8, 0.1, 0.1])]))
    assert np.isnan(ece([([], [0.7, 0.2, 0.1])]))
    assert np.isnan(ece([([-1], [0.1, 0.2, 0.7])]))
    assert np.isnan(ece([([-1, 2.5], [0.1, 0.2, 0.7])]))
    items = [([-100], [0.9, 0.1]), (0, [0.9, 0.1])]
    assert ece(items) == pytest.approx(0.1)


def test_ece_list_gold_invalid_elements_disregarded():
    # Invalid elements of a list gold are disregarded and the valid
    # elements decide correctness. Prediction 1 is not among the valid
    # golds {0} at confidence 0.66, so ECE is 0.66; prediction 2 is
    # among the valid golds {2} at confidence 0.7, so ECE is 0.3.
    assert ece([([0, -100], [0.2, 0.66, 0.14])]) == pytest.approx(0.66)
    assert ece([([2, -5], [0.1, 0.2, 0.7])]) == pytest.approx(0.3)


def test_ece_process_results_list_gold_sentinel():
    """Items emitted by process_results for list targets whose elements
    fall outside the choices carry the -100 sentinel inside the gold
    list; the aggregation excludes a list holding no valid index and
    judges a mixed list by its valid elements alone.
    """

    class ListTargetTask(MockConfigurableTask):
        def __init__(self, target):
            super().__init__()
            self._config = TaskConfig(
                task="test_ece_list_sentinel",
                output_type="multiple_choice",
                metric_list=[{"metric": "acc"}],
                doc_to_choice=["A", "B"],
                doc_to_target=0,
                target_delimiter=" ",
            )
            self._metric_fn_list = {"acc": None, "ece": None}
            self.multiple_target = 1
            self._target = target

        def doc_to_choice(self, doc):
            return ["A", "B"]

        def doc_to_target(self, doc):
            return self._target

    # Softmax of these loglikelihoods is [0.9, 0.1]: prediction 0 at
    # confidence 0.9.
    results = [(np.log(0.9), True), (np.log(0.1), False)]

    # Target [5] lies outside the two choices, so process_results
    # emits gold [-100]; alone, the aggregation returns NaN.
    emitted = ListTargetTask([5]).process_results({}, results)["ece"]
    assert emitted[0] == [-100]
    assert np.isnan(get_aggregation("ece")([emitted]))

    # Target [0, 5] emits gold [0, -100]; the valid element decides,
    # the prediction is correct at confidence 0.9, and ECE is 0.1.
    emitted = ListTargetTask([0, 5]).process_results({}, results)["ece"]
    assert emitted[0] == [0, -100]
    assert get_aggregation("ece")([emitted]) == pytest.approx(0.1)


def test_ece_mixed_choice_counts():
    """Rows with different numbers of choices share one aggregation.

    - two choice row: conf 0.8, pred 0, correct, gap 0.2 in bin [0.8, 0.9)
    - four choice row: conf 0.6, pred 2, gold 1, gap 0.6 in bin [0.6, 0.7)
    Each bin holds one of two items, so ECE is (0.2 + 0.6) / 2 = 0.4.
    Stacking the vectors into one array would raise here instead.
    """
    items = [(0, [0.8, 0.2]), (1, [0.1, 0.2, 0.6, 0.1])]
    assert get_aggregation("ece")(items) == pytest.approx(0.4)


def test_ece_registered_aggregation_matches():
    # The registered "ece" aggregation is the function tested above.
    assert get_aggregation("ece")(ECE_ITEMS) == pytest.approx(0.425)


def test_ece_process_results_wiring():
    """A multiple choice task requesting `ece` receives (gold, prob_norm)
    from process_results, where prob_norm is the softmax over the raw
    loglikelihoods for each choice, and the aggregation consumes it.
    """

    task = MockConfigurableTask()
    task._config = TaskConfig(
        task="test_ece",
        output_type="multiple_choice",
        metric_list=[{"metric": "acc"}, {"metric": "ece"}],
        doc_to_choice=["A", "B", "C"],
        doc_to_target=1,
        target_delimiter=" ",
    )
    task._metric_fn_list = {"acc": None, "ece": None}

    # Choice B (index 1, the gold) has the highest loglikelihood.
    results = [(-2.0, False), (-1.0, True), (-3.0, False)]
    result_dict = task.process_results({}, results)

    assert "ece" in result_dict
    gold, prob_norm = result_dict["ece"]
    assert gold == 1
    expected_probs = np.exp([-2.0, -1.0, -3.0])
    expected_probs = expected_probs / expected_probs.sum()
    assert np.allclose(prob_norm, expected_probs)

    # Single item: correct (argmax is the gold) at confidence
    # max(prob_norm) ~= 0.6652, so ECE = 1 - 0.6652 ~= 0.3348.
    value = get_aggregation("ece")([result_dict["ece"]])
    assert value == pytest.approx(1.0 - expected_probs.max())


def test_bootstrap_internal_no_mp():
    """Test basic functionality of _bootstrap_internal_no_mp"""

    data = [1, 2, 3, 4, 5]

    # Mock tqdm to avoid progress bar output during testing
    with mock.patch("tqdm.tqdm") as mock_tqdm:
        mock_tqdm.return_value = range(1)  # Single chunk

        # Mock print to avoid output during testing
        with mock.patch("builtins.print"):
            result = _bootstrap_internal_no_mp(mean, data, 100)

    # Should return 100 bootstrap replicates
    assert len(result) == 100

    # All results should be numbers (means)
    assert all(isinstance(x, (int, float)) for x in result)

    # Bootstrap means should be close to original mean
    bootstrap_mean = mean(result)
    original_mean = mean(data)
    assert abs(bootstrap_mean - original_mean) < 0.5  # Should be reasonably close


def test_dict_metric_uses_custom_aggregation():
    """Regression test for #3314: dict-valued metrics must use the custom
    aggregation function, not silently fall back to mean()."""
    from collections import defaultdict

    from lm_eval.evaluator_utils import _compute_task_aggregations

    def pass_at_k(references, predictions):
        return {"pass@1": 1.0, "pass@3": 0.5}

    def custom_sum(arr):
        return sum(arr)

    task = MockConfigurableTask()
    task.OUTPUT_TYPE = "generate_until"
    task.multiple_target = 0
    task._metric_fn_list = {"pass_at_k": pass_at_k}
    task._metric_fn_kwargs = {"pass_at_k": {}}
    task._aggregation_list = {"pass_at_k": custom_sum}
    task._higher_is_better = {"pass_at_k": True}

    # Simulate evaluating 3 docs
    raw_metrics = defaultdict(list)
    for _ in range(3):
        result_dict = task.process_results({"target": "hello"}, ["hello"])
        for key, value in result_dict.items():
            raw_metrics[(key, "none")].append(value)

    agg_metrics, _ = _compute_task_aggregations(task, raw_metrics, bootstrap_iters=0)

    # If fix works: sum([1.0, 1.0, 1.0]) = 3.0; if broken (mean fallback): 1.0
    assert agg_metrics["pass@1,none"] == 3.0
    # sum([0.5, 0.5, 0.5]) = 1.5; if broken: 0.5
    assert agg_metrics["pass@3,none"] == 1.5


def test_chrf_uses_zero_word_order():
    """chrf aggregation should use word_order=0 (plain ChrF, not ChrF++)."""
    import sacrebleu as sb

    from lm_eval.api.metrics import chrf

    items = [("the cat sat on the mat", "the dog ran across the floor")]
    result = chrf(items)
    refs, preds = [["the cat sat on the mat"]], ["the dog ran across the floor"]
    expected = sb.corpus_chrf(preds, refs, word_order=0).score
    assert abs(result - expected) < 1e-6


def test_chrfpp_uses_word_order_two():
    """chrf++ aggregation should use word_order=2, producing a different score than chrf."""
    import sacrebleu as sb

    from lm_eval.api.metrics import chrf, chrfpp

    items = [("the cat sat on the mat", "the dog ran across the floor")]
    chrf_score = chrf(items)
    chrfpp_score = chrfpp(items)

    refs, preds = [["the cat sat on the mat"]], ["the dog ran across the floor"]
    expected_chrfpp = sb.corpus_chrf(preds, refs, word_order=2).score
    assert abs(chrfpp_score - expected_chrfpp) < 1e-6
    assert chrf_score != chrfpp_score, (
        "chrf and chrf++ should differ when word n-grams affect the score"
    )


def test_brier_score_uniform_choice_counts():
    """brier_score over docs that all have the same number of choices."""
    from lm_eval.api.metrics import brier_score

    items = [(0, [0.5, 0.5]), (1, [0.25, 0.75])]
    # doc 1: (0.5-1)^2 + 0.5^2 = 0.5; doc 2: 0.25^2 + (0.75-1)^2 = 0.125
    assert abs(brier_score(items) - 0.3125) < 1e-9


def test_brier_score_ragged_choice_counts():
    """brier_score must not crash when docs have different numbers of choices
    (e.g. ARC mixes 3-, 4- and 5-option questions).
    """
    from lm_eval.api.metrics import brier_score

    items = [(0, [0.7, 0.2, 0.1]), (1, [0.1, 0.6, 0.2, 0.1])]
    # doc 1: (0.7-1)^2 + 0.2^2 + 0.1^2 = 0.14
    # doc 2: 0.1^2 + (0.6-1)^2 + 0.2^2 + 0.1^2 = 0.22
    assert abs(brier_score(items) - 0.18) < 1e-9


def test_chrfpp_perfect_match():
    """chrf++ should return 100.0 for identical hypothesis and reference."""
    from lm_eval.api.metrics import chrfpp

    items = [("the cat sat on the mat", "the cat sat on the mat")]
    assert chrfpp(items) == 100.0


if __name__ == "__main__":
    test_acc_mutual_info_slicing()
    test_acc_mutual_info_different_predictions()
    test_acc_mutual_info_without_metric()
    test_bootstrap_internal_no_mp()
    test_dict_metric_uses_custom_aggregation()
    print("All tests passed!")


@pytest.mark.parametrize(
    "prediction, reference",
    [
        ("O’Neill", "O'Neill"),  # right single quotation mark
        ("“Hamlet”", '"Hamlet"'),  # curly double quotes
        ("1914–1918", "1914-1918"),  # en dash
        ("well—known", "well-known"),  # em dash
        ("北京。", "北京"),  # CJK full stop
        ("¿Qué?", "Qué"),  # inverted question mark
        ("«Paris»", "Paris"),  # guillemets
    ],
)
def test_exact_match_ignore_punctuation_unicode(prediction, reference):
    result = exact_match_hf_evaluate(
        predictions=[prediction],
        references=[reference],
        ignore_punctuation=True,
    )

    assert result["exact_match"] == 1.0


def test_exact_match_ignore_punctuation_keeps_ascii_behaviour():
    # ASCII symbols in string.punctuation (e.g. "$", "+") are still removed,
    # while letters, accents and digits are kept.
    result = exact_match_hf_evaluate(
        predictions=["$5+", "été", "a1"],
        references=["5", "ete", "a"],
        ignore_punctuation=True,
    )

    assert result["exact_match"] == pytest.approx(1 / 3)


def test_exact_match_unicode_punctuation_kept_without_flag():
    result = exact_match_hf_evaluate(
        predictions=["O’Neill"], references=["O'Neill"], ignore_punctuation=False
    )

    assert result["exact_match"] == 0.0


def test_exact_match_ignore_punctuation_numeric_separators_are_opt_in():
    # ignore_punctuation drops decimal points and thousands separators, so
    # "1.5" and "15" collide. That already holds for ASCII; the full-width
    # forms now behave the same way. Without the flag they stay distinct, so
    # numeric-answer tasks should leave ignore_punctuation off.
    pairs = [("１．５", "１５"), ("1.5", "15"), ("1，000", "1000")]
    predictions, references = zip(*pairs)

    kept = exact_match_hf_evaluate(
        predictions=list(predictions),
        references=list(references),
        ignore_punctuation=False,
    )
    ignored = exact_match_hf_evaluate(
        predictions=list(predictions),
        references=list(references),
        ignore_punctuation=True,
    )

    assert kept["exact_match"] == 0.0
    assert ignored["exact_match"] == 1.0
