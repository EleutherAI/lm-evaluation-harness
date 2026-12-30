from unittest import mock

import pytest

from lm_eval.api.metrics import (
    _bootstrap_internal_no_mp,
    boundary_ci,
    exact_match_hf_evaluate,
    mean,
    mean_stderr,
    wilson_score_interval,
)
from lm_eval.api.task import ConfigurableTask
from lm_eval.config.task import TaskConfig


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
    aggregation function, not silently fall back to mean().
    """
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
    """Chrf aggregation should use word_order=0 (plain ChrF, not ChrF++)."""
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
    predictions, references = zip(*pairs, strict=True)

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


# Wilson 95% intervals at the degenerate boundary, contributed by @arrdel in #4090.
# Generated with statsmodels `proportion_confint(method="wilson")` and cross-checked
# against `scipy.stats.binomtest(...).proportion_ci(method="wilson")`, so these pin the
# implementation to two independent ones rather than to itself. Values are rounded to
# 1e-10, hence the 1e-9 tolerance below.
WILSON_BOUNDARY_CI95 = [
    (0, 10, (0.0, 0.2775327999)),
    (10, 10, (0.7224672001, 1.0)),
    (0, 25, (0.0, 0.1331922509)),
    (25, 25, (0.8668077491, 1.0)),
    (0, 50, (0.0, 0.0713475991)),
    (50, 50, (0.9286524009, 1.0)),
    (0, 100, (0.0, 0.0369934982)),
    (100, 100, (0.9630065018, 1.0)),
    (0, 200, (0.0, 0.0188453264)),
    (200, 200, (0.9811546736, 1.0)),
    (0, 500, (0.0, 0.0076243405)),
    (500, 500, (0.9923756595, 1.0)),
    (0, 1000, (0.0, 0.0038267585)),
    (1000, 1000, (0.9961732415, 1.0)),
    (0, 2000, (0.0, 0.0019170473)),
    (2000, 2000, (0.9980829527, 1.0)),
    (0, 5000, (0.0, 0.0007677019)),
    (5000, 5000, (0.9992322981, 1.0)),
]


class TestBoundaryInterval:
    """`mean_stderr` degenerates to 0.0 when every score sits on 0 or on 1.

    Regression coverage for the case where a null (or saturated) result is
    published as `0.0 +- 0.0000` at any sample size, hiding how much evidence
    backs it.
    """

    def test_wilson_interval_matches_closed_form_for_a_null_result(self):
        lower, upper = wilson_score_interval(successes=0, n=25)

        assert lower == 0.0
        assert upper == pytest.approx(0.13319, abs=1e-5)

    def test_wilson_interval_narrows_as_the_sample_grows(self):
        _, upper_small = wilson_score_interval(successes=0, n=25)
        _, upper_large = wilson_score_interval(successes=0, n=5000)

        assert upper_large < upper_small
        assert upper_large == pytest.approx(0.00077, abs=1e-5)

    def test_wilson_interval_rejects_an_empty_sample(self):
        with pytest.raises(ValueError):
            wilson_score_interval(successes=0, n=0)

    def test_boundary_ci_reports_an_interval_for_an_all_zero_vector(self):
        items = [0.0] * 25

        assert mean_stderr(items) == 0.0
        assert boundary_ci(items) == pytest.approx((0.0, 0.13319), abs=1e-5)

    def test_boundary_ci_reports_an_interval_for_an_all_one_vector(self):
        items = [1.0] * 25

        assert mean_stderr(items) == 0.0
        assert boundary_ci(items) == pytest.approx((0.86681, 1.0), abs=1e-5)

    def test_boundary_ci_ignores_a_vector_with_both_outcomes(self):
        assert boundary_ci([1.0, 0.0, 1.0, 0.0]) is None

    def test_boundary_ci_ignores_a_constant_vector_off_the_boundary(self):
        # Zero variance, but not a degenerate proportion: 0.5 carries no
        # binomial reading, so no interval is claimed for it.
        assert boundary_ci([0.5] * 25) is None

    def test_boundary_ci_ignores_non_numeric_items(self):
        # Metrics such as bleu aggregate (reference, prediction) pairs.
        assert boundary_ci([("ref", "pred"), ("ref", "pred")]) is None

    def test_boundary_ci_ignores_an_empty_vector(self):
        assert boundary_ci([]) is None

    def test_boundary_ci_handles_numpy_scalars(self):
        # Tasks return whatever their process_results produced; several compute with
        # numpy, and np.int64 / np.bool_ are not instances of int.
        import numpy as np

        assert boundary_ci([np.float64(0.0)] * 25) == pytest.approx(
            (0.0, 0.13319), abs=1e-5
        )
        assert boundary_ci([np.int64(0)] * 25) == pytest.approx(
            (0.0, 0.13319), abs=1e-5
        )
        assert boundary_ci([np.bool_(True)] * 25) == pytest.approx(
            (0.86681, 1.0), abs=1e-5
        )

    def test_boundary_ci_ignores_numeric_looking_strings(self):
        # float("0") would succeed; a string score is not a proportion.
        assert boundary_ci(["0"] * 25) is None

    @pytest.mark.parametrize(("successes", "n", "expected"), WILSON_BOUNDARY_CI95)
    def test_wilson_interval_matches_an_independent_implementation(
        self, successes, n, expected
    ):
        assert wilson_score_interval(successes, n) == pytest.approx(expected, abs=1e-9)

    @pytest.mark.parametrize(("successes", "n", "expected"), WILSON_BOUNDARY_CI95)
    def test_boundary_ci_matches_an_independent_implementation(
        self, successes, n, expected
    ):
        # The same table through the caller the aggregation path actually uses, so a
        # regression in how a score vector reaches the estimator is caught here too.
        items = [1.0 if successes else 0.0] * n

        assert mean_stderr(items) == 0.0
        assert boundary_ci(items) == pytest.approx(expected, abs=1e-9)

    @pytest.mark.parametrize("n", sorted({n for _, n, _ in WILSON_BOUNDARY_CI95}))
    def test_the_two_boundaries_mirror_about_one_half(self, n):
        # A one-sided table would not catch a sign or mirror error in the margin.
        _, null_upper = wilson_score_interval(successes=0, n=n)
        saturated_lower, saturated_upper = wilson_score_interval(successes=n, n=n)

        assert saturated_upper == 1.0
        assert saturated_lower == pytest.approx(1.0 - null_upper, abs=1e-12)
