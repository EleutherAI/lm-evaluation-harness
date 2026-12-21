import unittest.mock as mock

import pytest

from lm_eval.api.metrics import (
    _bootstrap_internal_no_mp,
    exact_match_hf_evaluate,
    mean,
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


def test_f1_score_degenerate_and_empty_return_nan():
    """Return NaN from f1_score when the positive class is absent in golds and preds or items is empty."""
    import math

    from lm_eval.api.metrics import f1_score

    assert math.isnan(f1_score([(0, 0), (0, 0), (0, 0)]))
    assert math.isnan(f1_score([(False, False), (False, False)]))
    assert math.isnan(f1_score([]))
    assert math.isnan(f1_score(iter([])))


def test_f1_score_non_degenerate_preserved():
    """Preserve 0.0 and valid f1_score values when positive labels or predictions exist."""
    import pytest

    from lm_eval.api.metrics import f1_score

    assert f1_score([(1, 0), (1, 0)]) == 0.0
    assert f1_score([(0, 1), (0, 1)]) == 0.0
    assert f1_score([(1, 1), (1, 1)]) == 1.0
    assert f1_score([(0, 0), (1, 1), (1, 0), (0, 1)]) == pytest.approx(0.5)


def test_matthews_corrcoef_degenerate_and_empty_return_nan():
    """Return NaN from matthews_corrcoef when gold labels are unanimous or items is empty."""
    import math

    from lm_eval.api.metrics import matthews_corrcoef

    assert math.isnan(matthews_corrcoef([(0, 0), (0, 0), (0, 0)]))
    assert math.isnan(matthews_corrcoef([(1, 1), (1, 1), (1, 1)]))
    assert math.isnan(matthews_corrcoef([(0, 0), (0, 1), (0, 0)]))
    assert math.isnan(matthews_corrcoef([]))
    assert math.isnan(matthews_corrcoef(iter([])))


def test_matthews_corrcoef_non_degenerate_preserved():
    """Keep 0.0 for constant predictions on non-degenerate golds and exact matthews_corrcoef scores otherwise."""
    import pytest

    from lm_eval.api.metrics import matthews_corrcoef

    assert matthews_corrcoef([(0, 0), (1, 0), (0, 0), (1, 0)]) == 0.0
    assert matthews_corrcoef([(0, 0), (1, 1), (0, 0), (1, 1)]) == pytest.approx(1.0)
    assert matthews_corrcoef([(0, 1), (1, 0), (0, 1), (1, 0)]) == pytest.approx(-1.0)


def test_bootstrap_stderr_handles_degenerate_and_partial_nan(monkeypatch):
    """Return NaN when all bootstrap replicates are undefined and ignore occasional undefined resamples."""
    import math

    from lm_eval.api.metrics import bootstrap_stderr, f1_score, matthews_corrcoef

    monkeypatch.setenv("DISABLE_MULTIPROC", "1")

    degenerate = [(0, 0), (0, 0), (0, 0)]
    assert math.isnan(bootstrap_stderr(f1_score, degenerate, iters=50))
    assert math.isnan(bootstrap_stderr(matthews_corrcoef, degenerate, iters=50))

    # Small imbalanced slice where some bootstrap draws omit the minority class
    imbalanced = [(0, 0)] * 8 + [(1, 1), (1, 0)]
    f1_se = bootstrap_stderr(f1_score, imbalanced, iters=200)
    mcc_se = bootstrap_stderr(matthews_corrcoef, imbalanced, iters=200)
    assert math.isfinite(f1_se) and f1_se > 0.0
    assert math.isfinite(mcc_se) and mcc_se > 0.0


def test_f1_score_sklearn_lt_1_3_fallback(monkeypatch):
    """Exercise cached sklearn < 1.3 fallback and re-raise unrelated ValueErrors."""
    import math

    import pytest
    import sklearn.metrics

    from lm_eval.api import metrics

    real_f1 = sklearn.metrics.f1_score
    nan_attempts = 0

    def legacy_f1(y_true, y_pred, *, zero_division="warn", **kwargs):
        nonlocal nan_attempts
        if isinstance(zero_division, float) and math.isnan(zero_division):
            nan_attempts += 1
            raise ValueError(
                "The 'zero_division' parameter of f1_score must be a str among {'warn'} or an int in {0, 1}."
            )
        return real_f1(y_true, y_pred, zero_division=zero_division, **kwargs)

    monkeypatch.setattr(metrics, "_SKLEARN_SUPPORTS_NAN_ZERO_DIVISION", None)
    monkeypatch.setattr(sklearn.metrics, "f1_score", legacy_f1)

    assert math.isnan(metrics.f1_score([(0, 0), (0, 0)]))
    assert metrics.f1_score([(1, 0), (1, 0)]) == 0.0
    assert nan_attempts == 1
    assert metrics._SKLEARN_SUPPORTS_NAN_ZERO_DIVISION is False
    with pytest.raises(ValueError, match="pos_label=1"):
        metrics.f1_score([("a", "a"), ("b", "b")])

    # Unrelated ValueErrors must propagate without poisoning the cache.
    def raise_invalid_label(*args, **kwargs):
        raise ValueError("pos_label=1 is not a valid label")

    monkeypatch.setattr(metrics, "_SKLEARN_SUPPORTS_NAN_ZERO_DIVISION", None)
    monkeypatch.setattr(sklearn.metrics, "f1_score", raise_invalid_label)
    with pytest.raises(ValueError, match="pos_label=1"):
        metrics.f1_score([("a", "a"), ("b", "b")])
    assert metrics._SKLEARN_SUPPORTS_NAN_ZERO_DIVISION is None


def test_bootstrap_stderr_single_valid_replicate_returns_nan(monkeypatch):
    """Return NaN instead of raising ZeroDivisionError when only one valid replicate exists."""
    import math

    from lm_eval.api import metrics

    monkeypatch.setenv("DISABLE_MULTIPROC", "1")
    monkeypatch.setattr(
        metrics,
        "_bootstrap_internal_no_mp",
        lambda f, xs, iters: [0.5, float("nan"), float("nan")],
    )

    assert math.isnan(metrics.bootstrap_stderr(metrics.f1_score, [(0, 0)], iters=3))


def test_task_aggregation_degenerate_f1_reports_nan(monkeypatch):
    """End-to-end task aggregation on a degenerate slice reports NaN for both f1 and f1_stderr."""
    import json
    import math

    from lm_eval.api.metrics import f1_score
    from lm_eval.evaluator_utils import _compute_task_aggregations
    from lm_eval.utils import handle_non_serializable, make_table

    monkeypatch.setenv("DISABLE_MULTIPROC", "1")

    task = MockConfigurableTask()
    task._aggregation_list = {"f1": f1_score}
    task._higher_is_better = {"f1": True}

    raw_metrics = {("f1", "none"): [(0, 0), (0, 0), (0, 0)]}
    agg_metrics, _ = _compute_task_aggregations(task, raw_metrics, bootstrap_iters=50)

    assert math.isnan(agg_metrics["f1,none"])
    assert math.isnan(agg_metrics["f1_stderr,none"])

    result_dict = {
        "results": {"test_f1": agg_metrics},
        "versions": {"test_f1": 1},
        "n-shot": {"test_f1": 0},
        "higher_is_better": {"test_f1": {"f1": True}},
    }
    table = make_table(result_dict)
    assert "f1" in table and "nan" in table.lower()

    parsed = json.loads(json.dumps(result_dict, default=handle_non_serializable))
    assert math.isnan(parsed["results"]["test_f1"]["f1,none"])
    assert math.isnan(parsed["results"]["test_f1"]["f1_stderr,none"])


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
