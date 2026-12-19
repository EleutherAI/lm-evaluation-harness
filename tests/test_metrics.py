import logging
import unittest.mock as mock

import pytest

from lm_eval.api.metrics import _bootstrap_internal_no_mp, mean
from lm_eval.api.task import DEFAULT_EMITTED_METRICS, ConfigurableTask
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


def _unemitted_metric_warnings(caplog):
    return [
        r.message
        for r in caplog.records
        if r.levelname == "WARNING" and "never be reported" in r.message
    ]


def test_warns_when_metric_list_names_a_metric_the_output_type_never_emits(caplog):
    """A multiple_choice task that asks for acc_all gets no acc_all column, so
    the task author should be told.
    """
    task = MockConfigurableTask()
    task._metric_fn_list = {"acc": None, "acc_all": None}

    with caplog.at_level(logging.WARNING):
        task._warn_on_unemitted_metrics()

    warnings = _unemitted_metric_warnings(caplog)
    assert len(warnings) == 1
    assert "test_acc_mutual_info" in warnings[0]
    assert "acc_all" in warnings[0]
    assert "multiple_choice" in warnings[0]


def test_no_unemitted_metric_warning_when_every_metric_is_emitted(caplog):
    task = MockConfigurableTask()

    with caplog.at_level(logging.WARNING):
        task._warn_on_unemitted_metrics()

    assert _unemitted_metric_warnings(caplog) == []


def test_no_unemitted_metric_warning_for_generate_until(caplog):
    """generate_until calls every declared metric function, and a dict-valued
    metric reports under other keys (pass_at_k -> pass@1), so nothing is dropped.
    """
    task = MockConfigurableTask()
    task.OUTPUT_TYPE = "generate_until"
    task._metric_fn_list = {"pass_at_k": lambda references, predictions: {}}

    with caplog.at_level(logging.WARNING):
        task._warn_on_unemitted_metrics()

    assert _unemitted_metric_warnings(caplog) == []


def test_no_unemitted_metric_warning_with_custom_process_results(caplog):
    """A custom process_results decides its own keys."""
    task = MockConfigurableTask()
    task._config = TaskConfig(
        task="test_custom_process_results",
        output_type="multiple_choice",
        metric_list=[{"metric": "acc_all"}],
        process_results=lambda doc, results: {"acc_all": 1.0},
    )
    task._metric_fn_list = {"acc_all": None}

    with caplog.at_level(logging.WARNING):
        task._warn_on_unemitted_metrics()

    assert _unemitted_metric_warnings(caplog) == []


@pytest.mark.parametrize(
    ("output_type", "results"),
    [
        ("loglikelihood", [(-1.0, True)]),
        ("loglikelihood_rolling", [-1.0]),
        (
            "multiple_choice",
            # 3 conditional loglikelihoods, then 3 unconditional for acc_mutual_info
            [(-2.0, False), (-1.0, True), (-3.0, False)] * 2,
        ),
    ],
)
def test_default_emitted_metrics_matches_process_results(output_type, results):
    """DEFAULT_EMITTED_METRICS has to list exactly what process_results emits,
    otherwise the warning goes stale when a metric is added to one of them.
    """
    declared = DEFAULT_EMITTED_METRICS[output_type]
    task = MockConfigurableTask()
    task.OUTPUT_TYPE = output_type
    # ask for one metric that no branch emits, to prove the lists are exact
    task._metric_fn_list = dict.fromkeys([*declared, "acc_all"])
    if output_type != "multiple_choice":
        task.doc_to_target = lambda doc: "two words"

    result_dict = task.process_results({}, results)

    assert set(result_dict) == set(declared)


if __name__ == "__main__":
    test_acc_mutual_info_slicing()
    test_acc_mutual_info_different_predictions()
    test_acc_mutual_info_without_metric()
    test_bootstrap_internal_no_mp()
    test_dict_metric_uses_custom_aggregation()
    print("All tests passed!")
