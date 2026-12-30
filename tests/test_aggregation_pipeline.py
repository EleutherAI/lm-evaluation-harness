# type:ignore[invalid-assignment]
"""
End-to-end tests for the aggregation pipeline:
  raw per-sample values → task aggregation → group aggregation

Tests the full path through:
  _compute_task_aggregations → _collect_results → aggregate_groups
  (wrapped by _process_results)
"""

import logging
from typing import Any

import pytest

from lm_eval.api.group import AggMetricConfig, Group
from lm_eval.api.metrics import mean, median, wilson_score_interval
from lm_eval.api.task import Task
from lm_eval.evaluator_utils import (
    ResultAcc,
    _process_results,
)
from lm_eval.result_schema import _TaskMetrics


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _m(d: dict[str, Any]) -> _TaskMetrics:
    """Cast a plain dict to _TaskMetrics for tests."""
    return d  # type: ignore[return-value]


class MockTask(Task):
    """Lightweight mock satisfying the Task ABC."""

    VERSION = 1

    def __init__(
        self,
        task_name: str,
        agg: dict | None = None,
        hib: dict | None = None,
        n_eval_docs: int = 100,
    ):
        self._task_name = task_name
        self._agg = agg or {}
        self._hib = hib or {}
        self._n_eval_docs = n_eval_docs

    @property
    def task_name(self):
        return self._task_name

    def dump_config(self) -> dict:
        return {"task_alias": self._task_name}

    def aggregation(self):
        return dict(self._agg)

    def higher_is_better(self):
        return dict(self._hib)

    @property
    def eval_docs(self):
        return [None] * self._n_eval_docs

    # ABC stubs
    def has_training_docs(self):
        return False

    def has_validation_docs(self):
        return False

    def has_test_docs(self):
        return True

    def test_docs(self):
        return [{}] * self._n_eval_docs

    def doc_to_text(self, doc):
        return ""

    def doc_to_target(self, doc):
        return ""

    def construct_requests(self, doc, ctx, **kwargs):
        return []

    def process_results(self, doc, results):
        return {}


def _make_acc(
    task: MockTask,
    raw_metrics: dict[tuple[str, str], list],
) -> ResultAcc:
    return {
        "task": task,
        "raw_metrics": raw_metrics,
        "logged_samples": [],
    }


# ---------------------------------------------------------------------------
# Pipeline: task raw values → _collect_results → group aggregation
# ---------------------------------------------------------------------------


class TestTaskToGroupPipeline:
    """End-to-end: raw per-sample values flow through task agg into group agg."""

    def test_single_task_single_group(self):
        """One task, one group — group metric == task metric."""
        task = MockTask("t1", agg={"acc": mean}, n_eval_docs=4)
        group = Group(name="g", aggregate_metric_list=[AggMetricConfig(metric="acc")])
        group.add(task)

        acc = {"t1": _make_acc(task, {("acc", "none"): [1.0, 0.0, 1.0, 0.0]})}
        result = _process_results(acc, groups={"g": group}, bootstrap_iters=0)

        # Task metrics
        assert result.metrics["t1"]["acc,none"] == pytest.approx(0.5)
        assert result.metrics["t1"]["sample_len"] == 4

        # Group metrics should match (single task)
        assert result.metrics["g"]["acc,none"] == pytest.approx(0.5)
        assert result.metrics["g"]["sample_len"] == 4

    def test_two_tasks_weighted_group(self):
        """Two tasks with different sizes — group uses weighted average."""
        t1 = MockTask("t1", agg={"acc": mean}, n_eval_docs=2)
        t2 = MockTask("t2", agg={"acc": mean}, n_eval_docs=4)

        group = Group(
            name="g",
            aggregate_metric_list=[AggMetricConfig(metric="acc", weight_by_size=True)],
        )
        group.add(t1)
        group.add(t2)

        acc = {
            "t1": _make_acc(t1, {("acc", "none"): [1.0, 1.0]}),  # mean=1.0, n=2
            "t2": _make_acc(
                t2, {("acc", "none"): [0.0, 0.0, 0.0, 1.0]}
            ),  # mean=0.25, n=4
        }
        result = _process_results(acc, groups={"g": group}, bootstrap_iters=0)

        # Weighted: (1.0*2 + 0.25*4) / (2+4) = 3.0/6 = 0.5
        assert result.metrics["g"]["acc,none"] == pytest.approx(0.5)
        assert result.metrics["g"]["sample_len"] == 6

    def test_two_tasks_unweighted_group(self):
        """Two tasks — unweighted means simple average of task means."""
        t1 = MockTask("t1", agg={"acc": mean}, n_eval_docs=2)
        t2 = MockTask("t2", agg={"acc": mean}, n_eval_docs=4)

        group = Group(
            name="g",
            aggregate_metric_list=[AggMetricConfig(metric="acc", weight_by_size=False)],
        )
        group.add(t1)
        group.add(t2)

        acc = {
            "t1": _make_acc(t1, {("acc", "none"): [1.0, 1.0]}),  # mean=1.0
            "t2": _make_acc(t2, {("acc", "none"): [0.0, 0.0, 0.0, 1.0]}),  # mean=0.25
        }
        result = _process_results(acc, groups={"g": group}, bootstrap_iters=0)

        # Unweighted: (1.0 + 0.25) / 2 = 0.625
        assert result.metrics["g"]["acc,none"] == pytest.approx(0.625)

    def test_sample_len_is_total_not_per_filter(self):
        """Group sample_len is total across all leaf tasks, not filter-dependent."""
        t1 = MockTask("t1", agg={"acc": mean}, n_eval_docs=3)
        t2 = MockTask("t2", agg={"acc": mean}, n_eval_docs=2)

        group = Group(name="g", aggregate_metric_list=[AggMetricConfig(metric="acc")])
        group.add(t1)
        group.add(t2)

        # t1 has both filters, t2 only has "none"
        acc = {
            "t1": _make_acc(
                t1,
                {
                    ("acc", "none"): [0.0, 1.0, 1.0],
                    ("acc", "prefix"): [0.5, 0.5, 0.5],
                },
            ),
            "t2": _make_acc(
                t2,
                {
                    ("acc", "none"): [1.0, 1.0],
                },
            ),
        }
        result = _process_results(acc, groups={"g": group}, bootstrap_iters=0)

        # sample_len = total across all leaf tasks (3 + 2 = 5)
        assert result.metrics["g"]["sample_len"] == 5

        # sample_count tracks per-metric contributing docs
        assert result.metrics["g"]["sample_count"]["acc,none"] == 5  # both tasks
        assert result.metrics["g"]["sample_count"]["acc,prefix"] == 3  # only t1

    def test_multiple_metrics_sample_count(self):
        """sample_count is correct when tasks report different metrics."""
        t1 = MockTask("t1", agg={"acc": mean, "f1": mean}, n_eval_docs=3)
        t2 = MockTask("t2", agg={"acc": mean}, n_eval_docs=2)

        group = Group(
            name="g",
            aggregate_metric_list=[
                AggMetricConfig(metric="acc"),
                AggMetricConfig(metric="f1"),
            ],
        )
        group.add(t1)
        group.add(t2)

        acc = {
            "t1": _make_acc(
                t1,
                {
                    ("acc", "none"): [0.8, 0.9, 0.7],
                    ("f1", "none"): [0.6, 0.7, 0.8],
                },
            ),
            "t2": _make_acc(
                t2,
                {
                    ("acc", "none"): [0.5, 0.5],
                },
            ),
        }
        result = _process_results(acc, groups={"g": group}, bootstrap_iters=0)

        assert result.metrics["g"]["sample_len"] == 5
        assert result.metrics["g"]["sample_count"]["acc,none"] == 5  # both tasks
        assert result.metrics["g"]["sample_count"]["f1,none"] == 3  # only t1


class TestNestedGroupPipeline:
    """Tests for nested group hierarchies (parent → child → tasks)."""

    def test_two_level_hierarchy(self):
        """Parent group aggregates child group which aggregates tasks."""
        t1 = MockTask("t1", agg={"acc": mean}, n_eval_docs=2)
        t2 = MockTask("t2", agg={"acc": mean}, n_eval_docs=2)

        child = Group(
            name="child",
            aggregate_metric_list=[AggMetricConfig(metric="acc")],
        )
        child.add(t1)
        child.add(t2)

        parent = Group(
            name="parent",
            aggregate_metric_list=[AggMetricConfig(metric="acc")],
        )
        parent.add(child)

        acc = {
            "t1": _make_acc(t1, {("acc", "none"): [1.0, 1.0]}),  # mean=1.0
            "t2": _make_acc(t2, {("acc", "none"): [0.0, 0.0]}),  # mean=0.0
        }
        result = _process_results(
            acc, groups={"parent": parent, "child": child}, bootstrap_iters=0
        )

        # Child: weighted avg of t1 and t2 = (1.0*2 + 0.0*2)/4 = 0.5
        assert result.metrics["child"]["acc,none"] == pytest.approx(0.5)
        assert result.metrics["child"]["sample_len"] == 4

        # Parent aggregates from leaf tasks (t1, t2), same result
        assert result.metrics["parent"]["acc,none"] == pytest.approx(0.5)
        assert result.metrics["parent"]["sample_len"] == 4

    def test_parent_with_mixed_children(self):
        """Parent has both a subgroup and a direct task."""
        t1 = MockTask("t1", agg={"acc": mean}, n_eval_docs=2)
        t2 = MockTask("t2", agg={"acc": mean}, n_eval_docs=2)

        subgroup = Group(
            name="sub",
            aggregate_metric_list=[AggMetricConfig(metric="acc")],
        )
        subgroup.add(t1)

        parent = Group(
            name="parent",
            aggregate_metric_list=[AggMetricConfig(metric="acc")],
        )
        parent.add(subgroup)
        parent.add(t2)

        acc = {
            "t1": _make_acc(t1, {("acc", "none"): [0.8, 0.6]}),  # mean=0.7
            "t2": _make_acc(t2, {("acc", "none"): [1.0, 1.0]}),  # mean=1.0
        }
        result = _process_results(
            acc, groups={"parent": parent, "sub": subgroup}, bootstrap_iters=0
        )

        # Subgroup: only t1 → 0.7
        assert result.metrics["sub"]["acc,none"] == pytest.approx(0.7)

        # Parent: leaf tasks are t1 + t2 → (0.7*2 + 1.0*2)/4 = 0.85
        assert result.metrics["parent"]["acc,none"] == pytest.approx(0.85)
        assert result.metrics["parent"]["sample_len"] == 4


class TestGroupStderrPipeline:
    """Tests that stderr flows correctly through the pipeline."""

    def test_group_stderr_aggregated(self):
        """Group produces pooled stderr from task stderrs."""
        t1 = MockTask("t1", agg={"acc": mean}, n_eval_docs=50)
        t2 = MockTask("t2", agg={"acc": mean}, n_eval_docs=50)

        group = Group(name="g", aggregate_metric_list=[AggMetricConfig(metric="acc")])
        group.add(t1)
        group.add(t2)

        # Use enough samples to get meaningful stderrs
        acc = {
            "t1": _make_acc(t1, {("acc", "none"): [1.0, 0.0] * 25}),
            "t2": _make_acc(t2, {("acc", "none"): [1.0, 0.0] * 25}),
        }
        result = _process_results(acc, groups={"g": group}, bootstrap_iters=100)

        # Task stderrs should exist
        assert isinstance(result.metrics["t1"]["acc_stderr,none"], float)
        assert isinstance(result.metrics["t2"]["acc_stderr,none"], float)

        # Group stderr should be computed (not N/A)
        assert isinstance(result.metrics["g"]["acc_stderr,none"], float)
        assert result.metrics["g"]["acc_stderr,none"] > 0

    def test_group_stderr_na_when_task_has_single_sample(self):
        """If a task has only 1 sample, its stderr is N/A → group stderr is N/A."""
        t1 = MockTask("t1", agg={"acc": mean}, n_eval_docs=1)

        group = Group(name="g", aggregate_metric_list=[AggMetricConfig(metric="acc")])
        group.add(t1)

        acc = {"t1": _make_acc(t1, {("acc", "none"): [1.0]})}
        result = _process_results(acc, groups={"g": group}, bootstrap_iters=100)

        assert result.metrics["t1"]["acc_stderr,none"] == "N/A"
        assert result.metrics["g"]["acc_stderr,none"] == "N/A"


class TestGroupAggregationWarnings:
    """Tests for warning logs during group aggregation."""

    def test_warns_when_metric_missing_in_some_tasks(self, caplog):
        """Log warning when a metric exists in some tasks but not others."""
        t1 = MockTask("t1", agg={"acc": mean}, n_eval_docs=3)
        t2 = MockTask("t2", agg={"acc": mean}, n_eval_docs=2)

        group = Group(name="g", aggregate_metric_list=[AggMetricConfig(metric="acc")])
        group.add(t1)
        group.add(t2)

        # t1 has both filters, t2 only has "none" → warning for "prefix"
        acc = {
            "t1": _make_acc(
                t1,
                {
                    ("acc", "none"): [0.8, 0.9, 0.7],
                    ("acc", "prefix"): [0.5, 0.5, 0.5],
                },
            ),
            "t2": _make_acc(
                t2,
                {
                    ("acc", "none"): [1.0, 1.0],
                },
            ),
        }
        with caplog.at_level(logging.WARNING):
            _process_results(acc, groups={"g": group}, bootstrap_iters=0)

        warning_messages = [
            r.message for r in caplog.records if r.levelname == "WARNING"
        ]
        # Should warn about "acc,prefix" missing in t2
        prefix_warnings = [m for m in warning_messages if "acc,prefix" in m]
        assert len(prefix_warnings) == 1
        assert "t2" in prefix_warnings[0]
        assert "1/2" in prefix_warnings[0]

    def test_warns_when_metric_missing_in_all_tasks(self, caplog):
        """Log warning when no tasks have the requested metric."""
        t1 = MockTask("t1", agg={"acc": mean}, n_eval_docs=2)

        group = Group(
            name="g",
            aggregate_metric_list=[
                AggMetricConfig(metric="nonexistent", filter_list=["none"]),
            ],
        )
        group.add(t1)

        acc = {"t1": _make_acc(t1, {("acc", "none"): [0.5, 0.5]})}
        with caplog.at_level(logging.WARNING):
            _process_results(acc, groups={"g": group}, bootstrap_iters=0)

        warning_messages = [
            r.message for r in caplog.records if r.levelname == "WARNING"
        ]
        missing_warnings = [m for m in warning_messages if "no values found" in m]
        assert len(missing_warnings) == 1
        assert "nonexistent,none" in missing_warnings[0]

    def test_no_warning_when_all_tasks_have_metric(self, caplog):
        """No warning when every task has the metric."""
        t1 = MockTask("t1", agg={"acc": mean}, n_eval_docs=2)
        t2 = MockTask("t2", agg={"acc": mean}, n_eval_docs=2)

        group = Group(name="g", aggregate_metric_list=[AggMetricConfig(metric="acc")])
        group.add(t1)
        group.add(t2)

        acc = {
            "t1": _make_acc(t1, {("acc", "none"): [0.8, 0.9]}),
            "t2": _make_acc(t2, {("acc", "none"): [0.7, 0.6]}),
        }
        with caplog.at_level(logging.WARNING):
            _process_results(acc, groups={"g": group}, bootstrap_iters=0)

        group_warnings = [
            r.message
            for r in caplog.records
            if r.levelname == "WARNING"
            and "g" in r.message
            and "missing" in r.message.lower()
        ]
        assert len(group_warnings) == 0


# ---------------------------------------------------------------------------
# Boundary reporting: all-0 / all-1 score vectors
# ---------------------------------------------------------------------------


class TestBoundaryReporting:
    """A task scored 0 (or 1) on every document has zero sample variance, so its
    stderr is 0.0 at any sample size. The aggregation reports a Wilson interval
    beside it so the sample size stays visible.
    """

    def test_all_zero_task_reports_a_boundary_interval(self):
        task = MockTask("t1", agg={"acc": mean}, n_eval_docs=25)
        acc = {"t1": _make_acc(task, {("acc", "none"): [0.0] * 25})}

        result = _process_results(acc, groups={}, bootstrap_iters=1000)

        assert result.metrics["t1"]["acc_stderr,none"] == 0.0
        assert result.metrics["t1"]["acc_boundary_ci95,none"] == pytest.approx(
            (0.0, 0.13319), abs=1e-5
        )

    def test_boundary_interval_narrows_with_more_documents(self):
        small = MockTask("small", agg={"acc": mean}, n_eval_docs=25)
        large = MockTask("large", agg={"acc": mean}, n_eval_docs=5000)
        acc = {
            "small": _make_acc(small, {("acc", "none"): [0.0] * 25}),
            "large": _make_acc(large, {("acc", "none"): [0.0] * 5000}),
        }

        result = _process_results(acc, groups={}, bootstrap_iters=1000)

        # Identical stderr, very different evidence — which is the whole point.
        assert result.metrics["small"]["acc_stderr,none"] == 0.0
        assert result.metrics["large"]["acc_stderr,none"] == 0.0
        assert (
            result.metrics["large"]["acc_boundary_ci95,none"][1]
            < result.metrics["small"]["acc_boundary_ci95,none"][1]
        )

    def test_mixed_task_reports_no_boundary_interval(self):
        task = MockTask("t1", agg={"acc": mean}, n_eval_docs=4)
        acc = {"t1": _make_acc(task, {("acc", "none"): [1.0, 0.0, 1.0, 0.0]})}

        result = _process_results(acc, groups={}, bootstrap_iters=1000)

        assert "acc_boundary_ci95,none" not in result.metrics["t1"]

    def test_no_boundary_interval_when_stderr_is_disabled(self):
        # bootstrap_iters=0 means the run opted out of stderr entirely; adding an
        # interval there would report uncertainty the user asked not to compute.
        task = MockTask("t1", agg={"acc": mean}, n_eval_docs=25)
        acc = {"t1": _make_acc(task, {("acc", "none"): [0.0] * 25})}

        result = _process_results(acc, groups={}, bootstrap_iters=0)

        assert result.metrics["t1"]["acc_stderr,none"] == "N/A"
        assert "acc_boundary_ci95,none" not in result.metrics["t1"]

    def test_no_boundary_interval_for_a_non_mean_aggregation(self):
        # The interval bounds a proportion. The median of the same 0/1 vector is a
        # different statistic, so claiming the interval for it would be wrong.
        task = MockTask("t1", agg={"acc": median}, n_eval_docs=25)
        acc = {"t1": _make_acc(task, {("acc", "none"): [0.0] * 25})}

        result = _process_results(acc, groups={}, bootstrap_iters=100)

        assert "acc_boundary_ci95,none" not in result.metrics["t1"]

    def test_one_subtask_off_the_boundary_keeps_the_interval_off_the_group(self):
        # The group inherits an interval only when every leaf is on the same
        # boundary (see TestGroupBoundaryInterval); a mixed leaf disqualifies it.
        # Group aggregation also discovers filters by the exact "<metric>," prefix,
        # so the leaf's extra key must not be picked up as a metric of its own or
        # weighted into the group score.
        t1 = MockTask("t1", agg={"acc": mean}, n_eval_docs=25)
        t2 = MockTask("t2", agg={"acc": mean}, n_eval_docs=25)
        group = Group(name="g", aggregate_metric_list=[AggMetricConfig(metric="acc")])
        group.add(t1)
        group.add(t2)
        acc = {
            "t1": _make_acc(t1, {("acc", "none"): [0.0] * 25}),
            "t2": _make_acc(t2, {("acc", "none"): [1.0, 0.0] * 12 + [1.0]}),
        }

        result = _process_results(acc, groups={"g": group}, bootstrap_iters=1000)

        assert "acc_boundary_ci95,none" in result.metrics["t1"]
        assert not any("boundary" in key for key in result.metrics["g"])
        assert result.metrics["g"]["acc,none"] == pytest.approx(0.26)


class TestGroupBoundaryInterval:
    """A group whose every leaf sits on the same boundary gets its own interval.

    The leaf rows already carry one (see `_compute_task_aggregations`). The group
    pools their evidence, so it is the row where the bound is tightest, and it was
    the one row publishing `0.0 +- 0.0000` with nothing beside it.
    """

    # The seven leaderboard_math_*_hard sizes, which is where this shows up in the
    # published result files.
    MATH_HARD_SIZES = (307, 123, 132, 280, 154, 193, 135)

    def _group_of(self, scores: list[list[float]], weight_by_size: bool = True):
        """Build a group of one leaf per score vector and run the pipeline."""
        group = Group(
            name="g",
            aggregate_metric_list=[
                AggMetricConfig(metric="acc", weight_by_size=weight_by_size)
            ],
        )
        acc = {}
        for i, items in enumerate(scores):
            task = MockTask(f"t{i}", agg={"acc": mean}, n_eval_docs=len(items))
            group.add(task)
            acc[f"t{i}"] = _make_acc(task, {("acc", "none"): items})
        return _process_results(acc, groups={"g": group}, bootstrap_iters=1000)

    def test_group_of_all_zero_subtasks_gets_the_pooled_interval(self):
        result = self._group_of([[0.0] * n for n in self.MATH_HARD_SIZES])

        assert result.metrics["g"]["acc,none"] == 0.0
        assert result.metrics["g"]["acc_stderr,none"] == 0.0
        assert result.metrics["g"]["acc_boundary_ci95,none"] == pytest.approx(
            wilson_score_interval(0, sum(self.MATH_HARD_SIZES))
        )

    def test_the_group_bound_is_tighter_than_every_subtask_bound(self):
        # The point of reporting it on the group: the group pools the evidence, so
        # it is where the bound is narrowest. A group looser than its own parts
        # would mean the n is not being summed.
        result = self._group_of([[0.0] * n for n in self.MATH_HARD_SIZES])

        _, group_upper = result.metrics["g"]["acc_boundary_ci95,none"]
        subtask_uppers = [
            result.metrics[f"t{i}"]["acc_boundary_ci95,none"][1]
            for i in range(len(self.MATH_HARD_SIZES))
        ]
        assert group_upper < min(subtask_uppers)

    def test_group_of_all_one_subtasks_gets_a_lower_bound(self):
        result = self._group_of([[1.0] * n for n in (250, 250)])

        lower, upper = result.metrics["g"]["acc_boundary_ci95,none"]
        assert upper == 1.0
        assert (lower, upper) == pytest.approx(wilson_score_interval(500, 500))

    def test_no_interval_when_a_single_subtask_is_off_the_boundary(self):
        # One leaf with a real spread means the concatenated vector is not
        # degenerate, so there is nothing to bound.
        result = self._group_of([[0.0] * 300, [0.0] * 299 + [1.0]])

        assert "acc_boundary_ci95,none" not in result.metrics["g"]
        assert "acc_boundary_ci95,none" in result.metrics["t0"]

    def test_no_interval_when_subtasks_sit_on_opposite_boundaries(self):
        # Each leaf is degenerate on its own, but together they are a 50/50 vector.
        # Both leaves keep their own interval; the group gets none.
        result = self._group_of([[0.0] * 100, [1.0] * 100])

        assert result.metrics["g"]["acc,none"] == pytest.approx(0.5)
        assert "acc_boundary_ci95,none" not in result.metrics["g"]
        assert "acc_boundary_ci95,none" in result.metrics["t0"]
        assert "acc_boundary_ci95,none" in result.metrics["t1"]

    def test_interval_does_not_depend_on_the_weighting_scheme(self):
        # On the boundary every item is the same value, so the weighted and the
        # unweighted group mean coincide and the same bound describes both.
        weighted = self._group_of([[0.0] * n for n in (307, 123)], weight_by_size=True)
        unweighted = self._group_of(
            [[0.0] * n for n in (307, 123)], weight_by_size=False
        )

        expected = wilson_score_interval(0, 430)
        assert weighted.metrics["g"]["acc_boundary_ci95,none"] == pytest.approx(
            expected
        )
        assert unweighted.metrics["g"]["acc_boundary_ci95,none"] == pytest.approx(
            expected
        )

    def test_nested_group_pools_the_leaves_not_the_child_groups(self):
        inner = Group(
            name="inner", aggregate_metric_list=[AggMetricConfig(metric="acc")]
        )
        outer = Group(
            name="outer", aggregate_metric_list=[AggMetricConfig(metric="acc")]
        )
        acc = {}
        for i, n in enumerate((100, 200)):
            task = MockTask(f"t{i}", agg={"acc": mean}, n_eval_docs=n)
            inner.add(task)
            acc[f"t{i}"] = _make_acc(task, {("acc", "none"): [0.0] * n})
        outer.add(inner)

        result = _process_results(
            acc, groups={"inner": inner, "outer": outer}, bootstrap_iters=1000
        )

        expected = wilson_score_interval(0, 300)
        assert result.metrics["inner"]["acc_boundary_ci95,none"] == pytest.approx(
            expected
        )
        assert result.metrics["outer"]["acc_boundary_ci95,none"] == pytest.approx(
            expected
        )

    def test_no_interval_without_a_stderr_to_qualify_it(self):
        # bootstrap_iters=0 leaves the leaves without an interval of their own, and
        # the group must not invent one.
        group = Group(name="g", aggregate_metric_list=[AggMetricConfig(metric="acc")])
        task = MockTask("t0", agg={"acc": mean}, n_eval_docs=25)
        group.add(task)
        acc = {"t0": _make_acc(task, {("acc", "none"): [0.0] * 25})}

        result = _process_results(acc, groups={"g": group}, bootstrap_iters=0)

        assert "acc_boundary_ci95,none" not in result.metrics["g"]

    def test_no_interval_when_the_leaf_aggregation_is_not_a_mean(self):
        # The leaf gets no interval for a median, so neither does the group: the
        # group inherits the qualification rather than re-deriving it.
        group = Group(name="g", aggregate_metric_list=[AggMetricConfig(metric="acc")])
        task = MockTask("t0", agg={"acc": median}, n_eval_docs=25)
        group.add(task)
        acc = {"t0": _make_acc(task, {("acc", "none"): [0.0] * 25})}

        result = _process_results(acc, groups={"g": group}, bootstrap_iters=1000)

        assert "acc_boundary_ci95,none" not in result.metrics["g"]

    def test_the_interval_key_is_not_aggregated_as_a_metric_of_its_own(self):
        # Filter discovery matches the exact "<metric>," prefix. The interval key
        # must stay out of the group's metric set and out of sample_count.
        result = self._group_of([[0.0] * n for n in (100, 200)])

        assert "acc_boundary_ci95_stderr,none" not in result.metrics["g"]
        assert "acc_boundary_ci95,none" not in result.metrics["g"]["sample_count"]
        assert set(result.metrics["g"]["sample_count"]) == {"acc,none"}
