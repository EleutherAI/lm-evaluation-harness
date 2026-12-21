from __future__ import annotations

import logging
import math
import os
import pathlib
import sys
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from typing_extensions import NotRequired, TypedDict

from lm_eval.api.metrics import (
    mean,
    stderr_for_metric,
)
from lm_eval.result_schema import EvalResults, _SampleCount, _TaskMetrics
from lm_eval.utils import positional_deprecated


if TYPE_CHECKING:
    from lm_eval.api.group import Group
    from lm_eval.api.instance import Instance
    from lm_eval.api.task import Task
    from lm_eval.tasks import TaskManager


eval_logger = logging.getLogger(__name__)

# Fraction of a generative task's documents that must look unusable before the
# run says so. A handful of refusals or format misses is ordinary; a third of
# the task returning nothing is a broken measurement.
_GENERATION_HEALTH_THRESHOLD = 0.10

# The default `fallback` of RegexFilter and friends. A filtered response equal
# to one of these means no answer was found, which the harness then scores as
# incorrect.
_UNPARSED_MARKERS = frozenset({"[invalid]", "[invalid!]"})


def _none_answer_placeholder() -> str:
    """The placeholder `api_models` substitutes for a null completion.

    Read at call time, not import time: it is configurable, and a value set
    after this module is imported would otherwise be ignored. Read rather
    than imported from `lm_eval.models` because this module sits below the
    model layer and the import would pull every API backend in.
    """
    return os.environ.get("LMEVAL_MODEL_NONE_ANSWER_PLACEHOLDER", "")


class ResultAcc(TypedDict):
    """Accumulator for results of a single task."""

    task: Task
    raw_metrics: dict[tuple[str, str], list[Any]]
    logged_samples: list[Any]
    # Present only for generate_until tasks; see assess_generation_health.
    generation_health: NotRequired[GenerationHealth]


def print_writeout(task: Task) -> None:
    for inst in task.instances:
        # print the prompt for the first few documents
        if inst.doc_id is not None and inst.doc_id < 1:
            eval_logger.info(
                f"Task: {task}; document {inst.doc_id}; context prompt (starting on next line):\
    \n{inst.args[0]}\n(end of prompt on previous line)\ntarget string or answer choice index (starting on next line):\n{task.doc_to_target(inst.doc)}\n(end of target on previous line)"
            )
            eval_logger.info(f"Request: {str(inst)}")
            break


def get_sample_size(task, limit: int | float | None) -> int | None:
    if limit is not None:
        limit = (
            int(math.ceil(len(task.eval_docs) * limit)) if limit < 1.0 else int(limit)
        )
    return limit


@positional_deprecated
def find_test_root(start_path: pathlib.Path) -> pathlib.Path:
    """
    Search upward in the directory tree to a maximum of three layers
    to find and return the package root (containing the 'tests' folder)
    """
    cur_path = start_path.resolve()
    max_layers = 3
    for _ in range(max_layers):
        if (cur_path / "tests" / "test_version_stable.py").exists():
            return cur_path
        else:
            cur_path = cur_path.parent.resolve()
    raise FileNotFoundError(
        f"Unable to find package root within {max_layers} upwards" + f"of {start_path}"
    )


@positional_deprecated
def run_task_tests(task_list: list[str]):
    """
    Find the package root and run the tests for the given tasks
    """
    import pytest

    package_root = find_test_root(start_path=pathlib.Path(__file__))
    task_string = " or ".join(task_list)
    args = [
        f"{package_root}/tests/test_version_stable.py",
        f"--rootdir={package_root}",
        "-k",
        f"{task_string}",
    ]
    sys.path.append(str(package_root))
    pytest_return_val = pytest.main(args)
    if pytest_return_val:
        raise ValueError(
            f"Not all tests for the specified tasks ({task_list}) ran successfully! Error code: {pytest_return_val}"
        )


@dataclass
class EvalAcc:
    """Container for evaluation results."""

    # Core results: {task_name: {metric_key: value}}
    metrics: dict[str, _TaskMetrics[float]] = field(default_factory=dict)

    # Per-task metadata
    configs: dict[str, dict[str, str]] = field(default_factory=dict)
    versions: dict[str, Any] = field(default_factory=dict)
    num_fewshot: dict[str, int] = field(default_factory=dict)
    higher_is_better: dict[str, dict[str, bool]] = field(default_factory=dict)

    # Sample-level data (optional)
    samples: dict[str, list[Any]] = field(default_factory=dict)

    # Original vs effective sample counts per task
    n_samples: dict[str, _SampleCount] = field(default_factory=dict)

    # All groups (for aggregation and formatting)
    groups: dict[str, Group] = field(default_factory=dict)

    def collect(self) -> tuple[dict[str, _TaskMetrics], dict[str, _TaskMetrics]]:
        """Collect metrics into task_results and group_results.

        All entries go into task_results. Groups with aggregation also go
        into group_results.
        """
        task_results = {}
        group_results = {}
        for name, metrics in self.metrics.items():
            task_results[name] = dict(metrics)
            if name in self.groups and self.groups[name].has_aggregation:
                group_results[name] = dict(metrics)
        return task_results, group_results

    def _to_eval_results(
        self, *, samples: dict[str, list] | None = None
    ) -> EvalResults:
        """Assemble the final EvalResults dict from accumulated data.

        Args:
            samples: Optional pre-processed samples dict (caller handles
                multimodal hashing before passing in).

        Returns:
            EvalResults TypedDict ready for serialisation / display.
        """
        task_data, group_data = self.collect()

        all_groups: list[Group] = list(self.groups.values())
        subtask_list = {group.name: group.child_names for group in all_groups}

        higher_is_better = dict(self.higher_is_better)
        _propagate_higher_is_better(all_groups, higher_is_better)

        num_fewshot = dict(self.num_fewshot)
        _propagate_num_fewshot(all_groups, num_fewshot)

        results_dict: EvalResults = {
            "results": task_data,
            **({"groups": group_data} if group_data else {}),
            "group_subtasks": subtask_list,
            "configs": dict(sorted(self.configs.items())),
            "versions": dict(sorted(self.versions.items())),
            "n-shot": dict(sorted(num_fewshot.items())),
            "higher_is_better": dict(sorted(higher_is_better.items())),
            "n-samples": dict(self.n_samples),
        }
        if samples is not None:
            results_dict["samples"] = dict(samples)

        return results_dict


def _compute_task_aggregations(
    task: Task,
    raw_metrics: dict[tuple[str, str], list],
    bootstrap_iters: int | None = 100000,
) -> tuple[dict[str, Any], int]:
    """
    Compute aggregated metrics from raw per-sample metrics.

    Args:
        task: Task object (for aggregation functions)
        raw_metrics: {(metric_name, filter_key): [values]}
        bootstrap_iters: Number of bootstrap iterations for stderr

    Returns:
        (agg_metrics dict, sample_count)
    """
    agg_metrics: dict[str, Any] = {}
    sample_len = 0
    metric_lens: dict[str, int] = {}

    for (metric, filter_key), items in raw_metrics.items():
        try:
            agg_fn = task.aggregation()[metric]  # type: ignore[index]
        except KeyError:
            # Arbitrary metric without a defined aggregation function
            eval_logger.warning(
                f"[{task.task_name}] No aggregation function defined for metric {metric}. Using mean."
            )
            agg_fn = mean

        metric_key = f"{metric},{filter_key}"
        agg_metrics[metric_key] = agg_fn(items)
        # Metrics can hold different numbers of values: a document whose
        # process_results omits a key contributes to some metrics and not others.
        # Assigning here would report whichever metric came last, so the same run
        # reports a different count depending on dict ordering. A document
        # contributes at most one value to each metric, so the largest per-metric
        # count is a lower bound on the number of documents evaluated.
        metric_lens[metric_key] = len(items)
        sample_len = max(sample_len, len(items))

        if isinstance(bootstrap_iters, int) and bootstrap_iters > 0:
            stderr_fn = stderr_for_metric(
                metric=agg_fn,
                bootstrap_iters=min(bootstrap_iters, 100)
                if metric in ["bleu", "chrf", "chrf++", "ter"]
                else bootstrap_iters,
            )
            agg_metrics[f"{metric}_stderr,{filter_key}"] = (
                stderr_fn(items) if (stderr_fn and len(items) > 1) else "N/A"
            )
        else:
            agg_metrics[f"{metric}_stderr,{filter_key}"] = "N/A"

    # Differing counts mean some documents were dropped from some metrics, so the
    # single reported sample count does not describe every metric. Surface the
    # per-metric counts, and the group-weighting consequence, rather than letting
    # the discrepancy pass silently. Group.aggregate weights each subtask by this
    # one task-level count (see lm_eval/api/group.py), so it has no way to give a
    # metric the number of documents that metric was actually scored on.
    # TODO: fix this: will need to return the per-metric counts and group.py to index them by metric_key
    if len(set(metric_lens.values())) > 1:
        counts = ", ".join(f"{key}={n}" for key, n in sorted(metric_lens.items()))
        eval_logger.warning(
            f"[{task.task_name}] Metrics were not scored on the same number of "
            f"documents ({counts}). Each metric was aggregated over only the "
            f"documents that produced it; reporting {sample_len} as the evaluated "
            f"sample count. Size-weighted group aggregation applies that single "
            f"count to every metric of this task, so any metric scored on fewer "
            f"than {sample_len} documents is over-weighted in the group score."
        )

    return agg_metrics, sample_len


def _collect_results(
    eval_results_acc: dict[str, ResultAcc],
    groups: dict[str, Group] | None = None,
    bootstrap_iters: int | None = 100000,
) -> EvalAcc:
    """
    Collect and aggregate task results into EvalAcc container.

    Args:
        eval_results_acc: Accumulated metrics from evaluation.
            Format: {task_name: {"task": Task, "raw_metrics": defaultdict, "logged_samples": []}}
        groups: Dict of group name -> Group objects
        bootstrap_iters: Number of bootstrap iterations for stderr calculation

    Returns:
        EvalAcc with all results consolidated
    """
    result = EvalAcc()
    result.groups = groups or {}

    for task_name, acc in eval_results_acc.items():
        task = acc["task"]

        # Compute aggregated metrics
        # TODO: note: currently assume all metrics are scalar-valued
        agg_metrics, sample_len = _compute_task_aggregations(
            task, acc["raw_metrics"], bootstrap_iters
        )

        # Get task config
        task_config = dict(task.dump_config())

        result.metrics[task_name] = {
            "name": task_name,
            "alias": task_config.get("task_alias", task_name),
            "sample_len": sample_len,
            **agg_metrics,
        }
        result.configs[task_name] = task_config
        result.versions[task_name] = task.VERSION
        result.num_fewshot[task_name] = task_config.get("num_fewshot", 0)
        result.higher_is_better[task_name] = task.higher_is_better()
        result.samples[task_name] = acc["logged_samples"]

        # Compute n_samples: effective comes from sample_len (actual evaluated count)
        original = len(task.eval_docs)
        result.n_samples[task_name] = _SampleCount(
            original=original, effective=sample_len
        )

    return result


def aggregate_groups(
    results: EvalAcc,
) -> EvalAcc:
    """
    Compute aggregated metrics for groups.

    Processes groups bottom-up (children before parents) and delegates
    aggregation to each Group's aggregate() method.

    Args:
        results: EvalAcc from collect_results

    Returns:
        Same EvalAcc with group metrics added
    """
    # Collect all groups in bottom-up order (children before parents)
    all_groups = _collect_groups_bottom_up(results.groups)

    for group in all_groups:
        # Each group aggregates its own metrics from leaf tasks
        results.metrics[group.name] = group.aggregate(results.metrics)
        # Set group version from metadata if available
        results.versions[group.name] = group.version

    return results


def _get_root_groups(groups: dict[str, Group]) -> list[Group]:
    """
    Find groups that aren't children of any other group.
    We assume all groups have unique names and no cycles exist.

    These are the "top-level" groups for traversal.
    """
    # Collect all group names that appear as children of other groups
    child_names: set[str] = set()
    for group in groups.values():
        for subgroup in group.get_all_groups(recursive=False):
            child_names.add(subgroup.name)

    # Root groups are those not in child_names
    return [g for name, g in groups.items() if name not in child_names]


def _collect_groups_bottom_up(groups: dict[str, Group]) -> list[Group]:
    """
    Collect all groups in bottom-up order (children before parents).

    This is a post-order traversal that ensures subgroups are processed
    before their parent groups.
    """
    from lm_eval.api.group import Group

    result: list[Group] = []
    visited: set[str] = set()

    def visit(group: Group) -> None:
        if group.name in visited:
            return
        # Visit children first (post-order)
        for child in group:
            if isinstance(child, Group):
                visit(child)
        # Then add this group
        visited.add(group.name)
        result.append(group)

    # Start from root groups and traverse down
    for root in _get_root_groups(groups):
        visit(root)

    return result


def _process_results(
    eval_results_acc: dict[str, ResultAcc],
    groups: dict[str, Group] | None = None,
    bootstrap_iters: int | None = 100000,
) -> EvalAcc:
    """
    Process evaluation results.

    Args:
        eval_results_acc: Accumulated metrics from evaluation.
            Format: {task_name: {"task": Task, "raw_metrics": defaultdict, "logged_samples": []}}
        groups: Dict of group name -> Group
        bootstrap_iters: Number of bootstrap iterations for stderr calculation

    Returns:
        EvalAcc dataclass with:
        - metrics: Dict of task/group metrics
        - configs: Task configurations
        - versions: Task versions
        - num_fewshot: Number of few-shot examples
        - higher_is_better: Metric direction info
        - samples: Sample-level results
        - n_samples: Original and effective sample counts per task
        - groups: Groups dict for traversal

    Example usage:
        loaded = task_manager.load(['arc', 'hellaswag'])

        # Run evaluation (populates raw_metrics and logged_samples)
        eval_results_acc = {name: {"task": t, "raw_metrics": defaultdict(list), "logged_samples": []}
                           for name, t in loaded['tasks'].items()}

        results = _process_results(eval_results_acc, loaded['groups'])

        # Convert to EvalResults dict
        eval_results = results._to_eval_results()
    """
    # Collect task results (includes aggregation)
    results = _collect_results(eval_results_acc, groups or {}, bootstrap_iters)

    # Aggregate group metrics
    results = aggregate_groups(results)

    return results


def _propagate_num_fewshot(
    all_groups: list[Group], num_fewshot: dict[str, int]
) -> None:
    for group in all_groups:
        values = {num_fewshot[c] for c in group.child_names if c in num_fewshot}
        if len(values) == 1:
            num_fewshot[group.name] = values.pop()


def _propagate_higher_is_better(
    all_groups: list[Group], higher_is_better: dict[str, dict[str, bool]]
) -> None:
    for group in all_groups:
        _higher_is_better = {}
        for child in group.child_names:
            if child in higher_is_better:
                for m, h in higher_is_better[child].items():
                    if m not in _higher_is_better:
                        _higher_is_better[m] = h
                    elif _higher_is_better[m] is not None and _higher_is_better[m] != h:
                        eval_logger.warning(
                            f"Higher_is_better values for metric {m} in group {group.name} are not consistent. Defaulting to None."
                        )
                        _higher_is_better[m] = None
        if _higher_is_better:
            higher_is_better[group.name] = _higher_is_better


def _log_selected_tasks(
    task_dict: dict,
    groups: dict[str, Group],
    task_manager: TaskManager,
) -> None:
    """Log selected tasks with hierarchy information."""
    from pathlib import Path

    # TODO: Add config info directly in Task object
    def get_task_path(task_name: str) -> str:
        """Get display path for a task."""
        if task_name not in task_manager.task_index:
            return "N/A"
        entry = task_manager.task_index[task_name]
        if not entry.yaml_path:
            return "N/A"
        yaml_path = Path(entry.yaml_path)
        tasks_dir = Path(__file__).parent / "tasks"
        try:
            return str(yaml_path.relative_to(tasks_dir))
        except ValueError:
            return str(yaml_path)

    eval_logger.info("Selected tasks:")

    # Find root groups (not children of other groups)
    all_children = set()
    for group in groups.values():
        all_children.update(group.child_names)
    root_groups = [name for name in groups if name not in all_children]

    # Log groups hierarchically
    logged_tasks = set()

    def log_group(group_name: str, indent: int = 0):
        if group_name not in groups:
            return
        group = groups[group_name]
        pad = "  " * indent
        eval_logger.info(f"{pad}Group: {group_name}")

        for child in group.child_names:
            if child in groups:
                log_group(child, indent + 1)
            elif child in task_dict:
                child_pad = "  " * (indent + 1)
                path = get_task_path(child)
                eval_logger.info(f"{child_pad}Task: {child} ({path})")
                logged_tasks.add(child)

    for root in sorted(root_groups):
        log_group(root)

    # Log standalone tasks (not in any group)
    for task_name in sorted(task_dict.keys()):
        if task_name not in logged_tasks:
            path = get_task_path(task_name)
            eval_logger.info(f"Task: {task_name} ({path})")


def _handle_back_comp(
    nested_dict: dict,
) -> tuple[dict[str, Group], dict[str, Task]]:
    """Handle backward compatibility for the legacy nested-dict task format.

    The legacy ``load_task_or_group`` returns::

        {ConfigurableGroup: {task_name: Task, ...}, task_name: Task, ...}

    This converts it into the ``(groups, tasks)`` tuple expected by the
    new evaluator code path.
    """
    from lm_eval.api.group import Group

    groups: dict[str, Group] = {}
    tasks: dict[str, Task] = {}

    for key, value in nested_dict.items():
        if isinstance(key, Group):
            # key is a ConfigurableGroup/Group, value is {task_name: Task}
            groups[key.name] = key
            if isinstance(value, dict):
                tasks.update(value)
        elif isinstance(key, str):
            # Standalone task
            if isinstance(value, dict):
                # Nested dict of tasks (shouldn't normally happen, but be safe)
                tasks.update(value)
            else:
                tasks[key] = value

    return groups, tasks


def _usable_budget(value: object) -> int | None:
    """A generation budget we are willing to quote, or None.

    Validated before use rather than after. The previous version added
    whatever `gen_kwargs` held straight into a set, which raises TypeError on
    an unhashable list or dict and would abort the evaluation from inside a
    diagnostic. `bool` is rejected explicitly because it passes
    `isinstance(x, int)`.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value > 0 else None


def _is_blank(response: object, placeholder: str = "") -> bool:
    """Whether a response carries no text at all."""
    if not isinstance(response, str):
        return True
    stripped = response.strip()
    return not stripped or stripped == placeholder.strip()


def _looks_unextracted(value: object) -> bool:
    """Whether a filtered value looks like no answer was found.

    Only strings are judged. A task may filter to a number, a list, or some
    custom object, and this makes no claim about those -- guessing at an
    unknown type is how a diagnostic starts inventing findings.
    """
    if not isinstance(value, str):
        return False
    stripped = value.strip()
    return not stripped or stripped in _UNPARSED_MARKERS


@dataclass
class GenerationHealth:
    """What a generative task's output looked like, without interpreting it.

    Requests, generations and documents are three different denominators. The
    evaluator groups instances by `doc_id` and scores a document from all of
    its requests at once, so a task with several requests per document has
    more requests than documents, and a task with `repeats > 1` has more
    generations than requests.
    """

    requests: int = 0
    generations: int = 0
    missing: int = 0
    blank_generations: int = 0
    blank_requests: int = 0
    documents: int = 0
    blank_documents: int = 0
    unparsed: dict[str, int] = field(default_factory=dict)
    filtered: dict[str, int] = field(default_factory=dict)
    budgets: tuple[int, ...] = ()
    budget_unknown: bool = False

    def merge(self, other: GenerationHealth) -> GenerationHealth:
        """Combine counts from another shard. Used to reduce a gather."""
        merged = GenerationHealth(
            requests=self.requests + other.requests,
            generations=self.generations + other.generations,
            missing=self.missing + other.missing,
            blank_generations=self.blank_generations + other.blank_generations,
            blank_requests=self.blank_requests + other.blank_requests,
            documents=self.documents + other.documents,
            blank_documents=self.blank_documents + other.blank_documents,
            budgets=tuple(sorted(set(self.budgets) | set(other.budgets))),
            budget_unknown=self.budget_unknown or other.budget_unknown,
        )
        for source in (self.unparsed, other.unparsed):
            for name, count in source.items():
                merged.unparsed[name] = merged.unparsed.get(name, 0) + count
        for source in (self.filtered, other.filtered):
            for name, count in source.items():
                merged.filtered[name] = merged.filtered.get(name, 0) + count
        return merged

    @property
    def budget(self) -> int | None:
        """The single budget in force, or None if it varied or is unknown."""
        if self.budget_unknown or len(self.budgets) != 1:
            return None
        return self.budgets[0]

    @property
    def blank_document_rate(self) -> float:
        return self.blank_documents / self.documents if self.documents else 0.0

    @property
    def blank_generation_rate(self) -> float:
        return self.blank_generations / self.generations if self.generations else 0.0

    @property
    def worst_unparsed(self) -> tuple[str | None, float]:
        """The filter that extracted nothing most often, by its own count."""
        best: tuple[str | None, float] = (None, 0.0)
        for name, count in sorted(self.unparsed.items()):
            denominator = self.filtered.get(name, 0)
            if not denominator:
                continue
            rate = count / denominator
            if rate > best[1]:
                best = (name, rate)
        return best

    def observation(self, task_name: str, world_size: int = 1) -> str | None:
        """What was observed, and what could cause it. Or None if unremarkable.

        Deliberately makes no claim about the score. Whether a blank
        generation counts as incorrect is decided by the task's own
        `process_results` and by whichever filter ran, neither of which is
        visible from here.
        """
        budget = (
            f" max_gen_toks was {self.budget} for this task."
            if self.budget is not None
            else ""
        )
        scope = f" Across {world_size} ranks." if world_size > 1 else ""
        causes = (
            " Common causes are a generation budget consumed before the answer"
            " (likely if the model emits a long chain of thought, since"
            " reasoning tokens count toward it), a stop sequence matching"
            " immediately, a refusal, or a provider returning no content."
        )

        if self.missing >= max(1, int(0.10 * self.requests)):
            return (
                f"{task_name}: {self.missing}/{self.requests} requests have no"
                f" recorded response at all. Results for this task may be"
                f" incomplete.{scope}"
            )
        if self.blank_document_rate >= _GENERATION_HEALTH_THRESHOLD:
            sampled = (
                f" {self.blank_generations}/{self.generations} individual"
                f" generations were empty."
                if self.generations > self.documents
                else ""
            )
            return (
                f"{task_name}: {self.blank_documents}/{self.documents}"
                f" ({self.blank_document_rate:.0%}) documents produced no text"
                f" in any of their requests.{sampled}{budget}{causes} How this"
                f" affects the reported metric depends on this task's filters"
                f" and scoring.{scope}"
            )
        if self.blank_generation_rate >= _GENERATION_HEALTH_THRESHOLD:
            return (
                f"{task_name}: {self.blank_generations}/{self.generations}"
                f" ({self.blank_generation_rate:.0%}) generations were empty,"
                f" across {self.documents} documents sampled more than"
                f" once.{budget}{causes}{scope}"
            )
        filter_name, rate = self.worst_unparsed
        if rate >= _GENERATION_HEALTH_THRESHOLD:
            return (
                f"{task_name}: the {filter_name!r} filter extracted no answer"
                f" from {self.unparsed[filter_name]}/"
                f"{self.filtered[filter_name]} ({rate:.0%}) responses."
                f"{budget} That is either output the filter does not match, or"
                f" generations cut off before the answer.{scope}"
            )
        return None


def assess_generation_health(instances: list[Instance]) -> GenerationHealth:
    """Describe a generative task's output. Counts only; no interpretation.

    Padding clones are excluded by honouring `repeats`: the evaluator appends
    one response per cloned request, and pads the final request to even out
    ranks, so responses beyond `repeats` are padding rather than data.
    """
    health = GenerationHealth()
    placeholder = _none_answer_placeholder()
    by_doc: dict[object, list[bool]] = {}
    budgets: set[int] = set()
    unknown_budget = False

    for instance in instances:
        health.requests += 1

        gen_kwargs = None
        arguments = instance.arguments
        if isinstance(arguments, tuple) and len(arguments) > 1:
            gen_kwargs = arguments[1]
        if isinstance(gen_kwargs, dict) and "max_gen_toks" in gen_kwargs:
            usable = _usable_budget(gen_kwargs["max_gen_toks"])
            if usable is None:
                unknown_budget = True
            else:
                budgets.add(usable)
        else:
            unknown_budget = True

        responses = instance.resps or []
        if instance.repeats:
            responses = responses[: instance.repeats]
        if not responses:
            health.missing += 1
            by_doc.setdefault(instance.doc_id, []).append(False)
            continue

        health.generations += len(responses)
        blanks = sum(1 for r in responses if _is_blank(r, placeholder))
        health.blank_generations += blanks
        request_blank = blanks == len(responses)
        if request_blank:
            health.blank_requests += 1
        by_doc.setdefault(instance.doc_id, []).append(request_blank)

        for name, filtered in (instance.filtered_resps or {}).items():
            health.filtered[name] = health.filtered.get(name, 0) + 1
            values = (
                list(filtered) if isinstance(filtered, (list, tuple)) else [filtered]
            )
            if values and all(_looks_unextracted(v) for v in values):
                health.unparsed[name] = health.unparsed.get(name, 0) + 1

    health.documents = len(by_doc)
    health.blank_documents = sum(1 for flags in by_doc.values() if flags and all(flags))
    health.budgets = tuple(sorted(budgets))
    health.budget_unknown = unknown_budget
    return health
