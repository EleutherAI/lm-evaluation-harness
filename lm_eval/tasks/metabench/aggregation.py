from __future__ import annotations

from typing import TYPE_CHECKING

from lm_eval.api.group import Group


if TYPE_CHECKING:
    from lm_eval.result_schema import _TaskMetrics


class MetaBenchGroup(Group):
    """Include GSM8K once per extraction while retaining the five-task mean."""

    def aggregate(self, task_metrics: dict[str, _TaskMetrics]) -> _TaskMetrics:
        choices = Group(self.name, self.alias, self.aggregate_metric_list)
        gsm8k = None
        for task in self.get_all_tasks():
            if task.task_name in {"metabench_gsm8k", "metabench_gsm8k_secondary"}:
                gsm8k = task.task_name
            else:
                choices.add(task)

        result = choices.aggregate(task_metrics)
        if gsm8k is None or gsm8k not in task_metrics:
            return result

        scores = task_metrics[gsm8k]
        gsm8k_size = scores.get("sample_len", 0)
        result["sample_len"] += gsm8k_size
        if any("acc,none" not in task_metrics.get(t, {}) for t in choices.child_names):
            return result

        # Project each extraction onto the same key as the multiple-choice
        # tasks for this group only. Keep the original task results intact.
        for extraction in ("strict-match", "flexible-extract"):
            key = f"exact_match,{extraction}"
            if key not in scores:
                continue
            aligned = {
                "sample_len": gsm8k_size,
                "acc,none": scores[key],
                "acc_stderr,none": scores.get(
                    f"exact_match_stderr,{extraction}", "N/A"
                ),
            }
            combined = super().aggregate({**task_metrics, gsm8k: aligned})
            result[f"acc,{extraction}"] = combined["acc,none"]
            result[f"acc_stderr,{extraction}"] = combined["acc_stderr,none"]
            result["sample_count"][f"acc,{extraction}"] = combined["sample_count"][
                "acc,none"
            ]

        return result
