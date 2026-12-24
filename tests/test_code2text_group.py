from pathlib import Path
from unittest.mock import MagicMock

import pytest

from lm_eval.api.group import Group
from lm_eval.api.task import Task
from lm_eval.tasks._yaml_loader import load_yaml


CODE2TEXT_DIR = (
    Path(__file__).parents[1] / "lm_eval" / "tasks" / "code_x_glue" / "code-text"
)


def test_code2text_group_reports_subtask_metric():
    """The group aggregates the metric under the name its subtasks report it."""
    group_config = load_yaml(CODE2TEXT_DIR / "_codexglue.yaml")
    leaf_config = load_yaml(CODE2TEXT_DIR / "_default_template_yaml")
    # tasks report a callable metric under the function's name
    metric_key = f"{leaf_config['metric_list'][0]['metric'].__name__},none"

    group = Group.from_config(group_config)
    task_metrics = {}
    for size, name in enumerate(group_config["task"], start=1):
        group.add(MagicMock(spec=Task, task_name=name))
        task_metrics[name] = {metric_key: 10.0 * size, "sample_len": size}

    result = group.aggregate(task_metrics)

    # weight_by_size: sum(10 * n * n) / sum(n) for n in 1..6
    assert result[metric_key] == pytest.approx(910 / 21)
