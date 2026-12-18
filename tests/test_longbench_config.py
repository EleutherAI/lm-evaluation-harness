from pathlib import Path

import pytest

from lm_eval.tasks import TaskManager


LONGBENCH_DIR = Path(__file__).parents[1] / "lm_eval" / "tasks" / "longbench"


@pytest.mark.parametrize(
    ("group", "tag", "count"),
    [("longbench", "longbench_tasks", 21), ("longbench_e", "longbench_tasks_e", 13)],
)
def test_longbench_group_includes_each_tagged_task_once(group, tag, count):
    # Reading the index avoids downloading datasets or importing optional scorers.
    manager = TaskManager(include_path=LONGBENCH_DIR, include_defaults=False)
    index = manager.task_index
    categories = index[group].cfg["task"]
    tasks = [task for category in categories for task in index[category].cfg["task"]]

    assert len(index[tag].tags) == count
    assert sorted(tasks) == sorted(index[tag].tags)
