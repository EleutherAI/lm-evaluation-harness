import runpy
import shutil
from pathlib import Path

import datasets
import pytest

from lm_eval.tasks._yaml_loader import load_yaml


@pytest.mark.parametrize(
    "variant",
    [
        "nonparallel_cloze",
        "nonparallel_generation",
        "parallel_cloze",
        "parallel_generation",
    ],
)
def test_global_piqa_regeneration_preserves_tasks_and_metrics(
    variant, tmp_path, monkeypatch
):
    source = Path(__file__).resolve().parents[1] / "lm_eval/tasks/global_piqa" / variant
    group_file = f"_global_piqa_{variant}.yaml"
    expected = load_yaml(source / group_file)
    subsets = [entry["task_alias"] for entry in expected["task"]]
    monkeypatch.setattr(datasets, "get_dataset_config_names", lambda _: subsets)

    script = shutil.copy(source / "_generate_config.py", tmp_path)
    runpy.run_path(str(script), run_name="__main__")

    generated = load_yaml(tmp_path / group_file)
    assert generated["group"] == expected["group"]
    assert generated["task"] == expected["task"]
    assert generated["aggregate_metric_list"] == expected["aggregate_metric_list"]
    for entry in expected["task"]:
        path = tmp_path / f"{entry['task_alias']}.yaml"
        assert load_yaml(path, recursive=False)["task"] == entry["task"]
