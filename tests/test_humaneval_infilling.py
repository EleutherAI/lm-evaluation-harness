import json
from pathlib import Path

import datasets
import pytest

from lm_eval.tasks._yaml_loader import load_yaml


TASKS = {
    "multi_line_infilling.yaml": "HumanEval-MultiLineInfilling",
    "single_line_infilling.yaml": "HumanEval-SingleLineInfilling",
    "random_span_infilling.yaml": "HumanEval-RandomSpanInfilling",
    "random_span_infilling_light.yaml": "HumanEval-RandomSpanInfillingLight",
}


@pytest.mark.parametrize(("config_name", "subset"), TASKS.items())
def test_humaneval_infilling_loads_jsonl_subset(
    config_name: str, subset: str, tmp_path: Path
):
    config_path = Path("lm_eval/tasks/humaneval_infilling") / config_name
    config = load_yaml(config_path, resolve_func=False)

    assert config["dataset_path"] == "json"
    source = config["dataset_kwargs"]["data_files"]["test"]
    assert source.endswith(f"data/{subset}.jsonl")
    assert "/resolve/ad46002/" in source

    fixture = tmp_path / f"{subset}.jsonl"
    fixture.write_text(
        json.dumps(
            {
                "task_id": "HumanEval/0",
                "entry_point": "add",
                "prompt": "def add(a, b):\n    ",
                "suffix": "\n",
                "canonical_solution": "return a + b",
                "test": "assert add(1, 2) == 3",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    kwargs = config["dataset_kwargs"] | {"data_files": {"test": str(fixture)}}

    dataset = datasets.load_dataset(
        config["dataset_path"], cache_dir=tmp_path / "cache", **kwargs
    )

    assert dataset["test"][0]["task_id"] == "HumanEval/0"
    assert dataset["test"][0]["entry_point"] == "add"
