from pathlib import Path
from unittest.mock import patch

import datasets
import pytest

from lm_eval.tasks import TaskManager
from lm_eval.tasks._yaml_loader import load_yaml


AFRIQA_PROMPTS = [f"prompt_{i}" for i in range(1, 6)]
AFRIQA_ROOT = (
    Path(__file__).resolve().parents[1] / "lm_eval" / "tasks" / "afrobench" / "afriqa"
)


@pytest.mark.parametrize("prompt_dir", AFRIQA_PROMPTS)
def test_afriqa_metric_list_types_and_regexes(prompt_dir):
    cfg = load_yaml(AFRIQA_ROOT / prompt_dir / "afriqa", resolve_func=False)
    metric_list = cfg["metric_list"]
    assert [m["metric"] for m in metric_list] == ["exact_match", "f1"]

    for metric_cfg in metric_list:
        assert metric_cfg["ignore_case"] is True
        assert metric_cfg["ignore_punctuation"] is True
        assert metric_cfg["regexes_to_ignore"] == [r"\.", ",", r"\$"]


def test_afriqa_task_loads_clean_metric_kwargs():
    mock_ds = datasets.DatasetDict(
        {
            "train": datasets.Dataset.from_list(
                [{"question_lang": "q", "context": "c", "answer_pivot": "100"}]
            ),
            "test": datasets.Dataset.from_list(
                [{"question_lang": "q", "context": "c", "answer_pivot": "1,000."}]
            ),
        }
    )
    tm = TaskManager()
    with patch("datasets.load_dataset", return_value=mock_ds):
        loaded = tm.load(["afriqa_bem_prompt_1"])
    task = loaded["tasks"]["afriqa_bem_prompt_1"]
    assert task._metric_fn_kwargs["exact_match"] == {
        "ignore_case": True,
        "ignore_punctuation": True,
        "regexes_to_ignore": [r"\.", ",", r"\$"],
    }
    res = task.process_results(mock_ds["test"][0], ["$1,000"])
    assert res["exact_match"] == pytest.approx(1.0)
    wrong = task.process_results(mock_ds["test"][0], ["2,000"])
    assert wrong["exact_match"] == pytest.approx(0.0)
