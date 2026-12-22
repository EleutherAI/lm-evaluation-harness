from pathlib import Path
from shutil import copytree
from unittest.mock import patch

from lm_eval.tasks._yaml_loader import load_yaml


CAREQA_DIR = Path(__file__).parents[1] / "lm_eval" / "tasks" / "careqa"


def test_careqa_perplexity_does_not_load_generation_metrics(tmp_path):
    # Use a fresh module path even if another test already loaded careqa_open.
    task_dir = copytree(CAREQA_DIR, tmp_path / "careqa")
    with patch("evaluate.load") as load_metric:
        cfg = load_yaml(task_dir / "careqa_open_perplexity.yaml")
        doc = {"answer": "café au lait"}
        assert cfg["doc_to_target"](doc) == doc["answer"]
        assert cfg["process_results"](doc, [-4.0]) == {
            "word_perplexity": (-4.0, 3),
            "byte_perplexity": (-4.0, 13),
            "bits_per_byte": (-4.0, 13),
        }
        load_metric.assert_not_called()


def test_careqa_open_tasks_share_dataset_and_prompt():
    generation = load_yaml(CAREQA_DIR / "careqa_open.yaml", resolve_func=False)
    perplexity = load_yaml(
        CAREQA_DIR / "careqa_open_perplexity.yaml", resolve_func=False
    )
    for key in ("dataset_path", "dataset_name", "test_split", "description"):
        assert generation[key] == perplexity[key]
