from pathlib import Path

import pytest
from datasets import Dataset, DownloadConfig

from lm_eval.tasks._yaml_loader import load_yaml
from lm_eval.tasks.mlqa.task import PARQUET_REVISION


MLQA_DIR = Path(__file__).parents[1] / "lm_eval" / "tasks" / "mlqa"


def write_example(path, sample_id, context, question):
    path.parent.mkdir(parents=True)
    Dataset.from_dict(
        {
            "id": [sample_id],
            "context": [context],
            "question": [question],
            "answers": [{"text": [context], "answer_start": [0]}],
        }
    ).to_parquet(path)


def test_mlqa_reloads_named_pairs_from_offline_hub_cache(tmp_path):
    hub_cache = tmp_path / "hub"
    snapshot = hub_cache / "datasets--facebook--mlqa" / "snapshots" / PARQUET_REVISION
    pairs = [("ar", "hi"), ("hi", "ar")]
    splits = ["test", "validation"]
    for context, question in pairs:
        for split in splits:
            directory = snapshot / f"mlqa.{context}.{question}" / split
            write_example(
                directory / "0000.parquet",
                f"{context}-{question}-{split}",
                context,
                question,
            )

    for context, question in pairs:
        config = load_yaml(MLQA_DIR / f"mlqa_{context}_{question}.yaml")
        config["dataset_kwargs"] = {
            "cache_dir": str(tmp_path / "datasets"),
            "download_config": DownloadConfig(
                cache_dir=hub_cache, local_files_only=True
            ),
        }
        task = config["class"](config=config)
        assert task.config.dataset_name == f"mlqa.{context}.{question}"
        assert list(task.dataset) == splits
        for split in splits:
            assert list(task.dataset[split]["id"]) == [f"{context}-{question}-{split}"]


@pytest.mark.parametrize("selector", ["data_dir", "data_files"])
def test_mlqa_uses_local_parquet_override(tmp_path, selector):
    directory = tmp_path / "data"
    files = {}
    for split in ("test", "validation"):
        path = directory / split / "0000.parquet"
        write_example(path, split, "ctx", "q")
        files[split] = str(path)
    config = load_yaml(MLQA_DIR / "mlqa_ar_hi.yaml")
    config["dataset_kwargs"] = {
        selector: str(directory) if selector == "data_dir" else files,
        "cache_dir": str(tmp_path / "datasets"),
        "download_config": DownloadConfig(
            cache_dir=tmp_path / "empty", local_files_only=True
        ),
    }
    task = config["class"](config=config)
    assert {s: list(rows["id"]) for s, rows in task.dataset.items()} == {
        "test": ["test"],
        "validation": ["validation"],
    }
