from pathlib import Path
from unittest.mock import Mock, patch

from datasets.utils.metadata import MetadataConfigs
from huggingface_hub import DatasetCard

from lm_eval.loggers.evaluation_tracker import EvaluationTracker


def test_card_keeps_dated_sample_splits_for_repeated_task(monkeypatch):
    older = "2026-01-01T12-00-00"
    newer = "2026-01-02T12-00-00"
    old_file = f"samples_task_{older}.jsonl"
    new_file = f"samples_task_{newer}.jsonl"
    tracker = EvaluationTracker(hub_results_org="example")
    tracker.api = Mock()
    tracker.api.list_repo_files.return_value = [
        f"model/{new_file}",
        f"model/{old_file}",
        f"model/results_{newer}.json",
        f"model/results_{older}.json",
    ]
    monkeypatch.setattr(
        "lm_eval.loggers.evaluation_tracker.load_dataset",
        Mock(return_value={"results": [{"task": {"acc": 1.0}}]}),
    )

    with patch.object(DatasetCard, "push_to_hub", autospec=True) as push:
        tracker.recreate_metadata_card()

    card = push.call_args.args[0]
    configs = MetadataConfigs.from_dataset_card_data(card.data)
    splits = configs["model__task"]["data_files"]
    assert sorted((item["split"], Path(item["path"][0]).name) for item in splits) == [
        (older.replace("-", "_"), old_file),
        (newer.replace("-", "_"), new_file),
        ("latest", new_file),
    ]
