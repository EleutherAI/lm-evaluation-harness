import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from lm_eval.loggers.evaluation_tracker import EvaluationTracker
from lm_eval.utils import get_file_task_name


@pytest.mark.parametrize(
    "model_args,task_name",
    [
        (
            "model=sn/mistral-7b-instruct,base_url=http://10.2.42.198:1234/v1",
            "gsm8k",
        ),
        (
            "pretrained=org/model:revision,dtype=float16",
            "mmmu_val:art_and_design",
        ),
        (
            "pretrained=org/model",
            "custom/subtask[card=cards.sst2]",
        ),
    ],
)
def test_evaluation_tracker_sanitizes_sample_and_result_paths(
    tmp_path: Path, model_args: str, task_name: str
) -> None:
    tracker = EvaluationTracker(output_path=str(tmp_path))
    tracker.general_config_tracker.log_experiment_args(
        model_source="local-chat-completions",
        model_args=model_args,
        system_instruction=None,
        chat_template=None,
        fewshot_as_multiturn=False,
    )

    samples = [
        {
            "doc_id": 0,
            "doc_hash": "a",
            "prompt_hash": "b",
            "target_hash": "c",
            "arguments": [("prompt", "continuation")],
            "resps": [["42"]],
            "filtered_resps": ["42"],
            "target": "42",
        }
    ]
    tracker.save_results_aggregated(
        results={"results": {task_name: {"acc": 1.0}}},
        samples={task_name: samples},
    )
    tracker.save_results_samples(task_name=task_name, samples=samples)

    model_dir = tmp_path / str(tracker.general_config_tracker.model_name_sanitized)
    assert model_dir.is_dir()
    result_files = list(model_dir.glob("results_*.json"))
    sample_files = list(model_dir.glob("samples_*.jsonl"))
    assert len(result_files) == 1
    assert len(sample_files) == 1
    for invalid_char in (":", "/", "\\", "[", "]"):
        assert invalid_char not in sample_files[0].name
    assert get_file_task_name(sample_files[0].name) == task_name


def test_save_results_samples_prevents_task_filename_collisions(tmp_path: Path) -> None:
    tracker = EvaluationTracker(output_path=str(tmp_path))
    tracker.general_config_tracker.log_experiment_args(
        model_source="hf",
        model_args="pretrained=org/model",
        system_instruction=None,
        chat_template=None,
        fewshot_as_multiturn=False,
    )

    def _sample(answer: str) -> dict:
        return {
            "doc_id": 0,
            "doc_hash": "a",
            "prompt_hash": "b",
            "target_hash": "c",
            "arguments": [("prompt", answer)],
            "resps": [[answer]],
            "filtered_resps": [answer],
            "target": answer,
        }

    names = ["babi:task1", "babi__task1", "babi/task1", "babi%3Atask1"]
    tracker.save_results_aggregated({"results": {n: {"acc": 1.0} for n in names}})
    for idx, name in enumerate(names):
        tracker.save_results_samples(name, [_sample(f"answer-{idx}")])

    model_dir = tmp_path / "org__model"
    files = sorted(model_dir.glob("samples_*.jsonl"))
    assert len(files) == len(names)
    recovered = {}
    for file_path in files:
        rows = [
            json.loads(line)["target"]
            for line in file_path.read_text(encoding="utf-8").splitlines()
        ]
        assert len(rows) == 1
        recovered[get_file_task_name(file_path.name)] = rows[0]

    assert recovered == {
        name: f"answer-{idx}" for idx, name in enumerate(names)
    }


def test_save_results_samples_standalone_and_posix_hub_path(tmp_path: Path) -> None:
    tracker = EvaluationTracker(output_path=str(tmp_path))
    tracker.general_config_tracker.log_experiment_args(
        model_source="hf",
        model_args="pretrained=org/model:v1",
        system_instruction=None,
        chat_template=None,
        fewshot_as_multiturn=False,
    )

    samples = [
        {
            "doc_id": 0,
            "doc_hash": "a",
            "prompt_hash": "b",
            "target_hash": "c",
            "arguments": [("p", "c")],
            "resps": [["ok"]],
            "filtered_resps": ["ok"],
            "target": "ok",
        }
    ]
    # Calling save_results_samples before save_results_aggregated must not fail on missing date_id
    tracker.save_results_samples(task_name="babi:task1", samples=samples)
    model_dir = tmp_path / "org__model__v1"
    assert len(list(model_dir.glob("samples_babi%3Atask1_*.jsonl"))) == 1

    mock_api = MagicMock()
    tracker.api = mock_api
    tracker.push_results_to_hub = True
    tracker.results_repo_private = "user/lm-eval-results-private"
    tracker.save_results_aggregated(results={"results": {}}, samples=None)

    upload_kwargs = mock_api.upload_file.call_args.kwargs
    assert "\\" not in upload_kwargs["path_in_repo"]
    assert upload_kwargs["path_in_repo"].startswith("org__model__v1/results_")
