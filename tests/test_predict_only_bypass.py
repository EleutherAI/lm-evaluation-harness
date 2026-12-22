from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from lm_eval.api.task import ConfigurableTask
from lm_eval.evaluator import simple_evaluate
from lm_eval.tasks import TaskManager
from lm_eval.utils import make_table


if TYPE_CHECKING:
    from pathlib import Path


_OUTPUT_TYPE_SETTINGS: dict[str, dict[str, Any]] = {
    "loglikelihood": {
        "doc_to_text": "{{question}}",
        "doc_to_target": " {{answer}}",
        "metric_list": [{"metric": "acc"}],
    },
    "loglikelihood_rolling": {
        "doc_to_text": "",
        "doc_to_target": "{{text}}",
        "metric_list": [{"metric": "word_perplexity"}],
    },
    "multiple_choice": {
        "doc_to_text": "{{question}}",
        "doc_to_choice": "choices",
        "doc_to_target": "label",
        "metric_list": [{"metric": "acc"}],
    },
    "generate_until": {
        "doc_to_text": "{{question}}",
        "doc_to_target": "{{answer}}",
        "generation_kwargs": {"until": ["\n"], "max_gen_toks": 4},
        "metric_list": [{"metric": "exact_match"}],
    },
}

_DOCS: dict[str, list[dict[str, Any]]] = {
    "loglikelihood": [
        {"question": "Q1:", "answer": "A1"},
        {"question": "Q2:", "answer": "A2"},
    ],
    "loglikelihood_rolling": [
        {"text": "the quick brown fox"},
        {"text": "jumps over the lazy dog"},
    ],
    "multiple_choice": [
        {"question": "Q1:", "choices": ["yes", "no"], "label": 0},
        {"question": "Q2:", "choices": ["yes", "no"], "label": 1},
    ],
    "generate_until": [
        {"question": "Q1:", "answer": "A1"},
        {"question": "Q2:", "answer": "A2"},
    ],
}


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return path


def _task_config(name: str, output_type: str, data_file: Path) -> dict[str, Any]:
    config: dict[str, Any] = {
        "task": name,
        "dataset_path": "json",
        "dataset_kwargs": {"data_files": {"test": data_file.as_posix()}},
        "test_split": "test",
        "output_type": output_type,
        "metadata": {"version": 1.0},
    }
    config.update(_OUTPUT_TYPE_SETTINGS[output_type])
    return config


def _write_yaml(path: Path, config: dict[str, Any]) -> Path:
    # JSON is a subset of YAML, so this avoids manual quoting of paths/templates.
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return path


def _make_task_manager(tmp_path: Path) -> TaskManager:
    return TaskManager(include_path=str(tmp_path), include_defaults=False)


def _run_predict_only(tm: TaskManager, tasks: list[str]) -> dict[str, Any]:
    results = simple_evaluate(
        model="dummy",
        tasks=tasks,
        task_manager=tm,
        predict_only=True,
        bootstrap_iters=0,
    )
    assert results is not None
    return results


@pytest.mark.parametrize(
    "output_type",
    ["loglikelihood", "loglikelihood_rolling", "multiple_choice", "generate_until"],
)
def test_predict_only_records_bypass_across_all_output_types(
    tmp_path: Path, output_type: str
) -> None:
    task_name = f"bypass_{output_type}"
    data_file = _write_jsonl(tmp_path / f"{task_name}.jsonl", _DOCS[output_type])
    _write_yaml(
        tmp_path / f"{task_name}.yaml",
        _task_config(task_name, output_type, data_file),
    )
    tm = _make_task_manager(tmp_path)

    results = _run_predict_only(tm, [task_name])

    task_results = results["results"][task_name]
    assert task_results["bypass,none"] == 999
    assert task_results["sample_len"] == 2
    assert results["n-samples"][task_name] == {"original": 2, "effective": 2}

    samples = results["samples"][task_name]
    assert len(samples) == 2
    for sample in samples:
        assert sample["metrics"] == ["bypass"]
        assert sample["bypass"] is None

    table = make_table(results)
    assert task_name in table
    assert "bypass" in table


def test_predict_only_multiple_choice_unlabeled_target_none(tmp_path: Path) -> None:
    task_name = "bypass_unlabeled_mc"
    rows: list[dict[str, Any]] = [
        {"question": "Q1:", "choices": ["yes", "no"], "gold": None},
        {"question": "Q2:", "choices": ["yes", "no"], "gold": None},
    ]
    data_file = _write_jsonl(tmp_path / f"{task_name}.jsonl", rows)
    config = _task_config(task_name, "multiple_choice", data_file)
    # Direct feature lookup (not a Jinja template) so the raw None is returned.
    config["doc_to_target"] = "gold"
    _write_yaml(tmp_path / f"{task_name}.yaml", config)
    tm = _make_task_manager(tmp_path)

    results = _run_predict_only(tm, [task_name])

    assert results["results"][task_name]["bypass,none"] == 999
    assert results["results"][task_name]["sample_len"] == 2
    assert results["n-samples"][task_name]["effective"] == 2

    samples = results["samples"][task_name]
    assert len(samples) == 2
    for sample in samples:
        assert sample["target"] is None
        assert sample["metrics"] == ["bypass"]


def test_predict_only_custom_callable_process_results(tmp_path: Path) -> None:
    def _scorer(doc: dict[str, Any], results: list[Any]) -> dict[str, Any]:
        raise AssertionError("should not score")

    data_file = _write_jsonl(tmp_path / "custom_scorer.jsonl", _DOCS["loglikelihood"])
    config = _task_config("bypass_custom_scorer", "loglikelihood", data_file)
    config["process_results"] = _scorer
    task = ConfigurableTask(config=config)

    doc = _DOCS["loglikelihood"][0]
    task.override_metric("bypass")

    assert task.process_results(doc, [(0.0, False)]) == {"bypass": None}


def test_predict_only_group_preserves_subtask_sample_len(tmp_path: Path) -> None:
    subtask_names = ["bypass_grp_a", "bypass_grp_b"]
    for name in subtask_names:
        data_file = _write_jsonl(tmp_path / f"{name}.jsonl", _DOCS["multiple_choice"])
        _write_yaml(
            tmp_path / f"{name}.yaml",
            _task_config(name, "multiple_choice", data_file),
        )
    _write_yaml(
        tmp_path / "grp.yaml",
        {
            "group": "grp",
            "task": subtask_names,
            "aggregate_metric_list": [{"metric": "acc"}],
            "metadata": {"version": 1.0},
        },
    )
    tm = _make_task_manager(tmp_path)

    results = _run_predict_only(tm, ["grp"])

    for name in subtask_names:
        assert results["results"][name]["bypass,none"] == 999
        assert results["results"][name]["sample_len"] == 2
    assert results["groups"]["grp"]["sample_len"] == 4


def test_mixed_bypass_and_acc_metrics_still_computes_acc(tmp_path: Path) -> None:
    data_file = _write_jsonl(tmp_path / "mixed.jsonl", _DOCS["multiple_choice"])
    config = _task_config("mixed_bypass_mc", "multiple_choice", data_file)
    config["metric_list"] = [{"metric": "bypass"}, {"metric": "acc"}]
    task = ConfigurableTask(config=config)

    doc = _DOCS["multiple_choice"][0]
    metrics = task.process_results(doc, [(0.0, True), (-5.0, False)])
    assert metrics == {"acc": 1.0}


def test_predict_only_generate_until_with_doc_to_choice_target_none(
    tmp_path: Path,
) -> None:
    task_name = "bypass_gen_choice_none"
    rows: list[dict[str, Any]] = [
        {"question": "Q1:", "choices": ["yes", "no"], "gold": None},
        {"question": "Q2:", "choices": ["yes", "no"], "gold": None},
    ]
    data_file = _write_jsonl(tmp_path / f"{task_name}.jsonl", rows)
    config = _task_config(task_name, "generate_until", data_file)
    config["doc_to_choice"] = "choices"
    config["doc_to_target"] = "gold"
    _write_yaml(tmp_path / f"{task_name}.yaml", config)
    tm = _make_task_manager(tmp_path)

    results = _run_predict_only(tm, [task_name])

    assert results["results"][task_name]["bypass,none"] == 999
    assert results["results"][task_name]["sample_len"] == 2
    assert results["n-samples"][task_name]["effective"] == 2
