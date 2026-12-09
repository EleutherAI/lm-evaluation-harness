import json
import sys
from unittest.mock import patch

import pytest

from lm_eval.__main__ import cli_evaluate
from lm_eval.evaluator import evaluate
from lm_eval.loggers import EvaluationTracker
from lm_eval.models.dummy import DummyLM
from lm_eval.rescore import rescore
from lm_eval.tasks import TaskManager


@pytest.fixture
def recorded_run(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "dataset_cache"))
    data = tmp_path / "data.jsonl"
    data.write_text(
        '{"question": "First?", "answer": "lol"}\n'
        '{"question": "Second?", "answer": "no"}\n',
        encoding="utf-8",
    )
    (tmp_path / "test_rescore.yaml").write_text(
        f"""
task: test_rescore
dataset_path: json
dataset_kwargs:
  data_files:
    test: {data}
test_split: test
output_type: generate_until
doc_to_text: "{{{{question}}}}"
doc_to_target: "{{{{answer}}}}"
generation_kwargs:
  until: ["END"]
repeats: 2
metric_list:
  - metric: exact_match
    aggregation: mean
    higher_is_better: true
filter_list:
  - name: first
    filter:
      - function: take_first
  - name: majority
    filter:
      - function: majority_vote
      - function: take_first
""",
        encoding="utf-8",
    )
    # Write the actual logging artifact rather than a hand-built approximation.
    manager = TaskManager(include_path=str(tmp_path), include_defaults=False)
    loaded = manager.load(["test_rescore"])
    loaded["tasks"]["test_rescore"].set_fewshot_seed(1234)
    loaded["tasks"]["test_rescore"].set_config("num_fewshot", 0)
    result = evaluate(lm=DummyLM(), task_dict=loaded, bootstrap_iters=0)
    assert result is not None
    samples = result.pop("samples")
    tracker = EvaluationTracker(output_path=str(tmp_path / "original.json"))
    tracker.save_results_aggregated(results=result, samples=samples)
    tracker.save_results_samples("test_rescore", samples["test_rescore"])
    [path] = tmp_path.glob("samples_test_rescore_*.jsonl")
    return manager, result, path


def test_rescore_cli_matches_inference(recorded_run, tmp_path, monkeypatch):
    _, original, path = recorded_run
    output = tmp_path / "rescored.json"
    # Old filtered values/scores shouldn't affect the new result; tolerate
    # records ordered by filter, doc or rank in the input artifact.
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        row["filtered_resps"] = ["incorrect"]
        row["exact_match"] = 0
    path.write_text("".join(json.dumps(row) + "\n" for row in reversed(rows)))

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lm-eval",
            "rescore",
            "--task",
            "test_rescore",
            "--samples_file",
            str(path),
            "--include_path",
            str(tmp_path),
            "--output_path",
            str(output),
        ],
    )
    with patch("lm_eval.api.registry.get_model", side_effect=AssertionError):
        cli_evaluate()
    rescored = json.loads(output.read_text())
    assert rescored["results"] == original["results"]
    assert rescored["results"]["test_rescore"]["exact_match,first"] == 0.5
    assert rescored["results"]["test_rescore"]["exact_match,majority"] == 0.5


@pytest.mark.parametrize(
    ("corruption", "error"),
    [
        ("missing", "missing doc_id 0"),
        ("duplicate", "duplicate doc_id 0"),
        ("different_docs", "dataset document does not match"),
        ("different_responses", "conflicting responses"),
        ("different_prompt", "expected logged text generation"),
        ("missing_filter", "inconsistent filter rows"),
    ],
)
def test_rescore_rejects_bad_samples(recorded_run, corruption, error):
    manager, _, path = recorded_run
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if corruption == "missing":
        rows = [row for row in rows if row["doc_id"] != 0]
    elif corruption == "duplicate":
        rows.append(rows[0])
    elif corruption == "different_docs":
        rows[0]["doc"] = {"question": "Different?", "answer": "no"}
    elif corruption == "different_responses":
        rows[0]["resps"] = [["different", "different"]]
    elif corruption == "different_prompt":
        rows[0]["arguments"]["gen_args_0"]["arg_0"] = "different"
    elif corruption == "missing_filter":
        rows.pop()
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    with pytest.raises(ValueError, match=error):
        rescore("test_rescore", path, task_manager=manager)


def test_rescore_requires_original_limit(recorded_run):
    manager, _, path = recorded_run
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows if row["doc_id"] == 0)
    )
    with pytest.raises(ValueError, match="missing doc_id 1"):
        rescore("test_rescore", path, task_manager=manager)
    result = rescore("test_rescore", path, task_manager=manager, limit=1)
    assert result["results"]["test_rescore"]["exact_match,first"] == 1.0
    assert result["n-samples"]["test_rescore"] == {"original": 2, "effective": 1}


def test_rescore_uses_current_target(recorded_run, tmp_path):
    _, _, path = recorded_run
    task_path = tmp_path / "test_rescore.yaml"
    task_path.write_text(
        task_path.read_text().replace(
            'doc_to_target: "{{answer}}"', 'doc_to_target: "never"'
        )
    )
    manager = TaskManager(include_path=str(tmp_path), include_defaults=False)
    result = rescore("test_rescore", path, task_manager=manager)
    assert result["results"]["test_rescore"]["exact_match,first"] == 0.0
