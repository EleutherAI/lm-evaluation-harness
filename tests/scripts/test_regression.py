"""Exercise the regression script without fetching a model or dataset."""

import subprocess
import sys
from pathlib import Path

import pytest

from lm_eval._cli import HarnessCLI
from lm_eval.config import EvaluatorConfig
from scripts import regression


def parse(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["regression.py", *args])
    return regression.parse_args()


def test_eval_models_cli_and_tracker(tmp_path, monkeypatch):
    """Cross the actual CLI parsing and result serialization boundaries."""
    from lm_eval.loggers import EvaluationTracker

    monkeypatch.chdir(tmp_path)
    args = parse(
        monkeypatch,
        "--models",
        "one/model,two/model",
        "--tasks",
        "boolq,wikitext",
        "--model_args",
        "dtype=float32,revision=v2,pretrained=ignored",
        "--num_fewshot",
        "2",
        "--limit",
        "0.5",
    )
    scores = {"one/model": 0.0, "two/model": 0.75}

    def evaluate(command, *, cwd, check):
        assert check and cwd == tmp_path
        assert command[:4] == [sys.executable, "-m", "lm_eval", "run"]
        monkeypatch.setattr(sys, "argv", command[2:])
        parsed = EvaluatorConfig.from_cli(HarnessCLI().parse_args())
        assert parsed.model == "hf"
        assert parsed.tasks == args.tasks
        assert parsed.num_fewshot == 2
        assert parsed.batch_size == "auto"
        assert parsed.limit == 0.5
        model = parsed.model_args["pretrained"]
        assert parsed.model_args == {
            "pretrained": model,
            "dtype": "float32",
            "revision": "v2",
        }
        tracker = EvaluationTracker(output_path=parsed.output_path)
        tracker.save_results_aggregated(
            {
                "results": {
                    "boolq": {"acc,none": scores[model], "acc_stderr,none": "N/A"}
                }
            }
        )

    monkeypatch.setattr(subprocess, "run", evaluate)
    results, _ = regression.eval_models(args, "current", tmp_path)
    assert regression.format_value(args, results, "one/model", "boolq") == "0.00"
    assert regression.format_value(args, results, "two/model", "boolq") == "75.00"
    assert regression.format_value(args, results, "one/model", "wikitext") == "N/A"


@pytest.mark.parametrize("count", [0, 2])
def test_reject_missing_or_ambiguous_output(tmp_path, monkeypatch, count):
    monkeypatch.chdir(tmp_path)
    args = parse(monkeypatch, "--models", "gpt2", "--tasks", "boolq")
    stale = tmp_path / "data" / "regression" / "results_old.json"
    stale.parent.mkdir(parents=True)
    stale.write_text("{}", encoding="utf-8")

    def evaluate(command, **kwargs):
        output = Path(command[command.index("--output_path") + 1])
        for i in range(count):
            output.with_name(f"results_{i}.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(subprocess, "run", evaluate)
    with pytest.raises(RuntimeError, match=f"found {count}"):
        regression.eval_models(args, "current", tmp_path)


def test_eval_failure_propagates(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = parse(monkeypatch, "--models", "gpt2")

    def fail(command, *, check, cwd):
        assert check
        raise subprocess.CalledProcessError(2, command)

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        regression.eval_models(args, "current", tmp_path)


def test_metrics_and_deltas(monkeypatch):
    args = parse(monkeypatch, "--acc_norm")
    first = {
        "gpt2": {
            "boolq": {"acc,none": 0.25, "acc_stderr,none": 0.02},
            "piqa": {"acc,none": 0.5, "acc_norm,none": 0.4},
            "wikitext": {"word_perplexity,none": 12.5},
        }
    }
    second = {
        "gpt2": {
            "boolq": {"acc,none": 0.3},
            "piqa": {"acc,none": 0.45},
            "wikitext": {"word_perplexity,none": 10.0},
        }
    }
    assert regression.format_value(args, first, "gpt2", "boolq") == "25.00 ± 2.00"
    assert regression.format_value(args, first, "gpt2", "piqa") == "40.00"
    assert regression.format_value(args, first, "gpt2", "wikitext") == "12.50"
    assert regression.format_diff(args, first, second, "gpt2", "boolq") == "**+5.00**"
    assert regression.format_diff(args, first, second, "gpt2", "wikitext") == "-2.50"
    assert regression.format_diff(args, first, second, "gpt2", "piqa") == "N/A"
    assert regression.format_diff(args, first, {}, "gpt2", "boolq") == "N/A"
    raw = parse(monkeypatch, "--acc_norm", "False")
    assert regression.format_value(raw, first, "gpt2", "piqa") == "50.00"


def test_task_patterns_use_the_current_index(tmp_path, monkeypatch):
    from lm_eval import tasks

    for name in ["example_a", "example_b"]:
        (tmp_path / f"{name}.yaml").write_text(f"task: {name}\n", encoding="utf-8")
    manager = tasks.TaskManager(include_defaults=False, include_path=tmp_path)
    monkeypatch.setattr(tasks, "TaskManager", lambda: manager)
    expected = ["example_a", "example_b"]
    assert parse(monkeypatch, "--tasks", "example_*,example_a").tasks == expected
    assert parse(monkeypatch, "--tasks", "all_tasks").tasks == expected
    with pytest.raises(SystemExit, match="2"):
        parse(monkeypatch, "--tasks", "example_*,missing_*")


def test_revision_cleanup_on_failure(monkeypatch):
    calls = []

    def git(*args):
        calls.append(args)
        return "abc123"

    monkeypatch.setattr(regression, "git", git)
    with (
        pytest.raises(RuntimeError, match="evaluation failed"),
        regression.revision_tree("test/compare") as tree,
    ):
        raise RuntimeError("evaluation failed")

    assert calls == [
        ("rev-parse", "--verify", "--end-of-options", "test/compare^{commit}"),
        ("worktree", "add", "--detach", tree, "abc123"),
        ("worktree", "remove", tree),
    ]
