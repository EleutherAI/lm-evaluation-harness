import json

import numpy as np

from lm_eval.loggers.evaluation_tracker import EvaluationTracker


def load_strict_json(text):
    def reject_nonfinite(token):
        raise ValueError(f"Non-standard JSON number: {token}")

    return json.loads(text, parse_constant=reject_nonfinite)


def test_aggregated_results_are_valid_json_when_metrics_are_nonfinite(tmp_path):
    tracker = EvaluationTracker(output_path=str(tmp_path / "results.json"))
    metrics = {
        "perplexity,none": float("inf"),
        "accuracy,none": np.float32(0.75),
        "failed_metric,none": float("nan"),
    }
    tracker.save_results_aggregated({"results": {"example": metrics}})

    [result_file] = tmp_path.glob("results_*.json")
    payload = load_strict_json(result_file.read_text(encoding="utf-8"))
    assert payload["results"]["example"] == {
        "perplexity,none": None,
        "accuracy,none": 0.75,
        "failed_metric,none": None,
    }
    assert np.isposinf(metrics["perplexity,none"])
    assert np.isnan(metrics["failed_metric,none"])


def test_samples_are_valid_json_when_metrics_are_nonfinite(tmp_path):
    tracker = EvaluationTracker(output_path=str(tmp_path / "results.json"))
    tracker.save_results_aggregated({"results": {}})
    tracker.save_results_samples(
        "example",
        [
            {
                "arguments": [("prefix", "target")],
                "resps": [[(-3.5, True)]],
                "filtered_resps": [(-3.5, True)],
                "target": "target",
                "metrics": (np.float32("-inf"), float("nan"), 0),
            }
        ],
    )

    [sample_file] = tmp_path.glob("samples_example_*.jsonl")
    sample = load_strict_json(sample_file.read_text(encoding="utf-8"))
    assert sample["metrics"] == [None, None, 0]
