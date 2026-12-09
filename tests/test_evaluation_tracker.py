import copy
import json

from lm_eval.loggers.evaluation_tracker import EvaluationTracker


def test_saving_samples_preserves_results_for_repeated_export(tmp_path):
    tracker = EvaluationTracker(output_path=str(tmp_path / "results.json"))
    samples = [
        {
            "doc_hash": "doc",
            "prompt_hash": "prompt",
            "target_hash": "target",
            "arguments": [("prompt", "choice")],
            "resps": [[(-3.5, True)]],
            "filtered_resps": [(-3.5, True)],
            "target": 1,
        }
    ]
    original_samples = copy.deepcopy(samples)
    tracker.save_results_aggregated({"results": {}}, {"example": samples})

    tracker.save_results_samples("example", samples)
    tracker.save_results_samples("example", samples)

    assert samples == original_samples
    [sample_file] = tmp_path.glob("samples_example_*.jsonl")
    first, second = [
        json.loads(line)
        for line in sample_file.read_text(encoding="utf-8").splitlines()
    ]
    assert first == second
    assert first["arguments"] == {"gen_args_0": {"arg_0": "prompt", "arg_1": "choice"}}
    assert first["target"] == "1"
    assert first["resps"] == [[["-3.5", "True"]]]
