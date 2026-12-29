import json
from copy import deepcopy

from lm_eval.loggers.evaluation_tracker import EvaluationTracker


def test_saving_samples_preserves_inputs_and_repeated_exports(tmp_path):
    tracker = EvaluationTracker(output_path=str(tmp_path))
    tracker.save_results_aggregated(results={})
    sample = {
        "arguments": [("context", " A"), ("context", " B")],
        "resps": [[(-0.2, True)], [(-1.0, False)]],
        "filtered_resps": [(-0.2, True), (-1.0, False)],
        "target": 0,
    }
    original = deepcopy(sample)
    for name in ("first", "second"):
        tracker.save_results_samples(task_name=name, samples=[sample])

    first, second = sorted(tmp_path.rglob("samples_*.jsonl"))
    record = json.loads(first.read_text(encoding="utf-8"))
    assert record["arguments"]["gen_args_1"]["arg_1"] == " B"
    assert record["resps"][0] == [["-0.2", "True"]]
    assert record["target"] == "0"
    assert json.loads(second.read_text(encoding="utf-8")) == record
    assert sample == original
