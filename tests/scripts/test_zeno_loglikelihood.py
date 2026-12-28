import json

import pytest

from lm_eval.loggers import EvaluationTracker


pytest.importorskip("zeno_client")
from scripts.zeno_visualize import generate_system_df


@pytest.mark.parametrize(("greedy", "label"), [(True, "correct"), (False, "incorrect")])
def test_loglikelihood_output_from_logged_sample(tmp_path, greedy, label):
    response = (-1.0, greedy)
    sample = {
        "doc_id": 0,
        "arguments": [("Hello", " world")],
        "target": " world",
        "resps": [[response]],
        "filtered_resps": [response],
        "acc": int(greedy),
    }
    tracker = EvaluationTracker(output_path=str(tmp_path / "results.json"))
    tracker.save_results_aggregated(results={})
    tracker.save_results_samples("completion", [sample])
    log = next(tmp_path.glob("samples_completion_*.jsonl"))
    logged = json.loads(log.read_text(encoding="utf-8"))

    config = {"output_type": "loglikelihood", "metric_list": [{"metric": "acc"}]}
    frame = generate_system_df([logged], config)
    assert frame.loc[0, "output"] == label
    assert frame.loc[0, "acc"] == int(greedy)


def test_loglikelihood_output_from_native_booleans():
    rows = [
        {"doc_id": 0, "filtered_resps": [[-1.0, True]]},
        {"doc_id": 1, "filtered_resps": [[-1.0, False]]},
    ]
    frame = generate_system_df(
        rows, {"output_type": "loglikelihood", "metric_list": []}
    )
    assert frame["output"].tolist() == ["correct", "incorrect"]
