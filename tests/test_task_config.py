import json
from inspect import getsource

from lm_eval.config.task import TaskConfig
from lm_eval.loggers.evaluation_tracker import EvaluationTracker


def test_saved_results_include_custom_filter_source(tmp_path):
    def first_response(resps, docs):
        return [[responses[0]] for responses in resps]

    config = TaskConfig(
        filter_list=[
            {
                "name": "first",
                "filter": [{"function": "custom", "filter_fn": first_response}],
            }
        ]
    )
    tracker = EvaluationTracker(output_path=str(tmp_path / "results.json"))
    tracker.save_results_aggregated({"configs": {"example": config.to_dict()}})

    (results_file,) = tmp_path.glob("results_*.json")
    saved = json.loads(results_file.read_text(encoding="utf-8"))
    step = saved["configs"]["example"]["filter_list"][0]["filter"][0]
    assert step == {"function": "custom", "filter_fn": getsource(first_response)}
    step = config.to_dict(keep_callable=True)["filter_list"][0]["filter"][0]
    assert step["filter_fn"] is first_response
