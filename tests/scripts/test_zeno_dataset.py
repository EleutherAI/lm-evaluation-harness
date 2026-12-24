import json

import pytest

from lm_eval.loggers import EvaluationTracker
from scripts.zeno_visualize import generate_dataset, generate_system_df


@pytest.mark.parametrize("mutual_info", [False, True])
@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        (
            [("Which planet?", "Venus"), ("Which planet?", "Mercury")],
            "Which planet?\n\n- Venus\n- Mercury",
        ),
        (
            [("Venus", " is nearest."), ("Mercury", " is nearest.")],
            "- Venus is nearest.\n- Mercury is nearest.",
        ),
        ([("", "Venus"), ("", "Mercury")], "\n\n- Venus\n- Mercury"),
    ],
    ids=["shared-prompt", "multiple-inputs", "empty-prompt"],
)
def test_multiple_choice_dataset_displays_logged_choices(
    tmp_path, arguments, expected, mutual_info
):
    config = {"output_type": "multiple_choice", "metric_list": []}
    scores = [(-2.0, False), (-1.0, True)]
    if mutual_info:
        arguments = [*arguments, ("", "Venus"), ("", "Mercury")]
        scores += [(-3.0, False), (-4.0, False)]
        config["metric_list"].append({"metric": "acc_mutual_info"})
    sample = {
        "doc_id": 0,
        "target": 1,
        "arguments": arguments,
        "resps": [[score] for score in scores],
        "filtered_resps": scores,
    }
    if mutual_info:
        sample["acc_mutual_info"] = 0.0
    tracker = EvaluationTracker(output_path=str(tmp_path / "results.json"))
    tracker.save_results_aggregated(results={})
    tracker.save_results_samples("planets", [sample])
    logged = json.loads(
        next(tmp_path.glob("samples_planets_*.jsonl")).read_text(encoding="utf-8")
    )

    frame = generate_dataset([logged], config)
    system = generate_system_df([logged], config)

    assert frame.loc[0, "data"] == expected
    assert system.loc[0, "num_answers"] == 2
    assert system.loc[0, "output"] == "-2.0, -1.0"
    if mutual_info:
        assert system.loc[0, "acc_mutual_info"] == 0.0
