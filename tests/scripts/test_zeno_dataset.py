import json

from lm_eval.loggers import EvaluationTracker
from scripts.zeno_visualize import generate_dataset


def test_multiple_choice_dataset_displays_logged_choices(tmp_path):
    prompt = "Which planet is closest to the Sun? "
    sample = {
        "doc_id": 0,
        "target": 1,
        "arguments": [(prompt, "Venus"), (prompt, "Mercury")],
        "resps": [[(-2.0, False)], [(-1.0, True)]],
        "filtered_resps": [(-2.0, False), (-1.0, True)],
    }
    tracker = EvaluationTracker(output_path=str(tmp_path / "results.json"))
    tracker.save_results_aggregated(results={})
    tracker.save_results_samples("planets", [sample])
    logged = json.loads(
        next(tmp_path.glob("samples_planets_*.jsonl")).read_text(encoding="utf-8")
    )

    frame = generate_dataset([logged], {"output_type": "multiple_choice"})

    assert frame.loc[0, "data"] == f"{prompt}\n\n- Venus\n- Mercury"
