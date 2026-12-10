from pathlib import Path

from lm_eval.tasks._yaml_loader import load_yaml


SUMMARIZATION_DIR = (
    Path(__file__).parents[1]
    / "lm_eval"
    / "tasks"
    / "darija_bench"
    / "darija_summarization"
)


def test_summarization_task_aggregates_metrics_like_its_group():
    """Run on its own, the task aggregates each metric the way its group does."""
    task = load_yaml(SUMMARIZATION_DIR / "summarization.yaml", resolve_func=False)
    group = load_yaml(
        SUMMARIZATION_DIR / "summarization_darija.yaml", resolve_func=False
    )

    assert all("aggregation" in metric for metric in task["metric_list"])
    assert task["metric_list"] == group["metric_list"]
