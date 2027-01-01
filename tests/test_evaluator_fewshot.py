import datasets
import pytest

from lm_eval import evaluator, tasks


@pytest.mark.parametrize(
    "num_fewshot,expected",
    [
        (None, {"pinned_zero": 0, "default_one": 1, "unset": 0}),
        (0, {"pinned_zero": 0, "default_one": 0, "unset": 0}),
        (2, {"pinned_zero": 0, "default_one": 2, "unset": 2}),
    ],
)
def test_simple_evaluate_fewshot_overrides(monkeypatch, num_fewshot, expected):
    """An explicit zero in a task config pins that task to zero-shot."""
    # Skip host diagnostics and DummyLM's tokenizer download.
    monkeypatch.setattr(evaluator, "add_env_info", lambda *args: None)
    monkeypatch.setattr(evaluator, "add_tokenizer_info", lambda *args: None)
    data = {
        "train": datasets.Dataset.from_dict({"q": ["1+1?", "2+2?"], "a": ["2", "4"]}),
        "test": datasets.Dataset.from_dict({"q": ["3+3?"], "a": ["6"]}),
    }
    config = {
        "custom_dataset": lambda **kwargs: data,
        "test_split": "test",
        "fewshot_split": "train",
        "fewshot_config": {"sampler": "first_n"},
        "output_type": "generate_until",
        "doc_to_text": "{{q}}",
        "doc_to_target": "{{a}}",
    }
    results = evaluator.simple_evaluate(
        model="dummy",
        tasks=[
            {**config, "task": "pinned_zero", "num_fewshot": 0},
            {**config, "task": "default_one", "num_fewshot": 1},
            {**config, "task": "unset"},
        ],
        task_manager=tasks.TaskManager(include_defaults=False),
        num_fewshot=num_fewshot,
        log_samples=True,
        bootstrap_iters=0,
    )

    assert results is not None
    assert results["n-shot"] == expected
    examples = ["1+1? 2", "2+2? 4"]
    for task, count in expected.items():
        prompt = results["samples"][task][0]["arguments"][0][0]
        assert prompt == "\n\n".join([*examples[:count], "3+3?"])
