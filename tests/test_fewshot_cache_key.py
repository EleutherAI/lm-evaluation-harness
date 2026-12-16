"""The request cache key has to record the few-shot sampling state.

Two runs of the same task that differ only in the few-shot seed, or only in the
pinned ``fewshot_indices``, put different examples in the prompt. They must not
share cached instances, or the second run silently reports a score computed over
the first run's prompts.
"""

import json

import pytest

from lm_eval.api.task import ConfigurableTask


def build_task(tmp_path, *, fewshot_indices=None, num_fewshot=2):
    train = [{"question": f"q{i}", "answer": f"a{i}"} for i in range(8)]
    test = [{"question": "tq", "answer": "ta"}]
    for name, rows in (("train.json", train), ("test.json", test)):
        (tmp_path / name).write_text(json.dumps(rows))

    config = {
        "task": "cache_key_probe",
        "dataset_path": "json",
        "dataset_kwargs": {
            "data_files": {
                "train": str(tmp_path / "train.json"),
                "test": str(tmp_path / "test.json"),
            }
        },
        "training_split": "train",
        "test_split": "test",
        "doc_to_text": "{{question}}",
        "doc_to_target": "{{answer}}",
        "num_fewshot": num_fewshot,
        "output_type": "generate_until",
        "generation_kwargs": {"until": ["\n"], "do_sample": False},
        "metric_list": [{"metric": "exact_match", "aggregation": "mean"}],
    }
    if fewshot_indices is not None:
        config["fewshot_config"] = {"fewshot_indices": fewshot_indices}
    return ConfigurableTask(config=config)


def request_cache_key(task, monkeypatch, seed):
    """Run build_all_requests with a seed and return the cache key it used."""
    seen = {}

    def fake_load_from_cache(*, file_name, cache):
        seen["key"] = file_name
        return None

    monkeypatch.setattr("lm_eval.api.task.load_from_cache", fake_load_from_cache)
    monkeypatch.setattr("lm_eval.api.task.save_to_cache", lambda **kwargs: None)

    task.set_fewshot_seed(seed)
    task.build_all_requests(cache_requests=True)
    return seen["key"]


def test_seed_changes_the_key(tmp_path, monkeypatch):
    task = build_task(tmp_path)

    first = request_cache_key(task, monkeypatch, seed=1)
    second = request_cache_key(task, monkeypatch, seed=2)

    assert first != second


def test_same_seed_keeps_the_key(tmp_path, monkeypatch):
    task = build_task(tmp_path)

    first = request_cache_key(task, monkeypatch, seed=7)
    second = request_cache_key(task, monkeypatch, seed=7)

    assert first == second


def test_pinned_indices_change_the_key(tmp_path, monkeypatch):
    pinned = build_task(tmp_path, fewshot_indices=[0, 1])
    other = build_task(tmp_path, fewshot_indices=[2, 3])

    first = request_cache_key(pinned, monkeypatch, seed=7)
    second = request_cache_key(other, monkeypatch, seed=7)

    assert first != second


@pytest.mark.parametrize("seed", [1, 2])
def test_zero_shot_key_does_not_depend_on_the_seed(tmp_path, monkeypatch, seed):
    task = build_task(tmp_path, num_fewshot=0)

    assert "fewshot_seed" not in request_cache_key(task, monkeypatch, seed=seed)
