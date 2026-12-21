import pytest

import lm_eval.api.task as task_module
from lm_eval.api.task import ConfigurableTask
from lm_eval.config.task import TaskConfig


class _KeyCaptured(Exception):
    pass


def _cache_key(monkeypatch, seed):
    def capture(file_name, cache):
        raise _KeyCaptured(file_name)

    monkeypatch.setattr(task_module, "load_from_cache", capture)
    task = object.__new__(ConfigurableTask)
    task._config = TaskConfig(task="demo", num_fewshot=2)
    task.set_fewshot_seed(seed)
    with pytest.raises(_KeyCaptured) as exc:
        task.build_all_requests(cache_requests=True)
    return exc.value.args[0]


def test_cache_key_depends_on_fewshot_seed(monkeypatch):
    assert _cache_key(monkeypatch, 1234) != _cache_key(monkeypatch, 42)
    assert _cache_key(monkeypatch, 42) == _cache_key(monkeypatch, 42)
