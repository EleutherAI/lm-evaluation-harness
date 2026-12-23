"""Tests for the SwanLab logger using a fake swanlab module (no network)."""

import logging
import sys

import pytest

from lm_eval.loggers import SwanlabLogger


class FakeConfig:
    def __init__(self):
        self.store = {}
        self.updates = []

    def __setitem__(self, key, value):
        self.store[key] = value

    def update(self, mapping):
        self.updates.append(mapping)
        self.store.update(mapping)


class FakeRun:
    def __init__(self):
        self.config = FakeConfig()


class FakeSwanlab:
    """Stand-in for the swanlab module that records every call."""

    def __init__(self, has_run=False):
        self._has_run = has_run
        self.run = FakeRun()
        self.init_calls = []
        self.log_calls = []
        self.finished = False

    def has_run(self):
        return self._has_run

    def get_run(self):
        return self.run

    def init(self, **kwargs):
        self.init_calls.append(kwargs)
        self._has_run = True
        return self.run

    def log(self, data, step=None):
        self.log_calls.append((data, step))

    def finish(self):
        self.finished = True


@pytest.fixture
def fake_swanlab(monkeypatch):
    module = FakeSwanlab()
    monkeypatch.setitem(sys.modules, "swanlab", module)
    return module


def make_results():
    return {
        "results": {
            "hellaswag": {
                "acc,none": 0.45,
                "acc_stderr,none": 0.01,
                "alias": "hswag",
                "acc_norm,none": "N/A",
            }
        },
        "groups": {},
        "configs": {"hellaswag": {"output_type": "multiple_choice"}},
        "config": {"batch_sizes": [1]},
    }


def test_init_forwards_args(fake_swanlab):
    SwanlabLogger({"project": "my-evals", "name": "run-1"})
    assert fake_swanlab.init_calls == [{"project": "my-evals", "name": "run-1"}]


def test_default_project(fake_swanlab):
    SwanlabLogger({})
    assert fake_swanlab.init_calls == [{"project": "lm-eval-harness"}]


def test_step_popped_from_init_args(fake_swanlab):
    swanlab_logger = SwanlabLogger({"project": "my-evals", "step": 3})
    assert swanlab_logger.step == 3
    assert "step" not in fake_swanlab.init_calls[0]


def test_reuses_active_run(monkeypatch):
    module = FakeSwanlab(has_run=True)
    monkeypatch.setitem(sys.modules, "swanlab", module)
    SwanlabLogger({"project": "my-evals"})
    assert module.init_calls == []
    assert module.run.config.store["FRAMEWORK"] == "lm-evaluation-harness"


def test_framework_set_on_fresh_run(fake_swanlab):
    swanlab_logger = SwanlabLogger({"project": "my-evals"})
    assert swanlab_logger.run.config.store["FRAMEWORK"] == "lm-evaluation-harness"


def test_post_init_deep_copies_results(fake_swanlab):
    results = make_results()
    swanlab_logger = SwanlabLogger({"project": "my-evals"})
    swanlab_logger.post_init(results)
    results["results"]["hellaswag"]["acc,none"] = 999
    assert swanlab_logger.results["results"]["hellaswag"]["acc,none"] == 0.45


def test_log_eval_result_flattens_metrics(fake_swanlab):
    swanlab_logger = SwanlabLogger({"project": "my-evals"})
    swanlab_logger.post_init(make_results())
    swanlab_logger.log_eval_result()

    assert fake_swanlab.log_calls == [
        (
            {
                "hellaswag/acc": 0.45,
                "hellaswag/acc_stderr": 0.01,
            },
            None,
        )
    ]


def test_log_eval_result_uses_step(fake_swanlab):
    swanlab_logger = SwanlabLogger({"project": "my-evals", "step": 7})
    swanlab_logger.post_init(make_results())
    swanlab_logger.log_eval_result()
    assert fake_swanlab.log_calls[0][1] == 7


def test_log_eval_result_updates_config(fake_swanlab):
    swanlab_logger = SwanlabLogger({"project": "my-evals"})
    swanlab_logger.post_init(make_results())
    swanlab_logger.log_eval_result()

    updates = swanlab_logger.run.config.updates
    assert updates == [
        {
            "task_configs": {"hellaswag": {"output_type": "multiple_choice"}},
            "cli_configs": {"batch_sizes": [1]},
        }
    ]


def test_log_eval_samples_warns_without_logging(fake_swanlab, caplog):
    swanlab_logger = SwanlabLogger({"project": "my-evals"})
    swanlab_logger.post_init(make_results())
    with caplog.at_level(logging.WARNING, logger="lm_eval.loggers.swanlab_logger"):
        swanlab_logger.log_eval_samples({"hellaswag": [{"doc_id": 0}]})
    assert any("not implemented" in r.message for r in caplog.records)
    assert fake_swanlab.log_calls == []


def test_finish(fake_swanlab):
    swanlab_logger = SwanlabLogger({"project": "my-evals"})
    swanlab_logger.finish()
    assert fake_swanlab.finished is True
