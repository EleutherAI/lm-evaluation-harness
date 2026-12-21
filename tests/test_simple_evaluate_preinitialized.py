"""Tests for passing pre-initialized LM instances to simple_evaluate()."""

from __future__ import annotations

import logging
from typing import Any

import datasets
import pytest

from lm_eval.api.model import LM
from lm_eval.api.task import ConfigurableTask
from lm_eval.evaluator import simple_evaluate
from lm_eval.tasks import TaskManager


class _FakeDevice:
    """Minimal stand-in for torch.device without requiring torch."""

    def __init__(self, spec: str) -> None:
        self._spec = spec

    def __str__(self) -> str:
        return self._spec


class _PreinitializedLM(LM):
    """Minimal LM mimicking HFLM's read-only batch_size/device properties."""

    def __init__(
        self,
        *,
        batch_size: int | str = 1,
        max_batch_size: int | None = 64,
        device: Any = None,
    ) -> None:
        super().__init__()
        self.batch_size_per_gpu = batch_size
        self.max_batch_size = max_batch_size
        self._device = device

    @property
    def batch_size(self) -> int | str:
        return self.batch_size_per_gpu

    def loglikelihood(self, requests):
        return [(-1.0, True) for _ in requests]

    def loglikelihood_rolling(self, requests):
        return [-1.0 for _ in requests]

    def generate_until(self, requests):
        return ["ok" for _ in requests]


class _BareLM(LM):
    """Minimal LM with no batch_size attribute and default device=None."""

    def loglikelihood(self, requests):
        return [(-1.0, True) for _ in requests]

    def loglikelihood_rolling(self, requests):
        return [-1.0 for _ in requests]

    def generate_until(self, requests):
        return ["ok" for _ in requests]


class _NotImplementedPropsLM(_BareLM):
    """Minimal LM mimicking AnthropicLM/TextSynthLM properties raising NotImplementedError."""

    @property
    def batch_size(self):
        raise NotImplementedError("No support for batch_size.")

    @property
    def device(self):
        raise NotImplementedError("No support for device.")


def _make_dummy_task() -> ConfigurableTask:
    data = datasets.DatasetDict(
        {
            "test": datasets.Dataset.from_list(
                [{"question": "1+1=", "choices": ["2", "3"], "label": 0}]
            )
        }
    )
    return ConfigurableTask(
        config={
            "task": "dummy_preinit_task",
            "test_split": "test",
            "output_type": "multiple_choice",
            "doc_to_text": "{{question}}",
            "doc_to_target": "label",
            "doc_to_choice": "choices",
            "metric_list": [
                {"metric": "acc", "aggregation": "mean", "higher_is_better": True}
            ],
            "custom_dataset": lambda **kwargs: data,
        }
    )


def _evaluator_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == "lm_eval.evaluator" and record.levelno == logging.WARNING
    ]


def test_preinitialized_lm_warns_when_batch_size_passed(caplog):
    lm = _PreinitializedLM(batch_size=1, device=_FakeDevice("cuda:0"))
    task = _make_dummy_task()

    with caplog.at_level(logging.WARNING, logger="lm_eval.evaluator"):
        results = simple_evaluate(
            model=lm,
            tasks=[task],
            batch_size=64,
            bootstrap_iters=0,
            task_manager=TaskManager(include_defaults=False),
        )

    assert results is not None
    # Pre-initialized model must not be silently mutated.
    assert lm.batch_size == 1
    # Config must reflect the model's effective settings, not ignored kwargs.
    assert results["config"]["batch_size"] == 1
    assert results["config"]["device"] == "cuda:0"

    warnings = _evaluator_warnings(caplog)
    assert len(warnings) == 1
    msg = warnings[0]
    assert "batch_size=64" in msg
    assert "_PreinitializedLM" in msg
    assert "batch_size=1" in msg


def test_preinitialized_lm_warns_for_all_ignored_init_args(caplog):
    lm = _PreinitializedLM(
        batch_size=4, max_batch_size=64, device=_FakeDevice("cuda:0")
    )
    task = _make_dummy_task()

    with caplog.at_level(logging.WARNING, logger="lm_eval.evaluator"):
        results = simple_evaluate(
            model=lm,
            model_args={"pretrained": "foo"},
            tasks=[task],
            batch_size=32,
            max_batch_size=128,
            device="cpu",
            bootstrap_iters=0,
            task_manager=TaskManager(include_defaults=False),
        )

    assert results is not None
    assert results["config"]["batch_size"] == 4
    assert results["config"]["device"] == "cuda:0"

    warnings = _evaluator_warnings(caplog)
    assert len(warnings) == 1
    msg = warnings[0]
    assert "model_args={'pretrained': 'foo'}" in msg
    assert "batch_size=32" in msg
    assert "max_batch_size=128" in msg
    assert "device='cpu'" in msg
    assert "batch_size=4" in msg
    assert "max_batch_size=64" in msg
    assert "device='cuda:0'" in msg


@pytest.mark.parametrize("model_args", [None, "", {}])
def test_preinitialized_lm_no_warning_when_no_init_args_passed(caplog, model_args):
    lm = _PreinitializedLM(batch_size=16, device=_FakeDevice("cpu"))
    task = _make_dummy_task()

    with caplog.at_level(logging.WARNING, logger="lm_eval.evaluator"):
        results = simple_evaluate(
            model=lm,
            model_args=model_args,
            tasks=[task],
            bootstrap_iters=0,
            task_manager=TaskManager(include_defaults=False),
        )

    assert results is not None
    assert results["config"]["batch_size"] == 16
    assert results["config"]["device"] == "cpu"
    assert _evaluator_warnings(caplog) == []


@pytest.mark.parametrize("lm_cls", [_BareLM, _NotImplementedPropsLM])
def test_preinitialized_lm_handles_missing_or_not_implemented_attrs(caplog, lm_cls):
    lm = lm_cls()
    task = _make_dummy_task()

    with caplog.at_level(logging.WARNING, logger="lm_eval.evaluator"):
        results = simple_evaluate(
            model=lm,
            tasks=[task],
            batch_size=16,
            device="cpu",
            bootstrap_iters=0,
            task_manager=TaskManager(include_defaults=False),
        )

    assert results is not None
    assert results["config"]["batch_size"] is None
    assert results["config"]["device"] is None
    warnings = _evaluator_warnings(caplog)
    assert len(warnings) == 1
    assert "batch_size=16" in warnings[0]
    assert "device='cpu'" in warnings[0]


def test_preinitialized_lm_with_use_cache_records_actual_config(caplog, tmp_path):
    lm = _PreinitializedLM(batch_size=8, device=_FakeDevice("cpu"))
    task = _make_dummy_task()

    with caplog.at_level(logging.WARNING, logger="lm_eval.evaluator"):
        results = simple_evaluate(
            model=lm,
            tasks=[task],
            batch_size=64,
            use_cache=str(tmp_path / "req_cache"),
            bootstrap_iters=0,
            task_manager=TaskManager(include_defaults=False),
        )

    assert results is not None
    assert results["config"]["batch_size"] == 8
    assert results["config"]["device"] == "cpu"
    warnings = _evaluator_warnings(caplog)
    assert len(warnings) == 1
    assert "batch_size=64" in warnings[0]


def test_string_model_forwards_init_args_without_warning(caplog, monkeypatch):
    captured: dict[str, Any] = {}

    class _CapturingLM(_PreinitializedLM):
        @classmethod
        def create_from_arg_string(cls, arg_string, additional_config=None):
            captured["arg_string"] = arg_string
            captured["additional_config"] = additional_config
            return cls(
                batch_size=(additional_config or {}).get("batch_size") or 1,
                max_batch_size=(additional_config or {}).get("max_batch_size"),
                device=(additional_config or {}).get("device"),
            )

    monkeypatch.setattr("lm_eval.api.registry.get_model", lambda name: _CapturingLM)
    task = _make_dummy_task()

    with caplog.at_level(logging.WARNING, logger="lm_eval.evaluator"):
        results = simple_evaluate(
            model="fake_str_model",
            model_args="pretrained=demo",
            tasks=[task],
            batch_size=16,
            max_batch_size=64,
            device="cpu",
            bootstrap_iters=0,
            task_manager=TaskManager(include_defaults=False),
        )

    assert results is not None
    assert captured["arg_string"] == "pretrained=demo"
    assert captured["additional_config"] == {
        "batch_size": 16,
        "max_batch_size": 64,
        "device": "cpu",
    }
    assert results["config"]["batch_size"] == 16
    assert results["config"]["device"] == "cpu"
    assert _evaluator_warnings(caplog) == []
