import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lm_eval.models.nemo_lm import _patch_pretrained_cfg


class _Config(SimpleNamespace):
    """NeMo reads fields as attributes and writes them by key."""

    def __setitem__(self, key, value):
        setattr(self, key, value)


@pytest.fixture
def config(monkeypatch):
    # NeMo and OmegaConf are optional in the CPU test environment.
    mock = SimpleNamespace(OmegaConf=Mock(), open_dict=nullcontext)
    monkeypatch.setitem(sys.modules, "omegaconf", mock)
    return _Config


def test_nemo_evaluation_overrides(config):
    checkpoint = config(
        precision=32,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        sequence_parallel=True,
        activations_checkpoint_granularity="full",
        activations_checkpoint_method="uniform",
        global_batch_size=64,
        apply_rope_fusion=True,
        hidden_size=4096,
    )
    result = _patch_pretrained_cfg(checkpoint, SimpleNamespace(precision="bf16"), 4, 2)

    assert vars(result) == {
        "precision": "bf16",
        "tensor_model_parallel_size": 4,
        "pipeline_model_parallel_size": 2,
        "sequence_parallel": False,
        "activations_checkpoint_granularity": None,
        "activations_checkpoint_method": None,
        "global_batch_size": None,
        "apply_rope_fusion": False,
        "hidden_size": 4096,
    }


def test_nemo_preserves_partial_checkpoint_schema(config):
    checkpoint = config(precision=32, target="example.Model")
    result = _patch_pretrained_cfg(checkpoint, SimpleNamespace(precision=16), 4, 2)

    assert vars(result) == {"precision": 16, "target": "example.Model"}
