from __future__ import annotations

import pickle
from types import SimpleNamespace

import pytest
import torch

from lm_eval.models import hf_steered
from lm_eval.models.hf_steered import SteeredModel


def _fake_hflm_init(self, *args, **kwargs):
    self._model = SimpleNamespace(dtype=torch.float32)
    self._device = torch.device("cpu")


class _Payload:
    ran = False

    def __reduce__(self):
        return (_mark_ran, ())


def _mark_ran():
    _Payload.ran = True
    return {}


@pytest.fixture(autouse=True)
def _no_hf_model(monkeypatch):
    monkeypatch.setattr(hf_steered.HFLM, "__init__", _fake_hflm_init)


def test_loads_documented_steer_file(tmp_path):
    path = tmp_path / "steer.pt"
    torch.save(
        {
            "layers.3": {
                "action": "add",
                "steering_vector": torch.ones(4),
                "steering_coefficient": 2.0,
                "bias": None,
                "head_index": None,
            }
        },
        path,
    )
    lm = SteeredModel(pretrained="unused", steer_path=str(path))
    assert list(lm.hook_to_steer) == ["layers.3"]


def test_steer_file_is_not_unpickled_as_code(tmp_path):
    path = tmp_path / "steer.pt"
    torch.save(_Payload(), path)
    with pytest.raises(pickle.UnpicklingError):
        SteeredModel(pretrained="unused", steer_path=str(path))
    assert not _Payload.ran
