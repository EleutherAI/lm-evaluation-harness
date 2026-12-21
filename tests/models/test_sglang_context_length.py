import importlib
import importlib.machinery
import sys
import types
from unittest.mock import MagicMock

import pytest


class FakeEngine:
    last_kwargs = None

    def __init__(self, **kwargs):
        FakeEngine.last_kwargs = kwargs
        self.tokenizer_manager = MagicMock()


@pytest.fixture
def sglang_module(monkeypatch):
    sgl = types.ModuleType("sglang")
    sgl.__spec__ = importlib.machinery.ModuleSpec("sglang", None)
    sgl.Engine = FakeEngine
    monkeypatch.setitem(sys.modules, "sglang", sgl)
    FakeEngine.last_kwargs = None
    # The module registers itself on import, so import it only once and
    # point its `sgl` name at the fake for each test.
    module = importlib.import_module("lm_eval.models.sglang_causallms")
    monkeypatch.setattr(module, "sgl", sgl, raising=False)
    return module


@pytest.mark.parametrize("arg", ["context_length", "max_model_len"])
def test_context_length_reaches_engine(sglang_module, arg):
    lm = sglang_module.SGLangLM(pretrained="some/model", **{arg: 4096})
    assert FakeEngine.last_kwargs.get("context_length") == 4096
    assert lm.max_length == 4096


def test_context_length_not_passed_when_unset(sglang_module):
    sglang_module.SGLangLM(pretrained="some/model")
    assert "context_length" not in FakeEngine.last_kwargs
