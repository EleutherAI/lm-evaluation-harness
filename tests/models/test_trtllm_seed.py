import importlib
import importlib.machinery
import sys
import types
from typing import ClassVar
from unittest.mock import MagicMock

import pytest


class FakeSamplingParams:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class FakeLLM:
    instances: ClassVar[list] = []

    def __init__(self, **kwargs):
        self.calls = []
        FakeLLM.instances.append(self)

    def generate(self, inputs, sampling_params, **kwargs):
        self.calls.append(sampling_params)
        outs = []
        for _ in inputs:
            o = MagicMock()
            o.outputs = [MagicMock(text="hello")]
            outs.append(o)
        return outs


class FakeTokenizer:
    eos_token_id = 0
    bos_token_id = 1
    pad_token_id = 0
    pad_token = "<pad>"  # noqa: S105
    eos_token = "<eos>"  # noqa: S105
    bos_token = "<bos>"  # noqa: S105
    name_or_path = "fake"

    def __len__(self):
        return 10

    def __call__(self, text, **kwargs):
        return types.SimpleNamespace(input_ids=[[2, 3, 4] for _ in text])

    def encode(self, text, **kwargs):
        return [2, 3, 4]

    def decode(self, ids, **kwargs):
        return "x"

    def batch_decode(self, ids, **kwargs):
        return ["x" for _ in ids]


@pytest.fixture
def trtllm_module(monkeypatch):
    trt = types.ModuleType("tensorrt_llm")
    trt.__spec__ = importlib.machinery.ModuleSpec("tensorrt_llm", None)
    trt.LLM = FakeLLM
    trt.SamplingParams = FakeSamplingParams
    llmapi = types.ModuleType("tensorrt_llm.llmapi")
    llmapi.__spec__ = importlib.machinery.ModuleSpec("tensorrt_llm.llmapi", None)
    llmapi.KvCacheConfig = lambda **kw: kw
    monkeypatch.setitem(sys.modules, "tensorrt_llm", trt)
    monkeypatch.setitem(sys.modules, "tensorrt_llm.llmapi", llmapi)
    import transformers

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda *a, **kw: FakeTokenizer(),
    )
    # The module registers itself on import, so import it only once and
    # point its names at the fakes for each test.
    module = importlib.import_module("lm_eval.models.trtllm_causallms")
    monkeypatch.setattr(module, "LLM", FakeLLM, raising=False)
    monkeypatch.setattr(module, "SamplingParams", FakeSamplingParams, raising=False)
    monkeypatch.setattr(module, "KvCacheConfig", llmapi.KvCacheConfig, raising=False)
    return module


def _generate(module, seed, gen_kwargs):
    from lm_eval.api.instance import Instance

    lm = module.TRTLLM(model="fake", seed=seed, batch_size=1)
    req = Instance(
        request_type="generate_until",
        doc={},
        arguments=("Hello", gen_kwargs),
        idx=0,
    )
    lm.generate_until([req], disable_tqdm=True)
    return FakeLLM.instances[-1].calls[-1]


def test_seed_reaches_generation_sampling_params(trtllm_module):
    params = _generate(
        trtllm_module, 7, {"until": ["\n"], "do_sample": True, "temperature": 0.8}
    )
    assert all(p.kwargs.get("seed") == 7 for p in params)


def test_per_request_seed_wins(trtllm_module):
    params = _generate(
        trtllm_module,
        7,
        {"until": ["\n"], "do_sample": True, "temperature": 0.8, "seed": 99},
    )
    assert all(p.kwargs.get("seed") == 99 for p in params)
