"""Interrupted ``generate_until`` runs must resume from the response cache.

CPU only: vLLM and TensorRT-LLM are replaced with stubs, so no engine is needed.
"""

import importlib
import importlib.metadata
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PIL import Image

import lm_eval.models  # noqa: F401 - registers the lazy model placeholders
from lm_eval.api.instance import Instance
from lm_eval.api.model import CachingLM
from lm_eval.api.registry import model_registry


BACKENDS = {
    "vllm": ("lm_eval.models.vllm_causallms", "VLLM"),
    "vllm-vlm": ("lm_eval.models.vllm_vlms", "VLLM_VLM"),
    "trtllm": ("lm_eval.models.trtllm_causallms", "TRTLLM"),
}
BATCH_SIZE = 2
RAW_OUTPUT = "one#two!three"


class EngineCrash(RuntimeError):
    pass


class FakeEngine:
    """Returns ``RAW_OUTPUT`` for each prompt, crashing after ``max_batches``."""

    def __init__(self, max_batches=None):
        self.max_batches = max_batches
        self.batches = 0
        self.prompts = 0

    def generate(self, prompts):
        if self.batches == self.max_batches:
            raise EngineCrash
        self.batches += 1
        self.prompts += len(prompts)
        return [
            SimpleNamespace(outputs=[SimpleNamespace(text=RAW_OUTPUT)]) for _ in prompts
        ]


def _stub_module(monkeypatch, name, **attrs):
    module = ModuleType(name)
    module.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, module)


@pytest.fixture
def load_backend(monkeypatch):
    """Import a backend against stubs, leaving no trace for other tests."""
    engine_api = {"LLM": MagicMock(), "SamplingParams": MagicMock()}
    _stub_module(monkeypatch, "vllm", **engine_api, TokensPrompt=dict, TextPrompt=dict)
    _stub_module(monkeypatch, "vllm.lora")
    _stub_module(monkeypatch, "vllm.lora.request", LoRARequest=object)
    _stub_module(monkeypatch, "vllm.tokenizers", get_tokenizer=MagicMock())
    _stub_module(monkeypatch, "ray")
    _stub_module(monkeypatch, "tensorrt_llm", **engine_api)
    _stub_module(monkeypatch, "tensorrt_llm.llmapi", KvCacheConfig=MagicMock())

    real_version = importlib.metadata.version
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda name: "0.0.0" if name == "vllm" else real_version(name),
    )
    # the backends register themselves on import, so work on a copy of the registry
    monkeypatch.setattr(
        model_registry,
        "_objs",
        {k: v for k, v in model_registry._objs.items() if k not in BACKENDS},
    )
    for module_name, _ in BACKENDS.values():
        # setitem makes monkeypatch restore the original state on teardown
        monkeypatch.setitem(sys.modules, module_name, None)
        del sys.modules[module_name]

    def _load(backend):
        module_name, class_name = BACKENDS[backend]
        return getattr(importlib.import_module(module_name), class_name)

    return _load


def _make_lm(cls, engine):
    lm = cls.__new__(cls)  # skip __init__, which would start an engine
    lm._rank = 0
    lm._max_length = 1024
    lm._max_gen_toks = 16
    lm.max_input_len, lm.max_output_len = 1008, 16
    lm.batch_size = BATCH_SIZE
    lm.truncation_side = "left"
    lm.think_end_token = None
    lm.image_width = lm.image_height = lm.image_max_side = None
    lm.tokenizer = MagicMock(eos_token_id=0)
    lm.tokenizer.decode.return_value = "</s>"
    lm.tok_encode = lambda text, **_: (
        [ord(c) for c in text]
        if isinstance(text, str)
        else [[ord(c) for c in t] for t in text]
    )
    # one entry point per backend: vllm, vllm-vlm, trtllm
    lm._model_generate = lambda requests, **_: engine.generate(requests)
    lm.tok_batch_multimodal_encode = lambda contexts, *_, **__: contexts
    lm._multimodal_model_generate = lambda requests, **_: engine.generate(requests)
    lm.llm = SimpleNamespace(generate=lambda inputs, **_: engine.generate(inputs))
    return lm


def _make_requests(backend):
    # Prompt lengths increase so that batching reorders the requests, and stop
    # sequences alternate so that a batch can mix generation kwargs.
    requests = []
    for i in range(8):
        args = (
            f"Question {i}" + "?" * i,
            {"until": ["#" if i % 2 else "!"], "do_sample": False},
        )
        if backend == "vllm-vlm":
            args += ({"visual": [Image.new("RGB", (2, 2), (i, 0, 0))]},)
        requests.append(
            Instance(request_type="generate_until", doc={}, arguments=args, idx=0)
        )
    return requests


@pytest.mark.parametrize("backend", BACKENDS)
def test_interrupted_generation_resumes_from_cache(backend, load_backend, tmp_path):
    cls = load_backend(backend)
    cache_db = str(tmp_path / "responses.db")

    crashing = FakeEngine(max_batches=3)
    interrupted = CachingLM(_make_lm(cls, crashing), cache_db)
    with pytest.raises(EngineCrash):
        interrupted.generate_until(_make_requests(backend))
    interrupted.dbdict.close()
    assert crashing.prompts == 6

    engine = FakeEngine()
    resumed = CachingLM(_make_lm(cls, engine), cache_db)
    responses = resumed.generate_until(_make_requests(backend))
    n_rows = len(resumed.dbdict)
    resumed.dbdict.close()

    assert engine.prompts == 2, "finished requests were generated again"
    assert n_rows == 8, "expected exactly one cache row per request"
    if backend == "vllm-vlm":  # does not trim stop sequences itself
        assert responses == [RAW_OUTPUT] * 8
    else:
        assert responses == ["one#two", "one"] * 4
