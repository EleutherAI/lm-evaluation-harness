"""``think_end_token`` must also apply to requests that contain images.

CPU only: generation is faked, and vLLM is replaced with a stub.
"""

import importlib
import importlib.metadata
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from PIL import Image

import lm_eval.models  # noqa: F401 - registers the lazy model placeholders
from lm_eval.api.instance import Instance
from lm_eval.api.model import CacheHook
from lm_eval.api.registry import model_registry
from lm_eval.models.hf_vlms import HFMultimodalLM


EOS = "<eos>"
THINK_END_ID = 7
VOCAB = {
    0: EOS,
    1: "Not (A). ",
    2: "STOP ",
    3: "The answer is B",
    4: "STOP trailing",
    THINK_END_ID: "</think>\n\n",
}
# the delimiter appears twice: only text after its last occurrence is the answer
REASONING_OUTPUT = [1, THINK_END_ID, 2, THINK_END_ID, 3, 4, 0]
PLAIN_OUTPUT = [1, 3, 4, 0]


def _decode(tokens, **_):
    return "".join(VOCAB[t] for t in ([tokens] if isinstance(tokens, int) else tokens))


def _requests():
    return [
        Instance(
            request_type="generate_until",
            doc={},
            arguments=(
                "<image>Question?",
                {"until": ["STOP"], "do_sample": False},
                {"visual": [Image.new("RGB", (2, 2))]},
            ),
            idx=0,
        )
    ]


def _configure(lm, think_end_token):
    lm._rank = 0
    lm._max_length = 1024
    lm.think_end_token = think_end_token
    lm.image_width = lm.image_height = lm.image_max_side = None
    lm.cache_hook = CacheHook(None)
    lm.tok_encode = lambda text, **_: [1] * len(text)
    lm.tokenizer = MagicMock(eos_token_id=0)
    lm.tokenizer.decode = _decode


@pytest.mark.parametrize(
    "think_end_token,output,expected",
    [
        ("</think>", REASONING_OUTPUT, "The answer is B"),
        (THINK_END_ID, REASONING_OUTPUT, "The answer is B"),
        (THINK_END_ID, PLAIN_OUTPUT, "Not (A). The answer is B"),
        (None, PLAIN_OUTPUT, "Not (A). The answer is B"),
    ],
)
def test_hf_multimodal(think_end_token, output, expected):
    lm = HFMultimodalLM.__new__(HFMultimodalLM)  # skip __init__, which loads a model
    _configure(lm, think_end_token)
    lm.batch_size_per_gpu = 1
    lm.truncation = False
    lm.tok_decode = _decode
    prompt = [[1, 1]]
    lm.tok_batch_multimodal_encode = lambda *_, **__: {
        "input_ids": torch.tensor(prompt)
    }
    lm._model_multimodal_generate = lambda *_, **__: torch.tensor([prompt[0] + output])

    assert lm.generate_until(_requests(), disable_tqdm=True) == [expected]


@pytest.fixture
def vllm_vlm_cls(monkeypatch):
    """Import VLLM_VLM against a stubbed vLLM, leaving no trace for other tests."""

    def stub(name, **attrs):
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)

    stub(
        "vllm",
        LLM=MagicMock(),
        SamplingParams=MagicMock(),
        TokensPrompt=dict,
        TextPrompt=dict,
    )
    stub("vllm.lora")
    stub("vllm.lora.request", LoRARequest=object)
    stub("vllm.tokenizers", get_tokenizer=MagicMock())
    stub("ray")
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
        {
            k: v
            for k, v in model_registry._objs.items()
            if k not in ("vllm", "vllm-vlm")
        },
    )
    for name in ("lm_eval.models.vllm_causallms", "lm_eval.models.vllm_vlms"):
        # setitem makes monkeypatch restore the original state on teardown
        monkeypatch.setitem(sys.modules, name, None)
        del sys.modules[name]
    return importlib.import_module("lm_eval.models.vllm_vlms").VLLM_VLM


@pytest.mark.parametrize(
    "think_end_token,output,expected,engine_stop",
    [
        # "STOP" occurs in the reasoning, so it must not reach the engine
        ("</think>", REASONING_OUTPUT, "The answer is B", [EOS]),
        (None, PLAIN_OUTPUT, "Not (A). The answer is B", ["STOP", EOS]),
    ],
)
def test_vllm_vlm(vllm_vlm_cls, think_end_token, output, expected, engine_stop):
    lm = vllm_vlm_cls.__new__(vllm_vlm_cls)  # skip __init__, which starts an engine
    _configure(lm, think_end_token)
    lm._max_gen_toks = 16
    lm.batch_size = 1
    lm.tok_batch_multimodal_encode = lambda contexts, *_, **__: contexts
    lm._multimodal_model_generate = MagicMock(
        return_value=[SimpleNamespace(outputs=[SimpleNamespace(text=_decode(output))])]
    )

    assert lm.generate_until(_requests(), disable_tqdm=True) == [expected]
    assert lm._multimodal_model_generate.call_args.kwargs["stop"] == engine_stop
