"""CPU regressions for per-request stop sequences in vLLM generation."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("reasoning", [False, True], ids=["task-stops", "reasoning"])
def test_generate_until_keeps_per_request_stops(reasoning):
    # Keep optional dependency stubs out of the pytest process and other backends.
    test_file = Path(__file__).resolve()
    repo_root = test_file.parents[2]
    result = subprocess.run(  # noqa: S603 - fixed interpreter, this file and a boolean
        [sys.executable, str(test_file), str(int(reasoning))],
        cwd=repo_root,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(
                [str(repo_root), os.environ.get("PYTHONPATH", "")]
            ),
            "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
        },
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _run_case(reasoning):
    import importlib.metadata
    from importlib.machinery import ModuleSpec
    from types import ModuleType, SimpleNamespace
    from unittest.mock import patch

    def unexpected_engine_call(*args, **kwargs):
        raise AssertionError("The regression must not load a tokenizer or vLLM engine")

    # Stub imports and package metadata before importing the real adapter.
    modules = {}
    for name in (
        "vllm",
        "vllm.lora",
        "vllm.lora.request",
        "vllm.tokenizers",
        "vllm.renderers",
        "vllm.renderers.hf",
    ):
        module = ModuleType(name)
        module.__spec__ = ModuleSpec(name, loader=None, is_package=True)
        module.__path__ = []
        modules[name] = module
    modules["vllm"].LLM = unexpected_engine_call
    modules["vllm"].SamplingParams = SimpleNamespace
    modules["vllm"].TokensPrompt = dict
    modules["vllm.lora.request"].LoRARequest = unexpected_engine_call
    modules["vllm.tokenizers"].get_tokenizer = unexpected_engine_call
    modules["vllm.renderers.hf"].resolve_chat_template = unexpected_engine_call
    original_version = importlib.metadata.version

    def package_version(name):
        return "0.18.0" if name == "vllm" else original_version(name)

    with (
        patch.dict(sys.modules, modules),
        patch("importlib.metadata.version", side_effect=package_version),
    ):
        from lm_eval.api.instance import Instance
        from lm_eval.api.model import LM
        from lm_eval.models.vllm_causallms import VLLM

    class Tokenizer:
        eos_token_id = 0
        bos_token_id = None

        def decode(self, token_id):
            assert token_id == 0
            return "<eos>"

        def __call__(self, texts, **kwargs):
            encodings = {"short": [11], "a longer prompt": [21, 22, 23]}
            return SimpleNamespace(input_ids=[encodings[text] for text in texts])

    # Bypass model loading; retain the real tokenizer path, collation and postprocessor.
    model = VLLM.__new__(VLLM)
    LM.__init__(model)
    model.tokenizer = Tokenizer()
    model.add_bos_token = False
    model.custom_prefix_token_id = None
    model.batch_size = 2
    model._max_length = 128
    model._max_gen_toks = 16
    model.truncation_side = "left"
    model.think_end_token = "</think>" if reasoning else None
    engine_calls = []

    def generate(requests, generate, sampling_params):
        engine_calls.append(requests)
        assert generate is True
        # The collator reverses the original short/long order.
        assert requests == [[21, 22, 23], [11]], requests
        expected_stops = (
            [["<eos>"], ["<eos>"]]
            if reasoning
            else [["STOP_B", "<eos>"], ["STOP_A", "<eos>"]]
        )
        assert [params.stop for params in sampling_params] == expected_stops
        texts = [
            "beta STOP_A retained.STOP_B tail",
            "alpha STOP_B retained.STOP_A tail",
        ]
        if reasoning:
            texts = [
                "<think>STOP_B inside reasoning</think> " + texts[0],
                "<think>STOP_A inside reasoning</think> " + texts[1],
            ]
        return [SimpleNamespace(outputs=[SimpleNamespace(text=text)]) for text in texts]

    model._model_generate = generate
    requests = [
        Instance(
            request_type="generate_until",
            doc={},
            arguments=("short", {"until": ["STOP_A"]}),
            idx=0,
        ),
        Instance(
            request_type="generate_until",
            doc={},
            arguments=("a longer prompt", {"until": ["STOP_B"]}),
            idx=1,
        ),
    ]
    answers = model.generate_until(requests, disable_tqdm=True)
    assert len(engine_calls) == 1
    assert answers == ["alpha STOP_B retained.", "beta STOP_A retained."], answers


if __name__ == "__main__":
    _run_case(bool(int(sys.argv[1])))
