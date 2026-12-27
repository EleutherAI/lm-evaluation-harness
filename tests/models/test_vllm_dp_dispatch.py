"""Exercise the two vLLM dispatch paths without starting a Ray cluster."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


pytest.importorskip("vllm")

from lm_eval.models import vllm_causallms, vllm_vlms
from lm_eval.models.vllm_causallms import VLLM
from lm_eval.models.vllm_vlms import VLLM_VLM


@pytest.mark.parametrize(("size", "replicas"), [(2, 3), (5, 3), (2, 1)])
@pytest.mark.parametrize("multimodal", [True, False])
def test_dp_dispatch_preserves_prompt_parameters_and_adapter(
    monkeypatch, size, replicas, multimodal
):
    calls = []
    resources = []

    def remote(fn=None, **options):
        resources.append(options)

        def wrap(worker):
            return SimpleNamespace(remote=worker)

        return wrap(fn) if fn else wrap

    ray = SimpleNamespace(remote=remote, get=list, shutdown=Mock())
    monkeypatch.setitem(sys.modules, "ray", ray)
    monkeypatch.setattr(vllm_vlms, "ray", ray, raising=False)

    def generate(prompts, sampling_params, lora_request=None, **kwargs):
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        calls.append((prompts, lora_request))
        return list(zip(prompts, sampling_params, strict=True))

    engine = Mock(return_value=SimpleNamespace(generate=generate))
    monkeypatch.setattr(vllm_causallms, "LLM", engine)
    monkeypatch.setattr(vllm_vlms, "LLM", engine, raising=False)
    monkeypatch.setenv("VLLM_DP_RANK", "3")
    cls = VLLM_VLM if multimodal else VLLM
    lm = object.__new__(cls)
    lm.tensor_parallel_size = 2
    lm.data_parallel_size = replicas
    lm.batch_size = "auto"
    lm.model = SimpleNamespace(generate=generate)
    lm.model_args = {"model": "test", "distributed_executor_backend": "ray"}
    lm.lora_request = object()

    if multimodal:
        prompts = [
            {"prompt": str(i), "multi_modal_data": {"image": [i]}} for i in range(size)
        ]
        result = lm._multimodal_model_generate(prompts, generate=True, max_tokens=7)
        assert [sp.max_tokens for _, sp in result] == [7] * size
    else:
        tokens = [[i] for i in range(size)]
        prompts = [{"prompt_token_ids": row} for row in tokens]
        params = [vllm_causallms.SamplingParams(max_tokens=i + 1) for i in range(size)]
        result = lm._model_generate(tokens, generate=True, sampling_params=params)
        assert [sp for _, sp in result] == params

    assert [prompt for prompt, _ in result] == prompts
    assert [shard for shard, _ in calls] == [
        prompts[r::replicas] for r in range(min(size, replicas))
    ]
    assert all(adapter is lm.lora_request for _, adapter in calls)
    if replicas == 1:
        assert not resources
        engine.assert_not_called()
        return
    assert resources == [{"num_gpus": 2}]
    engine.assert_called_with(model="test")
    assert lm.model_args["distributed_executor_backend"] == "ray"
