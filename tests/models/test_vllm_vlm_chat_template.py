"""Test multimodal vLLM prompt rendering without loading an inference engine."""

import runpy
import sys
from types import ModuleType
from unittest.mock import Mock

import pytest

from lm_eval.api import registry


@pytest.fixture
def adapter_class(monkeypatch):
    # The chat formatter does not use vLLM, Ray, or the base model's methods.
    vllm = ModuleType("vllm")
    vllm.LLM = vllm.SamplingParams = vllm.TextPrompt = None
    lora_request = ModuleType("vllm.lora.request")
    lora_request.LoRARequest = None
    base = ModuleType("lm_eval.models.vllm_causallms")
    base.VLLM = object
    for module in (vllm, lora_request, base, ModuleType("ray")):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(registry, "register_model", lambda *aliases: lambda cls: cls)
    return runpy.run_module("lm_eval.models.vllm_vlms")["VLLM_VLM"]


@pytest.mark.parametrize("interleave", [True, False])
def test_vllm_vlm_can_render_the_same_history_twice(adapter_class, interleave):
    model = adapter_class.__new__(adapter_class)
    model.interleave = interleave
    model.max_images = 1
    model.processor = Mock()
    model.processor.apply_chat_template.return_value = "rendered prompt"
    history = [
        {"role": "system", "content": "Answer briefly."},
        {"role": "user", "content": "Compare <image> with the previous example."},
    ]
    original = [message.copy() for message in history]

    assert model.apply_chat_template(history) == "rendered prompt"
    assert model.apply_chat_template(history) == "rendered prompt"
    assert history == original
    first, second = model.processor.apply_chat_template.call_args_list
    assert first == second
    messages = first.args[0]
    assert messages[0] == {
        "role": "system",
        "content": [{"type": "text", "text": "Answer briefly."}],
    }
    text_before = {"type": "text", "text": "Compare "}
    text_after = {"type": "text", "text": " with the previous example."}
    assert messages[1]["content"] == (
        [text_before, {"type": "image"}, text_after]
        if interleave
        else [
            {"type": "image", "image": None},
            {"type": "text", "text": "Compare  with the previous example."},
        ]
    )
