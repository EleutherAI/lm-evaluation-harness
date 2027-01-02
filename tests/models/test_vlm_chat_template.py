import importlib
import importlib.metadata
import sys
import types
from unittest.mock import MagicMock, patch

import pytest

import lm_eval.models as lm_eval_models
from lm_eval.models.hf_vlms import HFMultimodalLM
from lm_eval.models.utils import has_bos_prefix


class _TokenizingByDefaultProcessor:
    """Mimics HF tokenizers/processors whose apply_chat_template defaults to tokenize=True."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def apply_chat_template(
        self,
        conversation,
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        continue_final_message: bool = False,
        **kwargs,
    ):
        self.calls.append(
            {
                "conversation": conversation,
                "tokenize": tokenize,
                "add_generation_prompt": add_generation_prompt,
                "continue_final_message": continue_final_message,
                "kwargs": kwargs,
            }
        )
        if tokenize:
            return [151644, 872, 198, 151645]
        suffix = "<|assistant|>" if add_generation_prompt else ""
        return f"<|bos|>rendered:{len(conversation)}{suffix}"


@pytest.fixture(scope="module")
def vllm_vlm_cls():
    """Load VLLM_VLM on CPU without requiring vllm or ray to be installed."""
    if "lm_eval.models.vllm_vlms" in sys.modules:
        yield sys.modules["lm_eval.models.vllm_vlms"].VLLM_VLM
        return

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.LLM = MagicMock()
    fake_vllm.SamplingParams = MagicMock()
    fake_vllm.TextPrompt = MagicMock()
    fake_vllm.TokensPrompt = MagicMock()

    fake_lora = types.ModuleType("vllm.lora")
    fake_lora_req = types.ModuleType("vllm.lora.request")
    fake_lora_req.LoRARequest = MagicMock()

    fake_renderers = types.ModuleType("vllm.renderers")
    fake_renderers_hf = types.ModuleType("vllm.renderers.hf")
    fake_renderers_hf.resolve_chat_template = MagicMock()

    fake_tokenizers = types.ModuleType("vllm.tokenizers")
    fake_tokenizers.get_tokenizer = MagicMock()

    fake_ray = types.ModuleType("ray")

    stubs = {
        "ray": fake_ray,
        "vllm": fake_vllm,
        "vllm.lora": fake_lora,
        "vllm.lora.request": fake_lora_req,
        "vllm.renderers": fake_renderers,
        "vllm.renderers.hf": fake_renderers_hf,
        "vllm.tokenizers": fake_tokenizers,
    }
    orig_version = importlib.metadata.version

    def _fake_version(name: str) -> str:
        if name == "vllm":
            return "0.18.0"
        return orig_version(name)

    def _noop_register_model(*args, **kwargs):
        return lambda cls: cls

    had_causal = "lm_eval.models.vllm_causallms" in sys.modules
    had_causal_attr = hasattr(lm_eval_models, "vllm_causallms")
    had_vlm_attr = hasattr(lm_eval_models, "vllm_vlms")

    try:
        with (
            patch.dict(sys.modules, stubs),
            patch("importlib.metadata.version", side_effect=_fake_version),
            patch(
                "lm_eval.api.registry.register_model",
                side_effect=_noop_register_model,
            ),
        ):
            mod = importlib.import_module("lm_eval.models.vllm_vlms")
        yield mod.VLLM_VLM
    finally:
        sys.modules.pop("lm_eval.models.vllm_vlms", None)
        if not had_vlm_attr and hasattr(lm_eval_models, "vllm_vlms"):
            delattr(lm_eval_models, "vllm_vlms")
        if not had_causal:
            sys.modules.pop("lm_eval.models.vllm_causallms", None)
            if not had_causal_attr and hasattr(lm_eval_models, "vllm_causallms"):
                delattr(lm_eval_models, "vllm_causallms")


@pytest.mark.parametrize("interleave", [True, False])
@pytest.mark.parametrize("add_generation_prompt", [True, False])
def test_vllm_vlm_apply_chat_template_passes_tokenize_false(
    vllm_vlm_cls, interleave: bool, add_generation_prompt: bool
):
    lm = vllm_vlm_cls.__new__(vllm_vlm_cls)
    lm.interleave = interleave
    lm.max_images = 4
    lm.chat_applied = False
    lm.processor = _TokenizingByDefaultProcessor()

    chat_history = [{"role": "user", "content": "Describe <image> please."}]
    rendered = lm.apply_chat_template(
        chat_history, add_generation_prompt=add_generation_prompt
    )

    assert isinstance(rendered, str)
    assert has_bos_prefix(rendered, "<|bos|>") is True
    assert lm.processor.calls[-1]["tokenize"] is False
    assert lm.processor.calls[-1]["add_generation_prompt"] is add_generation_prompt
    assert lm.processor.calls[-1]["continue_final_message"] is (
        not add_generation_prompt
    )


@pytest.mark.parametrize("interleave", [True, False])
@pytest.mark.parametrize("add_generation_prompt", [True, False])
def test_hf_vlm_apply_chat_template_passes_tokenize_false(
    interleave: bool, add_generation_prompt: bool
):
    lm = HFMultimodalLM.__new__(HFMultimodalLM)
    lm.interleave = interleave
    lm.max_images = 4
    lm.chat_applied = False
    lm.processor = _TokenizingByDefaultProcessor()

    chat_history = [{"role": "user", "content": "Describe <image> please."}]
    rendered = lm.apply_chat_template(
        chat_history, add_generation_prompt=add_generation_prompt
    )

    assert isinstance(rendered, str)
    assert has_bos_prefix(rendered, "<|bos|>") is True
    assert lm.processor.calls[-1]["tokenize"] is False
    assert lm.processor.calls[-1]["add_generation_prompt"] is add_generation_prompt
    assert lm.processor.calls[-1]["continue_final_message"] is (
        not add_generation_prompt
    )


def test_vllm_vlm_apply_chat_template_output_works_with_has_bos_prefix(vllm_vlm_cls):
    """Regression test for #3637: downstream has_bos_prefix failed on token IDs."""
    lm = vllm_vlm_cls.__new__(vllm_vlm_cls)
    lm.interleave = True
    lm.max_images = 4
    lm.chat_applied = False
    lm.processor = _TokenizingByDefaultProcessor()

    rendered = lm.apply_chat_template([{"role": "user", "content": "<image> Hello"}])
    assert has_bos_prefix(rendered, "<|bos|>") is True
