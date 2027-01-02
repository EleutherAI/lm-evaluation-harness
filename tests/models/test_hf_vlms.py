from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from lm_eval.api import registry
from lm_eval.api.instance import Instance
from lm_eval.evaluator import evaluate
from lm_eval.models.hf_vlms import HFMultimodalLM


class _FakeEncoding(dict):
    def to(self, *args, **kwargs):
        return self


def _make_hf_vlm(*, interleave: bool = True, max_images: int = 2) -> HFMultimodalLM:
    lm = HFMultimodalLM.__new__(HFMultimodalLM)
    lm.chat_applied = False
    lm.interleave = interleave
    lm.max_images = max_images
    lm.image_token = "<|image_pad|>"  # noqa: S105
    lm.rgb = False
    lm._config = SimpleNamespace(model_type="qwen2_vl")
    lm._device = torch.device("cpu")
    lm._model = SimpleNamespace(dtype=torch.float32)
    lm.tokenizer = SimpleNamespace(padding_side="right")
    lm.processor = MagicMock(
        return_value=_FakeEncoding(
            input_ids=torch.tensor([[1, 2]]),
            attention_mask=torch.tensor([[1, 1]]),
        )
    )
    return lm


def _load_vllm_vlm_class(monkeypatch):
    """Import VLLM_VLM without requiring optional vllm/ray packages in CPU CI."""
    try:
        from lm_eval.models.vllm_vlms import VLLM_VLM

        return VLLM_VLM
    except ImportError:
        pass

    class _DummyTextPrompt(dict):
        def __init__(self, prompt: str, multi_modal_data: dict):
            super().__init__(prompt=prompt, multi_modal_data=multi_modal_data)
            self.prompt = prompt
            self.multi_modal_data = multi_modal_data

    vllm_mod = ModuleType("vllm")
    vllm_mod.LLM = MagicMock()
    vllm_mod.SamplingParams = MagicMock()
    vllm_mod.TextPrompt = _DummyTextPrompt
    vllm_lora_mod = ModuleType("vllm.lora")
    vllm_lora_req_mod = ModuleType("vllm.lora.request")
    vllm_lora_req_mod.LoRARequest = MagicMock()
    vllm_causallms_mod = ModuleType("lm_eval.models.vllm_causallms")
    vllm_causallms_mod.VLLM = type("VLLM", (), {})
    ray_mod = ModuleType("ray")

    monkeypatch.setitem(sys.modules, "ray", ray_mod)
    monkeypatch.setitem(sys.modules, "vllm", vllm_mod)
    monkeypatch.setitem(sys.modules, "vllm.lora", vllm_lora_mod)
    monkeypatch.setitem(sys.modules, "vllm.lora.request", vllm_lora_req_mod)
    monkeypatch.setitem(
        sys.modules, "lm_eval.models.vllm_causallms", vllm_causallms_mod
    )
    monkeypatch.setattr(registry, "register_model", lambda *a, **kw: lambda cls: cls)

    module_path = (
        Path(__file__).resolve().parents[2] / "lm_eval" / "models" / "vllm_vlms.py"
    )
    spec = importlib.util.spec_from_file_location("_test_vllm_vlms_stub", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.VLLM_VLM


class _DummyMultimodalTask:
    MULTIMODAL = True
    OUTPUT_TYPE = "generate_until"
    VERSION = 1

    def __init__(self, prompt: str = "<image> Describe this image.") -> None:
        self._prompt = prompt
        self._instances: list[Instance] = []
        self._docs = [{"id": 0, "prompt": prompt}]
        self.config = SimpleNamespace(
            task="dummy_mm",
            num_fewshot=0,
            output_type="generate_until",
            metadata=None,
        )

    @property
    def instances(self) -> list[Instance]:
        return self._instances

    def has_test_docs(self) -> bool:
        return True

    def test_docs(self):
        return self._docs

    @property
    def eval_docs(self):
        return self._docs

    def doc_iterator(self, rank=0, limit=None, world_size=1, samples=None):
        docs = self._docs[:limit] if limit is not None else self._docs
        yield from enumerate(docs)

    def build_all_requests(
        self,
        *,
        limit=None,
        samples=None,
        rank=0,
        world_size=1,
        cache_requests=False,
        rewrite_requests_cache=False,
        system_instruction=None,
        apply_chat_template=False,
        fewshot_as_multiturn=False,
        chat_template=None,
        tokenizer_name="",
    ) -> None:
        ctx = self._prompt
        if apply_chat_template and chat_template is not None:
            ctx = chat_template([{"role": "user", "content": self._prompt}])
        self._instances = [
            Instance(
                request_type="generate_until",
                doc=self._docs[0],
                arguments=(ctx, {"until": []}, {"visual": [object()]}),
                idx=0,
                metadata=("dummy_mm", 0, 1),
            )
        ]

    def apply_filters(self):
        for inst in self._instances:
            inst.filtered_resps["none"] = inst.resps[0]
        return self._instances

    def doc_to_target(self, doc):
        return "ok"

    def process_results(self, doc, results):
        return {"acc": 1.0 if results == ["ok"] else 0.0}

    def aggregation(self):
        return {"acc": lambda xs: sum(xs) / len(xs)}

    def higher_is_better(self):
        return {"acc": True}

    def dump_config(self):
        return {"task": "dummy_mm"}


class TestHFMultimodalChatState:
    @pytest.mark.parametrize("interleave", [True, False])
    def test_apply_chat_template_error_does_not_set_chat_applied(
        self, interleave: bool
    ) -> None:
        lm = _make_hf_vlm(interleave=interleave)
        lm.processor.apply_chat_template.side_effect = ValueError(
            "chat template missing"
        )
        chat_history = [{"role": "user", "content": "<image> What is shown?"}]

        with pytest.raises(ValueError, match="chat template missing"):
            lm.apply_chat_template(chat_history)

        assert lm.chat_applied is False
        assert chat_history == [{"role": "user", "content": "<image> What is shown?"}]

        lm.tok_batch_multimodal_encode(["<image> What is shown?"], [[object()]])
        assert lm.processor.call_args.kwargs["text"] == ["<|image_pad|> What is shown?"]

    @pytest.mark.parametrize("interleave", [True, False])
    def test_apply_chat_template_success_sets_chat_applied_without_mutating_input(
        self, interleave: bool
    ) -> None:
        lm = _make_hf_vlm(interleave=interleave)
        lm.processor.apply_chat_template.return_value = "<templated>"
        chat_history = [{"role": "user", "content": "<image> What is shown?"}]

        rendered = lm.apply_chat_template(chat_history)

        assert rendered == "<templated>"
        assert lm.chat_applied is True
        assert chat_history == [{"role": "user", "content": "<image> What is shown?"}]

        lm.tok_batch_multimodal_encode(["<image> already templated"], [[object()]])
        assert lm.processor.call_args.kwargs["text"] == ["<image> already templated"]

    def test_chat_template_restores_tokenizer_on_exception(self) -> None:
        lm = _make_hf_vlm()
        original_tokenizer = SimpleNamespace(chat_template="orig")
        lm.tokenizer = original_tokenizer
        lm.processor = SimpleNamespace(
            apply_chat_template=lambda *a, **kw: "",
            chat_template={"a": "tmpl_a", "b": "tmpl_b"},
            default_chat_template=None,
        )

        with pytest.raises(ValueError, match="not available"):
            lm.chat_template("missing")

        assert lm.tokenizer is original_tokenizer
        assert lm.chat_template("a") == "tmpl_a"
        assert lm.tokenizer is original_tokenizer

    def test_evaluate_resets_chat_applied_between_chat_and_non_chat_runs(self) -> None:
        lm = _make_hf_vlm()
        lm._rank = 0
        lm._world_size = 1
        lm.processor.apply_chat_template.return_value = "<chat><image> prompt"

        encoded_texts: list[list[str]] = []

        def fake_generate_until(requests):
            contexts = [req.args[0] for req in requests]
            visuals = [req.args[2]["visual"] for req in requests]
            lm.tok_batch_multimodal_encode(contexts, visuals)
            encoded_texts.append(lm.processor.call_args.kwargs["text"])
            return ["ok" for _ in requests]

        lm.generate_until = fake_generate_until

        chat_task = _DummyMultimodalTask()
        evaluate(
            lm=lm,
            task_dict={"tasks": {"vqa_chat": chat_task}, "groups": {}, "group_map": {}},
            apply_chat_template=True,
            bootstrap_iters=0,
        )
        assert encoded_texts[0] == ["<chat><image> prompt"]
        assert lm.chat_applied is False

        plain_task = _DummyMultimodalTask()
        evaluate(
            lm=lm,
            task_dict={
                "tasks": {"vqa_plain": plain_task},
                "groups": {},
                "group_map": {},
            },
            apply_chat_template=False,
            bootstrap_iters=0,
        )
        assert encoded_texts[1] == ["<|image_pad|> Describe this image."]
        assert lm.chat_applied is False

    def test_evaluate_resets_chat_applied_on_exception(self) -> None:
        lm = _make_hf_vlm()
        lm._rank = 0
        lm._world_size = 1
        lm.processor.apply_chat_template.return_value = "<chat> prompt"

        def failing_generate_until(requests):
            assert lm.chat_applied is True
            raise RuntimeError("generation failed")

        lm.generate_until = failing_generate_until

        with pytest.raises(RuntimeError, match="generation failed"):
            evaluate(
                lm=lm,
                task_dict={
                    "tasks": {"vqa_chat": _DummyMultimodalTask()},
                    "groups": {},
                    "group_map": {},
                },
                apply_chat_template=True,
                bootstrap_iters=0,
            )

        assert lm.chat_applied is False


class TestVLLMVLMChatState:
    @pytest.mark.parametrize("interleave", [True, False])
    def test_apply_chat_template_error_does_not_set_chat_applied(
        self, monkeypatch, interleave: bool
    ) -> None:
        vllm_vlm_cls = _load_vllm_vlm_class(monkeypatch)
        lm = vllm_vlm_cls.__new__(vllm_vlm_cls)
        lm.chat_applied = False
        lm.interleave = interleave
        lm.max_images = 1
        lm.processor = MagicMock()
        lm.processor.apply_chat_template.side_effect = ValueError(
            "chat template missing"
        )
        chat_history = [{"role": "user", "content": "<image> <image> Describe"}]

        with pytest.raises(ValueError, match="chat template missing"):
            lm.apply_chat_template(chat_history)

        assert lm.chat_applied is False
        assert chat_history == [{"role": "user", "content": "<image> <image> Describe"}]

        encoded = lm.tok_batch_multimodal_encode(
            ["<image> <image> Describe"], [[object(), object()]]
        )
        assert encoded[0].prompt == "<image>  Describe"
