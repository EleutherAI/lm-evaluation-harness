"""Exercise prompt routing without loading weights or contacting a model hub."""

from types import SimpleNamespace
from unittest.mock import Mock

import dill
import pytest

from lm_eval.api.model import hash_args


def _hf_model(model_cls):
    lm = model_cls.__new__(model_cls)
    lm.tokenizer = SimpleNamespace(padding_side="right")
    lm._device = "cpu"
    lm._model = SimpleNamespace(dtype=None)
    lm._config = SimpleNamespace(model_type="test")
    lm.rgb = False
    lm.image_token = "<vision>"  # noqa: S105
    return lm


@pytest.fixture(params=["hf", "vllm"])
def backend(request):
    if request.param == "hf":
        pytest.importorskip("transformers")
        pytest.importorskip("accelerate")
        from lm_eval.models.hf_vlms import HFMultimodalLM

        lm = _hf_model(HFMultimodalLM)

        def encode(prompts):
            lm.tok_batch_multimodal_encode(prompts, [[] for _ in prompts])
            return lm.processor.call_args.kwargs["text"]

        plain = "<vision>A<image>"
    else:
        pytest.importorskip("ray")
        pytest.importorskip("vllm")
        from lm_eval.models.vllm_vlms import VLLM_VLM

        lm = VLLM_VLM.__new__(VLLM_VLM)

        def encode(prompts):
            batch = lm.tok_batch_multimodal_encode(prompts, [[] for _ in prompts])
            return [item["prompt"] for item in batch]

        plain = "<image>A"

    lm.processor = Mock()
    lm.max_images = 1
    lm.interleave = True
    return lm, encode, plain


RAW = "<image>A<image>"


def test_rendered_and_plain_prompts_can_be_interleaved(backend):
    lm, encode, plain = backend
    lm.processor.apply_chat_template.return_value = RAW
    history = [{"role": "user", "content": RAW}]
    rendered = lm.apply_chat_template(history)
    assert encode([rendered]) == [RAW]
    assert encode([RAW]) == [plain]
    assert history[0]["content"] == RAW
    assert encode([RAW, rendered, RAW]) == [plain, RAW, plain]
    assert encode([dill.loads(dill.dumps(rendered))]) == [RAW]  # noqa: S301
    assert hash_args("generate_until", (RAW, {}, {"visual": []})) != hash_args(
        "generate_until", (rendered, {}, {"visual": []})
    )


@pytest.mark.parametrize("interleave", [True, False])
def test_failed_render_does_not_affect_plain_encoding(backend, interleave):
    lm, encode, plain = backend
    lm.interleave = interleave
    history = [{"role": "user", "content": RAW}]
    lm.processor.apply_chat_template.side_effect = ValueError("render failed")
    with pytest.raises(ValueError, match="render failed"):
        lm.apply_chat_template(history)
    assert encode([RAW]) == [plain]
    assert history[0]["content"] == RAW


def test_transformers_render_then_plain_on_same_hf_model():
    pytest.importorskip("accelerate")
    pytest.importorskip("transformers")
    from transformers.processing_utils import ProcessorMixin

    from lm_eval.models.hf_vlms import HFMultimodalLM

    processor = Mock()
    processor.chat_template = (
        "{% for message in messages %}{% for part in message.content %}"
        "{{ '<image>' if part.type == 'image' else part.text }}"
        "{% endfor %}{% endfor %}"
    )
    processor.tokenizer = SimpleNamespace(special_tokens_map={})
    processor.apply_chat_template = ProcessorMixin.apply_chat_template.__get__(
        processor
    )
    lm = _hf_model(HFMultimodalLM)
    lm.processor = processor
    lm.interleave = True
    lm.max_images = 1
    prompt = "<image>A"
    rendered = lm.apply_chat_template([{"role": "user", "content": prompt}])
    assert rendered == prompt
    lm.tok_batch_multimodal_encode([rendered, prompt], [[], []])
    assert processor.call_args.kwargs["text"] == [prompt, "<vision>A"]
