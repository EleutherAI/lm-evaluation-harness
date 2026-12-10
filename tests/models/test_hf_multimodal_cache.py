"""Exercise the HF multimodal adapter's partial response cache without a model download."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from PIL import Image

from lm_eval.api.instance import Instance
from lm_eval.api.model import LM, CachingLM
from lm_eval.api.registry import get_model
from lm_eval.models.huggingface import HFLM


@pytest.fixture
def cached_vlm(tmp_path, monkeypatch):
    adapter = get_model("hf-multimodal")
    model = adapter.__new__(adapter)
    LM.__init__(model)
    model.batch_size_per_gpu = 1
    model._max_length = 32
    model.truncation = False
    model.image_width = model.image_height = model.image_max_side = None
    model.tokenizer = SimpleNamespace(eos_token_id=0)
    model.tok_encode = str.split
    model.tok_decode = lambda tokens, **kwargs: (
        "<eos>" if tokens == 0 else str(tokens[0])
    )
    model.tok_batch_multimodal_encode = lambda contexts, visuals, **kwargs: {
        "input_ids": torch.tensor([[1]]),
        "answer": visuals[0][0].getpixel((0, 0))[0],
    }
    model._model_multimodal_generate = Mock(
        side_effect=lambda inputs, **kwargs: torch.tensor([[1, inputs["answer"]]])
    )
    monkeypatch.setattr(HFLM, "generate_until", Mock(return_value=["text only"]))
    cache = CachingLM(model, str(tmp_path / "responses.db"))
    try:
        yield cache, model._model_multimodal_generate
    finally:
        cache.dbdict.close()


def request(prompt, color=None):
    args = (prompt, {"max_gen_toks": 1})
    if color is not None:
        image = Image.new("RGB", (1, 1), (color, 0, 0))
        args += ({"visual": [image]},)
    return Instance(request_type="generate_until", doc={}, arguments=args, idx=0)


def test_image_generation_does_not_fill_text_only_cache(cached_vlm):
    cache, _ = cached_vlm
    prompt = "What is here?"
    assert cache.generate_until([request(prompt, 11)]) == ["11"]
    assert cache.generate_until([request(prompt)]) == ["text only"]


def test_partial_image_cache_resumes_with_only_unfinished_request(cached_vlm):
    cache, generate = cached_vlm
    prompt = "What is here?"
    first, second = request(prompt, 11), request(prompt, 22)
    generate.side_effect = [torch.tensor([[1, 11]]), RuntimeError("batch failed")]
    with pytest.raises(RuntimeError, match="batch failed"):
        cache.generate_until([first, second])

    generate.reset_mock()
    generate.side_effect = lambda inputs, **kwargs: torch.tensor(
        [[1, inputs["answer"]]]
    )
    assert cache.generate_until([first, second]) == ["11", "22"]
    generate.assert_called_once()
    assert generate.call_args.args[0]["answer"] == 22
