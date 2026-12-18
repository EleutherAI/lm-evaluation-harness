"""Test the vLLM vision adapter's partial response cache without a GPU."""

import sys
from contextlib import closing
from runpy import run_module
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from lm_eval.api.instance import Instance
from lm_eval.api.model import CachingLM, hash_args
from lm_eval.models.dummy import DummyLM


def test_vlm_partial_cache_distinguishes_images(monkeypatch, tmp_path):
    # Load the adapter in isolation without registering a fake vLLM backend.
    for name in ("ray", "transformers", "vllm", "vllm.lora.request"):
        monkeypatch.setitem(sys.modules, name, Mock())
    monkeypatch.setitem(
        sys.modules, "lm_eval.models.vllm_causallms", SimpleNamespace(VLLM=DummyLM)
    )
    monkeypatch.setattr("lm_eval.api.registry.model_registry", Mock())
    adapter = run_module("lm_eval.models.vllm_vlms")["VLLM_VLM"]
    lm = adapter.__new__(adapter)
    lm._rank = 0
    lm.batch_size = 2
    lm.max_length = 32
    lm.max_gen_toks = 8
    lm.image_width = lm.image_height = None
    lm.image_max_side = 1
    lm.tok_encode = list
    lm.tokenizer = Mock()
    lm.eot_token_id = 0
    lm.modify_gen_kwargs = Mock(return_value=({}, ["</s>"], 8))
    lm.tok_batch_multimodal_encode = Mock()
    lm._multimodal_model_generate = Mock(
        side_effect=[
            [Mock(outputs=[Mock(text=color)]) for color in ("red", "blue")],
            InterruptedError("second batch"),
        ]
    )

    requests = [
        Instance(
            "generate_until",
            {},
            (
                "<image> Color?",
                {"max_tokens": 8},
                {"visual": [Image.new("RGB", (2, 2), color)]},
            ),
            i,
        )
        for i, color in enumerate(("red", "blue", "green"))
    ]
    cached = CachingLM(lm, str(tmp_path / "responses.sqlite"))
    with closing(cached.dbdict):
        # Interrupt the second batch before CachingLM writes its final results.
        with pytest.raises(InterruptedError, match="second batch"):
            cached.generate_until(requests)

        completed = requests[:2]
        assert set(cached.dbdict) == {
            hash_args("generate_until", req.args) for req in completed
        }
        assert cached.generate_until(completed[::-1]) == ["blue", "red"]
        assert lm._multimodal_model_generate.call_count == 2
