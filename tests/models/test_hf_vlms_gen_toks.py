"""Offline tests for ``HFMultimodalLM.generate_until`` generation token limits."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from lm_eval.api.instance import Instance
from lm_eval.models.hf_vlms import HFMultimodalLM


MAX_LENGTH = 1024
DEFAULT_MAX_GEN_TOKS = 256


def _generate(gen_kwargs):
    """Run the real ``generate_until`` against a stub and record what it sends to the model."""
    seen = {}

    def encode(strings, images, left_truncate_len=None, **kwargs):
        seen["left_truncate_len"] = left_truncate_len
        return {"input_ids": torch.ones((len(strings), 8), dtype=torch.long)}

    def generate(inputs, max_length, stop, **kwargs):
        seen["max_length"] = max_length
        seen["kwargs"] = kwargs
        return torch.ones((inputs["input_ids"].shape[0], 10), dtype=torch.long)

    stub = SimpleNamespace(
        rank=0,
        batch_size=1,
        max_length=MAX_LENGTH,
        max_gen_toks=DEFAULT_MAX_GEN_TOKS,
        truncation=False,
        eot_token_id=0,
        image_width=None,
        image_height=None,
        image_max_side=None,
        cache_hook=SimpleNamespace(add_partial=lambda *args, **kwargs: None),
        tok_encode=lambda string, **kwargs: [1, 2, 3],
        tok_decode=lambda toks, **kwargs: "out",
        tok_batch_multimodal_encode=encode,
        _model_multimodal_generate=generate,
    )
    request = Instance(
        request_type="generate_until",
        doc={},
        arguments=("prompt", gen_kwargs, {"visual": []}),
        idx=0,
    )
    HFMultimodalLM.generate_until(stub, [request], disable_tqdm=True)
    return seen


class TestGenerateUntilTokenLimits:
    def test_default_budget(self):
        seen = _generate({"until": ["\n"]})
        assert seen["left_truncate_len"] == MAX_LENGTH - DEFAULT_MAX_GEN_TOKS

    @pytest.mark.parametrize(
        "alias",
        ["max_gen_toks", "max_new_tokens", "max_tokens", "max_completion_tokens"],
    )
    def test_alias_sizes_context_truncation(self, alias):
        seen = _generate({"until": ["\n"], alias: 64})
        assert seen["left_truncate_len"] == MAX_LENGTH - 64
        assert seen["max_length"] == 8 + 64

    @pytest.mark.parametrize(
        "alias", ["max_new_tokens", "max_tokens", "max_completion_tokens"]
    )
    def test_alias_not_forwarded_to_generate(self, alias):
        seen = _generate({"until": ["\n"], alias: 64})
        assert alias not in seen["kwargs"]
