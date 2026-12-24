from __future__ import annotations

import logging
from unittest.mock import MagicMock

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from lm_eval.api.instance import Instance
from lm_eval.models.hf_audiolm import HFAUDIOLMQWEN
from lm_eval.models.hf_vlms import HFMultimodalLM
from lm_eval.models.huggingface import HFLM


def _make_offline_hflm(gen_config_max_new_tokens: int = 64) -> HFLM:
    pad_tok = "<pad>"
    unk_tok = "<unk>"
    eos_tok = "<eos>"
    vocab = {pad_tok: 0, unk_tok: 1, eos_tok: 2}
    for idx in range(3, 64):
        vocab[f"t{idx}"] = idx
    raw_tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token=unk_tok))
    raw_tokenizer.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw_tokenizer,
        unk_token=unk_tok,
        pad_token=pad_tok,
        eos_token=eos_tok,
    )
    config = GPT2Config(
        vocab_size=len(vocab),
        n_positions=512,
        n_embd=32,
        n_layer=1,
        n_head=2,
        bos_token_id=2,
        eos_token_id=None,
    )
    model = GPT2LMHeadModel(config).eval()
    model.generation_config.max_new_tokens = gen_config_max_new_tokens
    model.generation_config.eos_token_id = None
    return HFLM(pretrained=model, tokenizer=tokenizer, device="cpu", dtype="float32")


def _make_instance(prompt: str, gen_kwargs: dict) -> Instance:
    return Instance(
        request_type="generate_until",
        doc={},
        arguments=(prompt, gen_kwargs),
        idx=0,
    )


def _record_generated_new_tokens(
    lm: HFLM,
) -> tuple[list[int], object]:
    orig_generate = lm.model.generate
    new_token_counts: list[int] = []

    def spy_generate(*args, **kwargs):
        output = orig_generate(*args, **kwargs)
        input_ids = kwargs["input_ids"]
        new_token_counts.append(int(output.shape[1] - input_ids.shape[1]))
        return output

    return new_token_counts, spy_generate


def test_generate_until_respects_max_gen_toks_over_generation_config_max_new_tokens(
    caplog: pytest.LogCaptureFixture,
) -> None:
    lm = _make_offline_hflm(gen_config_max_new_tokens=64)
    new_token_counts, spy_generate = _record_generated_new_tokens(lm)
    lm.model.generate = spy_generate

    with caplog.at_level(logging.WARNING):
        outputs = lm.generate_until(
            [_make_instance("t3 t4 t5", {"max_gen_toks": 5, "until": []})]
        )

    assert len(outputs) == 1
    assert new_token_counts == [5]
    assert lm.model.generation_config.max_new_tokens == 64
    assert not any(
        "Both `max_new_tokens`" in record.getMessage() for record in caplog.records
    )


def test_generate_until_respects_explicit_max_length_over_generation_config_max_new_tokens() -> (
    None
):
    lm = _make_offline_hflm(gen_config_max_new_tokens=64)
    new_token_counts, spy_generate = _record_generated_new_tokens(lm)
    lm.model.generate = spy_generate

    prompt = "t3 t4 t5"
    input_len = len(lm.tok_encode(prompt))
    lm.generate_until(
        [_make_instance(prompt, {"max_length": input_len + 4, "until": []})]
    )

    assert new_token_counts == [4]
    assert lm.model.generation_config.max_new_tokens == 64


def test_generate_until_respects_max_new_tokens_alias_in_gen_kwargs() -> None:
    lm = _make_offline_hflm(gen_config_max_new_tokens=64)
    new_token_counts, spy_generate = _record_generated_new_tokens(lm)
    lm.model.generate = spy_generate

    lm.generate_until([_make_instance("t3 t4 t5", {"max_new_tokens": 6, "until": []})])

    assert new_token_counts == [6]
    assert lm.model.generation_config.max_new_tokens == 64


def test_model_generate_preserves_explicit_max_new_tokens_kwarg() -> None:
    lm = _make_offline_hflm(gen_config_max_new_tokens=64)
    context = torch.tensor([[3, 4, 5]])

    output = lm._model_generate(
        context=context,
        max_length=context.shape[1] + 10,
        stop=[],
        max_new_tokens=3,
    )

    assert int(output.shape[1] - context.shape[1]) == 3


@pytest.mark.parametrize("cls", [HFMultimodalLM, HFAUDIOLMQWEN])
def test_multimodal_generate_clears_default_max_new_tokens(
    cls: type[HFMultimodalLM | HFAUDIOLMQWEN],
) -> None:
    lm = object.__new__(cls)
    lm._model = MagicMock()
    lm.model.generate.return_value = torch.tensor([[1, 2, 3]])
    lm.tokenizer = MagicMock()
    lm.tokenizer.pad_token_id = 0
    inputs = {"input_ids": torch.tensor([[1, 2]])}

    lm._model_multimodal_generate(inputs, max_length=7, stop=[])
    default_kwargs = lm.model.generate.call_args.kwargs
    assert default_kwargs["max_length"] == 7
    assert default_kwargs["max_new_tokens"] is None

    lm.model.generate.reset_mock()
    lm._model_multimodal_generate(inputs, max_length=7, stop=[], max_new_tokens=4)
    explicit_kwargs = lm.model.generate.call_args.kwargs
    assert explicit_kwargs["max_length"] == 7
    assert explicit_kwargs["max_new_tokens"] == 4
