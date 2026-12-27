"""Offline regression tests for reasoning delimiters in HF generation."""

from unittest.mock import patch

import pytest
from tokenizers import Tokenizer, decoders
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from lm_eval.api.instance import Instance
from lm_eval.models.huggingface import HFLM


@pytest.fixture(scope="module")
def lm():
    vocab = [
        "<eos>",
        "<channel|>",
        "<|channel|>",
        "<|message|>",
        "final",
        "draft",
        "answer",
        "stop",
        "after",
    ]
    backend = Tokenizer(WordLevel({word: i for i, word in enumerate(vocab)}))
    backend.pre_tokenizer = WhitespaceSplit()
    backend.decoder = decoders.Fuse()
    backend.add_special_tokens(vocab[:4])
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, eos_token=vocab[0], pad_token=vocab[0]
    )
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=len(vocab),
            n_layer=1,
            n_head=1,
            n_embd=8,
            bos_token_id=0,
            eos_token_id=0,
        )
    )
    return HFLM(pretrained=model, tokenizer=tokenizer, batch_size=2)


@pytest.mark.parametrize(
    "marker, completion",
    [
        ("<channel|>", "draft <channel|> draft stop <channel|> answer"),
        (
            "<|channel|>final<|message|>",
            "draft <|channel|>final<|message|> answer <|message|>",
        ),
        (1, "draft <channel|> answer"),
        ("final", "draft final answer"),
        (None, "answer"),
    ],
)
def test_generate_until_think_end_token(lm, marker, completion):
    request = Instance("generate_until", {}, ("draft", {"until": ["stop"]}), 0)
    generated = lm.tokenizer(
        [f"draft {completion} stop after <eos>", "draft answer <|message|> <eos>"],
        padding=True,
        return_tensors="pt",
    ).input_ids
    with (
        patch.object(lm, "think_end_token", marker),
        patch.object(lm, "_model_generate", return_value=generated),
    ):
        assert lm.generate_until([request, request], disable_tqdm=True) == [
            "answer",
            "answer",
        ]
