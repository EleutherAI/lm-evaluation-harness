"""HFLM should only ask the model for the logits it scores. Runs offline on tiny random models."""

from __future__ import annotations

import random

import pytest
import torch
from peft import LoraConfig, PromptTuningConfig, get_peft_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast

from lm_eval.models.huggingface import HFLM


VOCAB = 128
EXTRA = {"llama": {}, "gpt_neox": {}, "gemma2": {"head_dim": 8}}
SPECIAL_TOKENS = {"pad_token": "t0", "eos_token": "t1", "unk_token": "t2"}


def tiny_model(name: str = "llama"):
    torch.manual_seed(0)
    config = AutoConfig.for_model(
        name,
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=1,
        **EXTRA[name],
    )
    return AutoModelForCausalLM.from_config(config).eval()


def make_lm(model, **kwargs) -> HFLM:
    vocab = {f"t{i}": i for i in range(VOCAB)}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel(vocab, unk_token=SPECIAL_TOKENS["unk_token"])
        ),
        **SPECIAL_TOKENS,
    )
    kwargs = {"batch_size": 4, "max_length": 48} | kwargs
    return HFLM(pretrained=model, tokenizer=tokenizer, **kwargs)


def make_requests(longest_cont: int):
    rng = random.Random(0)

    def tokens(n):
        return [rng.randrange(3, VOCAB) for _ in range(n)]

    # Contexts of 1 to 60 tokens, so batches are padded and the longest prompts are truncated to 48.
    requests = [
        ((str(i), ""), tokens(rng.randint(1, 60)), tokens(rng.randint(1, longest_cont)))
        for i in range(21)
    ]
    # Multiple choice: one context with several one-token answers.
    for i in range(3):
        context = tokens(20 + i)
        requests += [((f"mc{i}", str(a)), context, [10 + a]) for a in range(4)]
    return requests


def score(lm: HFLM, requests, only_scored: bool):
    """Scores the requests and returns them with the sequence length of each logits tensor."""
    lm.__dict__["_can_select_logits"] = only_scored and lm._can_select_logits
    lengths, call = [], lm._model_call

    def spy(inps, **kwargs):
        logits = call(inps, **kwargs)
        lengths.append((logits.shape[1], inps.shape[1]))
        return logits

    lm._model_call = spy
    try:
        return lm._loglikelihood_tokens(requests, disable_tqdm=True), lengths
    finally:
        del lm._model_call, lm.__dict__["_can_select_logits"]


def assert_same(results, expected):
    assert [greedy for _, greedy in results] == [greedy for _, greedy in expected]
    assert [ll for ll, _ in results] == pytest.approx([ll for ll, _ in expected])


@pytest.mark.parametrize("name", EXTRA)
@pytest.mark.parametrize("logits_cache", [True, False])
@pytest.mark.parametrize("longest_cont", [1, 9])
def test_scores_match_full_logits(name, logits_cache, longest_cont):
    lm = make_lm(tiny_model(name), logits_cache=logits_cache)
    requests = make_requests(longest_cont)
    results, kept = score(lm, requests, only_scored=True)
    expected, full = score(lm, requests, only_scored=False)
    assert_same(results, expected)
    assert all(n == length for n, length in full)
    if longest_cont == 1:
        # One position per row at most, instead of the whole padded batch.
        assert all(n <= 4 for n, _ in kept)
    assert sum(n for n, _ in kept) < sum(n for n, _ in full)


def test_auto_batch_size():
    requests = make_requests(3)
    expected, _ = score(make_lm(tiny_model()), requests, only_scored=False)
    lm = make_lm(tiny_model(), batch_size="auto", max_batch_size=8)
    results, kept = score(lm, requests, only_scored=True)
    assert_same(results, expected)
    # The probe measures what a batch can need: 8 rows with up to 3 scored tokens each.
    assert kept[0] == (24, 48)


@pytest.mark.parametrize(
    ("config", "supported"),
    [
        (LoraConfig(task_type="CAUSAL_LM", target_modules=["q_proj"]), True),
        (PromptTuningConfig(task_type="CAUSAL_LM", num_virtual_tokens=5), False),
    ],
)
def test_peft(config, supported):
    lm = make_lm(get_peft_model(tiny_model(), config).eval())
    assert lm._can_select_logits is supported
    requests = make_requests(3)
    results, _ = score(lm, requests, only_scored=True)
    expected, _ = score(lm, requests, only_scored=False)
    assert_same(results, expected)


def test_model_without_logits_to_keep():
    model = tiny_model()
    expected, _ = score(make_lm(model), make_requests(3), only_scored=True)
    forward = model.forward
    model.forward = lambda input_ids: forward(input_ids)
    lm = make_lm(model)
    assert not lm._can_select_logits
    results, _ = score(lm, make_requests(3), only_scored=True)
    assert_same(results, expected)
