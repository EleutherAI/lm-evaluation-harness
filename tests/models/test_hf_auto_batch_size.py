from __future__ import annotations

from unittest.mock import patch

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from lm_eval.api.instance import Instance
from lm_eval.models.huggingface import HFLM


def _make_tiny_tokenizer() -> PreTrainedTokenizerFast:
    unk_tok = "<unk>"
    eos_tok = "<eos>"
    vocab = {unk_tok: 0, eos_tok: 1}
    for i in range(62):
        vocab[f"tok{i}"] = i + 2
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token=unk_tok))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token=unk_tok,
        eos_token=eos_tok,
        pad_token=eos_tok,
        bos_token=eos_tok,
        padding_side="left",
    )


def _make_tiny_hflm(
    *,
    max_length: int = 131072,
    batch_size: int | str = "auto",
    max_batch_size: int = 64,
) -> HFLM:
    config = GPT2Config(
        vocab_size=64,
        n_positions=1024,
        n_embd=32,
        n_layer=1,
        n_head=2,
    )
    model = GPT2LMHeadModel(config).eval()
    return HFLM(
        pretrained=model,
        tokenizer=_make_tiny_tokenizer(),
        max_length=max_length,
        batch_size=batch_size,
        max_batch_size=max_batch_size,
        device="cpu",
    )


def _make_gen_instance(prompt: str, **gen_kwargs) -> Instance:
    return Instance(
        request_type="generate_until",
        doc={},
        arguments=(prompt, gen_kwargs),
        idx=0,
    )


def test_generate_until_auto_batch_size_uses_prompt_plus_max_gen_toks():
    """Regression test for #2758: generate_until must not probe self.max_length."""
    lm = _make_tiny_hflm(max_length=131072, batch_size="auto", max_batch_size=64)
    probed_shapes: list[tuple[int, int]] = []
    generate_batch_sizes: list[int] = []

    orig_model_call = lm._model_call
    orig_model_generate = lm._model_generate

    def guarded_model_call(inps, attn_mask=None, labels=None):
        probed_shapes.append(tuple(inps.shape))
        if inps.shape[0] * inps.shape[1] > 4096:
            raise RuntimeError("CUDA out of memory.")
        return orig_model_call(inps, attn_mask=attn_mask, labels=labels)

    def tracking_generate(context, max_length, stop, **kwargs):
        generate_batch_sizes.append(context.shape[0])
        return orig_model_generate(context, max_length=max_length, stop=stop, **kwargs)

    requests = [
        _make_gen_instance(
            f"tok{i} tok{i + 1} tok{i + 2}", max_gen_toks=4, do_sample=False
        )
        for i in range(6)
    ]

    with (
        patch.object(lm, "_model_call", side_effect=guarded_model_call),
        patch.object(lm, "_model_generate", side_effect=tracking_generate),
        patch.object(F, "log_softmax", wraps=F.log_softmax) as log_softmax_spy,
    ):
        outputs = lm.generate_until(requests, disable_tqdm=True)

    assert len(outputs) == 6
    assert probed_shapes
    assert all(seq_len <= 16 for _, seq_len in probed_shapes)
    assert generate_batch_sizes == [6]
    assert log_softmax_spy.call_count == 0

    fixed_lm = _make_tiny_hflm(max_length=131072, batch_size=1)
    fixed_lm.model.load_state_dict(lm.model.state_dict())
    assert outputs == fixed_lm.generate_until(requests, disable_tqdm=True)


def test_generate_until_auto_batch_size_resets_between_gen_kwargs_groups():
    lm = _make_tiny_hflm(max_length=1024, batch_size="auto", max_batch_size=64)
    group_batch_sizes: list[tuple[int, int]] = []

    orig_model_call = lm._model_call
    orig_model_generate = lm._model_generate

    def guarded_model_call(inps, attn_mask=None, labels=None):
        # 2048 budget lets batch_size=64 fit at seq_len=10, but forces <=16 at seq_len=134.
        if inps.shape[0] * inps.shape[1] > 2048:
            raise RuntimeError("CUDA out of memory.")
        return orig_model_call(inps, attn_mask=attn_mask, labels=labels)

    def tracking_generate(context, max_length, stop, **kwargs):
        group_batch_sizes.append((context.shape[0], max_length))
        return orig_model_generate(context, max_length=max_length, stop=stop, **kwargs)

    requests = [
        _make_gen_instance("tok1 tok2", max_gen_toks=4),
        _make_gen_instance("tok3 tok4", max_gen_toks=4),
        *[
            _make_gen_instance(f"tok1 tok2 tok3 tok4 tok5 tok{i}", max_gen_toks=128)
            for i in range(18)
        ],
    ]

    with (
        patch.object(lm, "_model_call", side_effect=guarded_model_call),
        patch.object(lm, "_model_generate", side_effect=tracking_generate),
    ):
        outputs = lm.generate_until(requests, disable_tqdm=True)

    assert len(outputs) == 20
    long_group_batches = [bs for bs, ml in group_batch_sizes if ml >= 128]
    assert long_group_batches
    assert max(long_group_batches) <= 16


def test_generate_until_auto_schedule_larger_than_requests_does_not_fail():
    lm = _make_tiny_hflm(max_length=1024, batch_size="auto:8", max_batch_size=4)
    requests = [
        _make_gen_instance("tok1", max_gen_toks=2),
        _make_gen_instance("tok2", max_gen_toks=2),
    ]
    outputs = lm.generate_until(requests, disable_tqdm=True)
    assert len(outputs) == 2


def test_detect_batch_size_seq2seq_generate_until_uses_prompt_or_max_gen_toks():
    lm = _make_tiny_hflm(max_length=32768, batch_size="auto", max_batch_size=8)
    lm.backend = "seq2seq"
    probed_shapes: list[tuple[int, int]] = []

    def fake_model_call(inps, attn_mask=None, labels=None):
        assert attn_mask is not None and labels is not None
        probed_shapes.append(tuple(inps.shape))
        return torch.zeros((inps.shape[0], inps.shape[1], 64))

    with patch.object(lm, "_model_call", side_effect=fake_model_call):
        detected = lm._detect_batch_size(
            [("tok1 tok2 tok3", {"max_gen_toks": 12})], pos=0
        )

    assert detected == 8
    assert probed_shapes == [(8, 12)] * 5


def test_generate_until_empty_requests():
    lm = _make_tiny_hflm(max_length=1024, batch_size="auto")
    assert lm.generate_until([], disable_tqdm=True) == []


def test_detect_batch_size_generate_until_clamps_prompt_to_max_ctx_len():
    lm = _make_tiny_hflm(max_length=20, batch_size="auto", max_batch_size=8)
    long_prompt = " ".join(["tok1"] * 35)
    probed_shapes: list[tuple[int, int]] = []
    orig_model_call = lm._model_call

    def track_call(inps, attn_mask=None, labels=None):
        probed_shapes.append(tuple(inps.shape))
        return orig_model_call(inps, attn_mask=attn_mask, labels=labels)

    with patch.object(lm, "_model_call", side_effect=track_call):
        detected = lm._detect_batch_size([(long_prompt, {"max_gen_toks": 4})], pos=0)

    assert detected == 8
    assert probed_shapes == [(8, 20)] * 5


def test_loglikelihood_auto_batch_size_preserves_log_softmax_probe():
    lm = _make_tiny_hflm(max_length=1024, batch_size="auto", max_batch_size=8)
    requests = [
        Instance(
            request_type="loglikelihood",
            doc={},
            arguments=("tok1 tok2", " tok3"),
            idx=0,
        ),
        Instance(
            request_type="loglikelihood",
            doc={},
            arguments=("tok1 tok4", " tok5"),
            idx=1,
        ),
    ]
    with patch.object(F, "log_softmax", wraps=F.log_softmax) as log_softmax_spy:
        res = lm.loglikelihood(requests, disable_tqdm=True)

    assert len(res) == 2
    assert log_softmax_spy.call_count >= 5
