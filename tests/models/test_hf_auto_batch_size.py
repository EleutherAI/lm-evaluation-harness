from __future__ import annotations

from unittest.mock import patch

import pytest
import tokenizers
import torch
import torch.nn.functional as F
import transformers

from lm_eval.api.instance import Instance
from lm_eval.models.huggingface import HFLM


def _make_tokenizer(pad_token_id: int = 0) -> transformers.PreTrainedTokenizerFast:
    vocab = {
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "<unk>": 3,
        **{f"w{i}": i + 4 for i in range(60)},
    }
    if pad_token_id == 1:
        vocab["<pad>"], vocab["<bos>"] = 1, 0
    special_kwargs = {
        "pad_token": "<pad>",
        "bos_token": "<bos>",
        "eos_token": "<eos>",
        "unk_token": "<unk>",
    }
    tok_backend = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(vocab=vocab, unk_token=special_kwargs["unk_token"])
    )
    tok_backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        **special_kwargs,
    )


def _make_causal_hflm(
    *,
    max_length: int = 256,
    max_batch_size: int = 8,
    batch_size: int | str = "auto",
    pad_token_id: int = 0,
) -> HFLM:
    torch.manual_seed(0)
    tokenizer = _make_tokenizer(pad_token_id=pad_token_id)
    config = transformers.GPT2Config(
        vocab_size=len(tokenizer),
        n_positions=max_length,
        n_embd=32,
        n_layer=2,
        n_head=2,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    model = transformers.GPT2LMHeadModel(config).eval()
    return HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        backend="causal",
        batch_size=batch_size,
        max_batch_size=max_batch_size,
        max_length=max_length,
        device="cpu",
        dtype="float32",
    )


def _make_seq2seq_hflm(
    *,
    max_length: int = 128,
    max_batch_size: int = 8,
    batch_size: int | str = "auto",
) -> HFLM:
    torch.manual_seed(0)
    tokenizer = _make_tokenizer(pad_token_id=0)
    config = transformers.T5Config(
        vocab_size=len(tokenizer),
        d_model=32,
        d_kv=16,
        d_ff=64,
        num_layers=1,
        num_heads=2,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        decoder_start_token_id=tokenizer.pad_token_id,
    )
    model = transformers.T5ForConditionalGeneration(config).eval()
    return HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        backend="seq2seq",
        batch_size=batch_size,
        max_batch_size=max_batch_size,
        max_length=max_length,
        device="cpu",
        dtype="float32",
    )


def _gen_instance(prompt: str, gen_kwargs: dict, idx: int = 0) -> Instance:
    return Instance(
        request_type="generate_until",
        doc={},
        arguments=(prompt, gen_kwargs),
        idx=idx,
    )


def _ll_instance(context: str, continuation: str, idx: int = 0) -> Instance:
    return Instance(
        request_type="loglikelihood",
        doc={},
        arguments=(context, continuation),
        idx=idx,
    )


def test_generate_until_auto_probes_actual_length_and_matches_bs1():
    lm_auto = _make_causal_hflm(max_length=256, max_batch_size=8, batch_size="auto")
    lm_bs1 = _make_causal_hflm(max_length=256, max_batch_size=8, batch_size=1)
    lm_bs1.model.load_state_dict(lm_auto.model.state_dict())

    prompts = [
        " ".join(f"w{i}" for i in range(6)),
        " ".join(f"w{i}" for i in range(10)),
        " ".join(f"w{i}" for i in range(4)),
        " ".join(f"w{i}" for i in range(8)),
    ]
    gen_kwargs = {"max_gen_toks": 12, "do_sample": False, "until": []}
    requests_auto = [
        _gen_instance(p, dict(gen_kwargs), i) for i, p in enumerate(prompts)
    ]
    requests_bs1 = [
        _gen_instance(p, dict(gen_kwargs), i) for i, p in enumerate(prompts)
    ]

    probe_calls: list[tuple[tuple[int, ...], int, dict]] = []
    orig_generate = lm_auto._model_generate

    def spy_generate(context, max_length, stop, **kwargs):
        if stop == []:
            probe_calls.append((tuple(context.shape), max_length, dict(kwargs)))
        return orig_generate(
            context=context, max_length=max_length, stop=stop, **kwargs
        )

    with (
        patch.object(lm_auto, "_model_generate", side_effect=spy_generate),
        patch.object(
            lm_auto, "_batch_scheduler", wraps=lm_auto._batch_scheduler
        ) as sched_spy,
    ):
        out_auto = lm_auto.generate_until(requests_auto, disable_tqdm=True)

    out_bs1 = lm_bs1.generate_until(requests_bs1, disable_tqdm=True)

    assert sched_spy.called
    assert lm_auto.batch_sizes == {0: 8}
    assert out_auto == out_bs1
    assert len(probe_calls) == 1
    ctx_shape, probe_max_len, probe_kwargs = probe_calls[0]
    expected_total = len(lm_auto.tok_encode(prompts[1])) + 12
    assert ctx_shape == (8, expected_total - 1)
    assert probe_max_len == expected_total
    assert probe_max_len < lm_auto.max_length
    assert "attention_mask" in probe_kwargs


@pytest.mark.parametrize(
    ("gen_kwargs", "expected_total"),
    [
        ({"max_gen_toks": 10}, 16),
        ({"max_new_tokens": 14}, 20),
        ({"max_tokens": 18}, 24),
        ({"max_completion_tokens": 22}, 28),
        ({"max_length": 40}, 40),
        ({"max_length": 40, "max_gen_toks": 16}, 40),
    ],
)
def test_detect_batch_size_gen_kwargs_aliases(gen_kwargs, expected_total):
    lm = _make_causal_hflm(max_length=512, max_batch_size=4, batch_size="auto")
    prompt = " ".join(f"w{i}" for i in range(6))
    recorded: list[tuple[tuple[int, ...], int]] = []
    orig_generate = lm._model_generate

    def spy_generate(context, max_length, stop, **kwargs):
        recorded.append((tuple(context.shape), max_length))
        return orig_generate(
            context=context, max_length=max_length, stop=stop, **kwargs
        )

    with patch.object(lm, "_model_generate", side_effect=spy_generate):
        bs = lm._detect_batch_size([(prompt, gen_kwargs)], pos=0)

    assert bs == 4
    assert recorded == [((4, expected_total - 1), expected_total)]


@pytest.mark.parametrize(
    ("gen_kwargs", "expected_keys"),
    [
        (
            {"max_gen_toks": 8, "num_beams": 2, "do_sample": False},
            {"num_beams": 2, "do_sample": False},
        ),
        (
            {"max_gen_toks": 8, "num_beams": 2, "do_sample": True, "temperature": 0.7},
            {"num_beams": 2, "do_sample": True, "temperature": 0.7},
        ),
        (
            {"max_gen_toks": 8, "do_sample": True},
            {"do_sample": True, "temperature": 1.0},
        ),
        (
            {
                "max_gen_toks": 8,
                "num_beams": 2,
                "num_return_sequences": 2,
                "do_sample": False,
            },
            {"num_beams": 2, "num_return_sequences": 2, "do_sample": False},
        ),
        (
            {
                "max_gen_toks": 8,
                "do_sample": True,
                "temperature": 0.8,
                "num_return_sequences": 2,
            },
            {"do_sample": True, "temperature": 0.8, "num_return_sequences": 2},
        ),
    ],
)
def test_causal_probe_forwards_sampling_beams_and_runs_real_model(
    gen_kwargs, expected_keys
):
    lm = _make_causal_hflm(max_length=128, max_batch_size=2, batch_size="auto")
    prompt = "w0 w1 w2 w3"
    seen_kwargs: list[dict] = []
    orig_generate = lm._model_generate

    def spy_generate(context, max_length, stop, **kwargs):
        seen_kwargs.append(dict(kwargs))
        return orig_generate(
            context=context, max_length=max_length, stop=stop, **kwargs
        )

    with patch.object(lm, "_model_generate", side_effect=spy_generate):
        bs = lm._detect_batch_size([(prompt, gen_kwargs)], pos=0)

    assert bs == 2
    assert len(seen_kwargs) == 1
    for key, val in expected_keys.items():
        assert seen_kwargs[0][key] == val


def test_causal_probe_handles_pad_token_id_one():
    lm = _make_causal_hflm(
        max_length=128, max_batch_size=2, batch_size="auto", pad_token_id=1
    )
    seen: list[tuple[torch.Tensor, torch.Tensor]] = []
    orig_generate = lm._model_generate

    def spy_generate(context, max_length, stop, **kwargs):
        seen.append((context.clone(), kwargs["attention_mask"].clone()))
        return orig_generate(
            context=context, max_length=max_length, stop=stop, **kwargs
        )

    with patch.object(lm, "_model_generate", side_effect=spy_generate):
        bs = lm._detect_batch_size([("w0 w1 w2", {"max_gen_toks": 6})], pos=0)

    assert bs == 2
    ctx, attn = seen[0]
    assert bool((ctx != lm.tokenizer.pad_token_id).all())
    assert bool((attn == 1).all())


def test_causal_max_gen_toks_ge_max_length_raises():
    lm = _make_causal_hflm(max_length=64, max_batch_size=4, batch_size="auto")
    with pytest.raises(
        AssertionError, match="must be less than model's maximum sequence length"
    ):
        lm._detect_batch_size([("w0 w1", {"max_gen_toks": 64})], pos=0)


def test_multiple_gen_kwargs_groups_reset_and_redetect_batch_sizes():
    lm = _make_causal_hflm(max_length=256, max_batch_size=8, batch_size="auto")
    short_kwargs = {"max_gen_toks": 8, "do_sample": False, "until": []}
    long_kwargs = {"max_gen_toks": 80, "do_sample": False, "until": []}

    requests = [
        _gen_instance("w0 w1 w2", short_kwargs, 0),
        _gen_instance("w0 w1", short_kwargs, 1),
        _gen_instance("w0 w1 w2 w3", long_kwargs, 2),
        _gen_instance("w0 w1 w2", long_kwargs, 3),
    ]

    detected_per_group: list[int] = []
    orig_detect = lm._detect_batch_size
    orig_generate = lm._model_generate

    def oom_on_long_large_batch(context, max_length, stop, **kwargs):
        if stop == [] and max_length > 40 and context.shape[0] > 2:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory.")
        return orig_generate(
            context=context, max_length=max_length, stop=stop, **kwargs
        )

    def spy_detect(reqs=None, pos=0):
        bs = orig_detect(reqs, pos)
        detected_per_group.append(bs)
        return bs

    with (
        patch.object(lm, "_model_generate", side_effect=oom_on_long_large_batch),
        patch.object(lm, "_detect_batch_size", side_effect=spy_detect),
    ):
        res = lm.generate_until(requests, disable_tqdm=True)

    assert len(res) == 4
    assert detected_per_group == [8, 2]
    assert lm.batch_sizes == {0: 2}


def test_empty_requests_returns_empty_without_probing():
    lm = _make_causal_hflm(max_length=128, max_batch_size=4, batch_size="auto")
    with patch.object(lm, "_detect_batch_size") as detect_mock:
        assert lm.generate_until([], disable_tqdm=True) == []
    detect_mock.assert_not_called()


def test_oom_backoff_finds_largest_fitting_batch_size():
    lm = _make_causal_hflm(max_length=128, max_batch_size=8, batch_size="auto")
    orig_generate = lm._model_generate

    def oom_above_four(context, max_length, stop, **kwargs):
        if context.shape[0] > 4:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory.")
        return orig_generate(
            context=context, max_length=max_length, stop=stop, **kwargs
        )

    with patch.object(lm, "_model_generate", side_effect=oom_above_four):
        bs = lm._detect_batch_size([("w0 w1 w2 w3", {"max_gen_toks": 8})], pos=0)

    assert 1 < bs <= 4


def test_seq2seq_generate_probe_uses_distinct_shapes_and_skips_log_softmax():
    lm = _make_seq2seq_hflm(max_length=128, max_batch_size=4, batch_size="auto")
    prompt = " ".join(f"w{i}" for i in range(10))
    calls: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = []
    orig_call = lm._model_call

    def spy_call(inps, attn_mask=None, labels=None):
        calls.append((tuple(inps.shape), tuple(attn_mask.shape), tuple(labels.shape)))
        return orig_call(inps, attn_mask=attn_mask, labels=labels)

    with (
        patch.object(lm, "_model_call", side_effect=spy_call),
        patch.object(
            F, "log_softmax", side_effect=AssertionError("unexpected log_softmax")
        ),
    ):
        bs = lm._detect_batch_size(
            [(prompt, {"max_gen_toks": 24, "num_beams": 3})], pos=0
        )

    assert bs == 4
    assert len(calls) == 1
    inp_shape, mask_shape, label_shape = calls[0]
    prompt_len = len(lm.tok_encode(prompt))
    assert inp_shape == (4 * 3, prompt_len)
    assert mask_shape == (4 * 3, prompt_len)
    assert label_shape == (4 * 3, prompt_len + 24)
    assert inp_shape[1] != label_shape[1]


def test_loglikelihood_auto_preserves_log_softmax_probe():
    lm_auto = _make_causal_hflm(max_length=128, max_batch_size=4, batch_size="auto")
    lm_bs1 = _make_causal_hflm(max_length=128, max_batch_size=4, batch_size=1)
    lm_bs1.model.load_state_dict(lm_auto.model.state_dict())

    reqs_auto = [
        _ll_instance("w0 w1 w2", " w3 w4", 0),
        _ll_instance("w5 w6", " w7", 1),
    ]
    reqs_bs1 = [
        _ll_instance("w0 w1 w2", " w3 w4", 0),
        _ll_instance("w5 w6", " w7", 1),
    ]

    log_softmax_calls = 0
    orig_log_softmax = F.log_softmax

    def spy_log_softmax(*args, **kwargs):
        nonlocal log_softmax_calls
        log_softmax_calls += 1
        return orig_log_softmax(*args, **kwargs)

    with patch.object(F, "log_softmax", side_effect=spy_log_softmax):
        out_auto = lm_auto.loglikelihood(reqs_auto, disable_tqdm=True)

    out_bs1 = lm_bs1.loglikelihood(reqs_bs1, disable_tqdm=True)

    assert log_softmax_calls >= 5
    assert lm_auto.batch_sizes == {0: 4}
    for (ll_a, greedy_a), (ll_b, greedy_b) in zip(out_auto, out_bs1, strict=True):
        assert ll_a == pytest.approx(ll_b, abs=1e-4)
        assert greedy_a == greedy_b


@pytest.mark.parametrize("backend", ["causal", "seq2seq"])
def test_empty_prompt_string_does_not_crash(backend):
    lm = (
        _make_causal_hflm(max_length=64, max_batch_size=2, batch_size="auto")
        if backend == "causal"
        else _make_seq2seq_hflm(max_length=64, max_batch_size=2, batch_size="auto")
    )
    bs = lm._detect_batch_size([("", {"max_gen_toks": 8})], pos=0)
    assert bs == 2


def test_generation_config_max_new_tokens_does_not_hijack_probe():
    lm = _make_causal_hflm(max_length=64, max_batch_size=2, batch_size="auto")
    lm.model.generation_config.max_new_tokens = 100
    outputs: list[tuple[int, ...]] = []
    orig_generate = lm._model_generate

    def spy_generate(context, max_length, stop, **kwargs):
        out = orig_generate(context=context, max_length=max_length, stop=stop, **kwargs)
        outputs.append(tuple(out.shape))
        return out

    with patch.object(lm, "_model_generate", side_effect=spy_generate):
        bs = lm._detect_batch_size([("w0 w1 w2 w3", {"max_gen_toks": 8})], pos=0)

    assert bs == 2
    assert outputs == [(2, 12)]


def test_explicit_max_length_clamped_to_model_max_length():
    lm = _make_causal_hflm(max_length=64, max_batch_size=2, batch_size="auto")
    recorded: list[tuple[tuple[int, ...], int]] = []
    orig_generate = lm._model_generate

    def spy_generate(context, max_length, stop, **kwargs):
        recorded.append((tuple(context.shape), max_length))
        return orig_generate(
            context=context, max_length=max_length, stop=stop, **kwargs
        )

    with patch.object(lm, "_model_generate", side_effect=spy_generate):
        bs = lm._detect_batch_size(
            [("w0 w1 w2", {"max_length": 100, "max_gen_toks": 10})], pos=0
        )

    assert bs == 2
    assert recorded == [((2, 63), 64)]


@pytest.mark.parametrize("backend", ["causal", "seq2seq"])
def test_explicit_max_length_none_falls_back_to_prompt_plus_gen_toks(backend):
    lm = (
        _make_causal_hflm(max_length=128, max_batch_size=2, batch_size="auto")
        if backend == "causal"
        else _make_seq2seq_hflm(max_length=128, max_batch_size=2, batch_size="auto")
    )
    bs = lm._detect_batch_size(
        [("w0 w1 w2 w3", {"max_length": None, "max_gen_toks": 10})], pos=0
    )
    assert bs == 2


def test_seq2seq_probe_inherits_generation_config_num_beams():
    lm = _make_seq2seq_hflm(max_length=128, max_batch_size=2, batch_size="auto")
    lm.model.generation_config.num_beams = 4
    calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    orig_call = lm._model_call

    def spy_call(inps, attn_mask=None, labels=None):
        calls.append((tuple(inps.shape), tuple(labels.shape)))
        return orig_call(inps, attn_mask=attn_mask, labels=labels)

    with patch.object(lm, "_model_call", side_effect=spy_call):
        bs = lm._detect_batch_size([("w0 w1 w2 w3", {"max_gen_toks": 12})], pos=0)

    assert bs == 2
    prompt_len = len(lm.tok_encode("w0 w1 w2 w3"))
    assert calls == [((2 * 4, prompt_len), (2 * 4, prompt_len + 12))]


def test_multi_gpu_single_collective_probe_with_unequal_groups_and_empty_shard():
    lm_rank0 = _make_causal_hflm(max_length=128, max_batch_size=4, batch_size="auto")
    lm_rank0._world_size = 2
    lm_rank0._rank = 0

    reqs_rank0 = [
        _gen_instance("w0 w1 w2 w3 w4 w5", {"max_gen_toks": 8, "until": []}, 0),
        _gen_instance("w0 w1 w2", {"max_gen_toks": 10, "num_beams": 3, "until": []}, 1),
        _gen_instance("w0 w1", {"max_gen_toks": 16, "until": []}, 2),
    ]

    gather_calls_r0 = 0
    probed_reqs_r0: list[object] = []
    orig_detect_r0 = lm_rank0._detect_batch_size

    def fake_all_gather_r0(tensor):
        nonlocal gather_calls_r0
        gather_calls_r0 += 1
        return torch.tensor([int(tensor.item()), 2], device=tensor.device)

    def spy_detect_r0(reqs=None, pos=0):
        probed_reqs_r0.append(reqs)
        return orig_detect_r0(reqs, pos)

    with (
        patch.object(lm_rank0, "all_gather", side_effect=fake_all_gather_r0),
        patch.object(lm_rank0, "_detect_batch_size", side_effect=spy_detect_r0),
    ):
        res_r0 = lm_rank0.generate_until(reqs_rank0, disable_tqdm=True)

    assert len(res_r0) == 3
    assert gather_calls_r0 == 1
    assert len(probed_reqs_r0) == 1
    assert probed_reqs_r0[0][0][1]["num_beams"] == 3

    lm_rank1 = _make_causal_hflm(max_length=128, max_batch_size=4, batch_size="auto")
    lm_rank1._world_size = 2
    lm_rank1._rank = 1
    gather_calls_r1: list[int] = []

    def fake_all_gather_r1(tensor):
        gather_calls_r1.append(int(tensor.item()))
        return torch.tensor([4, int(tensor.item())], device=tensor.device)

    with (
        patch.object(lm_rank1, "all_gather", side_effect=fake_all_gather_r1),
        patch.object(
            lm_rank1,
            "_detect_batch_size",
            side_effect=AssertionError("empty rank must not probe"),
        ),
    ):
        res_r1 = lm_rank1.generate_until([], disable_tqdm=True)

    assert res_r1 == []
    assert gather_calls_r1 == [4]


def test_prompt_truncation_clamps_probe_shapes():
    lm_causal = _make_causal_hflm(max_length=64, max_batch_size=2, batch_size="auto")
    long_prompt = " ".join(f"w{i % 50}" for i in range(80))
    recorded_causal: list[tuple[tuple[int, ...], int]] = []
    orig_generate = lm_causal._model_generate

    def spy_generate(context, max_length, stop, **kwargs):
        recorded_causal.append((tuple(context.shape), max_length))
        return orig_generate(
            context=context, max_length=max_length, stop=stop, **kwargs
        )

    with patch.object(lm_causal, "_model_generate", side_effect=spy_generate):
        bs = lm_causal._detect_batch_size([(long_prompt, {"max_gen_toks": 16})], pos=0)

    assert bs == 2
    assert recorded_causal == [((2, 63), 64)]

    lm_s2s = _make_seq2seq_hflm(max_length=64, max_batch_size=2, batch_size="auto")
    recorded_s2s: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    orig_call = lm_s2s._model_call

    def spy_call(inps, attn_mask=None, labels=None):
        recorded_s2s.append((tuple(inps.shape), tuple(labels.shape)))
        return orig_call(inps, attn_mask=attn_mask, labels=labels)

    with patch.object(lm_s2s, "_model_call", side_effect=spy_call):
        bs_s2s = lm_s2s._detect_batch_size(
            [(" ".join(f"w{i % 50}" for i in range(50)), {"max_gen_toks": 30})], pos=0
        )

    assert bs_s2s == 2
    assert recorded_s2s == [((2, 50), (2, 64))]


def test_all_oom_generate_probe_falls_back_to_one():
    lm = _make_causal_hflm(max_length=64, max_batch_size=4, batch_size="auto")

    def always_oom(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory.")

    with patch.object(lm, "_model_generate", side_effect=always_oom):
        bs = lm._detect_batch_size([("w0 w1 w2", {"max_gen_toks": 8})], pos=0)

    assert bs == 1


def test_seq2seq_generate_until_auto_end_to_end_matches_fixed_batch():
    lm_auto = _make_seq2seq_hflm(max_length=128, max_batch_size=4, batch_size="auto")
    lm_fixed = _make_seq2seq_hflm(max_length=128, max_batch_size=4, batch_size=4)
    lm_fixed.model.load_state_dict(lm_auto.model.state_dict())

    prompts = ["w0 w1 w2 w3", "w4 w5", "w6 w7 w8"]
    gen_kwargs = {"max_gen_toks": 8, "do_sample": False, "until": []}
    reqs_auto = [_gen_instance(p, dict(gen_kwargs), i) for i, p in enumerate(prompts)]
    reqs_fixed = [_gen_instance(p, dict(gen_kwargs), i) for i, p in enumerate(prompts)]

    out_auto = lm_auto.generate_until(reqs_auto, disable_tqdm=True)
    out_fixed = lm_fixed.generate_until(reqs_fixed, disable_tqdm=True)

    assert lm_auto.batch_sizes == {0: 4}
    assert out_auto == out_fixed


def test_generate_until_auto_batch_schedule_redetects():
    lm = _make_causal_hflm(max_length=128, max_batch_size=4, batch_size="auto:2")
    prompts = [
        " ".join(f"w{i}" for i in range(20)),
        " ".join(f"w{i}" for i in range(18)),
        "w0 w1",
        "w2 w3",
    ]
    gen_kwargs = {"max_gen_toks": 10, "do_sample": False, "until": []}
    reqs = [_gen_instance(p, dict(gen_kwargs), i) for i, p in enumerate(prompts)]
    orig_generate = lm._model_generate

    def oom_long_large_batch(context, max_length, stop, **kwargs):
        if stop == [] and max_length > 20 and context.shape[0] > 2:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory.")
        return orig_generate(
            context=context, max_length=max_length, stop=stop, **kwargs
        )

    with patch.object(lm, "_model_generate", side_effect=oom_long_large_batch):
        res = lm.generate_until(reqs, disable_tqdm=True)

    assert len(res) == 4
    assert lm.batch_sizes == {0: 2, 1: 4}
