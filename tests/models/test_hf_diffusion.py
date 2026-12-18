from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from lm_eval.api.instance import Instance
from lm_eval.api.registry import get_model
from lm_eval.models import hf_diffusion
from lm_eval.models.hf_diffusion import (
    AUTO_ADAPTER,
    DiffusionLM,
    _tail_logits_forward,
    _TailLogits,
    gen_llada2,
    llada_v1_generate,
    resolve_adapter,
)


PROMPTS = [
    "Question: What is 2 + 3?\nAnswer:",
    "The capital of France is",
    "def fibonacci(n):",
]


class CharTokenizer:
    """Token id = ord(char); enough for the output normalization code paths."""

    pad_token_id = 0
    eos_token_id = 1

    def decode(self, ids, **kwargs):
        return "".join(chr(i) for i in ids)


def bare_lm(**attrs) -> DiffusionLM:
    """DiffusionLM without loading a model."""
    lm = DiffusionLM.__new__(DiffusionLM)
    lm.tokenizer = CharTokenizer()
    lm.strip_leading_newlines = False
    for key, value in attrs.items():
        setattr(lm, key, value)
    return lm


def ids(text: str) -> torch.Tensor:
    return torch.tensor([ord(c) for c in text])


def test_registered_names():
    assert get_model("dllm") is DiffusionLM
    assert get_model("hf-diffusion") is DiffusionLM


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (SimpleNamespace(model_type="llada2_moe", architectures=None), "llada2"),
        (SimpleNamespace(model_type="dream", architectures=["DreamModel"]), "dream"),
        (
            SimpleNamespace(model_type="qwen2", architectures=["Fast_dLLM_Qwen"]),
            "hf_like",
        ),
        (SimpleNamespace(model_type="gpt_neox", architectures=None), "hf_like"),
    ],
)
def test_auto_adapter(config, expected):
    assert resolve_adapter("auto", config) == expected


def test_explicit_and_unknown_adapter():
    config = SimpleNamespace(model_type="dream", architectures=None)
    assert resolve_adapter("llada_v1", config) == "llada_v1"
    with pytest.raises(ValueError, match="unknown adapter"):
        resolve_adapter("nope", config)


def test_auto_adapter_targets_exist():
    assert set(AUTO_ADAPTER.values()) <= set(hf_diffusion.ADAPTERS)


@pytest.mark.parametrize("with_prompt", [True, False])
def test_with_prompt_normalizes_and_pads(with_prompt):
    lm = bare_lm()
    context = torch.stack([ids("ab"), ids("cd")])
    answers = [ids("xyz"), ids("w")]
    out = [torch.cat([c, a]) for c, a in zip(context, answers, strict=True)]
    if not with_prompt:
        out = answers
    full = lm._with_prompt(context, out)
    assert full.tolist() == [
        ids("abxyz").tolist(),
        ids("cdw").tolist() + [CharTokenizer.pad_token_id] * 2,
    ]


def test_with_prompt_accepts_dict_and_tuple_outputs():
    lm = bare_lm()
    context = ids("ab")[None]
    expected = ids("abc")[None].tolist()
    assert lm._with_prompt(context, {"sequences": ids("abc")}).tolist() == expected
    assert lm._with_prompt(context, (ids("c")[None], 7)).tolist() == expected


def test_strip_leading_newlines():
    context = ids("ab")[None]
    out = ids("\n\n 42\n\n")[None]
    assert (
        bare_lm()._with_prompt(context, out).tolist()
        == ids("ab\n\n 42\n\n")[None].tolist()
    )
    stripped = bare_lm(strip_leading_newlines=True)._with_prompt(context, out)
    assert stripped.tolist() == ids("ab42\n\n")[None].tolist()


@pytest.mark.parametrize("method", ["loglikelihood", "loglikelihood_rolling"])
def test_loglikelihood_not_implemented(method):
    with pytest.raises(NotImplementedError, match="generate_until"):
        getattr(bare_lm(), method)([])


def test_batch_size_one_for_diffusion_adapters():
    lm = bare_lm(adapter_name="dream")
    with pytest.raises(ValueError, match="batch_size=1"):
        lm._model_generate(torch.ones(2, 3, dtype=torch.long), max_length=5, stop=[])


def test_hf_like_passes_stop_sequences(monkeypatch):
    calls = {}

    def generate(input_ids, attention_mask, max_new_tokens, **kwargs):
        calls.update(kwargs, max_new_tokens=max_new_tokens)
        return torch.cat([input_ids, ids("ok")[None]], dim=1)

    monkeypatch.setattr(
        hf_diffusion, "stop_sequences_criteria", lambda tok, stop, *a: ("stop", stop)
    )
    lm = bare_lm(adapter_name="hf_like", mixed_precision_dtype=None)
    lm._model = SimpleNamespace(generate=generate)
    lm._device = torch.device("cpu")
    context = ids("ab")[None]
    out = lm._model_generate(context, max_length=6, stop=["<|im_end|>"])
    assert out.tolist() == ids("abok")[None].tolist()
    assert calls["stopping_criteria"] == ("stop", ["<|im_end|>"])
    assert calls["pad_token_id"] == CharTokenizer.pad_token_id
    assert calls["max_new_tokens"] == 4
    assert calls["do_sample"] is False


class TinyLM(nn.Module):
    def __init__(self, vocab: int = 11, hidden: int = 8):
        super().__init__()
        torch.manual_seed(0)
        self.embed = nn.Embedding(vocab, hidden)
        self.lm_head = nn.Linear(hidden, vocab)

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(logits=self.lm_head(self.embed(input_ids)))


def test_tail_logits_match_full_forward():
    model, block = TinyLM(), 4
    input_ids = torch.randint(0, 11, (1, 10))
    full = model(input_ids).logits
    tail = _tail_logits_forward(model, block)(input_ids).logits
    assert isinstance(tail, _TailLogits)
    torch.testing.assert_close(tail[:, 6:10], full[:, 6:10])
    torch.testing.assert_close(tail[:, 7:9, :], full[:, 7:9, :])
    for outside in (slice(2, 6), slice(-4, None)):
        with pytest.raises(IndexError):
            tail[:, outside]
    # the hook is removed after the call
    assert model(input_ids).logits.shape == full.shape


def test_llada2_adapter_restores_forward():
    class LLaDA2Like(TinyLM):
        def generate(self, inputs, block_length, gen_length, temperature=0.0):
            x = torch.cat([inputs, torch.zeros(1, gen_length, dtype=torch.long)], 1)
            n = x.shape[1]
            return self(x).logits[:, n - block_length : n].argmax(-1)

    model = LLaDA2Like()
    lm = SimpleNamespace(model=model)
    out = gen_llada2(lm, torch.randint(0, 11, (1, 9)), None, 3, {"block_length": 4})
    assert out.shape == (1, 4)
    assert "forward" not in vars(model)


def test_llada_v1_sampler_fills_masks_and_stops_at_eos():
    mask_id, eos = 10, 3

    class Constant(nn.Module):
        def forward(self, x, **kwargs):
            logits = torch.zeros(*x.shape, 11)
            logits[..., eos] = 1.0
            return SimpleNamespace(logits=logits)

    prompt = torch.tensor([[5, 6]])
    out = llada_v1_generate(
        Constant(),
        prompt,
        gen_length=8,
        block_length=4,
        mask_id=mask_id,
        eos_ids=(eos,),
    )
    assert out.tolist() == [[5, 6, eos, eos, eos, eos]]


@pytest.fixture(scope="module")
def pythia():
    from lm_eval.models.huggingface import HFLM

    kwargs = {
        "pretrained": "EleutherAI/pythia-70m",
        "device": "cpu",
        "dtype": "float32",
    }
    return HFLM(**kwargs), DiffusionLM(adapter="hf_like", **kwargs)


@pytest.mark.parametrize("batch_size", [1, 2])
def test_hf_like_matches_hf(pythia, batch_size):
    hf, dllm = pythia
    gen_kwargs = {"until": ["\n\n"], "max_gen_toks": 16, "do_sample": False}
    requests = [
        Instance("generate_until", {}, (p, dict(gen_kwargs)), idx)
        for idx, p in enumerate(PROMPTS)
    ]
    hf.batch_size_per_gpu = dllm.batch_size_per_gpu = batch_size
    assert dllm.generate_until(requests) == hf.generate_until(requests)
