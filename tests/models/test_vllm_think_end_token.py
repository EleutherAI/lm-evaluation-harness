"""CPU-only tests for VLLM int and str think_end_token handling (#3414)."""

import importlib
import importlib.metadata
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import lm_eval.models as lm_eval_models
from lm_eval.api.instance import Instance


class _FakeSamplingParams:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


@pytest.fixture(scope="module")
def vllm_module():
    """Import lm_eval.models.vllm_causallms on CPU without requiring vllm."""
    if "lm_eval.models.vllm_causallms" in sys.modules:
        yield sys.modules["lm_eval.models.vllm_causallms"]
        return

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.LLM = MagicMock()
    fake_vllm.SamplingParams = _FakeSamplingParams
    fake_vllm.TokensPrompt = MagicMock()

    fake_lora = types.ModuleType("vllm.lora")
    fake_lora_req = types.ModuleType("vllm.lora.request")
    fake_lora_req.LoRARequest = MagicMock()

    fake_renderers = types.ModuleType("vllm.renderers")
    fake_renderers_hf = types.ModuleType("vllm.renderers.hf")
    fake_renderers_hf.resolve_chat_template = MagicMock()

    fake_tokenizers = types.ModuleType("vllm.tokenizers")
    fake_tokenizers.get_tokenizer = MagicMock()

    stubs = {
        "vllm": fake_vllm,
        "vllm.lora": fake_lora,
        "vllm.lora.request": fake_lora_req,
        "vllm.renderers": fake_renderers,
        "vllm.renderers.hf": fake_renderers_hf,
        "vllm.tokenizers": fake_tokenizers,
    }
    orig_version = importlib.metadata.version

    def _fake_version(name: str) -> str:
        if name == "vllm":
            return "0.18.0"
        return orig_version(name)

    def _noop_register_model(*args, **kwargs):
        return lambda cls: cls

    had_causal_attr = hasattr(lm_eval_models, "vllm_causallms")
    try:
        with (
            patch.dict(sys.modules, stubs),
            patch("importlib.metadata.version", side_effect=_fake_version),
            patch(
                "lm_eval.api.registry.register_model",
                side_effect=_noop_register_model,
            ),
        ):
            mod = importlib.import_module("lm_eval.models.vllm_causallms")
        yield mod
    finally:
        sys.modules.pop("lm_eval.models.vllm_causallms", None)
        if not had_causal_attr and hasattr(lm_eval_models, "vllm_causallms"):
            delattr(lm_eval_models, "vllm_causallms")


def _make_stub_vllm(vllm_cls, think_end_token, decode_map: dict[tuple[int, ...], str]):
    lm = vllm_cls.__new__(vllm_cls)
    lm.think_end_token = think_end_token
    lm._max_length = 128
    lm._max_gen_toks = 32
    lm.batch_size = 4
    lm.truncation_side = "left"
    lm.add_bos_token = False
    lm.cache_hook = MagicMock()

    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2
    tokenizer.eos_token = "</s>"  # noqa: S105
    tokenizer.decode_calls = []

    def _decode(ids, skip_special_tokens=False):
        if isinstance(ids, int):
            return "</s>" if ids == 2 else f"<tok:{ids}>"
        tokenizer.decode_calls.append((list(ids), skip_special_tokens))
        return decode_map.get(tuple(ids), "")

    tokenizer.decode.side_effect = _decode
    lm.tokenizer = tokenizer
    lm.tok_encode = lambda text, **kwargs: (
        [[10, 11] for _ in text] if not isinstance(text, str) else [10, 11]
    )
    return lm


def _make_request(prompt: str, gen_kwargs: dict) -> Instance:
    return Instance(
        request_type="generate_until",
        doc={},
        arguments=(prompt, gen_kwargs),
        idx=0,
    )


@pytest.mark.parametrize(
    "raw_value,expected",
    [
        (151668, 151668),
        ("151668", 151668),
        (0, 0),
        ("0", 0),
        ("</think>", "</think>"),
        (None, None),
    ],
)
def test_vllm_init_normalizes_think_end_token(vllm_module, raw_value, expected):
    fake_tok = MagicMock()
    fake_tok.eos_token_id = 2
    fake_tok.pad_token = "<pad>"  # noqa: S105
    fake_tok.name_or_path = "mock-model"
    with (
        patch.object(vllm_module, "find_spec", return_value=MagicMock()),
        patch.object(vllm_module, "LLM", return_value=MagicMock()),
        patch.object(vllm_module, "get_tokenizer", return_value=fake_tok),
        patch.object(vllm_module, "configure_pad_token", return_value=fake_tok),
        patch.object(vllm_module, "resolve_hf_chat_template", return_value=None),
        patch("transformers.AutoConfig.from_pretrained", return_value=MagicMock()),
    ):
        lm = vllm_module.VLLM(pretrained="mock-model", think_end_token=raw_value)
    assert lm.think_end_token == expected
    assert type(lm.think_end_token) is type(expected)


def test_vllm_generate_until_int_think_end_token_strips_and_applies_stops(vllm_module):
    lm = _make_stub_vllm(
        vllm_module.VLLM,
        think_end_token=151668,
        decode_map={(40, 41, 2): "  42</s>\n\nextra text"},
    )
    captured_params = []

    def _fake_generate(requests, generate, sampling_params):
        captured_params.extend(sampling_params)
        return [
            SimpleNamespace(
                outputs=[
                    SimpleNamespace(
                        text="let me think\n\nstep 2</think>  42\n\nextra text",
                        token_ids=(100, 101, 151668, 40, 41, 2),
                    )
                ]
            )
        ]

    lm._model_generate = _fake_generate
    with patch.object(vllm_module, "SamplingParams", _FakeSamplingParams):
        out = lm.generate_until(
            [_make_request("What is 6*7?", {"until": ["\n\n"], "max_gen_toks": 32})],
            disable_tqdm=True,
        )

    assert out == ["42"]
    assert captured_params[0].kwargs["stop"] == ["</s>"]
    assert lm.tokenizer.decode_calls == [([40, 41, 2], False)]


def test_vllm_generate_until_int_think_end_token_uses_last_occurrence(vllm_module):
    lm = _make_stub_vllm(
        vllm_module.VLLM,
        think_end_token=151668,
        decode_map={(50,): " final answer"},
    )
    lm._model_generate = lambda requests, generate, sampling_params: [
        SimpleNamespace(
            outputs=[
                SimpleNamespace(
                    text="first</think>more thinking</think> final answer",
                    token_ids=(10, 151668, 20, 151668, 50),
                )
            ]
        )
    ]
    with patch.object(vllm_module, "SamplingParams", _FakeSamplingParams):
        out = lm.generate_until(
            [_make_request("Prompt", {"until": [], "max_gen_toks": 32})],
            disable_tqdm=True,
        )

    assert out == ["final answer"]
    assert lm.tokenizer.decode_calls == [([50], False)]


def test_vllm_generate_until_int_think_end_token_zero(vllm_module):
    """Token ID 0 is falsy in Python and must still trigger think stripping and stop deferral."""
    lm = _make_stub_vllm(
        vllm_module.VLLM,
        think_end_token=0,
        decode_map={(60,): " answer\n\ntrailing"},
    )
    captured_params = []

    def _fake_generate(requests, generate, sampling_params):
        captured_params.extend(sampling_params)
        return [
            SimpleNamespace(
                outputs=[
                    SimpleNamespace(
                        text="thought\n\n<0> answer\n\ntrailing",
                        token_ids=(10, 0, 60),
                    )
                ]
            )
        ]

    lm._model_generate = _fake_generate
    with patch.object(vllm_module, "SamplingParams", _FakeSamplingParams):
        out = lm.generate_until(
            [_make_request("Prompt", {"until": ["\n\n"], "max_gen_toks": 32})],
            disable_tqdm=True,
        )

    assert out == ["answer"]
    assert captured_params[0].kwargs["stop"] == ["</s>"]


def test_vllm_generate_until_bool_false_think_end_token_does_not_match_zero(
    vllm_module,
):
    """False is an int subclass in Python and must not act as token ID 0."""
    lm = _make_stub_vllm(
        vllm_module.VLLM,
        think_end_token=False,
        decode_map={(60,): "wrong"},
    )
    captured_params = []

    def _fake_generate(requests, generate, sampling_params):
        captured_params.extend(sampling_params)
        return [
            SimpleNamespace(
                outputs=[
                    SimpleNamespace(
                        text="plain output\n\ntrailing",
                        token_ids=(10, 0, 60),
                    )
                ]
            )
        ]

    lm._model_generate = _fake_generate
    with patch.object(vllm_module, "SamplingParams", _FakeSamplingParams):
        out = lm.generate_until(
            [_make_request("Prompt", {"until": ["\n\n"], "max_gen_toks": 32})],
            disable_tqdm=True,
        )

    assert out == ["plain output"]
    assert captured_params[0].kwargs["stop"] == ["\n\n", "</s>"]
    assert lm.tokenizer.decode_calls == []


def test_vllm_generate_until_int_think_end_token_absent_and_respects_skip_special_tokens(
    vllm_module,
):
    lm = _make_stub_vllm(
        vllm_module.VLLM,
        think_end_token=151668,
        decode_map={(70,): " <spec>ok"},
    )
    lm._model_generate = lambda requests, generate, sampling_params: [
        SimpleNamespace(
            outputs=[
                SimpleNamespace(
                    text="  unclosed thinking\n\npart",
                    token_ids=(10, 11, 12),
                )
            ]
        ),
        SimpleNamespace(
            outputs=[
                SimpleNamespace(
                    text="thinking</think> <spec>ok",
                    token_ids=(10, 151668, 70),
                )
            ]
        ),
    ]
    with patch.object(vllm_module, "SamplingParams", _FakeSamplingParams):
        out = lm.generate_until(
            [
                _make_request(
                    "P1",
                    {
                        "until": ["\n\n"],
                        "max_gen_toks": 32,
                        "skip_special_tokens": True,
                    },
                ),
                _make_request(
                    "P2",
                    {
                        "until": ["\n\n"],
                        "max_gen_toks": 32,
                        "skip_special_tokens": True,
                    },
                ),
            ],
            disable_tqdm=True,
        )

    assert out == ["unclosed thinking", "<spec>ok"]
    assert lm.tokenizer.decode_calls == [([70], True)]


def test_vllm_generate_until_str_think_end_token_unchanged(vllm_module):
    lm = _make_stub_vllm(vllm_module.VLLM, "</think>", {})
    lm._model_generate = lambda requests, generate, sampling_params: [
        SimpleNamespace(
            outputs=[
                SimpleNamespace(
                    text="reasoning</think>  yes\n\nmore",
                    token_ids=(1, 2, 3),
                )
            ]
        )
    ]
    with patch.object(vllm_module, "SamplingParams", _FakeSamplingParams):
        out = lm.generate_until(
            [_make_request("P", {"until": ["\n\n"], "max_gen_toks": 32})],
            disable_tqdm=True,
        )

    assert out == ["yes"]
    assert lm.tokenizer.decode_calls == []
