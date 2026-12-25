"""CPU-only tests for full-continuation scoring in the TensorRT-LLM adapter."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lm_eval.api.instance import Instance
from lm_eval.api.model import TemplateLM
from lm_eval.models import trtllm_causallms as trt


class _Tokenizer:
    """One token per character, no implicit special tokens."""

    bos_token_id = 0
    eos_token_id = 0

    def decode(self, token):
        return "<BOS>" if token == 0 else chr(token)

    def __call__(self, texts, **kwargs):
        return SimpleNamespace(input_ids=[[ord(c) for c in text] for text in texts])


def _backend_generate(inputs, sampling_params):
    """Supply the adapter's documented prompt-logprobs representation."""
    assert sampling_params.prompt_logprobs == 1
    assert sampling_params.max_tokens == 1
    return [
        SimpleNamespace(
            outputs=[
                SimpleNamespace(
                    prompt_logprobs=[
                        {token: SimpleNamespace(logprob=-1.0, rank=1)}
                        for token in prompt
                    ]
                )
            ]
        )
        for prompt in inputs
    ]


@pytest.fixture
def trt_lm(monkeypatch):
    """Use the real adapter except for the GPU constructor and generation boundary."""
    model = trt.TRTLLM.__new__(trt.TRTLLM)
    TemplateLM.__init__(model)
    model.max_input_len = 8
    model.max_output_len = 16
    model.batch_size = 2
    model.custom_prefix_token_id = None
    model.tokenizer = _Tokenizer()
    model.add_bos_token = False
    model.llm = SimpleNamespace(generate=Mock(side_effect=_backend_generate))
    monkeypatch.setattr(trt, "SamplingParams", SimpleNamespace, raising=False)
    return model


def _request(context, continuation, idx=0):
    return Instance(
        request_type="loglikelihood", doc={}, arguments=(context, continuation), idx=idx
    )


@pytest.mark.parametrize("length", [8, 9, 16])
def test_oversized_continuation_is_rejected_before_generation(trt_lm, length):
    with pytest.raises(ValueError, match=r"continuation.*at most 7"):
        trt_lm.loglikelihood([_request("C", "a" * length)], disable_tqdm=True)
    trt_lm.llm.generate.assert_not_called()


def test_maximum_valid_continuation_preserves_conditioning_token(trt_lm):
    result = trt_lm.loglikelihood([_request("XYZ", "abcdefg")], disable_tqdm=True)

    assert result == [(-7.0, True)]
    prompt = trt_lm.llm.generate.call_args.kwargs["inputs"]
    assert prompt == [[ord(c) for c in "Zabcdefg"]]


def test_reordered_valid_batch_only_truncates_context(trt_lm):
    result = trt_lm.loglikelihood(
        [_request("C", "ab", 0), _request("ABCDEF", "defg", 1)],
        disable_tqdm=True,
    )

    assert result == [(-2.0, True), (-4.0, True)]
    prompts = trt_lm.llm.generate.call_args.kwargs["inputs"]
    assert prompts == [[ord(c) for c in "CDEFdefg"], [ord(c) for c in "Cab"]]


def test_oversized_member_rejects_mixed_batch_before_generation(trt_lm):
    requests = [_request("C", "ab", 0), _request("C", "a" * 9, 1)]
    with pytest.raises(ValueError, match=r"continuation.*at most 7"):
        trt_lm.loglikelihood(requests, disable_tqdm=True)
    trt_lm.llm.generate.assert_not_called()


def test_rolling_scores_all_tokens_without_scoring_prefix(trt_lm):
    text = "abcdefghijklmnopq"
    request = Instance(
        request_type="loglikelihood_rolling", doc={}, arguments=(text,), idx=0
    )

    assert trt_lm.loglikelihood_rolling([request], disable_tqdm=True) == [-17.0]
