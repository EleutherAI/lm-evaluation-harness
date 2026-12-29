"""Offline generation tests for the Qwen2-Audio adapter."""

from unittest.mock import Mock

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from lm_eval.models.hf_audiolm import HFAUDIOLMQWEN


@pytest.fixture
def audio_lm():
    # Skip pretrained weights but use the real stop criteria and token decoding.
    lm = HFAUDIOLMQWEN.__new__(HFAUDIOLMQWEN)
    lm._model = Mock(spec=["generate"])
    pad = "<pad>"
    lm.tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({pad: 0, "listen": 1, "stop": 2})),
        pad_token=pad,
    )
    return lm


@pytest.mark.parametrize(
    "options",
    [{}, {"temperature": 0.0}, {"do_sample": True, "temperature": 0.7}],
    ids=["default", "zero-temperature", "sampling"],
)
def test_audio_inputs_and_decoding_options(audio_lm, options):
    inputs = {
        "input_ids": torch.tensor([[1, 1]]),
        "input_features": torch.ones(1, 128, 4),
        "feature_attention_mask": torch.tensor([[1, 1, 1, 0]]),
    }
    result = audio_lm._model_multimodal_generate(
        inputs, max_length=12, stop=[], **options
    )

    generate = audio_lm.model.generate
    assert result is generate.return_value
    kwargs = generate.call_args.kwargs
    for key, value in inputs.items():
        assert torch.equal(kwargs[key], value)
    assert kwargs["max_length"] == 12
    assert kwargs["pad_token_id"] == audio_lm.tokenizer.pad_token_id
    if options.get("do_sample"):
        assert kwargs["do_sample"] is True
        assert kwargs["temperature"] == 0.7
    else:
        assert kwargs["do_sample"] is False
        assert "temperature" not in kwargs


def test_stop_ignores_prompt_and_waits_for_both_rows(audio_lm):
    # Both prompts end in "stop", with left padding on the shorter prompt.
    prompts = torch.tensor([[0, 0, 1, 2], [1, 1, 1, 2]])
    audio_lm._model_multimodal_generate(
        {"input_ids": prompts}, max_length=12, stop=["stop"]
    )
    criteria = audio_lm.model.generate.call_args.kwargs["stopping_criteria"]

    # Only the first row generates "stop" immediately. The second needs another token.
    first = torch.cat([prompts, torch.tensor([[2], [1]])], dim=1)
    assert not criteria(first, scores=None).all()
    second = torch.cat([first, torch.tensor([[1], [2]])], dim=1)
    assert criteria(second, scores=None).all()
