"""Offline coverage for the Qwen audio adapter's per-request clip limit."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lm_eval.api.instance import Instance
from lm_eval.models.hf_audiolm import HFAUDIOLMQWEN


class ProcessorCalled(Exception):
    """Stop at the processor boundary, before moving tensors to CUDA."""


@pytest.mark.parametrize("legacy_processor", [True, False])
@pytest.mark.parametrize(
    ("max_audios", "expected_clips", "expected_counts"),
    [(1, ["a", "c"], [1, 1]), (2, ["a", "b", "c"], [2, 1])],
)
def test_audio_limit_applies_before_flattening(
    legacy_processor, max_audios, expected_clips, expected_counts
):
    def check_batch(text, clips):
        assert clips == expected_clips
        assert [prompt.count("<|AUDIO|>") for prompt in text] == expected_counts
        raise ProcessorCalled

    # Qwen2AudioProcessor renamed its second argument from audios to audio.
    def old_processor(text, audios=None, **kwargs):
        check_batch(text, audios)

    def new_processor(text, audio=None, **kwargs):
        check_batch(text, audio)

    model = HFAUDIOLMQWEN.__new__(HFAUDIOLMQWEN)
    model.max_audios = max_audios
    model.chat_applied = False
    model.batch_size_per_gpu = 2
    model._max_length = 512
    model.truncation = False
    model.tokenizer = SimpleNamespace(eos_token_id=0)
    model.tok_encode = list
    model.tok_decode = Mock(return_value="<eos>")
    model.processor = old_processor if legacy_processor else new_processor

    # The collator puts the longer prompt first, regardless of input order.
    single = {"audio": [{"array": "c"}]}
    pair = {"audio": [{"array": "a"}, {"array": "b"}]}
    requests = [
        Instance("generate_until", {}, ("<audio>", {}, single), 0),
        Instance("generate_until", {}, ("<audio> and <audio>", {}, pair), 1),
    ]
    with pytest.raises(ProcessorCalled):
        model.generate_until(requests, disable_tqdm=True)
    assert len(pair["audio"]) == 2
