"""Batch padding for decoder-only Qwen2-Audio generation."""

import inspect
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    PreTrainedTokenizerFast,
    Qwen2AudioProcessor,
    WhisperFeatureExtractor,
)

from lm_eval.models.hf_audiolm import HFAUDIOLMQWEN


@pytest.mark.parametrize(
    ("initial_side", "options", "short_ids"),
    [
        ("right", {}, [0, 1, 2, 3, 4]),
        ("left", {}, [0, 1, 2, 3, 4]),
        ("left", {"padding_side": "right"}, [1, 2, 3, 4, 0]),
    ],
)
def test_audio_batch_padding(initial_side, options, short_ids):
    audio_tokens = ["<|audio_bos|>", "<|AUDIO|>", "<|audio_eos|>"]
    vocab = ["<pad>", *audio_tokens, "a", "b"]
    backend = Tokenizer(models.WordLevel({word: i for i, word in enumerate(vocab)}))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.add_special_tokens(audio_tokens)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token=vocab[0], padding_side=initial_side
    )
    processor = Qwen2AudioProcessor(
        WhisperFeatureExtractor(feature_size=16, chunk_length=1), tokenizer
    )

    # Transformers renamed the audio argument. Keep the padding kwargs intact.
    def process(text, audios, **kwargs):
        if "audio" in inspect.signature(processor.__call__).parameters:
            return processor(text=text, audio=audios, **kwargs)
        return processor(text=text, audios=audios, **kwargs)

    lm = SimpleNamespace(
        processor=process,
        tokenizer=tokenizer,
        chat_applied=False,
        max_audios=1,
        device=torch.device("cpu"),
        model=SimpleNamespace(dtype=torch.float32),
    )
    # Four frames per clip yield one audio token, leaving only the text unequal.
    clips = [np.zeros(640, dtype=np.float32) for _ in range(2)]
    inputs = HFAUDIOLMQWEN.tok_batch_multimodal_encode(
        lm, ["<audio> a", "b <audio> a"], clips, **options
    )

    assert inputs["input_ids"].tolist() == [short_ids, [5, 1, 2, 3, 4]]
    assert torch.equal(inputs["attention_mask"], inputs["input_ids"].ne(0).long())
    assert inputs["feature_attention_mask"].sum(-1).tolist() == [4, 4]
    assert tokenizer.padding_side == initial_side
