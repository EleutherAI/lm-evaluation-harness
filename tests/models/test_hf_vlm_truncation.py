from unittest.mock import Mock

import pytest
import torch
from transformers import BatchFeature

from lm_eval.models.hf_vlms import HFMultimodalLM


@pytest.mark.parametrize("type_key", ["mm_token_type_ids", "token_type_ids", None])
def test_left_truncation_keeps_token_types_aligned(type_key):
    lm = HFMultimodalLM.__new__(HFMultimodalLM)
    lm.chat_applied = True
    lm.max_images = 1
    lm.rgb = False
    lm.tokenizer = Mock(padding_side="right")
    lm._config = Mock(model_type="test")
    lm._device = torch.device("cpu")
    lm._model = Mock(dtype=torch.float32)

    pixels = torch.arange(8, dtype=torch.float32).view(2, 4)
    features = BatchFeature(
        {
            "input_ids": torch.tensor([[0, 4, 5, 6], [7, 8, 5, 9]]),
            "attention_mask": torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]]),
            "pixel_values": pixels,
        }
    )
    if type_key:
        features[type_key] = torch.tensor([[0, 0, 1, 0], [0, 0, 1, 0]])
    lm.processor = Mock(return_value=features)

    batch = lm.tok_batch_multimodal_encode(
        ["first", "second"], [[object()], [object()]], left_truncate_len=2
    )

    assert batch["input_ids"].tolist() == [[5, 6], [5, 9]]
    assert batch["attention_mask"].tolist() == [[1, 1], [1, 1]]
    if type_key:
        assert batch[type_key].tolist() == [[1, 0], [1, 0]]
    assert torch.equal(batch["pixel_values"], pixels)
