"""Check Habana's static-shape scoring forward pass with CPU tensors."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lm_eval.api.registry import get_model


@pytest.mark.parametrize(
    ("length", "use_cache", "reuse_cache", "bucket"),
    [
        (3, True, True, 4),
        (3, False, True, 4),
        (3, True, False, 4),
        (4, True, True, 4),
        (7, True, True, 7),
    ],
)
def test_habana_scoring_forward_uses_static_buckets(
    length, use_cache, reuse_cache, bucket
):
    def forward(input_ids):
        return SimpleNamespace(logits=torch.nn.functional.one_hot(input_ids, 8).float())

    engine = Mock(side_effect=forward, config=SimpleNamespace(pad_token_id=7))
    adapter = get_model("habana")
    lm = adapter.__new__(adapter)
    lm.buckets = [2, 4, 6]
    lm.options = SimpleNamespace(use_cache=use_cache, reuse_cache=reuse_cache)
    lm._device = torch.device("cpu")
    lm.mixed_precision_dtype = None
    lm._model = engine

    tokens = torch.arange(length).expand(2, -1)
    logits = lm._model_call(tokens)

    engine.assert_called_once()
    (padded_tokens,) = engine.call_args.args
    expected_padding = torch.full((2, bucket - length), engine.config.pad_token_id)
    torch.testing.assert_close(
        padded_tokens, torch.cat((tokens, expected_padding), dim=1)
    )
    torch.testing.assert_close(logits, forward(tokens).logits)
    assert lm.buckets == ([2, 4, 6, 7] if length == 7 else [2, 4, 6])
    if use_cache and reuse_cache:
        engine.allocate_kv_cache.assert_called_once_with(2, bucket + 1, bucket)
    else:
        engine.allocate_kv_cache.assert_not_called()
