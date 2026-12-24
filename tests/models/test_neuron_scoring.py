import math
from types import SimpleNamespace

import pytest
import torch

from lm_eval.models.neuron_optimum import NEURON_HF


class NextTokenModel:
    """Assign the highest logit to the token after the input ID, modulo eight."""

    max_length = 5

    def __init__(self, output_all_logits):
        self.model = SimpleNamespace(
            neuron_config=SimpleNamespace(output_all_logits=output_all_logits)
        )

    def prepare_inputs_for_prefill(self, input_ids, attention_mask):
        return {"input_ids": input_ids}

    def prepare_inputs_for_decode(self, input_ids, attention_mask):
        return {"input_ids": input_ids[:, -1:]}

    def forward(self, input_ids):
        assert input_ids.shape[0] == 4
        assert input_ids.shape[1] <= self.max_length
        logits = torch.nn.functional.one_hot((input_ids + 1) % 8, num_classes=8)
        return SimpleNamespace(logits=3.0 * logits)


@pytest.mark.parametrize("output_all_logits", [True, False], ids=["prefill", "decode"])
def test_neuron_scores_only_continuations(output_all_logits):
    adapter = object.__new__(NEURON_HF)
    adapter.model = NextTokenModel(output_all_logits)
    adapter.batch_size_per_gpu = 4
    requests = [
        (None, [1], [2]),
        (None, [1, 2, 3], [4, 5]),
        (None, [6, 7, 1, 2, 3, 4], [0, 1]),
    ]

    results = adapter._loglikelihood_tokens(requests, disable_tqdm=True)

    # One token has logit 3; the other seven have logit 0.
    normalizer = math.log(math.exp(3) + 7)
    hit, miss = 3 - normalizer, -normalizer
    scores, greedy = zip(*results, strict=True)
    assert scores == pytest.approx((hit, 2 * hit, miss + hit))
    assert greedy == (True, True, False)
