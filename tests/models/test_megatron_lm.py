"""CPU tests for Megatron's causal log-likelihood scoring."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest


torch = pytest.importorskip("torch")

from lm_eval.models.megatron_lm import MegatronLMEval


@pytest.fixture
def lm():
    # Skip Megatron checkpoint loading, but exercise the real batching and forward path.
    model = object.__new__(MegatronLMEval)
    model._device = torch.device("cpu")
    model._max_length = 4
    model._batch_size = 2
    model.tokenizer = SimpleNamespace(eod=7, bos_token_id=0)

    def forward(input_ids, **kwargs):
        # A deterministic causal model: token n predicts (n + 1) mod 8.
        logits = torch.zeros(*input_ids.shape, 8)
        return logits.scatter_(-1, ((input_ids + 1) % 8).unsqueeze(-1), 4.0)

    model.model = Mock(side_effect=forward)
    return model


def test_full_window_continuation_in_left_padded_batch(lm):
    # A padding token (7) would predict 0, while the real context (5) does not.
    short, full = lm._loglikelihood_tokens(
        [(None, [5], [0]), (None, [6, 0], [1, 2, 3, 4])], disable_tqdm=True
    )

    # The first target must be predicted from 0, not the last target (4).
    log_probs = torch.tensor([4.0] + [0.0] * 7).log_softmax(dim=0)
    assert full == (pytest.approx(4 * log_probs[0].item()), True)
    assert short == (pytest.approx(log_probs[1].item()), False)


def test_truncation_keeps_all_available_context(lm):
    lm._loglikelihood_tokens([(None, [7, 6, 3, 2], [3, 4])], disable_tqdm=True)

    assert lm.model.call_args.kwargs["input_ids"].tolist() == [[6, 3, 2, 3]]


def test_continuation_longer_than_window(lm):
    with pytest.raises(ValueError, match="max_length"):
        lm._loglikelihood_tokens([(None, [0], [1, 2, 3, 4, 5])], disable_tqdm=True)
    lm.model.assert_not_called()


def test_empty_encoded_context_uses_prefix(lm):
    # Moving trailing whitespace into the continuation can leave no context.
    result = lm._loglikelihood_tokens([(None, [], [1])], disable_tqdm=True)

    assert result[0][1] is True
    assert lm.model.call_args.kwargs["input_ids"].tolist() == [[0]]
