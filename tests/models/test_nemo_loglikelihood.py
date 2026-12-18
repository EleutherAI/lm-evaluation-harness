import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lm_eval.api.instance import Instance
from lm_eval.api.model import LM


torch = pytest.importorskip("torch")

from lm_eval.models.nemo_lm import NeMoLM


def generate(_model, *, inputs, tokens_to_generate, min_tokens_to_generate, **kwargs):
    assert tokens_to_generate == min_tokens_to_generate == 1
    assert kwargs["compute_logprob"] and kwargs["all_probs"]

    # Each digit is a token. A row gives the next-token probabilities after it.
    transitions = torch.tensor(
        [
            [0.1, 0.6, 0.2, 0.1],
            [0.2, 0.2, 0.5, 0.1],
            [0.1, 0.3, 0.2, 0.4],
            [0.4, 0.1, 0.2, 0.3],
        ]
    ).log()
    # NeMo returns rows of equal length, including generated tokens after each input.
    length = max(map(len, inputs)) + tokens_to_generate
    ids = torch.tensor([list(map(int, text.ljust(length, "0"))) for text in inputs])
    full_logprob = transitions[ids[:, :-1]]
    return {
        "token_ids": ids.tolist(),
        "full_logprob": full_logprob,
        "logprob": full_logprob.gather(2, ids[:, 1:, None]).squeeze(-1),
    }


def test_loglikelihood_mixed_context_lengths():
    lm = NeMoLM.__new__(NeMoLM)
    LM.__init__(lm)
    lm.model = object()
    lm.generate = Mock(side_effect=generate)
    lm.tokenizer = SimpleNamespace(
        eos_id=0,
        text_to_ids=lambda text: list(map(int, text)),
        ids_to_text=lambda ids: "".join(map(str, ids)),
    )
    lm._batch_size = 2
    lm._max_length = 6

    # The requests span three batches after length sorting.
    cases = [
        (("3", "0"), 0.4, True),
        (("01230", "12"), 0.6 * 0.5, True),
        (("1", "230"), 0.5 * 0.4 * 0.4, True),
        (("", "2"), 0.2, False),
        (("30", "13"), 0.6 * 0.1, False),
    ]
    requests = [
        Instance(request_type="loglikelihood", doc={}, arguments=args, idx=i)
        for i, (args, _, _) in enumerate(cases)
    ]
    results = lm.loglikelihood(requests)

    for (score, greedy), (args, probability, expected_greedy) in zip(
        results, cases, strict=True
    ):
        assert score == pytest.approx(math.log(probability)), args
        assert greedy == expected_greedy, args

    inputs = [
        text for call in lm.generate.call_args_list for text in call.kwargs["inputs"]
    ]
    assert "23012" in inputs  # Left-truncated to leave one generation token.
    assert "02" in inputs  # Empty context uses the end-of-text token.
