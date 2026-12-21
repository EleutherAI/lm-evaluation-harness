from unittest.mock import Mock

import pytest

from lm_eval.api.instance import Instance
from lm_eval.models.openai_completions import LocalCompletionsAPI


def completion_choice(index, score):
    return {
        "index": index,
        "logprobs": {
            "token_logprobs": [None, score, -5.0],
            "top_logprobs": [None, {"token": score}, {"token": -5.0}],
        },
    }


@pytest.mark.parametrize("indices", [(1,), (0, 0), (0, 2), (0, 1, 2)])
def test_incomplete_logprob_batch_does_not_cache_misassigned_scores(
    monkeypatch, indices
):
    api = LocalCompletionsAPI(
        base_url="http://test-url.com",
        model="mock-model",
        tokenizer_backend=None,
        batch_size=2,
        num_concurrent=1,
    )
    monkeypatch.setattr(api, "tokenizer", object())
    monkeypatch.setattr(api, "tok_encode", lambda text, **kwargs: list(map(ord, text)))
    partial = Mock()
    monkeypatch.setattr(api.cache_hook, "add_partial", partial)
    requested = [
        Instance("loglikelihood", {}, ("A", "a"), idx=0),
        Instance("loglikelihood", {}, ("B", "b"), idx=1),
    ]
    invalid = {"choices": [completion_choice(i, -1.0 - i) for i in indices]}
    recovered = {"choices": [completion_choice(1, -3.0), completion_choice(0, -2.0)]}
    monkeypatch.setattr(api, "model_call", Mock(side_effect=[invalid, recovered]))

    with pytest.raises(ValueError, match="Logprob response choice indices"):
        api.loglikelihood(requested)
    partial.assert_not_called()

    assert api.loglikelihood(requested) == [(-2.0, True), (-3.0, True)]
    assert partial.call_count == 2


def test_logprob_response_list_uses_context_length_from_each_prompt():
    first = completion_choice(0, -2.0)
    second = {
        "index": 0,
        "logprobs": {
            "token_logprobs": [None, -7.0, -3.0, -5.0],
            "top_logprobs": [
                None,
                {"prefix": -7.0},
                {"token": -3.0},
                {"token": -5.0},
            ],
        },
    }
    assert LocalCompletionsAPI.parse_logprobs(
        [{"choices": [first]}, {"choices": [second]}], ctxlens=[1, 2]
    ) == [(-2.0, True), (-3.0, True)]
