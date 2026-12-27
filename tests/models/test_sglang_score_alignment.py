from unittest.mock import Mock

import pytest

from lm_eval.models.sglang_causallms import SGLangLM


def _response(tokens):
    rows = [(None, tokens[0], None)] + [(-0.5, t, None) for t in tokens[1:]]
    return {
        "meta_info": {
            "input_token_logprobs": rows,
            "input_top_logprobs": [None] + [[row] for row in rows[1:]],
        }
    }


@pytest.mark.parametrize(
    "fault",
    [
        "missing_output",
        "extra_output",
        "swapped",
        "short_scores",
        "short_top",
        "empty_top",
        "wrong_id",
        "unexpected_zero",
        "missing_score",
    ],
)
def test_invalid_sglang_batch_does_not_cache_partial_scores(fault):
    model = object.__new__(SGLangLM)
    model.batch_size = 2
    model._max_length = 4
    model._token_id_vocab_size = 32
    model.cache_hook = Mock()
    requests = [(("a", "b"), [1], [2, 3]), (("c", "d"), [4], [5, 6])]
    responses = [_response([1, 2, 3]), _response([4, 5, 6])]
    last = responses[-1]["meta_info"]
    if fault == "missing_output":
        responses.pop()
    elif fault == "extra_output":
        responses.append(_response([7, 8]))
    elif fault == "swapped":
        responses.reverse()
    elif fault == "short_scores":
        last["input_token_logprobs"].pop()
    elif fault == "short_top":
        last["input_top_logprobs"].pop()
    elif fault == "empty_top":
        last["input_top_logprobs"][-1] = []
    elif fault == "missing_score":
        last["input_token_logprobs"][-1] = (None, 6, None)
    elif fault == "unexpected_zero":
        last["input_token_logprobs"][-1] = (-0.5, 0, None)
    elif fault == "wrong_id":
        last["input_token_logprobs"][-1] = (-0.5, 7, None)

    model._model_generate = Mock(return_value=responses)
    with pytest.raises(ValueError, match="SGLang"):
        model._loglikelihood_tokens(requests, disable_tqdm=True)
    model.cache_hook.add_partial.assert_not_called()


def test_aligned_sglang_scores_use_only_continuation_after_truncation():
    model = object.__new__(SGLangLM)
    model.batch_size = 2
    model._max_length = 4
    model._token_id_vocab_size = 32
    model.cache_hook = Mock()
    requests = [(None, [1], [2]), (("ctx", "answer"), [3, 4, 5], [6, 7])]
    long = _response([4, 5, 6, 7])
    long["meta_info"]["input_top_logprobs"][-1].append((-0.1, 9, None))
    model._model_generate = Mock(return_value=[long, _response([1, 2])])

    assert model._loglikelihood_tokens(requests, disable_tqdm=True) == [
        (-0.5, True),
        (-1.0, False),
    ]
    model.cache_hook.add_partial.assert_called_once_with(
        "loglikelihood", ("ctx", "answer"), (-1.0, False)
    )


def test_sglang_clipped_input_id_preserves_original_greedy_token():
    model = object.__new__(SGLangLM)
    model.batch_size = 1
    model._max_length = 4
    model._token_id_vocab_size = 32
    response = _response([1, 31])
    response["meta_info"]["input_token_logprobs"][-1] = (-0.5, 0, None)
    model._model_generate = Mock(return_value=[response])
    assert model._loglikelihood_tokens([(None, [1], [31])], disable_tqdm=True) == [
        (-0.5, True)
    ]
