import asyncio
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

from lm_eval.models.openai_completions import LocalCompletionsAPI


def _choice(index, token_logprobs, top_logprobs):
    return {
        "index": index,
        "logprobs": {
            "token_logprobs": token_logprobs,
            "top_logprobs": top_logprobs,
        },
    }


def test_parse_logprobs_scores_only_continuation_in_batch():
    # Responses may arrive out of order. The leading context token has no score,
    # and the last score is for the extra token requested with max_tokens=1.
    response = {
        "choices": [
            _choice(1, [None, -0.8, -0.1], [None, {"B": -0.8}, {"gen": -0.1}]),
            _choice(
                0,
                [None, -0.2, -1.5, -0.4, -0.1],
                [
                    None,
                    {"ctx": -0.2},
                    {"preferred": -0.3},
                    {"answer": -0.4},
                    {"gen": -0.1},
                ],
            ),
        ]
    }

    scores = LocalCompletionsAPI.parse_logprobs(
        response, tokens=[[10, 11, 12, 13], [20, 21]], ctxlens=[2, 1]
    )

    assert scores[0][0] == pytest.approx(-1.9)
    assert scores[0][1] is False
    assert scores[1] == (-0.8, True)


def test_parse_logprobs_allows_empty_continuation_with_complete_echo():
    response = {
        "choices": [
            _choice(0, [None, -0.2, -0.1], [None, {"ctx": -0.2}, {"gen": -0.1}])
        ]
    }

    assert LocalCompletionsAPI.parse_logprobs(
        response, tokens=[[10, 11]], ctxlens=[2]
    ) == [(0.0, True)]


def test_parse_logprobs_aligns_multiple_response_objects():
    first = _choice(0, [None, -0.2, -0.1], [None, {"a": -0.2}, {"gen": -0.1}])
    second = _choice(
        0,
        [None, -0.3, -0.6, -0.1],
        [None, {"ctx": -0.3}, {"b": -0.6}, {"gen": -0.1}],
    )
    assert LocalCompletionsAPI.parse_logprobs(
        [{"choices": [first]}, {"choices": [second]}],
        tokens=[[10, 11], [20, 21, 22]],
        ctxlens=[1, 2],
    ) == [(-0.2, True), (-0.6, True)]


def test_parse_logprobs_rejects_missing_batch_choice():
    with pytest.raises(ValueError, match="one logprobs choice per input context"):
        LocalCompletionsAPI.parse_logprobs(
            {"choices": []}, tokens=[[10, 11]], ctxlens=[1]
        )


def test_parse_logprobs_without_tokens_rejects_missing_echo():
    with pytest.raises(ValueError, match="echo=True"):
        LocalCompletionsAPI.parse_logprobs(
            {"choices": [_choice(0, [-0.1], [{"gen": -0.1}])]}, ctxlens=[1]
        )


@pytest.mark.parametrize(
    "choice",
    [
        # Endpoint returns only the generated token, ignoring echo=True.
        _choice(0, [-0.1], [{"gen": -0.1}]),
        # A partial echo can yield a plausible but incomplete continuation score.
        _choice(
            0,
            [None, -0.2, -1.5, -0.1],
            [None, {"ctx": -0.2}, {"answer": -1.5}, {"gen": -0.1}],
        ),
        # Missing top scores could make a non-greedy answer appear greedy.
        _choice(
            0,
            [None, -0.2, -1.5, -0.4, -0.1],
            [None, {"ctx": -0.2}],
        ),
        {"index": 0, "logprobs": None},
    ],
    ids=["no-echo", "partial-echo", "missing-top-scores", "null-logprobs"],
)
def test_parse_logprobs_rejects_incomplete_echo(choice):
    with pytest.raises(ValueError, match="echo=True"):
        LocalCompletionsAPI.parse_logprobs(
            {"choices": [choice]}, tokens=[[10, 11, 12, 13]], ctxlens=[2]
        )


def test_loglikelihood_does_not_cache_score_when_endpoint_ignores_echo():
    api = LocalCompletionsAPI(
        base_url="http://test-url.com", model="test-model", tokenizer_backend=None
    )
    api.tokenizer = Mock()
    api.model_call = Mock(
        return_value={"choices": [_choice(0, [-0.1], [{"gen": -0.1}])]}
    )
    api.cache_hook = Mock()

    with pytest.raises(ValueError, match="echo=True"):
        api._loglikelihood_tokens([(("context", "answer"), [10, 11], [12])])

    api.cache_hook.add_partial.assert_not_called()


def test_async_loglikelihood_does_not_cache_missing_echo():
    api = LocalCompletionsAPI(
        base_url="http://test-url.com", model="test-model", tokenizer_backend=None
    )
    api.tokenized_requests = True
    api.cache_hook = Mock()
    response = MagicMock()
    response.ok = True
    response.json = AsyncMock(
        return_value={"choices": [_choice(0, [-0.1], [{"gen": -0.1}])]}
    )
    session = MagicMock()
    session.post.return_value.__aenter__.return_value = response

    async def request():
        return await api.amodel_call(
            session=session,
            sem=asyncio.Semaphore(1),
            messages=[[10, 11, 12]],
            generate=False,
            cache_keys=[("context", "answer")],
            ctxlens=[2],
        )

    with pytest.raises(ValueError, match="echo=True"):
        asyncio.run(request())
    api.cache_hook.add_partial.assert_not_called()
