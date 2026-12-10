import json
from unittest.mock import Mock, patch

import pytest

from lm_eval.api.instance import Instance
from lm_eval.models import api_models
from lm_eval.models.api_models import JsonChatStr
from lm_eval.models.openai_completions import LocalChatCompletion


@pytest.mark.parametrize(
    "think_end_token, content, expected",
    [
        (
            None,
            "<think>reasoning</think> final answer",
            "<think>reasoning</think> final answer",
        ),
        ("</think>", "<think>reasoning</think>  final answer", "final answer"),
        ("</think>", "first</think> draft</think> final answer", "final answer"),
        (
            "</think>",
            "answer without a thinking marker",
            "answer without a thinking marker",
        ),
        ("</think>", None, None),
    ],
)
def test_parse_generations_strips_thinking(think_end_token, content, expected):
    model = LocalChatCompletion(
        base_url="http://test-url.com",
        model="test-model",
        think_end_token=think_end_token,
    )
    response = {
        "choices": [{"index": 0, "message": {"content": content}}],
    }

    assert model.parse_generations(response) == [expected]


def test_parse_generations_keeps_choices_without_content():
    thinking_end_marker = "</think>"
    model = LocalChatCompletion(
        base_url="http://test-url.com",
        model="test-model",
        think_end_token=thinking_end_marker,
    )
    response = {
        "choices": [
            {"index": 2, "message": {}, "finish_reason": "content_filter"},
            {
                "index": 1,
                "message": {"content": "<think>reasoning</think> final answer"},
            },
            {"index": 0, "message": {}, "finish_reason": "content_filter"},
        ]
    }

    assert model.parse_generations(response) == [None, "final answer", None]


def test_generate_until_does_not_cache_omitted_content(monkeypatch):
    monkeypatch.setattr(
        api_models, "LMEVAL_MODEL_NONE_ANSWER_PLACEHOLDER", "unavailable"
    )
    model = LocalChatCompletion(base_url="http://test-url.com", model="test-model")
    cache_hook = Mock()
    model.set_cache_hook(cache_hook)
    context = JsonChatStr(json.dumps([{"role": "user", "content": "Hello"}]))
    request = Instance("generate_until", {}, (context, {}), 0)

    with patch("requests.post") as post:
        post.return_value.json.return_value = {
            "choices": [
                {"index": 0, "message": {}, "finish_reason": "content_filter"},
            ]
        }

        assert model.generate_until([request]) == ["unavailable"]

    cache_hook.add_partial.assert_not_called()
