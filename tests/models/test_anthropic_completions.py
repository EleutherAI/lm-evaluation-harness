"""Offline contract tests for the legacy Anthropic completions adapter."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from lm_eval.api.instance import Instance
from lm_eval.models.anthropic_llms import AnthropicLM, anthropic_completion


@pytest.fixture
def anthropic_client(monkeypatch):
    class RateLimitError(Exception):
        pass

    class APIConnectionError(Exception):
        pass

    class APIStatusError(Exception):
        pass

    tokenizer = Mock()
    client = Mock()
    client.get_tokenizer.return_value = tokenizer
    sdk = SimpleNamespace(
        Anthropic=Mock(return_value=client),
        HUMAN_PROMPT="\n\nHuman:",
        AI_PROMPT="\n\nAssistant:",
        RateLimitError=RateLimitError,
        APIConnectionError=APIConnectionError,
        APIStatusError=APIStatusError,
    )
    monkeypatch.setitem(sys.modules, "anthropic", sdk)
    return client, sdk


def test_completion_formats_prompt_and_forwards_options(anthropic_client):
    client, _ = anthropic_client
    client.completions.create.return_value.completion = "  answer\n"
    stops = ["END", "\nQuestion:"]

    result = anthropic_completion(
        client,
        model="claude-test",
        prompt="hello",
        max_tokens_to_sample=42,
        temperature=0.3,
        stop=stops,
        top_k=5,
    )

    assert result == "  answer\n"
    client.completions.create.assert_called_once_with(
        prompt="\n\nHuman: hello\n\nAssistant:",
        model="claude-test",
        stop_sequences=["\n\nHuman:", "END", "\nQuestion:"],
        max_tokens_to_sample=42,
        temperature=0.3,
        top_k=5,
    )
    assert stops == ["END", "\nQuestion:"]


def test_completion_retries_rate_limits(anthropic_client, monkeypatch):
    client, sdk = anthropic_client
    client.completions.create.side_effect = [
        sdk.RateLimitError("rate limited"),
        SimpleNamespace(completion="ok"),
    ]
    sleep = Mock()
    monkeypatch.setattr("lm_eval.models.utils.time.sleep", sleep)

    assert anthropic_completion(client, "test", "prompt", 10, 0, []) == "ok"
    assert client.completions.create.call_count == 2
    first_call, second_call = client.completions.create.call_args_list
    assert first_call == second_call
    sleep.assert_called_once_with(3.0)


def test_generate_until_forwards_per_request_options_and_caches(anthropic_client):
    client, _ = anthropic_client
    client.completions.create.side_effect = [
        SimpleNamespace(completion="first"),
        SimpleNamespace(completion="second"),
    ]
    model = AnthropicLM(model="claude-test", temperature=0.2, top_k=4)
    model.cache_hook = Mock()
    args = [
        ("question one", {"until": ["END"], "max_gen_toks": 12, "temperature": 0.7}),
        ("question two", {"until": ["STOP"], "max_gen_toks": 18}),
    ]
    requests = [
        Instance("generate_until", {}, arguments, idx)
        for idx, arguments in enumerate(args)
    ]

    assert model.generate_until(requests, disable_tqdm=True) == ["first", "second"]
    assert client.completions.create.call_args_list == [
        call(
            prompt="\n\nHuman: question one\n\nAssistant:",
            model="claude-test",
            stop_sequences=["\n\nHuman:", "END"],
            max_tokens_to_sample=12,
            temperature=0.7,
            top_k=4,
        ),
        call(
            prompt="\n\nHuman: question two\n\nAssistant:",
            model="claude-test",
            stop_sequences=["\n\nHuman:", "STOP"],
            max_tokens_to_sample=18,
            temperature=0.2,
            top_k=4,
        ),
    ]
    assert model.cache_hook.add_partial.call_args_list == [
        call("generate_until", args[0], "first"),
        call("generate_until", args[1], "second"),
    ]


def test_generate_until_empty_requests_make_no_api_calls(anthropic_client):
    client, _ = anthropic_client
    model = AnthropicLM()

    assert model.generate_until([], disable_tqdm=True) == []
    client.completions.create.assert_not_called()
