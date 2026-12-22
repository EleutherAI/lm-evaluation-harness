"""OpenAIChatCompletion must only drop ``stop``/force temperature for reasoning models."""

import pytest

from lm_eval.models.openai_completions import OpenAIChatCompletion


def _payload(model_name):
    model = OpenAIChatCompletion(
        base_url="http://test-url.com", model=model_name, tokenizer_backend=None
    )
    messages = [{"role": "user", "content": "hi"}]
    return model._create_payload(
        messages,
        generate=True,
        gen_kwargs={"temperature": 0.3, "until": ["STOP"]},
    )


@pytest.mark.parametrize(
    "model_name",
    [
        "gpt-3.5-turbo",
        "gpt-3.5-turbo-0125",
        "gpt-4-0125-preview",
        "gpt-4o-2024-05-13",
        "gpt-4o",
        "gpt-4.1",
        "gpt-4.5-preview",
    ],
)
def test_non_reasoning_models_keep_stop_and_temperature(model_name):
    payload = _payload(model_name)
    assert payload["temperature"] == 0.3
    assert payload["stop"] == ["STOP", "<|endoftext|>"]


@pytest.mark.parametrize(
    "model_name",
    ["o1", "o1-mini", "o3-mini", "o4-mini", "gpt-5", "gpt-5-mini", "openai/gpt-5.1"],
)
def test_reasoning_models_drop_stop_and_force_temperature(model_name):
    payload = _payload(model_name)
    assert payload["temperature"] == 1
    assert "stop" not in payload
