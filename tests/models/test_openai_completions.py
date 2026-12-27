import pytest

from lm_eval.models.openai_completions import (
    AzureOpenaiChatCompletionsLM,
    OpenAIChatCompletion,
)


@pytest.fixture(autouse=True)
def _api_keys(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")


def _payload(model):
    lm = OpenAIChatCompletion(model=model)
    return lm._create_payload(
        [{"role": "user", "content": "hi"}],
        gen_kwargs={"temperature": 0, "until": ["STOP"]},
    )


@pytest.mark.parametrize(
    "model",
    [
        "gpt-3.5-turbo",
        "gpt-4.5-preview",
        "gpt-4.1-2025-04-14",
        "gpt-4o-2024-05-13",
        "qwen2.5-72b-instruct",
        "llama-3.1-405b",
        "gpt-4o",
    ],
)
def test_non_reasoning_models_keep_temperature_and_stop(model):
    payload = _payload(model)
    assert payload["temperature"] == 0
    assert "STOP" in payload["stop"]


@pytest.mark.parametrize(
    "model",
    ["o1", "o1-mini", "o3-mini", "o4-mini", "gpt-5", "gpt-5-mini", "openai/gpt-5"],
)
def test_reasoning_models_force_temperature_and_drop_stop(model):
    payload = _payload(model)
    assert payload["temperature"] == 1
    assert "stop" not in payload


def test_azure_forwards_kwargs_to_base_class():
    lm = AzureOpenaiChatCompletionsLM(
        model="my-deployment",
        base_url="https://example.openai.azure.com",
        max_gen_toks=1024,
        num_concurrent=7,
    )
    assert lm.model == "my-deployment"
    assert lm._max_gen_toks == 1024
    assert lm._concurrent == 7
    assert lm.base_url.startswith(
        "https://example.openai.azure.com/openai/deployments/my-deployment/"
    )
