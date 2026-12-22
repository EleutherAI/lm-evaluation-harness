import sys
import types

from lm_eval.api.instance import Instance
from lm_eval.models import anthropic_llms
from lm_eval.models.anthropic_llms import AnthropicLM


def _make_model(monkeypatch, max_tokens_to_sample):
    fake = types.ModuleType("anthropic")
    fake.APIConnectionError = type("APIConnectionError", (Exception,), {})
    fake.APIStatusError = type("APIStatusError", (Exception,), {})
    monkeypatch.setitem(sys.modules, "anthropic", fake)

    calls = []

    def fake_completion(**kwargs):
        calls.append(kwargs)
        return "out"

    monkeypatch.setattr(anthropic_llms, "anthropic_completion", fake_completion)

    model = AnthropicLM.__new__(AnthropicLM)
    LMInit = anthropic_llms.LM.__init__
    LMInit(model)
    model.client = object()
    model.model = "claude-test"
    model.temperature = 0
    model.max_tokens_to_sample = max_tokens_to_sample
    model.kwargs = {}
    return model, calls


def test_generate_until_defaults_to_configured_max_tokens_to_sample(monkeypatch):
    model, calls = _make_model(monkeypatch, max_tokens_to_sample=77)
    request = Instance("generate_until", {}, ("prompt", {"until": ["\n"]}), 0)

    model.generate_until([request], disable_tqdm=True)

    assert calls[0]["max_tokens_to_sample"] == 77


def test_generate_until_request_max_gen_toks_overrides_default(monkeypatch):
    model, calls = _make_model(monkeypatch, max_tokens_to_sample=77)
    request = Instance(
        "generate_until", {}, ("prompt", {"until": ["\n"], "max_gen_toks": 12}), 0
    )

    model.generate_until([request], disable_tqdm=True)

    assert calls[0]["max_tokens_to_sample"] == 12
