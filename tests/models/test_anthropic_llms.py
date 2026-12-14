import builtins
import sys
from types import SimpleNamespace

import pytest

from lm_eval.api.instance import Instance
from lm_eval.models.anthropic_llms import AnthropicChat, AnthropicLM


class _FakeError(Exception):
    status_code = 500
    message = "server error"


def _fake_anthropic(client_cls, *, include_prompts: bool = False):
    attrs = {
        "Anthropic": client_cls,
        "RateLimitError": _FakeError,
        "APIConnectionError": _FakeError,
        "APIStatusError": _FakeError,
    }
    if include_prompts:
        attrs.update(HUMAN_PROMPT="\n\nHuman:", AI_PROMPT="\n\nAssistant:")
    return SimpleNamespace(**attrs)


def test_anthropic_chat_uses_default_stop_when_until_is_missing():
    api = AnthropicChat(model="claude-test", tokenizer_backend=None)

    payload = api._create_payload(
        [{"role": "user", "content": "hello"}],
        gen_kwargs={},
    )

    assert payload["stop_sequences"] == ["\n\nHuman:"]


def test_anthropic_chat_uses_default_stop_when_until_is_whitespace_only():
    api = AnthropicChat(model="claude-test", tokenizer_backend=None)

    payload = api._create_payload(
        [{"role": "user", "content": "hello"}],
        gen_kwargs={"until": ["\n\n", "  "]},
    )

    assert payload["stop_sequences"] == ["\n\nHuman:"]


def test_anthropic_lm_init_without_get_tokenizer(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "anthropic", _fake_anthropic(type("Client", (), {}))
    )
    lm = AnthropicLM.create_from_arg_string("model=claude-3-haiku-20240307")
    assert lm.model == "claude-3-haiku-20240307"
    assert lm.tokenizer is None
    with pytest.raises(NotImplementedError, match="get_tokenizer"):
        lm.tok_encode("hello")
    with pytest.raises(NotImplementedError, match="get_tokenizer"):
        lm.tok_decode([1, 2])


def test_anthropic_lm_init_preserves_legacy_get_tokenizer(monkeypatch):
    tok = SimpleNamespace(
        encode=lambda text: SimpleNamespace(ids=[ord(c) for c in text]),
        decode=lambda toks: "".join(chr(t) for t in toks),
    )
    client_cls = type("LegacyClient", (), {"get_tokenizer": lambda self: tok})
    monkeypatch.setitem(sys.modules, "anthropic", _fake_anthropic(client_cls))
    lm = AnthropicLM(model="claude-2.1")
    assert lm.tok_encode("hi") == [104, 105]
    assert lm.tok_decode([104, 105]) == "hi"


def test_anthropic_lm_generate_until_falls_back_to_messages_api(monkeypatch):
    captured = []
    messages = SimpleNamespace(
        create=lambda **kw: (
            captured.append(kw),
            SimpleNamespace(content=[SimpleNamespace(text="42")]),
        )[1]
    )
    client_cls = type("ModernClient", (), {"messages": messages})
    monkeypatch.setitem(sys.modules, "anthropic", _fake_anthropic(client_cls))
    lm = AnthropicLM(model="claude-3-haiku-20240307")
    reqs = [
        Instance("generate_until", {}, ("What is 6*7?", {}), 0),
        Instance(
            "generate_until",
            {},
            ("Hi", {"until": ["END", "  "], "max_gen_toks": 16}),
            1,
        ),
    ]
    assert lm.generate_until(reqs, disable_tqdm=True) == ["42", "42"]
    assert "stop_sequences" not in captured[0]
    assert captured[0]["messages"] == [{"role": "user", "content": "What is 6*7?"}]
    assert captured[1]["stop_sequences"] == ["END"]
    assert captured[1]["max_tokens"] == 16


def test_anthropic_lm_generate_until_legacy_completions(monkeypatch):
    captured = []
    completions = SimpleNamespace(
        create=lambda **kw: (captured.append(kw), SimpleNamespace(completion="ok"))[1]
    )
    client_cls = type("LegacyClient", (), {"completions": completions})
    monkeypatch.setitem(
        sys.modules, "anthropic", _fake_anthropic(client_cls, include_prompts=True)
    )
    lm = AnthropicLM(model="claude-2.1")
    reqs = [
        Instance("generate_until", {}, ("Prompt A", {}), 0),
        Instance("generate_until", {}, ("Prompt B", {"until": "STOP"}), 1),
    ]
    assert lm.generate_until(reqs, disable_tqdm=True) == ["ok", "ok"]
    assert captured[0]["stop_sequences"] == ["\n\nHuman:"]
    assert captured[1]["stop_sequences"] == ["\n\nHuman:", "STOP"]


def test_anthropic_missing_package_error_suggests_pip_install_anthropic(monkeypatch):
    monkeypatch.delitem(sys.modules, "anthropic", raising=False)
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "anthropic":
            raise ModuleNotFoundError("No module named 'anthropic'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ModuleNotFoundError, match=r"pip install anthropic") as exc:
        AnthropicLM(model="claude-3-haiku-20240307")
    assert "lm-eval[anthropic]" not in str(exc.value)
