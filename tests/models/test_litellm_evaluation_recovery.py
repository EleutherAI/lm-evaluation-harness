"""Exercise LiteLLM evaluation recovery through the real batching and cache paths."""

import asyncio
import copy
import json
import sys
from collections import Counter
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
from tenacity import wait_none

from lm_eval.api.instance import Instance
from lm_eval.api.model import CachingLM, hash_args
from lm_eval.models import api_models
from lm_eval.models.api_models import JsonChatStr
from lm_eval.models.litellm_llms import LiteLLMChatCompletion
from lm_eval.models.openai_completions import LocalCompletionsAPI


@pytest.fixture
def sdk(monkeypatch):
    # Mock only the optional SDK boundary: no credentials or network required.
    module = ModuleType("litellm")
    module.completion = Mock()
    module.acompletion = AsyncMock()
    monkeypatch.setitem(sys.modules, "litellm", module)
    monkeypatch.setattr(api_models, "wait_exponential", lambda **kwargs: wait_none())
    # The LiteLLM SDK owns its transport. Fail on unused aiohttp setup,
    # independently of whether aiodns is installed or the OS is Windows.
    for name in ("TCPConnector", "ClientSession"):
        monkeypatch.setattr(
            api_models, name, Mock(side_effect=AssertionError(f"unexpected {name}"))
        )
    return module


def _request(text, budget):
    prompt = JsonChatStr(json.dumps([{"role": "user", "content": text}]))
    return Instance(
        request_type="generate_until",
        doc={},
        arguments=(prompt, {"max_gen_toks": budget, "until": ["END"]}),
        idx=0,
    )


def _response(text):
    return SimpleNamespace(
        model_dump=lambda: {"choices": [{"index": 0, "message": {"content": text}}]}
    )


def _key(payload):
    return payload["messages"][0]["content"], payload["max_tokens"]


@pytest.mark.parametrize("concurrency", [1, 2])
def test_retry_preserves_request_identity_and_cached_answers(
    sdk, tmp_path, concurrency
):
    attempts = Counter()
    payloads = []
    requests = [_request("lookup", 32), _request("lookup", 64), _request("retry", 32)]
    original_args = copy.deepcopy([req.args for req in requests])

    def completion(**payload):
        key = _key(payload)
        attempts[key] += 1
        payloads.append(copy.deepcopy(payload))
        if key == ("retry", 32) and attempts[key] == 1:
            raise RuntimeError("transient provider error")
        return _response(f"{key[0]}:{key[1]}")

    async def acompletion(**payload):
        # Let the real async request runner interleave requests and retries.
        await asyncio.sleep(0)
        return completion(**payload)

    sdk.completion.side_effect = completion
    sdk.acompletion.side_effect = acompletion
    model = LiteLLMChatCompletion(
        model="test-model", num_concurrent=concurrency, max_retries=2
    )
    cached = CachingLM(model, str(tmp_path / "responses.sqlite"))
    try:
        expected = ["lookup:32", "lookup:64", "retry:32"]
        assert cached.generate_until(requests) == expected
        assert attempts == {("lookup", 32): 1, ("retry", 32): 2, ("lookup", 64): 1}
        assert [req.args for req in requests] == original_args
        assert all(
            p["stop"] == ["END"] and p["model"] == "test-model" for p in payloads
        )
        retry_payloads = [p for p in payloads if _key(p) == ("retry", 32)]
        assert retry_payloads[0] == retry_payloads[1]
        assert len(cached.dbdict) == len(requests)
        assert cached.generate_until(requests[::-1]) == expected[::-1]
        assert sum(attempts.values()) == 4
    finally:
        cached.dbdict.close()


@pytest.mark.parametrize("concurrency", [1, 2])
def test_resume_after_exhausted_retries_reuses_only_successes(
    sdk, tmp_path, concurrency
):
    requests = [_request("good", 32), _request("unavailable", 32)]
    attempts = Counter()
    available = False

    def completion(**payload):
        name, _ = _key(payload)
        attempts[name] += 1
        if name == "unavailable" and not available:
            raise RuntimeError("provider unavailable")
        return _response(f"answer:{name}")

    async def acompletion(**payload):
        return completion(**payload)

    sdk.completion.side_effect = completion
    sdk.acompletion.side_effect = acompletion
    db_path = str(tmp_path / "responses.sqlite")
    model = LiteLLMChatCompletion(
        model="test-model", num_concurrent=concurrency, max_retries=2
    )
    cached = CachingLM(model, db_path)
    try:
        with pytest.raises(RuntimeError, match="provider unavailable"):
            cached.generate_until(requests)
        assert attempts == {"good": 1, "unavailable": 2}
        assert (
            cached.dbdict[hash_args("generate_until", requests[0].args)]
            == "answer:good"
        )
        assert hash_args("generate_until", requests[1].args) not in cached.dbdict
    finally:
        cached.dbdict.close()

    # Reopen the on-disk cache with a new model, as in a resumed evaluation.
    available = True
    resumed_model = LiteLLMChatCompletion(
        model="test-model", num_concurrent=concurrency, max_retries=2
    )
    resumed = CachingLM(resumed_model, db_path)
    try:
        assert resumed.generate_until(requests[::-1]) == [
            "answer:unavailable",
            "answer:good",
        ]
        assert attempts == {"good": 1, "unavailable": 3}
        assert len(resumed.dbdict) == 2
    finally:
        resumed.dbdict.close()


@pytest.mark.parametrize("fails", [False, True])
def test_http_backend_still_uses_and_closes_configured_session(monkeypatch, fails):
    connector = Mock()
    session_factory = MagicMock()
    session = object()
    session_factory.return_value.__aenter__.return_value = session
    monkeypatch.setattr(api_models, "TCPConnector", connector)
    monkeypatch.setattr(api_models, "ClientSession", session_factory)
    model = LocalCompletionsAPI(
        model="test-model",
        tokenizer_backend=None,
        num_concurrent=2,
        verify_certificate=False,
        timeout=17,
        max_retries=1,
    )
    call = AsyncMock(return_value=["answer"])
    if fails:
        call.side_effect = RuntimeError("HTTP error")
    monkeypatch.setattr(model, "amodel_call", call)

    async def run():
        return await model.get_batched_requests(["prompt"], [("prompt", {})])

    if fails:
        with pytest.raises(RuntimeError, match="HTTP error"):
            asyncio.run(run())
    else:
        assert asyncio.run(run()) == [["answer"]]
    connector.assert_called_once_with(limit=2, ssl=False)
    assert session_factory.call_args.kwargs["connector"] is connector.return_value
    assert session_factory.call_args.kwargs["timeout"].total == 17
    assert call.call_args.kwargs["session"] is session
    session_factory.return_value.__aexit__.assert_awaited_once()
