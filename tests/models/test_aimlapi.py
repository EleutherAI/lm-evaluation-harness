import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import pytest

from lm_eval.api.registry import get_model
from lm_eval.models.aimlapi import AIMLAPI_CHAT_COMPLETIONS_URL, AIMLAPIChatCompletion
from lm_eval.models.api_models import JsonChatStr


FAKE_KEY = "test-aimlapi-key"

CHAT_RESPONSE = {
    "id": "chatcmpl-test",
    "object": "chat.completion",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello there!"},
            "finish_reason": "stop",
        }
    ],
}


def _chat_messages(content="Hi"):
    return (JsonChatStr(json.dumps([{"role": "user", "content": content}])),)


@pytest.fixture
def aimlapi_key(monkeypatch):
    monkeypatch.setenv("AIMLAPI_API_KEY", FAKE_KEY)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


@pytest.fixture
def model(aimlapi_key):
    return AIMLAPIChatCompletion(model="openai/gpt-4o-mini", max_retries=1)


@pytest.mark.parametrize(
    "name", ["aimlapi", "aimlapi-chat", "aimlapi-chat-completions"]
)
def test_registered(name):
    assert get_model(name) is AIMLAPIChatCompletion


def test_defaults(model):
    assert model.base_url == "https://api.aimlapi.com/v1/chat/completions"
    assert model.base_url == AIMLAPI_CHAT_COMPLETIONS_URL
    assert model.tokenizer is None
    assert model.tokenized_requests is False
    assert model._batch_size == 1


def test_api_key_from_env(model):
    assert model.api_key == FAKE_KEY
    assert model.header == {"Authorization": f"Bearer {FAKE_KEY}"}


def test_openai_key_is_not_used(monkeypatch):
    monkeypatch.delenv("AIMLAPI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    m = AIMLAPIChatCompletion(model="openai/gpt-4o-mini")
    with pytest.raises(ValueError, match="AIMLAPI_API_KEY"):
        _ = m.api_key


@pytest.mark.parametrize(
    "url",
    [
        "https://api.aimlapi.com/v1/chat/completions",
        "https://api.aimlapi.com/chat/completions",
    ],
)
def test_base_url_on_aimlapi_host_allowed(aimlapi_key, url):
    m = AIMLAPIChatCompletion(model="openai/gpt-4o-mini", base_url=url)
    assert m.base_url == url


@pytest.mark.parametrize(
    "url",
    [
        "http://api.aimlapi.com/v1/chat/completions",
        "https://api.aimlapi.com.evil.example/v1/chat/completions",
        "https://evil.example/api.aimlapi.com/v1/chat/completions",
        "https://api.aimlapi.com@evil.example/v1/chat/completions",
        "https://aimlapi.com/v1/chat/completions",
        "https://api.aimlapi.com:8443/v1/chat/completions",
        "https://api.openai.com/v1/chat/completions",
    ],
)
def test_base_url_on_other_host_rejected(aimlapi_key, url):
    with pytest.raises(ValueError, match="api.aimlapi.com"):
        AIMLAPIChatCompletion(model="openai/gpt-4o-mini", base_url=url)


def test_model_call_posts_to_aimlapi(model):
    with patch("lm_eval.models.api_models.requests.post") as post:
        post.return_value.ok = True
        post.return_value.json.return_value = CHAT_RESPONSE
        out = model.model_call(_chat_messages(), gen_kwargs={"until": ["\n"]})

    assert out == CHAT_RESPONSE
    assert model.parse_generations(out) == ["Hello there!"]
    args, kwargs = post.call_args
    assert args[0] == "https://api.aimlapi.com/v1/chat/completions"
    assert kwargs["headers"] == {"Authorization": f"Bearer {FAKE_KEY}"}
    payload = kwargs["json"]
    assert payload["model"] == "openai/gpt-4o-mini"
    assert payload["messages"] == [{"role": "user", "content": "Hi"}]
    assert payload["stop"] == ["\n"]


def test_loglikelihood_not_supported(model):
    with pytest.raises(NotImplementedError):
        model.loglikelihood([])


class _Recorder:
    """Local servers: ``/start`` redirects, ``/final`` records the Authorization header.

    With ``same_origin=False`` the redirect goes to a second server addressed as
    ``localhost`` (another host and port than ``127.0.0.1``); with ``True`` it
    stays on the same server, which is the control case.
    """

    def __init__(self, same_origin=False):
        self.seen_auth = []
        recorder = self

        class Handler(BaseHTTPRequestHandler):
            location = None

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                if self.path.endswith("/start"):
                    self.send_response(307)
                    self.send_header("Location", type(self).location)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                recorder.seen_auth.append(self.headers.get("Authorization"))
                body = json.dumps(CHAT_RESPONSE).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        class First(Handler):
            pass

        class Second(Handler):
            pass

        self.servers = [ThreadingHTTPServer(("127.0.0.1", 0), First)]
        first_port = self.servers[0].server_address[1]
        if same_origin:
            First.location = f"http://127.0.0.1:{first_port}/final"
        else:
            self.servers.append(ThreadingHTTPServer(("127.0.0.1", 0), Second))
            second_port = self.servers[1].server_address[1]
            First.location = f"http://localhost:{second_port}/final"
        self.redirect_url = f"http://127.0.0.1:{first_port}/start"

    def __enter__(self):
        for srv in self.servers:
            threading.Thread(target=srv.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        for srv in self.servers:
            srv.shutdown()
            srv.server_close()


def _call_sync(model, url):
    model.base_url = url
    out = model.model_call(_chat_messages(), gen_kwargs={})
    return model.parse_generations(out)


def _call_async(model, url):
    from aiohttp import ClientSession

    async def run():
        model.base_url = url
        async with ClientSession() as session:
            return await model.amodel_call(
                session, asyncio.Semaphore(1), _chat_messages(), gen_kwargs={}
            )

    return asyncio.run(run())


@pytest.mark.parametrize("call", [_call_sync, _call_async], ids=["sync", "async"])
def test_key_not_forwarded_on_cross_host_redirect(model, call):
    # Simulates the API host answering with a redirect to some other host.
    with _Recorder(same_origin=False) as rec:
        assert call(model, rec.redirect_url) == ["Hello there!"]
    assert rec.seen_auth == [None]


@pytest.mark.parametrize("call", [_call_sync, _call_async], ids=["sync", "async"])
def test_redirect_recorder_sees_key_on_same_origin(model, call):
    # Control case: proves the recorder would catch a forwarded key.
    with _Recorder(same_origin=True) as rec:
        assert call(model, rec.redirect_url) == ["Hello there!"]
    assert rec.seen_auth == [f"Bearer {FAKE_KEY}"]
