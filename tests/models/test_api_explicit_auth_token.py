import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from lm_eval.api.instance import Instance
from lm_eval.models.openai_completions import LocalChatCompletion, LocalCompletionsAPI


EXPLICIT_TOKEN = "explicit-test-token"  # noqa: S105 - fixed test sentinel


@pytest.fixture
def authenticated_server(monkeypatch):
    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-environment-key")
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            authorization = self.headers.get("Authorization")
            received.append(authorization)
            if authorization != f"Bearer {EXPLICIT_TOKEN}":
                self.send_response(401)
                result = {"error": "wrong bearer token"}
            else:
                self.send_response(200)
                result = {
                    "choices": [
                        {"index": 0, "text": "answer", "message": {"content": "answer"}}
                    ]
                }
            data = json.dumps(result).encode()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1/completions", received
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("concurrency", [1, 2])
@pytest.mark.parametrize("model_class", [LocalCompletionsAPI, LocalChatCompletion])
def test_inference_uses_explicit_auth_token(
    authenticated_server, concurrency, model_class
):
    endpoint, received = authenticated_server
    model = model_class(
        model="local-test",
        base_url=endpoint,
        tokenizer_backend=None,
        auth_token=EXPLICIT_TOKEN,
        num_concurrent=concurrency,
        max_retries=1,
        timeout=3,
    )
    prompt = (
        model.apply_chat_template([{"role": "user", "content": "Question"}])
        if model_class is LocalChatCompletion
        else "Question"
    )
    request = Instance("generate_until", {}, (prompt, {"max_gen_toks": 4}), 0)
    assert model.generate_until([request]) == ["answer"]
    assert received == [f"Bearer {EXPLICIT_TOKEN}"]


def test_custom_headers_keep_precedence_over_auth_token(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    headers = {"Authorization": "Bearer custom-header"}
    model = LocalCompletionsAPI(
        model="local-test",
        tokenizer_backend=None,
        auth_token=EXPLICIT_TOKEN,
        header=headers,
    )
    assert model.header == headers


def test_environment_api_key_remains_default(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "default-test-key")
    model = LocalCompletionsAPI(model="local-test", tokenizer_backend=None)
    assert model.header == {"Authorization": "Bearer default-test-key"}
