import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from lm_eval.api.instance import Instance
from lm_eval.models.openai_completions import AzureOpenaiChatCompletionsLM


pytest.importorskip("openai")
TEST_KEY = "azure-test-key"


@pytest.fixture
def azure_server(monkeypatch):
    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", TEST_KEY)
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append((self.path, dict(self.headers), payload))
            if self.headers.get("api-key") != TEST_KEY:
                self.send_response(401)
                result = {"error": "expected Azure api-key authentication"}
            else:
                self.send_response(200)
                result = {"choices": [{"index": 0, "message": {"content": "answer"}}]}
            body = json.dumps(result).encode()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", received
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("concurrency", [1, 2])
def test_azure_requests_reach_deployment_with_api_key(azure_server, concurrency):
    endpoint, received = azure_server
    model = AzureOpenaiChatCompletionsLM(
        model="eval-deployment",
        base_url=endpoint,
        api_version="2025-03-01-preview",
        num_concurrent=concurrency,
        max_retries=1,
        timeout=3,
    )
    try:
        prompt = model.apply_chat_template([{"role": "user", "content": "Question"}])
        request = Instance("generate_until", {}, (prompt, {"max_gen_toks": 4}), 0)
        assert model.generate_until([request]) == ["answer"]
        path, headers, payload = received[0]
        assert (
            path
            == "/openai/deployments/eval-deployment/chat/completions?api-version=2025-03-01-preview"
        )
        assert headers["api-key"] == TEST_KEY
        assert payload["model"] == "eval-deployment"
        assert model._concurrent == concurrency
    finally:
        model.client.close()


def test_azure_forwards_common_model_options(azure_server):
    endpoint, _ = azure_server
    model = AzureOpenaiChatCompletionsLM(
        model="eval-deployment",
        base_url=endpoint,
        num_concurrent=4,
        timeout=17,
        max_retries=1,
        max_gen_toks=42,
        seed=8,
        truncate=True,
    )
    try:
        assert (model._concurrent, model.timeout, model.max_retries) == (4, 17, 1)
        assert (model._max_gen_toks, model._seed, model._truncate) == (42, 8, True)
    finally:
        model.client.close()


def test_azure_reads_environment_when_constructed(azure_server, monkeypatch):
    endpoint, _ = azure_server
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT_NAME", "env-deployment")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", endpoint + "/")
    monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2025-01-01-preview")
    model = AzureOpenaiChatCompletionsLM()
    try:
        assert model.model == "env-deployment"
        assert (
            model.base_url
            == f"{endpoint}/openai/deployments/env-deployment/chat/completions?api-version=2025-01-01-preview"
        )
    finally:
        model.client.close()


def test_azure_accepts_pretrained_alias_and_custom_headers(azure_server):
    endpoint, _ = azure_server
    custom_headers = {"api-key": TEST_KEY, "X-Evaluation": "test"}
    model = AzureOpenaiChatCompletionsLM(
        pretrained="alias-deployment", base_url=endpoint, header=custom_headers
    )
    try:
        assert model.model == "alias-deployment"
        assert model.header == custom_headers
    finally:
        model.client.close()
