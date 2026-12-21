import asyncio
import importlib.util
import json
import ssl
import sys
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest
import requests
from multidict import CIMultiDict, CIMultiDictProxy
from yarl import URL

import lm_eval.models.api_models as api_models_mod
from lm_eval.api.instance import Instance
from lm_eval.models.api_models import (
    _RETRYABLE_TRANSPORT_EXCEPTIONS,
    create_image_prompt,
)
from lm_eval.models.openai_completions import LocalCompletionsAPI


TEST_AUTH_TOKEN = "secure-token"  # noqa: S105 - fixed test sentinel


@pytest.fixture
def api():
    return LocalCompletionsAPI(
        base_url="http://test-url.com", tokenizer_backend=None, model="gpt-3.5-turbo"
    )


@pytest.fixture
def api_tokenized(request):
    return LocalCompletionsAPI(
        base_url="http://test-url.com",
        model="EleutherAI/pythia-1b",
        tokenizer_backend="huggingface",
        add_bos_token=getattr(request, "param", False),
    )


@pytest.fixture
def api_batch_ssl_tokenized():
    return LocalCompletionsAPI(
        base_url="https://test-url.com",
        model="EleutherAI/pythia-1b",
        verify_certificate=False,
        num_concurrent=2,
        tokenizer_backend="huggingface",
    )


def test_create_payload_generate(api):
    messages = ["Generate a story"]
    gen_kwargs = {
        "max_tokens": 100,
        "temperature": 0.7,
        "until": ["The End"],
        "do_sample": True,
        "seed": 1234,
    }
    payload = api._create_payload(messages, generate=True, gen_kwargs=gen_kwargs)

    assert payload == {
        "prompt": ["Generate a story"],
        "model": "gpt-3.5-turbo",
        "max_tokens": 100,
        "temperature": 0.7,
        "stop": ["The End"],
        "seed": 1234,
    }


def test_create_payload_loglikelihood(api):
    messages = ["The capital of France is"]
    payload = api._create_payload(messages, generate=False, gen_kwargs=None)

    assert payload == {
        "model": "gpt-3.5-turbo",
        "prompt": ["The capital of France is"],
        "max_tokens": 1,
        "logprobs": 1,
        "echo": True,
        "temperature": 0,
        "seed": 1234,
    }


@pytest.mark.parametrize(
    "input_messages, generate, gen_kwargs, expected_payload",
    [
        (
            ["Hello, how are"],
            True,
            {"max_gen_toks": 100, "temperature": 0.7, "until": ["hi"]},
            {
                "prompt": "Hello, how are",
                "model": "gpt-3.5-turbo",
                "max_tokens": 100,
                "temperature": 0.7,
                "stop": ["hi"],
                "seed": 1234,
            },
        ),
        (
            ["Hello, how are", "you"],
            True,
            {},
            {
                "prompt": "Hello, how are",
                "model": "gpt-3.5-turbo",
                "max_tokens": 256,
                "temperature": 0,
                "stop": [],
                "seed": 1234,
            },
        ),
    ],
)
def test_model_generate_call_usage(
    api, input_messages, generate, gen_kwargs, expected_payload
):
    with patch("requests.post") as mock_post:
        mock_response = MagicMock()
        mock_response.json.return_value = {"result": "success"}
        mock_post.return_value = mock_response

        # Act
        result = api.model_call(
            input_messages, generate=generate, gen_kwargs=gen_kwargs
        )

        # Assert
        mock_post.assert_called_once()
        _, kwargs = mock_post.call_args
        assert "json" in kwargs
        assert kwargs["json"] == expected_payload
        assert result == {"result": "success"}


def test_model_call_passes_configured_timeout():
    api = LocalCompletionsAPI(
        base_url="http://test-url.com",
        tokenizer_backend=None,
        model="gpt-3.5-turbo",
        timeout=17,
    )

    with patch("requests.post") as mock_post:
        mock_response = MagicMock()
        mock_response.json.return_value = {"result": "success"}
        mock_post.return_value = mock_response

        api.model_call(["Hello"], generate=True, gen_kwargs={})

        assert mock_post.call_args.kwargs["timeout"] == 17


@pytest.mark.parametrize(
    "api_tokenized", [False, True], indirect=True, ids=["off", "on"]
)
def test_local_completions_hf_bos_in_request(api_tokenized):
    tokenizer = api_tokenized.tokenizer
    prompt = "Hello"
    bare_ids = tokenizer.encode(prompt, add_special_tokens=False)
    prefixed_ids = [tokenizer.bos_token_id, *bare_ids]
    requests = [
        Instance("generate_until", {}, (tokenizer.bos_token + prompt, {}), 0),
        Instance("generate_until", {}, (prompt, {}), 1),
    ]
    with patch("requests.post") as mock_post:
        mock_post.return_value.json.return_value = {
            "choices": [{"index": 0, "text": "done"}]
        }
        api_tokenized.generate_until(requests)

    sent_prompts = [call.kwargs["json"]["prompt"] for call in mock_post.call_args_list]
    expected = prefixed_ids if api_tokenized.add_bos_token else bare_ids
    assert sent_prompts == [[prefixed_ids], [expected]]


@pytest.mark.parametrize(
    "input_messages, generate, gen_kwargs, expected_payload",
    [
        (
            [[1, 2, 3, 4, 5]],
            False,
            None,
            {
                "model": "EleutherAI/pythia-1b",
                "prompt": [[1, 2, 3, 4, 5]],
                "max_tokens": 1,
                "logprobs": 1,
                "echo": True,
                "seed": 1234,
                "temperature": 0,
            },
        ),
    ],
)
def test_model_tokenized_call_usage(
    api_tokenized, input_messages, generate, gen_kwargs, expected_payload
):
    with patch("requests.post") as mock_post:
        mock_response = MagicMock()
        mock_response.json.return_value = {"result": "success"}
        mock_post.return_value = mock_response

        # Act
        result = api_tokenized.model_call(
            input_messages, generate=generate, gen_kwargs=gen_kwargs
        )

        # Assert
        mock_post.assert_called_once()
        _, kwargs = mock_post.call_args
        assert "json" in kwargs
        assert kwargs["json"] == expected_payload
        assert result == {"result": "success"}


@pytest.mark.parametrize(
    "model_cls",
    [
        pytest.param(
            "LocalChatCompletion",
            id="local-chat-completions",
        ),
        pytest.param(
            "OpenAIChatCompletion",
            id="openai-chat-completions",
        ),
    ],
)
def test_chat_template_payload_does_not_add_top_level_type(model_cls):
    from lm_eval.models import openai_completions

    model = getattr(openai_completions, model_cls)(
        base_url="http://test-url.com",
        model="test-model",
    )
    chat = [{"role": "user", "content": "Reply with one word: hello"}]

    messages = model.create_message((model.apply_chat_template(chat),))
    payload = model._create_payload(messages, generate=True, gen_kwargs={})

    assert payload["messages"] == chat
    assert "type" not in payload["messages"][0]


@pytest.mark.parametrize("include_legacy_type", [False, True])
def test_create_image_prompt_uses_content_parts_without_top_level_type(
    include_legacy_type,
):
    class DummyImage:
        def save(self, buf, format):
            buf.write(b"image-bytes")

    chat = [{"role": "user", "content": "Describe this image"}]
    if include_legacy_type:
        chat[0]["type"] = "text"

    messages = create_image_prompt([DummyImage()], json.loads(json.dumps(chat)))

    assert "type" not in messages[-1]
    assert messages[-1]["content"][0]["type"] == "image_url"
    assert messages[-1]["content"][1] == {
        "type": "text",
        "text": "Describe this image",
    }


class DummyAsyncContextManager:
    def __init__(self, result):
        self.result = result

    async def __aenter__(self):
        return self.result

    async def __aexit__(self, exc_type, exc, tb):
        pass


@pytest.mark.parametrize(
    "expected_inputs, expected_ctxlens, expected_cache_keys",
    [
        (
            [
                [1, 2, 3, 4, 5],
                [6, 7, 8, 9, 10],
                [11, 12, 13, 14, 15],
                [16, 17, 18, 19, 20],
            ],
            [3, 3, 3, 3],
            ["cache_key1", "cache_key2", "cache_key3", "cache_key4"],
        ),
    ],
)
def test_get_batched_requests_with_no_ssl(
    api_batch_ssl_tokenized, expected_inputs, expected_ctxlens, expected_cache_keys
):
    with (
        patch(
            "lm_eval.models.api_models.TCPConnector", autospec=True
        ) as mock_connector,
        patch(
            "lm_eval.models.api_models.ClientSession", autospec=True
        ) as mock_client_session,
        patch(
            "lm_eval.models.openai_completions.LocalCompletionsAPI.parse_logprobs",
            autospec=True,
        ) as mock_parse,
    ):
        mock_session_instance = AsyncMock()
        mock_post_response = AsyncMock()
        mock_post_response.status = 200
        mock_post_response.ok = True
        mock_post_response.json = AsyncMock(return_value={"mocked": "response"})
        mock_post_response.raise_for_status = lambda: None
        mock_session_instance.post = lambda *args, **kwargs: DummyAsyncContextManager(
            mock_post_response
        )
        mock_client_session.return_value.__aenter__.return_value = mock_session_instance
        mock_parse.return_value = [(1.23, True), (4.56, False)]

        async def run():
            return await api_batch_ssl_tokenized.get_batched_requests(
                expected_inputs,
                expected_cache_keys,
                generate=False,
                ctxlens=expected_ctxlens,
            )

        result_batches = asyncio.run(run())

        mock_connector.assert_called_with(limit=2, ssl=False)
        assert result_batches


def test_local_completionsapi_remote_tokenizer_authenticated(monkeypatch):
    captured = {}

    class DummyTokenizer:
        def __init__(
            self, base_url, timeout, verify_certificate, ca_cert_path, auth_token
        ):
            captured.update(locals())

    monkeypatch.setattr("lm_eval.utils.RemoteTokenizer", DummyTokenizer)
    LocalCompletionsAPI(
        base_url="https://secure-server",
        tokenizer_backend="remote",
        verify_certificate=True,
        ca_cert_path="secure.crt",
        auth_token=TEST_AUTH_TOKEN,
    )
    assert captured["base_url"] == "https://secure-server"
    assert captured["verify_certificate"] is True
    assert captured["ca_cert_path"] == "secure.crt"
    assert captured["auth_token"] == TEST_AUTH_TOKEN


def test_local_completionsapi_remote_tokenizer_unauthenticated(monkeypatch):
    captured = {}

    class DummyTokenizer:
        def __init__(
            self, base_url, timeout, verify_certificate, ca_cert_path, auth_token
        ):
            captured.update(locals())

    monkeypatch.setattr("lm_eval.utils.RemoteTokenizer", DummyTokenizer)
    LocalCompletionsAPI(
        base_url="http://localhost:8000",
        tokenizer_backend="remote",
        verify_certificate=False,
        ca_cert_path=None,
        auth_token=None,
    )
    assert captured["base_url"] == "http://localhost:8000"
    assert captured["verify_certificate"] is False
    assert captured["ca_cert_path"] is None
    assert captured["auth_token"] is None


def test_localchatcompletion_remote_tokenizer_authenticated(monkeypatch):
    captured = {}

    class DummyTokenizer:
        def __init__(
            self, base_url, timeout, verify_certificate, ca_cert_path, auth_token
        ):
            captured.update(locals())

    monkeypatch.setattr("lm_eval.utils.RemoteTokenizer", DummyTokenizer)
    from lm_eval.models.openai_completions import LocalChatCompletion

    LocalChatCompletion(
        base_url="https://secure-server",
        tokenizer_backend="remote",
        verify_certificate=True,
        ca_cert_path="secure.crt",
        auth_token=TEST_AUTH_TOKEN,
    )
    assert captured["base_url"] == "https://secure-server"
    assert captured["verify_certificate"] is True
    assert captured["ca_cert_path"] == "secure.crt"
    assert captured["auth_token"] == TEST_AUTH_TOKEN


def test_localchatcompletion_remote_tokenizer_unauthenticated(monkeypatch):
    captured = {}

    class DummyTokenizer:
        def __init__(
            self, base_url, timeout, verify_certificate, ca_cert_path, auth_token
        ):
            captured.update(locals())

    monkeypatch.setattr("lm_eval.utils.RemoteTokenizer", DummyTokenizer)
    from lm_eval.models.openai_completions import LocalChatCompletion

    LocalChatCompletion(
        base_url="http://localhost:8000",
        tokenizer_backend="remote",
        verify_certificate=False,
        ca_cert_path=None,
        auth_token=None,
    )
    assert captured["base_url"] == "http://localhost:8000"
    assert captured["verify_certificate"] is False
    assert captured["ca_cert_path"] is None
    assert captured["auth_token"] is None


def _make_requests_response(
    status_code: int,
    *,
    json_data: dict | None = None,
    text: str = "",
    headers: dict[str, str] | None = None,
) -> requests.Response:
    resp = requests.Response()
    resp.status_code = status_code
    resp.url = "http://test-url.com/v1/completions"
    if headers:
        resp.headers.update(headers)
    if json_data is not None:
        resp._content = json.dumps(json_data).encode("utf-8")
    else:
        resp._content = text.encode("utf-8")
    return resp


def _make_aiohttp_response(
    status: int,
    *,
    json_data: dict | None = None,
    text: str = "",
    headers: dict[str, str] | list[tuple[str, str]] | None = None,
    text_error: BaseException | None = None,
):
    ci_headers = CIMultiDictProxy(CIMultiDict(headers or ()))
    req_info = aiohttp.RequestInfo(
        url=URL("http://test-url.com/v1/completions"),
        method="POST",
        headers=CIMultiDictProxy(CIMultiDict()),
        real_url=URL("http://test-url.com/v1/completions"),
    )

    class _FakeAiohttpResponse:
        def __init__(self):
            self.status = status
            self.ok = 200 <= status < 300
            self.headers = ci_headers

        async def text(self, encoding=None, errors="strict"):
            if text_error is not None:
                if isinstance(text_error, UnicodeDecodeError) and errors == "replace":
                    return "<replaced>"
                raise text_error
            return text

        async def json(self):
            return json_data

        def raise_for_status(self):
            if not self.ok:
                raise aiohttp.ClientResponseError(
                    request_info=req_info,
                    history=(),
                    status=self.status,
                    message=text or f"HTTP {self.status}",
                    headers=self.headers,
                )

    return _FakeAiohttpResponse()


def _make_sync_api(**kwargs) -> LocalCompletionsAPI:
    defaults = {
        "base_url": "http://test-url.com/v1/completions",
        "tokenizer_backend": None,
        "model": "test-model",
        "num_concurrent": 1,
        "max_retries": 3,
    }
    defaults.update(kwargs)
    return LocalCompletionsAPI(**defaults)


def _make_async_api(**kwargs) -> LocalCompletionsAPI:
    defaults = {
        "base_url": "http://test-url.com/v1/completions",
        "tokenizer_backend": None,
        "model": "test-model",
        "num_concurrent": 2,
        "max_retries": 3,
    }
    defaults.update(kwargs)
    return LocalCompletionsAPI(**defaults)


def _patch_async_session(responses_or_effects):
    """Build a mock ClientSession whose .post() replays responses or exceptions."""
    call_count = 0
    iterator = iter(responses_or_effects)

    def _post(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        item = next(iterator)
        if isinstance(item, BaseException):
            raise item
        return DummyAsyncContextManager(item)

    session = MagicMock()
    session.post = _post
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=session)
    cm.__aexit__ = AsyncMock(return_value=None)
    return cm, lambda: call_count


_OK_GEN_JSON = {"choices": [{"index": 0, "text": "ok"}]}


@pytest.mark.parametrize("status_code", [400, 401, 403, 404, 422])
def test_sync_generate_does_not_retry_permanent_http_errors(monkeypatch, status_code):
    api = _make_sync_api(max_retries=4)
    sleeps = []
    monkeypatch.setattr("time.sleep", sleeps.append)

    resp = _make_requests_response(
        status_code, text="permanent error", headers={"Retry-After": "1"}
    )
    with (
        patch("requests.post", return_value=resp) as mock_post,
        pytest.raises(requests.HTTPError) as exc_info,
    ):
        api.generate_until([Instance("generate_until", {}, ("hi", {}), 0)])

    assert exc_info.value.response.status_code == status_code
    assert mock_post.call_count == 1
    assert sleeps == []


@pytest.mark.parametrize("status_code", [400, 401, 403, 404, 422])
def test_async_generate_does_not_retry_permanent_http_errors(monkeypatch, status_code):
    api = _make_async_api(max_retries=4)
    sleeps = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr("asyncio.sleep", fake_sleep)

    session_cm, get_calls = _patch_async_session(
        [
            _make_aiohttp_response(
                status_code, text="permanent error", headers={"Retry-After": "1"}
            )
            for _ in range(4)
        ]
    )
    with (
        patch("lm_eval.models.api_models.TCPConnector"),
        patch("lm_eval.models.api_models.ClientSession", return_value=session_cm),
        pytest.raises(aiohttp.ClientResponseError) as exc_info,
    ):
        api.generate_until([Instance("generate_until", {}, ("hi", {}), 0)])

    assert exc_info.value.status == status_code
    assert get_calls() == 1
    assert sleeps == []


@pytest.mark.parametrize("status_code", [408, 429, 500, 502, 503, 504])
def test_sync_retries_transient_http_statuses_with_backoff(monkeypatch, status_code):
    api = _make_sync_api(max_retries=3)
    sleeps = []
    monkeypatch.setattr("time.sleep", sleeps.append)

    responses = [
        _make_requests_response(status_code, text="transient"),
        _make_requests_response(status_code, text="transient"),
        _make_requests_response(200, json_data=_OK_GEN_JSON),
    ]
    with patch("requests.post", side_effect=responses) as mock_post:
        out = api.generate_until([Instance("generate_until", {}, ("hi", {}), 0)])

    assert out == ["ok"]
    assert mock_post.call_count == 3
    assert sleeps == [1.0, 1.0]


@pytest.mark.parametrize("status_code", [408, 429, 500, 502, 503, 504])
def test_async_retries_transient_http_statuses_with_backoff(monkeypatch, status_code):
    api = _make_async_api(max_retries=3)
    sleeps = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr("asyncio.sleep", fake_sleep)

    session_cm, get_calls = _patch_async_session(
        [
            _make_aiohttp_response(status_code, text="transient"),
            _make_aiohttp_response(status_code, text="transient"),
            _make_aiohttp_response(200, json_data=_OK_GEN_JSON),
        ]
    )
    with (
        patch("lm_eval.models.api_models.TCPConnector"),
        patch("lm_eval.models.api_models.ClientSession", return_value=session_cm),
    ):
        out = api.generate_until([Instance("generate_until", {}, ("hi", {}), 0)])

    assert out == ["ok"]
    assert get_calls() == 3
    assert sleeps == [1.0, 1.0]


@pytest.mark.parametrize(
    "exc",
    [
        requests.Timeout("timed out"),
        requests.ConnectionError("connection reset"),
    ],
)
def test_sync_retries_transient_transport_errors(monkeypatch, exc):
    api = _make_sync_api(max_retries=3)
    sleeps = []
    monkeypatch.setattr("time.sleep", sleeps.append)

    effects = [exc, _make_requests_response(200, json_data=_OK_GEN_JSON)]
    with patch("requests.post", side_effect=effects) as mock_post:
        out = api.generate_until([Instance("generate_until", {}, ("hi", {}), 0)])

    assert out == ["ok"]
    assert mock_post.call_count == 2
    assert sleeps == [1.0]


@pytest.mark.parametrize(
    "exc",
    [
        aiohttp.ServerDisconnectedError("disconnected"),
        TimeoutError("timed out"),
        asyncio.TimeoutError("async timed out"),
    ],
)
def test_async_retries_transient_transport_errors(monkeypatch, exc):
    assert asyncio.TimeoutError in _RETRYABLE_TRANSPORT_EXCEPTIONS
    api = _make_async_api(max_retries=3)
    sleeps = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr("asyncio.sleep", fake_sleep)

    session_cm, get_calls = _patch_async_session(
        [exc, _make_aiohttp_response(200, json_data=_OK_GEN_JSON)]
    )
    with (
        patch("lm_eval.models.api_models.TCPConnector"),
        patch("lm_eval.models.api_models.ClientSession", return_value=session_cm),
    ):
        out = api.generate_until([Instance("generate_until", {}, ("hi", {}), 0)])

    assert out == ["ok"]
    assert get_calls() == 2
    assert sleeps == [1.0]


@pytest.mark.parametrize(
    "exc",
    [
        requests.exceptions.SSLError("certificate verify failed"),
        requests.exceptions.InvalidURL("bad url"),
        ValueError("missing api key"),
    ],
)
def test_sync_does_not_retry_permanent_client_or_ssl_errors(monkeypatch, exc):
    api = _make_sync_api(max_retries=3)
    sleeps = []
    monkeypatch.setattr("time.sleep", sleeps.append)

    with (
        patch("requests.post", side_effect=exc) as mock_post,
        pytest.raises(type(exc)),
    ):
        api.generate_until([Instance("generate_until", {}, ("hi", {}), 0)])

    assert mock_post.call_count == 1
    assert sleeps == []


@pytest.mark.parametrize(
    "exc",
    [
        ssl.SSLError("certificate verify failed"),
        aiohttp.ServerFingerprintMismatch(b"expected", b"got", "test-url.com", 443),
        aiohttp.InvalidURL("bad url"),
        ValueError("invalid payload"),
    ],
)
def test_async_does_not_retry_permanent_client_or_ssl_errors(monkeypatch, exc):
    api = _make_async_api(max_retries=3)
    sleeps = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr("asyncio.sleep", fake_sleep)

    session_cm, get_calls = _patch_async_session([exc, exc, exc])
    with (
        patch("lm_eval.models.api_models.TCPConnector"),
        patch("lm_eval.models.api_models.ClientSession", return_value=session_cm),
        pytest.raises(type(exc)),
    ):
        api.generate_until([Instance("generate_until", {}, ("hi", {}), 0)])

    assert get_calls() == 1
    assert sleeps == []


@pytest.mark.parametrize(
    "status_code, header_name, header_val, expected_wait",
    [
        (429, "Retry-After", "5", 5.0),
        (503, "retry-after", "15", 15.0),
        (429, "Retry-After", "0", 0.0),
    ],
)
def test_sync_respects_retry_after_delta_seconds(
    monkeypatch, status_code, header_name, header_val, expected_wait
):
    api = _make_sync_api(max_retries=3)
    sleeps = []
    monkeypatch.setattr("time.sleep", sleeps.append)

    responses = [
        _make_requests_response(status_code, headers={header_name: header_val}),
        _make_requests_response(200, json_data=_OK_GEN_JSON),
    ]
    with patch("requests.post", side_effect=responses) as mock_post:
        out = api.generate_until([Instance("generate_until", {}, ("hi", {}), 0)])

    assert out == ["ok"]
    assert mock_post.call_count == 2
    assert sleeps == [expected_wait]


@pytest.mark.parametrize(
    "status_code, header_name, header_val, expected_wait",
    [
        (429, "Retry-After", "5", 5.0),
        (503, "retry-after", "15", 15.0),
        (429, "Retry-After", "0", 0.0),
    ],
)
def test_async_respects_retry_after_delta_seconds(
    monkeypatch, status_code, header_name, header_val, expected_wait
):
    api = _make_async_api(max_retries=3)
    sleeps = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr("asyncio.sleep", fake_sleep)

    session_cm, get_calls = _patch_async_session(
        [
            _make_aiohttp_response(status_code, headers={header_name: header_val}),
            _make_aiohttp_response(200, json_data=_OK_GEN_JSON),
        ]
    )
    with (
        patch("lm_eval.models.api_models.TCPConnector"),
        patch("lm_eval.models.api_models.ClientSession", return_value=session_cm),
    ):
        out = api.generate_until([Instance("generate_until", {}, ("hi", {}), 0)])

    assert out == ["ok"]
    assert get_calls() == 2
    assert sleeps == [expected_wait]


def test_sync_and_async_respect_retry_after_http_date(monkeypatch):
    fixed_now = datetime(2026, 12, 13, 0, 0, 0, tzinfo=timezone.utc)
    monkeypatch.setattr("lm_eval.models.api_models._utc_now", lambda: fixed_now)

    imf_future = format_datetime(fixed_now + timedelta(seconds=8), usegmt=True)
    rfc850_future = "Sunday, 13-Dec-26 00:00:12 GMT"
    asctime_future = "Sun Dec 13 00:00:06 2026"
    past_date = format_datetime(fixed_now - timedelta(seconds=10), usegmt=True)

    # Sync: IMF-fixdate, RFC 850, asctime, and past date
    sync_sleeps = []
    monkeypatch.setattr("time.sleep", sync_sleeps.append)
    sync_api = _make_sync_api(max_retries=5)
    sync_responses = [
        _make_requests_response(429, headers={"Retry-After": imf_future}),
        _make_requests_response(503, headers={"Retry-After": rfc850_future}),
        _make_requests_response(503, headers={"Retry-After": asctime_future}),
        _make_requests_response(503, headers={"Retry-After": past_date}),
        _make_requests_response(200, json_data=_OK_GEN_JSON),
    ]
    with patch("requests.post", side_effect=sync_responses):
        assert sync_api.generate_until(
            [Instance("generate_until", {}, ("hi", {}), 0)]
        ) == ["ok"]
    assert sync_sleeps == [8.0, 12.0, 6.0, 0.0]

    # Async: IMF-fixdate, RFC 850, asctime, and past date
    async_sleeps = []

    async def fake_sleep(delay):
        async_sleeps.append(delay)

    monkeypatch.setattr("asyncio.sleep", fake_sleep)
    async_api = _make_async_api(max_retries=5)
    session_cm, _ = _patch_async_session(
        [
            _make_aiohttp_response(429, headers={"Retry-After": imf_future}),
            _make_aiohttp_response(503, headers={"Retry-After": rfc850_future}),
            _make_aiohttp_response(503, headers={"Retry-After": asctime_future}),
            _make_aiohttp_response(503, headers={"Retry-After": past_date}),
            _make_aiohttp_response(200, json_data=_OK_GEN_JSON),
        ]
    )
    with (
        patch("lm_eval.models.api_models.TCPConnector"),
        patch("lm_eval.models.api_models.ClientSession", return_value=session_cm),
    ):
        assert async_api.generate_until(
            [Instance("generate_until", {}, ("hi", {}), 0)]
        ) == ["ok"]
    assert async_sleeps == [8.0, 12.0, 6.0, 0.0]


def test_sync_and_async_fail_fast_when_retry_after_exceeds_budget(monkeypatch):
    # Sync: Retry-After longer than default 60s budget stops immediately
    sync_sleeps = []
    monkeypatch.setattr("time.sleep", sync_sleeps.append)
    sync_api = _make_sync_api(max_retries=3)
    with (
        patch(
            "requests.post",
            return_value=_make_requests_response(429, headers={"Retry-After": "120"}),
        ) as mock_post,
        pytest.raises(requests.HTTPError) as exc_info,
    ):
        sync_api.generate_until([Instance("generate_until", {}, ("hi", {}), 0)])
    assert exc_info.value.response.status_code == 429
    assert mock_post.call_count == 1
    assert sync_sleeps == []

    # Async: Retry-After longer than default 60s budget stops immediately
    async_sleeps = []

    async def fake_sleep(delay):
        async_sleeps.append(delay)

    monkeypatch.setattr("asyncio.sleep", fake_sleep)
    async_api = _make_async_api(max_retries=3)
    session_cm, get_calls = _patch_async_session(
        [_make_aiohttp_response(429, headers={"Retry-After": "120"}) for _ in range(3)]
    )
    with (
        patch("lm_eval.models.api_models.TCPConnector"),
        patch("lm_eval.models.api_models.ClientSession", return_value=session_cm),
        pytest.raises(aiohttp.ClientResponseError) as exc_info,
    ):
        async_api.generate_until([Instance("generate_until", {}, ("hi", {}), 0)])
    assert exc_info.value.status == 429
    assert get_calls() == 1
    assert async_sleeps == []


def test_sync_and_async_stop_when_retry_after_exceeds_remaining_budget(monkeypatch):
    # First Retry-After (40s) fits in 60s budget; second (30s) exceeds remaining 20s.
    sync_sleeps = []
    monkeypatch.setattr("time.sleep", sync_sleeps.append)
    sync_api = _make_sync_api(max_retries=4)
    sync_responses = [
        _make_requests_response(429, headers={"Retry-After": "40"}),
        _make_requests_response(503, headers={"Retry-After": "30"}),
        _make_requests_response(200, json_data=_OK_GEN_JSON),
    ]
    with (
        patch("requests.post", side_effect=sync_responses) as mock_post,
        pytest.raises(requests.HTTPError) as exc_info,
    ):
        sync_api.generate_until([Instance("generate_until", {}, ("hi", {}), 0)])
    assert exc_info.value.response.status_code == 503
    assert mock_post.call_count == 2
    assert sync_sleeps == [40.0]

    async_sleeps = []

    async def fake_sleep(delay):
        async_sleeps.append(delay)

    monkeypatch.setattr("asyncio.sleep", fake_sleep)
    async_api = _make_async_api(max_retries=4)
    session_cm, get_calls = _patch_async_session(
        [
            _make_aiohttp_response(429, headers={"Retry-After": "40"}),
            _make_aiohttp_response(503, headers={"Retry-After": "30"}),
            _make_aiohttp_response(200, json_data=_OK_GEN_JSON),
        ]
    )
    with (
        patch("lm_eval.models.api_models.TCPConnector"),
        patch("lm_eval.models.api_models.ClientSession", return_value=session_cm),
        pytest.raises(aiohttp.ClientResponseError) as exc_info,
    ):
        async_api.generate_until([Instance("generate_until", {}, ("hi", {}), 0)])
    assert exc_info.value.status == 503
    assert get_calls() == 2
    assert async_sleeps == [40.0]


@pytest.mark.parametrize(
    "bad_header",
    [
        "",
        "   ",
        "not-a-date",
        "-5",
        "nan",
        "inf",
        "0.01",
        "1.5",
        "١٢٠",
        "１２",
        "06 Nov 1994 08:49:37",
        "Wed, 21 Oct 2015 07:28:00 +0200",
        "Wed, 21 Oct 2015 07:28:00 GMT, Wed, 21 Oct 2015 07:28:00 GMT",
        "5, 10",
    ],
)
def test_malformed_retry_after_falls_back_to_exponential_backoff(
    monkeypatch, bad_header
):
    # Sync
    sync_sleeps = []
    monkeypatch.setattr("time.sleep", sync_sleeps.append)
    sync_api = _make_sync_api(max_retries=3)
    with patch(
        "requests.post",
        side_effect=[
            _make_requests_response(429, headers={"Retry-After": bad_header}),
            _make_requests_response(429, headers={"Retry-After": bad_header}),
            _make_requests_response(200, json_data=_OK_GEN_JSON),
        ],
    ):
        assert sync_api.generate_until(
            [Instance("generate_until", {}, ("hi", {}), 0)]
        ) == ["ok"]
    assert sync_sleeps == [1.0, 1.0]

    # Async
    async_sleeps = []

    async def fake_sleep(delay):
        async_sleeps.append(delay)

    monkeypatch.setattr("asyncio.sleep", fake_sleep)
    async_api = _make_async_api(max_retries=3)
    session_cm, _ = _patch_async_session(
        [
            _make_aiohttp_response(429, headers={"Retry-After": bad_header}),
            _make_aiohttp_response(429, headers={"Retry-After": bad_header}),
            _make_aiohttp_response(200, json_data=_OK_GEN_JSON),
        ]
    )
    with (
        patch("lm_eval.models.api_models.TCPConnector"),
        patch("lm_eval.models.api_models.ClientSession", return_value=session_cm),
    ):
        assert async_api.generate_until(
            [Instance("generate_until", {}, ("hi", {}), 0)]
        ) == ["ok"]
    assert async_sleeps == [1.0, 1.0]


def test_sync_loglikelihood_uses_same_retry_policy(monkeypatch):
    api = _make_sync_api(max_retries=3)
    api.tokenizer = MagicMock()
    api.tokenized_requests = True

    sleeps = []
    monkeypatch.setattr("time.sleep", sleeps.append)

    # Permanent 401 fails on first attempt
    with (
        patch(
            "requests.post",
            return_value=_make_requests_response(401, text="bad key"),
        ) as mock_post,
        pytest.raises(requests.HTTPError),
    ):
        api._loglikelihood_tokens([(None, [1, 2], [3])])
    assert mock_post.call_count == 1
    assert sleeps == []

    # 429 with Retry-After: 5 retries after 5s and succeeds
    ok_ll_json = {
        "choices": [
            {
                "index": 0,
                "logprobs": {
                    "token_logprobs": [None, -0.1, -0.2, -0.3],
                    "top_logprobs": [None, {"a": -0.1}, {"b": -0.2}, {"c": -0.3}],
                },
            }
        ]
    }
    with patch(
        "requests.post",
        side_effect=[
            _make_requests_response(429, headers={"Retry-After": "5"}),
            _make_requests_response(200, json_data=ok_ll_json),
        ],
    ) as mock_post:
        res = api._loglikelihood_tokens([(None, [1, 2], [3])])
    assert res == [(-0.2, True)]
    assert mock_post.call_count == 2
    assert sleeps == [5.0]


def test_async_concurrent_batches_have_isolated_retry_budgets(monkeypatch):
    # Two concurrent requests each get Retry-After: 40 (total 80s across both,
    # but each individual request stays within its own 60s budget). An asyncio
    # barrier guarantees both tasks overlap in their retry sleep.
    async_sleeps = []
    entered = 0
    both_sleeping = None

    async def fake_sleep(delay):
        nonlocal entered, both_sleeping
        if both_sleeping is None:
            both_sleeping = asyncio.Event()
        async_sleeps.append(delay)
        entered += 1
        if entered == 2:
            both_sleeping.set()
        await asyncio.wait_for(both_sleeping.wait(), timeout=2.0)

    monkeypatch.setattr("asyncio.sleep", fake_sleep)
    api = _make_async_api(num_concurrent=2, max_retries=3)

    per_prompt_attempts = {"p1": 0, "p2": 0}

    def _post(*args, **kwargs):
        prompt = kwargs["json"]["prompt"]
        per_prompt_attempts[prompt] += 1
        if per_prompt_attempts[prompt] == 1:
            return DummyAsyncContextManager(
                _make_aiohttp_response(429, headers={"Retry-After": "40"})
            )
        return DummyAsyncContextManager(
            _make_aiohttp_response(
                200, json_data={"choices": [{"index": 0, "text": f"ans-{prompt}"}]}
            )
        )

    session = MagicMock()
    session.post = _post
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=session)
    cm.__aexit__ = AsyncMock(return_value=None)

    with (
        patch("lm_eval.models.api_models.TCPConnector"),
        patch("lm_eval.models.api_models.ClientSession", return_value=cm),
    ):
        out = api.generate_until(
            [
                Instance("generate_until", {}, ("p1", {}), 0),
                Instance("generate_until", {}, ("p2", {}), 1),
            ]
        )

    assert out == ["ans-p1", "ans-p2"]
    assert per_prompt_attempts == {"p1": 2, "p2": 2}
    assert async_sleeps == [40.0, 40.0]


def test_custom_max_retry_wait_budget_and_validation(monkeypatch):
    with pytest.raises(TypeError, match="max_retry_wait"):
        _make_sync_api(max_retry_wait=True)
    with pytest.raises(ValueError, match="max_retry_wait"):
        _make_sync_api(max_retry_wait=-1)
    with pytest.raises(ValueError, match="max_retry_wait"):
        _make_sync_api(max_retry_wait=float("nan"))
    with pytest.raises(ValueError, match="max_retry_wait"):
        _make_sync_api(max_retry_wait=float("inf"))

    sleeps = []
    monkeypatch.setattr("time.sleep", sleeps.append)

    api = _make_sync_api(max_retries=3, max_retry_wait=5)
    with patch(
        "requests.post",
        side_effect=[
            _make_requests_response(429, headers={"Retry-After": "5"}),
            _make_requests_response(200, json_data=_OK_GEN_JSON),
        ],
    ):
        assert api.generate_until([Instance("generate_until", {}, ("hi", {}), 0)]) == [
            "ok"
        ]
    assert sleeps == [5.0]

    sleeps.clear()
    with (
        patch(
            "requests.post",
            return_value=_make_requests_response(429, headers={"Retry-After": "6"}),
        ) as mock_post,
        pytest.raises(requests.HTTPError),
    ):
        api.generate_until([Instance("generate_until", {}, ("hi", {}), 0)])
    assert mock_post.call_count == 1
    assert sleeps == []


def test_subclass_status_code_exceptions_follow_retry_policy(monkeypatch):
    class _SDKStatusError(Exception):
        def __init__(self, status_code: int, headers: dict[str, str] | None = None):
            super().__init__(f"HTTP {status_code}")
            self.status_code = status_code
            self.headers = headers

    class _ResponseOnlyStatusError(Exception):
        def __init__(self, status_code: int, headers: dict[str, str] | None = None):
            super().__init__(f"HTTP {status_code}")
            self.response = SimpleNamespace(
                status_code=status_code, headers=headers or {}
            )

    sleeps = []
    monkeypatch.setattr("time.sleep", sleeps.append)
    api = _make_sync_api(max_retries=3)

    for exc_cls in (_SDKStatusError, _ResponseOnlyStatusError):
        sleeps.clear()
        with (
            patch.object(api, "model_call", side_effect=exc_cls(401)) as mock_call,
            pytest.raises(exc_cls),
        ):
            api.generate_until([Instance("generate_until", {}, ("hi", {}), 0)])
        assert mock_call.call_count == 1
        assert sleeps == []

        with patch.object(
            api,
            "model_call",
            side_effect=[exc_cls(429, {"Retry-After": "3"}), _OK_GEN_JSON],
        ) as mock_call:
            assert api.generate_until(
                [Instance("generate_until", {}, ("hi", {}), 0)]
            ) == ["ok"]
        assert mock_call.call_count == 2
        assert sleeps == [3.0]

    # Async path with response-only status exception (e.g. httpx.HTTPStatusError)
    async_sleeps = []

    async def fake_sleep(delay):
        async_sleeps.append(delay)

    monkeypatch.setattr("asyncio.sleep", fake_sleep)
    async_api = _make_async_api(max_retries=3)

    with (
        patch("lm_eval.models.api_models.TCPConnector"),
        patch("lm_eval.models.api_models.ClientSession"),
        patch.object(
            async_api,
            "amodel_call",
            new=AsyncMock(
                side_effect=[
                    _ResponseOnlyStatusError(429, {"Retry-After": "4"}),
                    ["ok"],
                ]
            ),
        ) as mock_acall,
    ):
        assert async_api.generate_until(
            [Instance("generate_until", {}, ("hi", {}), 0)]
        ) == ["ok"]
    assert mock_acall.await_count == 2
    assert async_sleeps == [4.0]


def test_error_body_read_failure_does_not_mask_http_status_or_retry_after(monkeypatch):
    # Async: 401 with broken payload or bad UTF-8 must NOT be retried
    async_sleeps = []

    async def fake_sleep(delay):
        async_sleeps.append(delay)

    monkeypatch.setattr("asyncio.sleep", fake_sleep)
    async_api = _make_async_api(max_retries=3)

    for read_err in (
        aiohttp.ClientPayloadError("truncated error body"),
        UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid byte"),
        LookupError("'base64' is not a text encoding"),
    ):
        async_sleeps.clear()
        session_cm, get_calls = _patch_async_session(
            [
                _make_aiohttp_response(401, text_error=read_err),
                _make_aiohttp_response(200, json_data=_OK_GEN_JSON),
            ]
        )
        with (
            patch("lm_eval.models.api_models.TCPConnector"),
            patch("lm_eval.models.api_models.ClientSession", return_value=session_cm),
            pytest.raises(aiohttp.ClientResponseError) as exc_info,
        ):
            async_api.generate_until([Instance("generate_until", {}, ("hi", {}), 0)])
        assert exc_info.value.status == 401
        assert get_calls() == 1
        assert async_sleeps == []

    # Async: 429 Retry-After: 5 with non-text charset (LookupError) still waits 5s and retries
    async_sleeps.clear()
    session_cm, get_calls = _patch_async_session(
        [
            _make_aiohttp_response(
                429,
                headers={"Retry-After": "5"},
                text_error=LookupError("'base64' is not a text encoding"),
            ),
            _make_aiohttp_response(200, json_data=_OK_GEN_JSON),
        ]
    )
    with (
        patch("lm_eval.models.api_models.TCPConnector"),
        patch("lm_eval.models.api_models.ClientSession", return_value=session_cm),
    ):
        assert async_api.generate_until(
            [Instance("generate_until", {}, ("hi", {}), 0)]
        ) == ["ok"]
    assert get_calls() == 2
    assert async_sleeps == [5.0]

    # Async: 429 with Retry-After exceeding budget and broken body must NOT retry early
    async_sleeps.clear()
    session_cm, get_calls = _patch_async_session(
        [
            _make_aiohttp_response(
                429,
                headers={"Retry-After": "120"},
                text_error=aiohttp.ClientPayloadError("truncated error body"),
            ),
            _make_aiohttp_response(200, json_data=_OK_GEN_JSON),
        ]
    )
    with (
        patch("lm_eval.models.api_models.TCPConnector"),
        patch("lm_eval.models.api_models.ClientSession", return_value=session_cm),
        pytest.raises(aiohttp.ClientResponseError) as exc_info,
    ):
        async_api.generate_until([Instance("generate_until", {}, ("hi", {}), 0)])
    assert exc_info.value.status == 429
    assert get_calls() == 1
    assert async_sleeps == []

    # Sync: 401 and over-budget 429 whose body fails to read still raise HTTPError & close
    sync_sleeps = []
    monkeypatch.setattr("time.sleep", sync_sleeps.append)
    sync_api = _make_sync_api(max_retries=3)

    for status_code, headers, body_exc in (
        (401, {}, requests.exceptions.ChunkedEncodingError("truncated")),
        (
            429,
            {"Retry-After": "120"},
            requests.exceptions.ChunkedEncodingError("truncated"),
        ),
        (401, {}, LookupError("'base64' is not a text encoding")),
    ):
        sync_sleeps.clear()
        closed = False

        class _BrokenBodyResponse(requests.Response):
            def __init__(self, err: BaseException):
                super().__init__()
                self._err = err

            @property
            def text(self):
                raise self._err

            def close(self):
                nonlocal closed
                closed = True

        resp = _BrokenBodyResponse(body_exc)
        resp.status_code = status_code
        resp.url = "http://test-url.com/v1/completions"
        resp.headers.update(headers)

        with (
            patch("requests.post", return_value=resp) as mock_post,
            pytest.raises(requests.HTTPError) as exc_info,
        ):
            sync_api.generate_until([Instance("generate_until", {}, ("hi", {}), 0)])
        assert exc_info.value.response.status_code == status_code
        assert mock_post.call_count == 1
        assert mock_post.call_args.kwargs["stream"] is True
        assert closed is True
        assert sync_sleeps == []


def test_duplicate_retry_after_headers_and_huge_integer_handling(monkeypatch):
    # Duplicate Retry-After headers in aiohttp CIMultiDict fall back to backoff
    async_sleeps = []

    async def fake_sleep(delay):
        async_sleeps.append(delay)

    monkeypatch.setattr("asyncio.sleep", fake_sleep)
    async_api = _make_async_api(max_retries=3)
    session_cm, _ = _patch_async_session(
        [
            _make_aiohttp_response(
                429, headers=[("Retry-After", "5"), ("Retry-After", "10")]
            ),
            _make_aiohttp_response(200, json_data=_OK_GEN_JSON),
        ]
    )
    with (
        patch("lm_eval.models.api_models.TCPConnector"),
        patch("lm_eval.models.api_models.ClientSession", return_value=session_cm),
    ):
        assert async_api.generate_until(
            [Instance("generate_until", {}, ("hi", {}), 0)]
        ) == ["ok"]
    assert async_sleeps == [1.0]

    # Huge ASCII integer Retry-After exceeds budget cleanly without overflow
    sync_sleeps = []
    monkeypatch.setattr("time.sleep", sync_sleeps.append)
    sync_api = _make_sync_api(max_retries=3)
    with (
        patch(
            "requests.post",
            return_value=_make_requests_response(
                429, headers={"Retry-After": "9" * 5000}
            ),
        ) as mock_post,
        pytest.raises(requests.HTTPError),
    ):
        sync_api.generate_until([Instance("generate_until", {}, ("hi", {}), 0)])
    assert mock_post.call_count == 1
    assert sync_sleeps == []


def test_large_max_retries_preserves_default_backoff_attempts(monkeypatch):
    # With max_retries=12 and default max_retry_wait=None, all 11 exponential
    # backoff retries (76s total) remain available, while huge Retry-After still
    # fails fast when exceeding the 76s budget.
    sleeps = []
    monkeypatch.setattr("time.sleep", sleeps.append)
    api = _make_sync_api(max_retries=12)
    assert api.max_retry_wait == 76.0

    responses = [_make_requests_response(503) for _ in range(11)] + [
        _make_requests_response(200, json_data=_OK_GEN_JSON)
    ]
    with patch("requests.post", side_effect=responses) as mock_post:
        assert api.generate_until([Instance("generate_until", {}, ("hi", {}), 0)]) == [
            "ok"
        ]
    assert mock_post.call_count == 12
    assert sleeps == [1.0, 1.0, 2.0, 4.0, 8.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]

    sleeps.clear()
    with (
        patch(
            "requests.post",
            return_value=_make_requests_response(429, headers={"Retry-After": "100"}),
        ) as mock_post,
        pytest.raises(requests.HTTPError),
    ):
        api.generate_until([Instance("generate_until", {}, ("hi", {}), 0)])
    assert mock_post.call_count == 1
    assert sleeps == []


def test_rfc850_fifty_year_boundary_uses_full_datetime(monkeypatch):
    fixed_now = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    monkeypatch.setattr("lm_eval.models.api_models._utc_now", lambda: fixed_now)

    sleeps = []
    monkeypatch.setattr("time.sleep", sleeps.append)
    api = _make_sync_api(max_retries=4)

    # > 50 years ahead (50y + 6mo and 50y + 1s) -> interpreted as 1976 (past -> 0s)
    responses = [
        _make_requests_response(
            429, headers={"Retry-After": "Sunday, 04-Jul-76 00:00:00 GMT"}
        ),
        _make_requests_response(
            503, headers={"Retry-After": "Thursday, 01-Jan-76 00:00:01 GMT"}
        ),
        _make_requests_response(200, json_data=_OK_GEN_JSON),
    ]
    with patch("requests.post", side_effect=responses):
        assert api.generate_until([Instance("generate_until", {}, ("hi", {}), 0)]) == [
            "ok"
        ]
    assert sleeps == [0.0, 0.0]

    # Exactly 50 years ahead -> stays 2076 (exceeds retry budget -> stops immediately)
    sleeps.clear()
    with (
        patch(
            "requests.post",
            return_value=_make_requests_response(
                429, headers={"Retry-After": "Thursday, 01-Jan-76 00:00:00 GMT"}
            ),
        ) as mock_post,
        pytest.raises(requests.HTTPError),
    ):
        api.generate_until([Instance("generate_until", {}, ("hi", {}), 0)])
    assert mock_post.call_count == 1
    assert sleeps == []

    # Century rollover: 2099-12-31 23:59:55 UTC + "01-Jan-00 00:00:05 GMT" -> 2100 (+10s)
    rollover_now = datetime(2099, 12, 31, 23, 59, 55, tzinfo=timezone.utc)
    monkeypatch.setattr("lm_eval.models.api_models._utc_now", lambda: rollover_now)
    sleeps.clear()
    with patch(
        "requests.post",
        side_effect=[
            _make_requests_response(
                429, headers={"Retry-After": "Friday, 01-Jan-00 00:00:05 GMT"}
            ),
            _make_requests_response(200, json_data=_OK_GEN_JSON),
        ],
    ):
        assert api.generate_until([Instance("generate_until", {}, ("hi", {}), 0)]) == [
            "ok"
        ]
    assert sleeps == [10.0]


def test_api_models_importable_without_optional_api_dependencies(monkeypatch):
    monkeypatch.setitem(sys.modules, "aiohttp", None)
    monkeypatch.setitem(sys.modules, "tenacity", None)
    spec = importlib.util.spec_from_file_location(
        "_test_api_models_no_optional", api_models_mod.__file__
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module._AIOHTTP_RESPONSE_ERROR is None
    assert asyncio.TimeoutError in module._RETRYABLE_TRANSPORT_EXCEPTIONS
