import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from lm_eval.api.instance import Instance
from lm_eval.models.api_models import create_image_prompt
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


_STOP_TEST_UNTIL = ["\nclass", "\ndef", "\n#", "\nif", "\nprint"]
_STOP_TEST_CONTENT = "    return a + b\nprint(add(1, 2))\n"


def _chat_stop_request():
    from lm_eval.models.api_models import JsonChatStr

    return Instance(
        request_type="generate_until",
        doc={},
        arguments=(
            JsonChatStr(json.dumps([{"role": "user", "content": "def add(a, b):"}])),
            {"until": list(_STOP_TEST_UNTIL), "do_sample": False},
        ),
        idx=0,
    )


@pytest.mark.parametrize(
    "model_cls, model_name",
    [
        ("LocalChatCompletion", "test-model"),  # payload keeps only 4 stops
        ("OpenAIChatCompletion", "o3-mini"),  # payload drops `stop` entirely
    ],
)
def test_chat_generate_until_applies_every_stop_sequence(
    monkeypatch, model_cls, model_name
):
    import lm_eval.models.openai_completions as oc

    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    model = getattr(oc, model_cls)(
        base_url="http://test-url.com/v1/chat/completions", model=model_name
    )
    with patch("requests.post") as mock_post:
        mock_response = MagicMock(ok=True)
        mock_response.json.return_value = {
            "choices": [{"index": 0, "message": {"content": _STOP_TEST_CONTENT}}]
        }
        mock_post.return_value = mock_response
        out = model.generate_until([_chat_stop_request()])

    sent_stop = mock_post.call_args.kwargs["json"].get("stop")
    assert sent_stop is None or "\nprint" not in sent_stop
    assert out == ["    return a + b"]


def test_chat_generate_until_applies_every_stop_sequence_concurrent():
    from lm_eval.models.openai_completions import LocalChatCompletion

    model = LocalChatCompletion(
        base_url="http://test-url.com/v1/chat/completions",
        model="test-model",
        num_concurrent=2,
    )
    with patch("lm_eval.models.api_models.ClientSession", autospec=True) as session:
        mock_session_instance = AsyncMock()
        mock_post_response = AsyncMock()
        mock_post_response.ok = True
        mock_post_response.json = AsyncMock(
            return_value={
                "choices": [{"index": 0, "message": {"content": _STOP_TEST_CONTENT}}]
            }
        )
        mock_post_response.raise_for_status = lambda: None
        mock_session_instance.post = lambda *args, **kwargs: DummyAsyncContextManager(
            mock_post_response
        )
        session.return_value.__aenter__.return_value = mock_session_instance
        out = model.generate_until([_chat_stop_request()])

    assert out == ["    return a + b"]


@pytest.mark.parametrize(
    "model_cls, model_name",
    [
        ("LocalChatCompletion", "test-model"),
        ("OpenAIChatCompletion", "o3-mini"),
    ],
)
def test_chat_generate_until_applies_eos_string(monkeypatch, model_cls, model_name):
    import lm_eval.models.openai_completions as oc

    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    model = getattr(oc, model_cls)(
        base_url="http://test-url.com/v1/chat/completions",
        model=model_name,
        eos_string="<PROBE_EOS>",
    )
    with patch("requests.post") as mock_post:
        mock_response = MagicMock(ok=True)
        mock_response.json.return_value = {
            "choices": [{"index": 0, "message": {"content": "42<PROBE_EOS> debug 7"}}]
        }
        mock_post.return_value = mock_response
        out = model.generate_until([_chat_stop_request()])

    assert out == ["42"]


@pytest.mark.parametrize(
    "content",
    ["reason</think>\n\n42", "reason</think>42\n\nnext"],
)
def test_chat_generate_until_matches_local_backends_after_think_end_token(content):
    # vLLM, HF and SGLang strip the thinking block (and the whitespace after it)
    # before applying the task's stops; the API path must give the same text.
    from lm_eval.models.openai_completions import LocalChatCompletion
    from lm_eval.models.utils import postprocess_generated_text

    until = ["\nclass", "\ndef", "\n#", "\nif", "\n\n"]  # "\n\n" is not sent
    think_end = "</think>"
    model = LocalChatCompletion(
        base_url="http://test-url.com/v1/chat/completions",
        model="test-model",
        think_end_token=think_end,
    )
    request = _chat_stop_request()
    request.arguments[1]["until"] = list(until)
    with patch("requests.post") as mock_post:
        mock_response = MagicMock(ok=True)
        mock_response.json.return_value = {
            "choices": [{"index": 0, "message": {"content": content}}]
        }
        mock_post.return_value = mock_response
        out = model.generate_until([request])

    assert "\n\n" not in mock_post.call_args.kwargs["json"]["stop"]
    assert out == [postprocess_generated_text(content, until, think_end)] == ["42"]


def _stop_applying_server(raw):
    """Mock chat server that cuts `raw` at the first forwarded stop sequence."""

    def post(*args, **kwargs):
        text = raw
        for stop in kwargs["json"].get("stop") or []:
            text = text.split(stop)[0]
        response = MagicMock(ok=True)
        response.json.return_value = {
            "choices": [{"index": 0, "message": {"content": text}}]
        }
        return response

    return post


_THINK_END = "</think>"
_THINK_STOP_RAW = [
    "reason\n\nmore reasoning</think>42\n\nnext",
    "reason</think>\n\n42",
    "reason</think>42\n\nnext",
]


@pytest.mark.parametrize("raw", _THINK_STOP_RAW)
@pytest.mark.parametrize("position", ["first", "fifth"])
@pytest.mark.parametrize(
    "model_cls, model_name",
    [
        ("LocalChatCompletion", "test-model"),
        ("OpenAIChatCompletion", "gpt-4o-mini"),
        ("OpenAIChatCompletion", "o3-mini"),
    ],
)
def test_chat_think_end_token_does_not_forward_task_stops(
    monkeypatch, model_cls, model_name, position, raw
):
    # With think_end_token set, a server-side stop would cut inside the
    # reasoning. Only EOS is forwarded (as in vLLM) and the task stops are
    # applied after the thinking block is removed, wherever "\n\n" sits.
    import lm_eval.models.openai_completions as oc
    from lm_eval.models.utils import postprocess_generated_text

    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    others = ["\nclass", "\ndef", "\n#", "\nif"]
    until = ["\n\n", *others] if position == "first" else [*others, "\n\n"]
    think_end = "</think>"
    model = getattr(oc, model_cls)(
        base_url="http://test-url.com/v1/chat/completions",
        model=model_name,
        think_end_token=think_end,
        eos_string="<PROBE_EOS>",
    )
    request = _chat_stop_request()
    request.arguments[1]["until"] = list(until)
    with patch("requests.post", side_effect=_stop_applying_server(raw)) as post:
        out = model.generate_until([request])

    sent_stop = post.call_args.kwargs["json"].get("stop")
    assert sent_stop is None or sent_stop == ["<PROBE_EOS>"]
    assert out == [postprocess_generated_text(raw, until, think_end)] == ["42"]


def test_chat_think_end_token_does_not_forward_task_stops_concurrent():
    from lm_eval.models.openai_completions import LocalChatCompletion

    raw = _THINK_STOP_RAW[0]
    model = LocalChatCompletion(
        base_url="http://test-url.com/v1/chat/completions",
        model="test-model",
        think_end_token=_THINK_END,
        num_concurrent=2,
    )
    request = _chat_stop_request()
    request.arguments[1]["until"] = ["\n\n", "\nclass", "\ndef", "\n#", "\nif"]
    sent = {}

    def post(*args, **kwargs):
        sent["stop"] = kwargs["json"].get("stop")
        text = raw
        for stop in sent["stop"] or []:
            text = text.split(stop)[0]
        response = AsyncMock(ok=True)
        response.json = AsyncMock(
            return_value={"choices": [{"index": 0, "message": {"content": text}}]}
        )
        response.raise_for_status = lambda: None
        return DummyAsyncContextManager(response)

    with patch("lm_eval.models.api_models.ClientSession", autospec=True) as session:
        mock_session_instance = AsyncMock()
        mock_session_instance.post = post
        session.return_value.__aenter__.return_value = mock_session_instance
        out = model.generate_until([request])

    assert sent["stop"] == []
    assert out == ["42"]


def test_chat_without_think_end_token_still_forwards_task_stops():
    from lm_eval.models.openai_completions import LocalChatCompletion

    model = LocalChatCompletion(
        base_url="http://test-url.com/v1/chat/completions", model="test-model"
    )
    request = _chat_stop_request()
    request.arguments[1]["until"] = ["\n\n", "\nclass", "\ndef", "\n#", "\nif"]
    with patch(
        "requests.post", side_effect=_stop_applying_server("42\n\nnext")
    ) as post:
        out = model.generate_until([request])

    assert post.call_args.kwargs["json"]["stop"] == ["\n\n", "\nclass", "\ndef", "\n#"]
    assert out == ["42"]


def test_chat_think_end_token_concurrent_forwards_configured_eos():
    # The async path must build the same EOS-only stop list as the
    # sequential one, so the configured EOS reaches the server at any
    # concurrency.
    from lm_eval.models.openai_completions import LocalChatCompletion

    model = LocalChatCompletion(
        base_url="http://test-url.com/v1/chat/completions",
        model="test-model",
        think_end_token=_THINK_END,
        eos_string="<PROBE_EOS>",
        num_concurrent=3,
    )
    request = _chat_stop_request()
    request.arguments[1]["until"] = ["<UNUSED>"]
    sent = {}

    def post(*args, **kwargs):
        sent["stop"] = kwargs["json"].get("stop")
        response = AsyncMock(ok=True)
        response.json = AsyncMock(
            return_value={
                "choices": [{"index": 0, "message": {"content": "r</think>42"}}]
            }
        )
        response.raise_for_status = lambda: None
        return DummyAsyncContextManager(response)

    with patch("lm_eval.models.api_models.ClientSession", autospec=True) as session:
        mock_session_instance = AsyncMock()
        mock_session_instance.post = post
        session.return_value.__aenter__.return_value = mock_session_instance
        out = model.generate_until([request])

    assert sent["stop"] == ["<PROBE_EOS>"]
    assert out == ["42"]
