import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from PIL import Image

from lm_eval.api.instance import Instance
from lm_eval.models.api_models import JsonChatStr
from lm_eval.models.openai_completions import (
    LocalChatCompletion,
    LocalCompletionsAPI,
    OpenAIChatCompletion,
)


def _dummy_image(color: tuple[int, int, int] = (255, 0, 0)) -> Image.Image:
    return Image.new("RGB", (2, 2), color)


def _mock_chat_response(text: str = "answer") -> MagicMock:
    resp = MagicMock()
    resp.json.return_value = {
        "choices": [{"index": 0, "message": {"content": text}}],
    }
    return resp


def _make_chat_model(model_cls, **kwargs):
    kwargs.setdefault("base_url", "http://localhost:8000/v1/chat/completions")
    return model_cls(model="test-model", **kwargs)


@pytest.mark.parametrize(
    "model_cls",
    [
        pytest.param(LocalChatCompletion, id="local-chat-completions"),
        pytest.param(OpenAIChatCompletion, id="openai-chat-completions"),
    ],
)
@pytest.mark.parametrize("num_concurrent", [1, 2], ids=["sync", "async"])
def test_multimodal_without_chat_template_raises_clear_type_error(
    model_cls, num_concurrent
):
    model = _make_chat_model(model_cls, num_concurrent=num_concurrent)
    request = Instance(
        request_type="generate_until",
        doc={},
        arguments=(
            "What is in this image?",
            {"until": ["\n"]},
            {"visual": [_dummy_image()]},
        ),
        idx=0,
    )

    with patch("requests.post") as mock_post:
        with pytest.raises(TypeError, match="--apply_chat_template"):
            model.generate_until([request], disable_tqdm=True)
        mock_post.assert_not_called()


def test_multimodal_with_chat_template_embeds_images_and_respects_max_images():
    model = _make_chat_model(LocalChatCompletion, max_images=1)
    chat_prompt = model.apply_chat_template(
        [{"role": "user", "content": "Describe this café photo"}]
    )
    request = Instance(
        request_type="generate_until",
        doc={},
        arguments=(
            chat_prompt,
            {"until": ["\n"]},
            {"visual": [_dummy_image((255, 0, 0)), _dummy_image((0, 0, 255))]},
        ),
        idx=0,
    )

    with patch(
        "requests.post", return_value=_mock_chat_response("A café")
    ) as mock_post:
        outputs = model.generate_until([request], disable_tqdm=True)

    assert outputs == ["A café"]
    mock_post.assert_called_once()
    sent_messages = mock_post.call_args.kwargs["json"]["messages"]
    assert len(sent_messages) == 1
    content = sent_messages[0]["content"]
    assert isinstance(content, list)
    assert len(content) == 2  # 1 image (capped by max_images=1) + 1 text part
    assert content[0]["type"] == "image_url"
    assert content[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert content[1] == {"type": "text", "text": "Describe this café photo"}


@pytest.mark.parametrize(
    "bad_prompt",
    [
        pytest.param(JsonChatStr("not valid json"), id="invalid-json"),
        pytest.param(JsonChatStr("[]"), id="empty-list"),
        pytest.param(JsonChatStr('"just a string"'), id="json-string"),
        pytest.param(JsonChatStr('["not a dict"]'), id="non-dict-message"),
        pytest.param(JsonChatStr('[{"role": "user"}]'), id="missing-content"),
    ],
)
def test_multimodal_invalid_json_chat_str_raises_value_error(bad_prompt):
    model = _make_chat_model(LocalChatCompletion)
    request = Instance(
        request_type="generate_until",
        doc={},
        arguments=(bad_prompt, {}, {"visual": [_dummy_image()]}),
        idx=0,
    )

    with patch("requests.post") as mock_post:
        with pytest.raises(ValueError, match="chat"):
            model.generate_until([request], disable_tqdm=True)
        mock_post.assert_not_called()


def test_multimodal_non_visual_auxiliary_args_raises_not_implemented_error():
    model = _make_chat_model(LocalChatCompletion)
    chat_prompt = model.apply_chat_template(
        [{"role": "user", "content": "Transcribe this clip"}]
    )
    request = Instance(
        request_type="generate_until",
        doc={},
        arguments=(chat_prompt, {}, {"audio": [b"pcm-bytes"]}),
        idx=0,
    )

    with patch("requests.post") as mock_post:
        with pytest.raises(NotImplementedError, match="visual"):
            model.generate_until([request], disable_tqdm=True)
        mock_post.assert_not_called()


@pytest.mark.parametrize(
    "multimodal_first",
    [
        pytest.param(False, id="text-then-multimodal"),
        pytest.param(True, id="multimodal-then-text"),
    ],
)
def test_mixed_text_and_multimodal_requests_preserve_images_in_both_orders(
    multimodal_first,
):
    model = _make_chat_model(LocalChatCompletion, max_images=2)
    text_prompt = model.apply_chat_template(
        [{"role": "user", "content": "What is 2 + 2?"}]
    )
    mm_prompt = model.apply_chat_template(
        [{"role": "user", "content": "What color is the square?"}]
    )
    text_req = Instance(
        request_type="generate_until",
        doc={},
        arguments=(text_prompt, {"until": ["\n"]}),
        idx=0,
    )
    mm_req = Instance(
        request_type="generate_until",
        doc={},
        arguments=(
            mm_prompt,
            {"until": ["\n"]},
            {"visual": [_dummy_image((0, 255, 0))]},
        ),
        idx=1,
    )
    reqs = [mm_req, text_req] if multimodal_first else [text_req, mm_req]

    seen_payloads = []

    def fake_post(*args, **kwargs):
        msgs = kwargs["json"]["messages"]
        seen_payloads.append(msgs)
        content = msgs[-1]["content"]
        if isinstance(content, list):
            return _mock_chat_response("green")
        return _mock_chat_response("4")

    with patch("requests.post", side_effect=fake_post):
        outputs = model.generate_until(reqs, disable_tqdm=True)

    expected_outputs = ["green", "4"] if multimodal_first else ["4", "green"]
    assert outputs == expected_outputs
    assert len(seen_payloads) == 2
    mm_payloads = [p for p in seen_payloads if isinstance(p[-1]["content"], list)]
    text_payloads = [p for p in seen_payloads if isinstance(p[-1]["content"], str)]
    assert len(mm_payloads) == 1
    assert len(text_payloads) == 1
    assert mm_payloads[0][-1]["content"][0]["type"] == "image_url"
    assert mm_payloads[0][-1]["content"][1] == {
        "type": "text",
        "text": "What color is the square?",
    }
    assert text_payloads[0][-1]["content"] == "What is 2 + 2?"


def test_multimodal_with_tokenizer_still_raises_assertion_error():
    model = LocalCompletionsAPI(
        base_url="http://localhost:8000/v1/completions",
        tokenizer_backend=None,
        model="test-model",
    )
    model.tokenizer = object()
    text_req = Instance(
        request_type="generate_until",
        doc={},
        arguments=("plain text", {}),
        idx=0,
    )
    mm_req = Instance(
        request_type="generate_until",
        doc={},
        arguments=(
            JsonChatStr(json.dumps([{"role": "user", "content": "describe"}])),
            {},
            {"visual": [_dummy_image()]},
        ),
        idx=1,
    )

    with patch("requests.post") as mock_post:
        with pytest.raises(
            AssertionError, match="tokenizer is not supported for multimodal requests"
        ):
            model.generate_until([text_req, mm_req], disable_tqdm=True)
        mock_post.assert_not_called()


def test_text_only_generate_until_unchanged():
    model = LocalCompletionsAPI(
        base_url="http://localhost:8000/v1/completions",
        tokenizer_backend=None,
        model="test-model",
    )
    request = Instance(
        request_type="generate_until",
        doc={},
        arguments=("Complete this:", {"until": ["\n"]}),
        idx=0,
    )
    resp = MagicMock()
    resp.json.return_value = {"choices": [{"index": 0, "text": " done"}]}

    with patch("requests.post", return_value=resp) as mock_post:
        outputs = model.generate_until([request], disable_tqdm=True)

    assert outputs == [" done"]
    assert mock_post.call_args.kwargs["json"]["prompt"] == "Complete this:"


def test_multimodal_with_chat_template_async_embeds_images():
    class _DummyAsyncCtx:
        def __init__(self, result):
            self.result = result

        async def __aenter__(self):
            return self.result

        async def __aexit__(self, exc_type, exc, tb):
            return False

    model = _make_chat_model(LocalChatCompletion, num_concurrent=2, max_images=1)
    chat_prompt = model.apply_chat_template(
        [{"role": "user", "content": "Describe asynchronously"}]
    )
    request = Instance(
        request_type="generate_until",
        doc={},
        arguments=(
            chat_prompt,
            {"until": ["\n"]},
            {"visual": [_dummy_image((10, 20, 30)), _dummy_image((40, 50, 60))]},
        ),
        idx=0,
    )

    captured_payloads = []
    mock_post_response = AsyncMock()
    mock_post_response.status = 200
    mock_post_response.ok = True
    mock_post_response.json = AsyncMock(
        return_value={"choices": [{"index": 0, "message": {"content": "async ok"}}]}
    )
    mock_post_response.raise_for_status = lambda: None

    def fake_session_post(*args, **kwargs):
        captured_payloads.append(kwargs["json"])
        return _DummyAsyncCtx(mock_post_response)

    mock_session = AsyncMock()
    mock_session.post = fake_session_post

    with patch("lm_eval.models.api_models.ClientSession", autospec=True) as mock_cs:
        mock_cs.return_value.__aenter__.return_value = mock_session
        outputs = model.generate_until([request], disable_tqdm=True)

    assert outputs == ["async ok"]
    assert len(captured_payloads) == 1
    content = captured_payloads[0]["messages"][0]["content"]
    assert len(content) == 2
    assert content[0]["type"] == "image_url"
    assert content[1] == {"type": "text", "text": "Describe asynchronously"}
