import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lm_eval.api.instance import Instance
from lm_eval.api.model import CachingLM
from lm_eval.models.ibm_watsonx_ai import WatsonxLLM


def test_generate_until_reuses_partial_results_after_failure(tmp_path, monkeypatch):
    sdk_model = Mock()
    monkeypatch.setitem(
        sys.modules,
        "ibm_watsonx_ai",
        SimpleNamespace(APIClient=Mock(), Credentials=Mock()),
    )
    monkeypatch.setitem(
        sys.modules,
        "ibm_watsonx_ai.foundation_models",
        SimpleNamespace(ModelInference=Mock(return_value=sdk_model)),
    )
    generation_params = {"max_new_tokens": 16}
    model = WatsonxLLM(
        watsonx_credentials={}, model_id="test-model", generate_params=generation_params
    )
    messages = [{"role": "user", "content": "Chat prompt"}]
    chat = model.apply_chat_template(messages)
    requests = [
        Instance("generate_until", {}, (chat, {"until": ["END"]}), 0),
        Instance("generate_until", {}, ("Plain text prompt", {}), 1),
    ]
    sdk_model.chat.return_value = {"choices": [{"message": {"content": "Chat reply"}}]}
    sdk_model.generate_text.side_effect = [
        RuntimeError("temporary API failure"),
        "Plain reply",
    ]

    cache_path = str(tmp_path / "responses.db")
    cached_model = CachingLM(model, cache_path)
    with (
        cached_model.dbdict,
        pytest.raises(RuntimeError, match="temporary API failure"),
    ):
        cached_model.generate_until(requests)

    # Reopen the cache as a resumed evaluation would.
    cached_model = CachingLM(model, cache_path)
    with cached_model.dbdict:
        assert cached_model.generate_until(requests) == ["Chat reply", "Plain reply"]

    sdk_model.chat.assert_called_once_with(messages, generation_params)
    assert sdk_model.generate_text.call_count == 2
    sdk_model.generate_text.assert_called_with("Plain text prompt", generation_params)
