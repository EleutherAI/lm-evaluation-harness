"""Exercise SGLang generation on CPU without starting an engine."""

from unittest.mock import Mock, call

import pytest

from lm_eval.api.instance import Instance
from lm_eval.models.sglang_causallms import SGLangLM


@pytest.fixture
def lm():
    model = SGLangLM.__new__(SGLangLM)
    model.batch_size = 2
    model._max_length = 128
    model._max_gen_toks = 32
    model.add_bos_token = False
    model.think_end_token = None
    model.tokenizer = Mock(eos_token_id=0)
    model.tokenizer.decode.return_value = "</s>"
    model.tokenizer.return_value.input_ids = [[1], [2, 3]]
    model.model = Mock()
    model.cache_hook = Mock()
    return model


def test_generate_until_uses_each_requests_stops(lm):
    requests = [
        Instance("generate_until", {}, ("short", {"until": "!"}), 0),
        Instance("generate_until", {}, ("longer prompt", {"until": ["#"]}), 1),
    ]
    # The collator sends the longer prompt first. Its answer may contain "!".
    lm.model.generate.return_value = [
        {"text": "keep! this#discard"},
        {"text": "short answer!discard"},
    ]

    results = lm.generate_until(requests, disable_tqdm=True)

    assert results == ["short answer", "keep! this"]


def test_generate_until_caches_with_original_request_kwargs(lm):
    requests = [
        Instance("generate_until", {}, ("short", {"max_gen_toks": 4}), 0),
        Instance("generate_until", {}, ("longer prompt", {"max_gen_toks": 8}), 1),
    ]
    lm.model.generate.return_value = [{"text": "first"}, {"text": "second"}]

    lm.generate_until(requests, disable_tqdm=True)

    assert lm.cache_hook.add_partial.call_args_list == [
        call("generate_until", requests[1].args, "first"),
        call("generate_until", requests[0].args, "second"),
    ]
