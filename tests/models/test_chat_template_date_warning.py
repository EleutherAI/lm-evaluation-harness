import logging
from unittest.mock import MagicMock

from lm_eval.api.model import TemplateLM
from lm_eval.models.huggingface import HFLM


class DummyTemplateLM(TemplateLM):
    def __init__(self, chat_template_str, chat_template_args=None):
        super().__init__()
        self.tokenizer = MagicMock()
        self.tokenizer.chat_template = chat_template_str
        self.tokenizer.default_chat_template = None
        self.chat_template_args = chat_template_args or {}

    @property
    def eot_token_id(self) -> int:
        return 0

    def tok_encode(self, string: str, add_special_tokens: bool | None = None, **kwargs):
        return [0]

    def _loglikelihood_tokens(self, requests, **kwargs):
        return [(0.0, True)]

    def generate_until(self, requests, disable_tqdm: bool = False):
        return [""]

    def loglikelihood_rolling(self, requests, disable_tqdm: bool = False):
        return [(0.0, True)]


def test_strftime_warning_emitted_when_unpinned(caplog):
    template = "{{- strftime_now('%Y-%m-%d') -}}\n{{ messages[0]['content'] }}"
    lm = DummyTemplateLM(template)

    with caplog.at_level(logging.WARNING):
        res = lm.chat_template(True)

    assert res == template
    assert any("The selected chat template can insert the current date or time ('strftime_now')" in r.message for r in caplog.records)


def test_strftime_warning_emitted_only_once(caplog):
    template = "{{- strftime_now('%Y-%m-%d') -}}\n{{ messages[0]['content'] }}"
    lm = DummyTemplateLM(template)

    with caplog.at_level(logging.WARNING):
        lm.chat_template(True)
        lm.chat_template(True)

    matches = [r for r in caplog.records if "The selected chat template can insert the current date or time ('strftime_now')" in r.message]
    assert len(matches) == 1


def test_strftime_warning_suppressed_when_template_references_date_string(caplog):
    # Llama 3.1 style: template reads date_string override if provided
    template = "{%- set date_string = date_string if date_string is defined else strftime_now('%Y-%m-%d') -%}\n{{ messages[0]['content'] }}"
    lm = DummyTemplateLM(template, chat_template_args={"date_string": "2026-01-01"})

    with caplog.at_level(logging.WARNING):
        res = lm.chat_template(True)

    assert res == template
    assert not any("The selected chat template can insert the current date or time ('strftime_now')" in r.message for r in caplog.records)


def test_strftime_warning_emitted_when_template_ignores_date_arg(caplog):
    # SmolLM3 style: template always calls strftime_now and ignores date_string/today
    template = "{{- strftime_now('%Y-%m-%d') -}}\n{{ messages[0]['content'] }}"
    lm = DummyTemplateLM(template, chat_template_args={"date_string": "2026-01-01", "today": "2026-01-01"})

    with caplog.at_level(logging.WARNING):
        res = lm.chat_template(True)

    assert res == template
    assert any("The selected chat template can insert the current date or time ('strftime_now')" in r.message for r in caplog.records)


def test_strftime_warning_not_emitted_without_strftime(caplog):
    template = "{{ messages[0]['content'] }}"
    lm = DummyTemplateLM(template)

    with caplog.at_level(logging.WARNING):
        res = lm.chat_template(True)

    assert res == template
    assert not any("The selected chat template can insert the current date or time ('strftime_now')" in r.message for r in caplog.records)


def test_hflm_apply_chat_template_checks_strftime(caplog):
    template = "{{- strftime_now('%Y-%m-%d') -}}\n{{ messages[0]['content'] }}"
    lm = HFLM.__new__(HFLM)
    TemplateLM.__init__(lm)
    lm.tokenizer = MagicMock()
    lm.tokenizer.chat_template = template
    lm.tokenizer.default_chat_template = None
    lm.chat_template_args = {}
    lm.image_token = None
    lm.tokenizer.apply_chat_template.return_value = "rendered prompt"

    with caplog.at_level(logging.WARNING):
        out = lm.apply_chat_template([{"role": "user", "content": "hi"}])

    assert out == "rendered prompt"
    assert any("The selected chat template can insert the current date or time ('strftime_now')" in r.message for r in caplog.records)
