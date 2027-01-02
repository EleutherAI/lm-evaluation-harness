import logging
from types import SimpleNamespace

import pytest

from lm_eval import utils
from lm_eval.api.model import TemplateLM


DATE_TEMPLATE = (
    "{%- set today = strftime_now('%d %B %Y') %}\n"
    "{{- 'Today Date: ' ~ today }}\n"
    "{%- for message in messages %}{{ message['content'] }}{%- endfor %}"
)
PLAIN_TEMPLATE = "{%- for message in messages %}{{ message['content'] }}{%- endfor %}"
WARNING_SNIPPET = "can insert the current date or time"


class _StubLM:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer


def _tokenizer(chat_template=None, default_chat_template=None):
    return SimpleNamespace(
        chat_template=chat_template,
        default_chat_template=default_chat_template,
    )


def _resolve(tokenizer, chat_template=True):
    return TemplateLM.chat_template(_StubLM(tokenizer), chat_template)


def _date_warnings(caplog):
    return [
        record
        for record in caplog.records
        if record.levelno == logging.WARNING and WARNING_SNIPPET in record.getMessage()
    ]


@pytest.fixture(autouse=True)
def _reset_warning_cache():
    utils.warning_once.cache_clear()
    yield
    utils.warning_once.cache_clear()


def test_warns_once_when_strftime_now_is_present(caplog):
    tokenizer = _tokenizer(chat_template=DATE_TEMPLATE)
    with caplog.at_level(logging.WARNING, logger="lm_eval.api.model"):
        for _ in range(3):
            assert _resolve(tokenizer) == DATE_TEMPLATE
    assert len(_date_warnings(caplog)) == 1


def test_does_not_warn_when_strftime_now_is_absent(caplog):
    tokenizer = _tokenizer(chat_template=PLAIN_TEMPLATE)
    with caplog.at_level(logging.WARNING, logger="lm_eval.api.model"):
        assert _resolve(tokenizer) == PLAIN_TEMPLATE
    assert _date_warnings(caplog) == []


def test_does_not_warn_when_chat_template_is_disabled(caplog):
    tokenizer = _tokenizer(chat_template=DATE_TEMPLATE)
    with caplog.at_level(logging.WARNING, logger="lm_eval.api.model"):
        assert _resolve(tokenizer, chat_template=False) is None
    assert _date_warnings(caplog) == []


def test_handles_missing_chat_template(caplog):
    tokenizer = _tokenizer(chat_template=None, default_chat_template=None)
    with caplog.at_level(logging.WARNING, logger="lm_eval.api.model"):
        assert _resolve(tokenizer) is None
    assert _date_warnings(caplog) == []


def test_handles_tokenizer_without_chat_template_attributes(caplog):
    with caplog.at_level(logging.WARNING, logger="lm_eval.api.model"):
        assert _resolve(SimpleNamespace()) is None
    assert _date_warnings(caplog) == []


def test_dict_template_warns_for_selected_default(caplog):
    tokenizer = _tokenizer(
        chat_template={"default": DATE_TEMPLATE, "tool_use": PLAIN_TEMPLATE}
    )
    with caplog.at_level(logging.WARNING, logger="lm_eval.api.model"):
        assert _resolve(tokenizer) == DATE_TEMPLATE
        assert _resolve(tokenizer, chat_template="tool_use") == PLAIN_TEMPLATE
    assert len(_date_warnings(caplog)) == 1


def test_dict_template_does_not_warn_when_selected_template_is_plain(caplog):
    tokenizer = _tokenizer(
        chat_template={"default": PLAIN_TEMPLATE, "dated": DATE_TEMPLATE}
    )
    with caplog.at_level(logging.WARNING, logger="lm_eval.api.model"):
        assert _resolve(tokenizer) == PLAIN_TEMPLATE
    assert _date_warnings(caplog) == []


def test_dict_template_warns_when_named_template_uses_strftime_now(caplog):
    tokenizer = _tokenizer(
        chat_template={"default": PLAIN_TEMPLATE, "dated": DATE_TEMPLATE}
    )
    with caplog.at_level(logging.WARNING, logger="lm_eval.api.model"):
        assert _resolve(tokenizer, chat_template="dated") == DATE_TEMPLATE
    assert len(_date_warnings(caplog)) == 1


def test_falls_back_to_default_chat_template(caplog):
    tokenizer = _tokenizer(chat_template=None, default_chat_template=DATE_TEMPLATE)
    with caplog.at_level(logging.WARNING, logger="lm_eval.api.model"):
        assert _resolve(tokenizer) == DATE_TEMPLATE
    assert len(_date_warnings(caplog)) == 1


def test_ignores_strftime_now_inside_jinja_comment(caplog):
    template = "{# strftime_now('%Y') #}" + PLAIN_TEMPLATE
    tokenizer = _tokenizer(chat_template=template)
    with caplog.at_level(logging.WARNING, logger="lm_eval.api.model"):
        assert _resolve(tokenizer) == template
    assert _date_warnings(caplog) == []
