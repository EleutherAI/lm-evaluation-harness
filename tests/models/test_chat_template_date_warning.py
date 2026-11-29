from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast
from transformers.utils import chat_template_utils

from lm_eval.models.huggingface import HFLM


CLOCK_TEMPLATE = "{{ strftime_now('%Y-%m-%d') }}"
MESSAGES = [{"role": "user", "content": "Hello"}]
WARNING = "The selected chat template contains a call to strftime_now()"


@pytest.fixture(autouse=True)
def fixed_clock(monkeypatch):
    monkeypatch.setattr(
        chat_template_utils,
        "datetime",
        SimpleNamespace(now=lambda: datetime(2026, 1, 2, tzinfo=timezone.utc)),
    )


def make_model(template, **template_args):
    model = HFLM.__new__(HFLM)
    model.tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0})),
        chat_template=template,
    )
    model.chat_template_args = template_args
    return model


@pytest.mark.parametrize(
    "template,template_args,expected,should_warn",
    [
        ("plain", {}, "plain", False),
        ("{# strftime_now('%Y') #}plain", {}, "plain", False),
        ('{{ "strftime_now()" }}', {}, "strftime_now()", False),
        (
            "{% generation %}" + CLOCK_TEMPLATE + "{% endgeneration %}",
            {},
            "2026-01-02",
            True,
        ),
        (CLOCK_TEMPLATE, {"date_string": "2025-01-01"}, "2026-01-02", True),
        (
            "{% if date_string is defined %}{{ date_string }}{% else %}"
            + CLOCK_TEMPLATE
            + "{% endif %}",
            {"date_string": "2025-01-01"},
            "2025-01-01",
            True,
        ),
    ],
    ids=["plain", "comment", "literal", "clock", "unused-date-argument", "pinned-date"],
)
def test_strftime_warning(template, template_args, expected, should_warn, caplog):
    model = make_model(template, **template_args)

    assert model.apply_chat_template(MESSAGES) == expected
    assert model.apply_chat_template(MESSAGES) == expected
    assert sum(WARNING in record.message for record in caplog.records) == int(
        should_warn
    )


def test_explicit_template_overrides_the_default(caplog):
    model = make_model(
        {"default": CLOCK_TEMPLATE, "fixed": "fixed prompt"}, chat_template="fixed"
    )

    assert model.chat_template(True) == CLOCK_TEMPLATE
    assert model.apply_chat_template(MESSAGES) == "fixed prompt"
    assert WARNING not in caplog.text


def test_explicit_template_renders_without_a_default(caplog):
    model = make_model(
        {"clock": CLOCK_TEMPLATE, "fixed": "fixed prompt"}, chat_template="fixed"
    )

    assert model.apply_chat_template(MESSAGES) == "fixed prompt"
    assert WARNING not in caplog.text


def test_tools_select_the_tool_template(caplog):
    model = make_model({"default": "plain", "tool_use": CLOCK_TEMPLATE}, tools=[])

    assert model.chat_template(True) == "plain"
    assert model.apply_chat_template(MESSAGES) == "2026-01-02"
    assert WARNING in caplog.text


def test_template_inspection_failure_keeps_the_rendered_prompt(caplog):
    model = HFLM.__new__(HFLM)
    model.chat_template_args = {}
    model.tokenizer = Mock()
    model.tokenizer.apply_chat_template.return_value = "rendered prompt"
    model.tokenizer.get_chat_template.side_effect = RuntimeError(
        "Unsupported tokenizer"
    )

    assert model.apply_chat_template(MESSAGES) == "rendered prompt"
    assert WARNING not in caplog.text
