from unittest.mock import Mock, PropertyMock

import pytest

from lm_eval.models.hf_vlms import HFMultimodalLM


@pytest.mark.parametrize("already_applied", [False, True])
def test_failed_chat_render_preserves_chat_state(already_applied):
    lm = HFMultimodalLM.__new__(HFMultimodalLM)
    lm.processor = Mock()
    lm.interleave = True
    lm.max_images = 1
    lm.chat_applied = already_applied
    lm.processor.apply_chat_template.side_effect = [
        ValueError("render failed"),
        "rendered",
    ]

    with pytest.raises(ValueError, match="render failed"):
        lm.apply_chat_template([{"role": "user", "content": "<image>"}])
    assert lm.chat_applied is already_applied

    result = lm.apply_chat_template([{"role": "user", "content": "<image>"}])
    assert result == "rendered"
    assert lm.chat_applied is True


def test_missing_chat_template_restores_tokenizer():
    lm = HFMultimodalLM.__new__(HFMultimodalLM)
    tokenizer = object()
    lm.tokenizer = tokenizer
    lm.processor = Mock(chat_template={"known": "template"})

    with pytest.raises(ValueError, match="missing"):
        lm.chat_template("missing")
    assert lm.tokenizer is tokenizer
    assert lm.chat_template("known") == "template"
    assert lm.tokenizer is tokenizer


def test_chat_template_restores_tokenizer_on_processor_error():
    lm = HFMultimodalLM.__new__(HFMultimodalLM)
    tokenizer = object()
    lm.tokenizer = tokenizer
    lm.processor = Mock()
    error = RuntimeError("template lookup failed")
    type(lm.processor).chat_template = PropertyMock(side_effect=error)

    with pytest.raises(RuntimeError) as exc_info:
        lm.chat_template(True)
    assert exc_info.value is error
    assert lm.tokenizer is tokenizer
