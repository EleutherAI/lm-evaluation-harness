"""Offline tests for context and continuation boundaries in TemplateLM."""

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from lm_eval.api.model import TemplateLM


# The joint token 者が absorbs the first character of the continuation.
BOS, USER, WIN, PERSON, PERSON_GA, GA, WON, SPACE = range(8)
PIECES = ("", "", "勝", "者", "者が", "が", "勝った", " ")


def decode(tokens):
    return "".join(PIECES[t] for t in tokens)


@pytest.fixture
def model(monkeypatch):
    # A fresh logger gives warning_once a separate cache key for each test.
    logger = Mock()
    monkeypatch.setattr("lm_eval.api.model.eval_logger", logger)
    return SimpleNamespace(
        backend="causal",
        prefix_token_id=BOS,
        tok_encode=Mock(),
        tok_decode=Mock(side_effect=decode),
        logger=logger,
    )


@pytest.mark.parametrize(
    "context, prefix",
    [("勝者", [BOS]), ("<s>勝者", [BOS]), ("<|user|>勝者", [BOS, USER])],
)
def test_preserves_particle_across_token_boundary(model, context, prefix):
    joint = [*prefix, WIN, PERSON_GA, WON]
    context_ids = [*prefix, WIN, PERSON]
    model.tok_encode.side_effect = [joint, context_ids, [GA, WON]]

    assert TemplateLM._encode_pair(model, context, "が勝った") == (
        context_ids,
        [GA, WON],
    )
    assert model.tok_encode.call_args_list == [
        call(context + "が勝った"),
        call(context),
        call("が勝った", add_special_tokens=False),
    ]
    model.logger.warning.assert_not_called()


@pytest.mark.parametrize(
    "separate",
    [[SPACE, GA, WON], [BOS, GA, WON], [WON], []],
    ids=["extra-space", "hidden-bos", "missing-particle", "empty"],
)
def test_unverified_fallback_keeps_original_split(model, separate):
    context = [BOS, WIN, PERSON]
    joint = [BOS, WIN, PERSON_GA, WON]
    model.tok_encode.side_effect = [joint, context, separate] * 2
    for _ in range(2):
        assert TemplateLM._encode_pair(model, "勝者", "が勝った") == (context, [WON])
    model.logger.warning.assert_called_once()
    assert "勝者" not in str(model.logger.warning.call_args)


@pytest.mark.parametrize("stub", [True, False])
def test_missing_or_stub_decoder_keeps_original_split(model, stub):
    context = [BOS, WIN, PERSON]
    model.tok_encode.side_effect = [[BOS, WIN, PERSON_GA, WON], context, [GA, WON]]
    if stub:
        model.tok_decode = Mock(return_value=None)
    else:
        del model.tok_decode

    assert TemplateLM._encode_pair(model, "勝者", "が勝った") == (context, [WON])
    model.logger.warning.assert_called_once()


def test_stable_prefix_needs_no_extra_work(model):
    context = [BOS, WIN, PERSON]
    model.tok_encode.side_effect = [[*context, SPACE, GA, WON], context]

    assert TemplateLM._encode_pair(model, "勝者 ", "が勝った") == (
        context,
        [SPACE, GA, WON],
    )
    assert model.tok_encode.call_args_list == [call("勝者 が勝った"), call("勝者")]
    model.tok_decode.assert_not_called()
    model.logger.warning.assert_not_called()


def test_seq2seq_encodes_parts_separately(model):
    model.backend = "seq2seq"
    context = [BOS, WIN, PERSON]
    model.tok_encode.side_effect = [context, [GA, WON]]

    assert TemplateLM._encode_pair(model, "勝者", "が勝った") == (context, [GA, WON])
    assert model.tok_encode.call_args_list == [
        call("勝者"),
        call("が勝った", add_special_tokens=False),
    ]
    model.tok_decode.assert_not_called()
