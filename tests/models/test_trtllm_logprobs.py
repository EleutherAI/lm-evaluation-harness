"""TensorRT-LLM prompt scoring without loading an engine."""

from types import SimpleNamespace

import pytest

from lm_eval.models.trtllm_causallms import TRTLLM


def _lp(value, rank=1):
    return SimpleNamespace(logprob=value, rank=rank)


def _output(rows):
    return SimpleNamespace(outputs=[SimpleNamespace(prompt_logprobs=rows)])


@pytest.mark.parametrize("rank", [2, None])
def test_scores_next_token_even_when_outside_top_one(rank):
    # For input [1, 2, 3, 4], row 0 predicts the rest of the context,
    # rows 1 and 2 predict the continuation, and row 3 predicts a generated token.
    rows = [
        {2: _lp(-0.7)},
        {8: _lp(-0.2), 3: _lp(-3.0, rank)},
        {4: _lp(-0.4)},
        {9: _lp(-0.1)},
    ]
    score, greedy = TRTLLM._parse_logprobs([1, 2, 3, 4], _output(rows), ctxlen=2)

    assert score == pytest.approx(-3.4)
    assert not greedy


def test_repeated_tokens_use_their_own_prediction_rows():
    # A same-position lookup succeeds for every token here, but silently
    # includes the generated token and omits the first continuation token.
    rows = [{4: _lp(-1.5, 2), 5: _lp(-0.4)}, {4: _lp(-0.1)}, {4: _lp(-0.2)}]
    score, greedy = TRTLLM._parse_logprobs([4, 4, 4], _output(rows), ctxlen=1)

    assert score == pytest.approx(-1.6)
    assert not greedy


def test_single_greedy_token_leaves_engine_response_intact():
    rows = [{2: _lp(-0.2)}, {9: _lp(-0.3)}]
    expected = [row.copy() for row in rows]

    assert TRTLLM._parse_logprobs([1, 2], _output(rows), ctxlen=1) == (-0.2, True)
    assert rows == expected


@pytest.mark.parametrize(
    "rows",
    [
        None,
        [{2: _lp(-0.2)}],
        [{2: _lp(-0.2)}, None, {3: _lp(-0.1)}],
        [{2: _lp(-0.2)}, {9: _lp(-0.3)}, {3: _lp(-0.1)}],
    ],
    ids=["absent", "short", "missing-row", "missing-target"],
)
def test_incomplete_prompt_logprobs_fail_instead_of_scoring_a_suffix(rows):
    with pytest.raises(RuntimeError, match="prompt_logprobs"):
        TRTLLM._parse_logprobs([1, 2, 3], _output(rows), ctxlen=1)


def test_no_context_cannot_use_the_generation_row_as_a_prefix():
    with pytest.raises(ValueError, match="context"):
        TRTLLM._parse_logprobs(
            [1, 2], _output([{2: _lp(-0.1)}, {1: _lp(-0.2)}]), ctxlen=0
        )
