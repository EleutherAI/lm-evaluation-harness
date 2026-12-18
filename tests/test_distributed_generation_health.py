"""Distributed integration for generation-health reporting (see #3400).

The unit tests cover `merge` in isolation. This exercises the real path in
`evaluator.evaluate`: computed on every rank, gathered unconditionally,
reduced, and reported once.

The case that matters is a healthy rank 0 beside a blank rank 1. The previous
version of this feature guarded the warning to rank 0 and would have said
nothing at all here, while half the task produced no output.
"""

import copy
import logging

import pytest

from lm_eval import evaluator, tasks
from lm_eval.evaluator_utils import GenerationHealth
from lm_eval.models.dummy import DummyLM


class _FakeTensor:
    """Just enough of a tensor for the evaluator's padding arithmetic.

    `evaluate` does `lm.all_gather(n).cpu().detach().numpy().tolist()`, and
    the base no-op returns the integer unchanged, which `max()` cannot
    iterate. Equal counts on both ranks means no padding, which keeps this
    test about the health gather rather than about padding.
    """

    def __init__(self, values: list[int]) -> None:
        self._values = values

    def cpu(self) -> "_FakeTensor":
        return self

    def detach(self) -> "_FakeTensor":
        return self

    def numpy(self) -> "_FakeTensor":
        return self

    def tolist(self) -> list[int]:
        return self._values


class _TwoRankLM(DummyLM):
    """Rank 0 of a two-rank world, with the other rank's shard supplied.

    `gather_object` is the only place the other rank is visible, which is
    exactly the seam the feature has to use.
    """

    def __init__(self, text: str, other_shard: dict) -> None:
        super().__init__()
        self._rank = 0
        self._world_size = 2
        self._text = text
        self._other_shard = other_shard
        self.gather_calls = 0

    def generate_until(self, requests, disable_tqdm: bool = False):
        return [self._text] * len(requests)

    def all_gather(self, tensor):
        count = int(tensor)
        return _FakeTensor([count, count])

    def gather_object(self, obj, dst=0):
        self.gather_calls += 1
        values = list(obj.values()) if isinstance(obj, dict) else []
        # Duck-typed rather than isinstance: a class identity can be
        # duplicated by a module reload elsewhere in the suite, and this
        # stub silently returning the wrong shard would make a different
        # test measure something other than what it claims.
        if any(v is None or hasattr(v, "blank_documents") for v in values):
            return [obj, self._other_shard]
        # Any other gather (metrics, samples). Hand the other rank an
        # independent copy of the same shape rather than guessing at its
        # internals; nothing here is asserted on, and the copy keeps the two
        # ranks from sharing mutable state.
        return [obj, copy.deepcopy(obj)]


def _blank_shard(task_name: str, documents: int) -> dict:
    return {
        task_name: GenerationHealth(
            requests=documents,
            generations=documents,
            blank_generations=documents,
            blank_requests=documents,
            documents=documents,
            blank_documents=documents,
            budgets=(256,),
        )
    }


# `evaluate` shards documents by rank, so with limit=10 and world_size=2
# this process sees 5 of them. The other rank's shard is supplied explicitly
# at the same size, which keeps the expected arithmetic obvious.
RANK0_DOCS = 5


@pytest.fixture
def task_dict():
    return tasks.TaskManager().load(["gsm8k_cot"])


def _warnings_for(caplog, task_name):
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and task_name in record.getMessage()
    ]


def test_blank_other_rank_is_reported_even_though_rank0_is_clean(caplog, task_dict):
    # Rank 0 answers everything; rank 1 returned nothing. Reporting rank 0's
    # own view would be silence, which is the defect this replaces.
    lm = _TwoRankLM("The answer is 7.", _blank_shard("gsm8k_cot", RANK0_DOCS))
    with caplog.at_level(logging.WARNING, logger="lm_eval.evaluator"):
        evaluator.evaluate(lm=lm, task_dict=task_dict, limit=10, bootstrap_iters=0)

    messages = _warnings_for(caplog, "gsm8k_cot")
    assert len(messages) == 1, messages
    assert f"{RANK0_DOCS}/{RANK0_DOCS * 2}" in messages[0]
    assert "50%" in messages[0]
    assert lm.gather_calls > 0


def test_one_warning_only_not_one_per_rank(caplog, task_dict):
    lm = _TwoRankLM("", _blank_shard("gsm8k_cot", RANK0_DOCS))
    with caplog.at_level(logging.WARNING, logger="lm_eval.evaluator"):
        evaluator.evaluate(lm=lm, task_dict=task_dict, limit=10, bootstrap_iters=0)

    messages = _warnings_for(caplog, "gsm8k_cot")
    assert len(messages) == 1, messages
    assert f"{RANK0_DOCS * 2}/{RANK0_DOCS * 2}" in messages[0]
    assert "2 ranks" in messages[0]


def test_empty_other_shard_does_not_distort_the_rate(caplog, task_dict):
    lm = _TwoRankLM("", {"gsm8k_cot": GenerationHealth()})
    with caplog.at_level(logging.WARNING, logger="lm_eval.evaluator"):
        evaluator.evaluate(lm=lm, task_dict=task_dict, limit=10, bootstrap_iters=0)

    messages = _warnings_for(caplog, "gsm8k_cot")
    assert len(messages) == 1, messages
    assert f"{RANK0_DOCS}/{RANK0_DOCS}" in messages[0]


def test_mixed_budgets_across_ranks_quote_no_number(caplog, task_dict):
    other = _blank_shard("gsm8k_cot", RANK0_DOCS)
    other["gsm8k_cot"].budgets = (999,)
    lm = _TwoRankLM("", other)
    with caplog.at_level(logging.WARNING, logger="lm_eval.evaluator"):
        evaluator.evaluate(lm=lm, task_dict=task_dict, limit=10, bootstrap_iters=0)

    messages = _warnings_for(caplog, "gsm8k_cot")
    assert len(messages) == 1, messages
    assert "max_gen_toks was" not in messages[0]


def test_healthy_everywhere_stays_silent(caplog, task_dict):
    lm = _TwoRankLM(
        "The answer is 7.",
        {
            "gsm8k_cot": GenerationHealth(
                requests=RANK0_DOCS,
                generations=RANK0_DOCS,
                documents=RANK0_DOCS,
                budgets=(256,),
            )
        },
    )
    with caplog.at_level(logging.WARNING, logger="lm_eval.evaluator"):
        evaluator.evaluate(lm=lm, task_dict=task_dict, limit=10, bootstrap_iters=0)

    assert _warnings_for(caplog, "gsm8k_cot") == []
