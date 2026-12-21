import random
import runpy
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def preserve_random_state():
    state = random.getstate()
    try:
        yield
    finally:
        random.setstate(state)


@pytest.fixture
def scorer():
    from lm_eval.tasks.mmmu.utils import process_results

    return process_results


def _question(index):
    return {
        "id": f"validation_Accounting_{index}",
        "question": "Which color is shown?",
        "question_type": "multiple-choice",
        "options": "['red', 'blue', 'green', 'yellow']",
        "answer": "A",
    }


def test_loading_mmmu_preserves_random_state():
    random.seed(123)
    state = random.getstate()
    runpy.run_path(str(Path(__file__).parents[1] / "lm_eval/tasks/mmmu/utils.py"))
    assert random.getstate() == state


def test_fallback_preserves_random_state(scorer):
    state = random.getstate()
    scorer(_question(1), ["unknown"])
    assert random.getstate() == state


def test_fallback_is_independent_of_order_and_subset(scorer):
    docs = [_question(i) for i in range(32)]
    scores = [scorer(doc, ["unknown"])["acc"] for doc in docs]
    assert set(scores) == {0.0, 1.0}
    random.random()
    assert [scorer(doc, ["unknown"])["acc"] for doc in docs[::-2]] == scores[::-2]


def test_fallback_does_not_depend_on_the_gold_label(scorer):
    doc = _question(1)
    scores = [scorer({**doc, "answer": label}, ["unknown"])["acc"] for label in "ABCD"]
    assert sum(scores) == 1.0


@pytest.mark.parametrize(("response", "score"), [("(A)", 1.0), ("B", 0.0)])
def test_explicit_answer_takes_priority(scorer, response, score):
    assert scorer(_question(1), [response]) == {"acc": score}
