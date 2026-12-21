import random

import datasets
import pytest

from lm_eval.tasks.arabic_leaderboard_complete.arabic_leaderboard_arabic_mt_sciq import (
    utils as complete,
)
from lm_eval.tasks.arabic_leaderboard_light.arabic_leaderboard_arabic_mt_sciq_light import (
    utils as light,
)


def _row(i):
    return {
        "question": f"سؤال {i}",
        "support": "سياق",
        "correct_answer": "ذهب",
        "distractor1": "فضة",
        "distractor2": "حديد",
        "distractor3": "نحاس",
    }


@pytest.mark.parametrize("task", [complete, light])
def test_sciq_preprocessing_is_independent_of_global_rng(task):
    data = datasets.Dataset.from_list([_row(i) for i in range(12)])
    state = random.getstate()
    try:
        first = task.process_docs(data)
        assert random.getstate() == state
        random.random()
        second = task.process_docs(data)
        assert first[:] == second[:]
    finally:
        random.setstate(state)


def test_sciq_light_subset_keeps_the_same_options_and_labels():
    data = datasets.Dataset.from_list([_row(i) for i in range(12)])
    full = complete.process_docs(data)
    subset = light.process_docs(data.select([8, 2, 5]))
    assert subset[:] == full.select([8, 2, 5])[:]
    assert len(set(full["gold"])) > 1
    for row in full:
        assert row["choices"][row["gold"]] == row["correct_answer"]
        assert sorted(row["choices"]) == sorted(["ذهب", "فضة", "حديد", "نحاس"])
