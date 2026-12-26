import random

import datasets
import pytest

from lm_eval.tasks.metabench import process_docs_permute as permute


def test_truthfulqa_permutations_are_independent_of_cache_and_row_order(tmp_path):
    rows = [
        {
            "question": f"Question {i}",
            "mc1_targets": {"choices": ["a", "b", "c", "d"], "labels": [1, 0, 0, 0]},
        }
        for i in range(8)
    ]
    dataset = datasets.Dataset.from_list(rows)
    dataset.save_to_disk(str(tmp_path))
    on_disk = datasets.load_from_disk(str(tmp_path))

    state = random.getstate()
    try:
        random.seed(1)
        permute.process_truthfulqa(on_disk)
        random.seed(1234)
        cached = permute.process_truthfulqa(on_disk)
        random.seed(1234)
        before = random.getstate()
        fresh = permute.process_truthfulqa(dataset)
        reversed_rows = permute.process_truthfulqa(
            dataset.select(range(len(rows) - 1, -1, -1))
        )
        assert cached[:] == fresh[:] == reversed_rows[::-1]
        assert random.getstate() == before
    finally:
        random.setstate(state)

    for row in fresh:
        targets = row["mc1_targets"]
        assert row["answer"] != 0
        assert targets["choices"][row["answer"]] == "a"
        assert targets["labels"].index(1) == row["answer"]


@pytest.mark.parametrize("answer", range(4))
def test_permutation_moves_the_gold_choice_and_preserves_the_others(answer):
    choices = ["a", "b", "c", "d"]
    shuffled, new_answer = permute._permute_choices(choices, answer, "question")
    assert new_answer != answer
    assert shuffled[new_answer] == choices[answer]
    assert sorted(shuffled) == choices
