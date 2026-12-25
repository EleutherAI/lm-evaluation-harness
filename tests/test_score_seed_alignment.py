import json
import sys

import pandas as pd
import pytest

from lm_eval.tasks.score import non_greedy_summarizer as summary


@pytest.mark.parametrize(
    "second",
    [
        [(1, "A", "A")],  # missing question
        [(1, "A", "A"), (3, "B", "B")],  # different cohort of equal size
        [(1, "A", "A"), (1, "B", "A")],  # duplicate
        [(1, "A", "B"), (2, "B", "B")],  # changed gold
    ],
)
def test_invalid_seed_logs_fail_before_scoring(tmp_path, monkeypatch, second):
    for seed, rows in enumerate([[(1, "A", "A"), (2, "A", "B")], second], 1):
        folder = tmp_path / f"seed_{seed}" / "model"
        folder.mkdir(parents=True)
        log = folder / "samples_score_non_greedy_robustness_mmlu_pro_run.jsonl"
        log.write_text(
            "".join(
                json.dumps({"non_greedy_accuracy": [*row, "law"]}) + "\n"
                for row in rows
            )
        )
    monkeypatch.setattr(summary, "N_SEEDS", 2)
    monkeypatch.setattr(
        sys, "argv", ["summary", "--log_dir", str(tmp_path), "--dataset", "mmlu_pro"]
    )
    with pytest.raises(ValueError, match="seed 2"):
        summary.main()


def test_reordered_questions_can_share_ids_across_categories():
    first = pd.DataFrame(
        {
            "question_id": [1, 1],
            "category": ["a", "b"],
            "gt": ["A", "B"],
            "final_answer_seed_": ["A", "B"],
        }
    )
    second = first.iloc[::-1].copy()
    second["final_answer_seed_"] = [None, "C"]
    result = summary.align_seed(summary.align_seed(None, first, 1), second, 2)
    assert result["final_answer_seed_1"].tolist() == ["A", "B"]
    assert result["final_answer_seed_2"].iloc[0] == "C"
    assert pd.isna(result["final_answer_seed_2"].iloc[1])
