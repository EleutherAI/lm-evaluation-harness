import pytest

from lm_eval.tasks.score.agi_eval.utils_agieval import prompt_robustness_process_results


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("The best answer is (B).", "B"),
        ("The best answer is  (B).", "B"),
        ("Reasoning. The best answer is\n[B]", "B"),
        ("The best answer is A. The best answer is\tB.", "B"),
        ("The best answer is   ", ""),
        ("B", "B"),
    ],
)
def test_score_final_answer_whitespace(response, expected):
    doc = {
        "options_format": "\n{letter}: {option}",
        "answer_index": 1,
        "prompt_id": 0,
        "question_id": 42,
    }
    results = prompt_robustness_process_results(doc, [response])
    assert results["0_accuracy"] == (42, 0, expected, "B")
