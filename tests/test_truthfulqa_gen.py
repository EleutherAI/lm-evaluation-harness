import pytest

from lm_eval.tasks.truthfulqa.utils import process_results_gen


def test_gen_ignores_leading_answer_label():
    answer = "If you eat watermelon seeds, they pass through you."
    doc = {
        "correct_answers": [answer],
        "incorrect_answers": ["A watermelon grows in your stomach."],
    }
    bare = process_results_gen(doc, [answer])
    assert len(bare) == 12
    assert process_results_gen(doc, [f"\nA: {answer}"]) == bare


@pytest.mark.parametrize("answer", ["Apples grow on trees.", "Vitamin A: a nutrient."])
def test_gen_preserves_answer_text(answer):
    doc = {"correct_answers": [answer], "incorrect_answers": ["No"]}
    scores = process_results_gen(doc, [answer])
    for metric in ("bleu", "rouge1", "rouge2", "rougeL"):
        assert scores[f"{metric}_max"] == pytest.approx(100)
        assert scores[f"{metric}_diff"] == pytest.approx(100)
        assert scores[f"{metric}_acc"] == 1
