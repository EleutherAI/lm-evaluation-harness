"""Tests for the CoQA task utilities (issue #1231).

CoQA is a multi-turn conversational QA benchmark. The official evaluation
scores every turn, so ``process_docs`` expands each conversation into one
row per turn. These tests check the expansion, the prompt/history building,
and the scoring without needing a model.
"""

from datasets import Dataset

from lm_eval.tasks.coqa.utils import (
    compute_exact,
    compute_f1,
    doc_to_target,
    doc_to_text,
    process_docs,
    process_results,
)


def _conversation() -> dict:
    return {
        "id": "test_conv",
        "story": "The sky is blue.",
        "questions": {"input_text": ["What color?", "Where?"]},
        "answers": {
            "span_start": [0, 0],
            "span_end": [0, 0],
            "span_text": ["blue", "in the sky"],
        },
        "additional_answers": {
            "0": {
                "span_start": [0, 0],
                "span_end": [0, 0],
                "span_text": ["navy", "up high"],
            }
        },
    }


def _expanded():
    return process_docs(Dataset.from_list([_conversation()]))


def test_process_docs_expands_each_turn():
    expanded = _expanded()
    assert len(expanded) == 2  # two turns -> two samples
    assert expanded[0]["question"] == "What color?"
    assert expanded[0]["prev_questions"] == []
    assert expanded[0]["prev_answers"] == []
    assert expanded[1]["question"] == "Where?"
    assert expanded[1]["prev_questions"] == ["What color?"]
    assert expanded[1]["prev_answers"] == ["blue"]


def test_doc_to_text_builds_history_and_current_question():
    expanded = _expanded()
    text = doc_to_text(expanded[1])
    assert "The sky is blue." in text
    assert "Q: What color?" in text
    assert "A: blue" in text
    assert "Q: Where?" in text
    assert text.rstrip().endswith("A:")


def test_doc_to_target_includes_additional_answers():
    expanded = _expanded()
    assert doc_to_target(expanded[0]) == ["blue", "navy"]


def test_process_results_scores_correct_answer():
    expanded = _expanded()
    # Turn 0 has two gold answers ["blue", "navy"]; the leave-one-out scoring
    # in compute_scores gives em/f1 == 0.5 for a prediction matching one of them.
    scores = process_results(expanded[0], ["blue"])
    assert scores["em"] == 0.5
    assert scores["f1"] == 0.5


def test_process_results_single_gold_is_exact():
    doc = {
        "story": "The sky is blue.",
        "question": "What color?",
        "answer": "blue",
        "prev_questions": [],
        "prev_answers": [],
        "alt_answers": [],
    }
    scores = process_results(doc, ["blue"])
    assert scores["em"] == 1.0
    assert scores["f1"] == 1.0


def test_process_results_scores_wrong_answer_zero():
    expanded = _expanded()
    scores = process_results(expanded[0], ["totally wrong answer"])
    assert scores["em"] == 0.0
    assert scores["f1"] == 0.0


def test_compute_f1_and_exact():
    # "a" is removed by normalize_answer, so gold has 3 tokens.
    assert round(compute_f1("a little white kitten", "white kitten"), 4) == 0.8
    assert compute_exact("a white kitten", "a white kitten") == 1
    assert compute_exact("a white kitten", "the white kitten") == 1
