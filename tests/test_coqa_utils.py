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
            "input_text": ["blue", "in the sky"],
            "span_text": ["The sky is blue", "in the sky"],
        },
        "additional_answers": {
            "0": {
                "span_start": [0, 0],
                "span_end": [0, 0],
                "input_text": ["navy", "up high"],
                "span_text": ["The sky is navy", "up high"],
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


def test_yes_no_answer_uses_input_text_not_span():
    conversation = {
        "id": "yes_no",
        "story": "Jo left on Tuesday.",
        "questions": {"input_text": ["Did Jo leave?"]},
        "answers": {
            "span_start": [0],
            "span_end": [0],
            "input_text": ["Yes"],
            "span_text": ["Jo left on Tuesday."],
        },
        "additional_answers": {},
    }
    expanded = process_docs(Dataset.from_list([conversation]))
    # The free-form answer "Yes" is kept, not the evidence sentence.
    assert expanded[0]["answer"] == "Yes"
    assert process_results(expanded[0], ["Yes"])["em"] == 1.0
    assert process_results(expanded[0], ["Jo left on Tuesday."])["em"] == 0.0


def test_unanswerable_uses_unknown_not_blank():
    conversation = {
        "id": "unanswerable",
        "story": "Jo left on Tuesday.",
        "questions": {"input_text": ["Who else left?"]},
        "answers": {
            "span_start": [0],
            "span_end": [0],
            "input_text": ["unknown"],
            "span_text": [""],
        },
        "additional_answers": {},
    }
    expanded = process_docs(Dataset.from_list([conversation]))
    # "unknown" is the gold answer; an empty span must not reward blank output.
    assert expanded[0]["answer"] == "unknown"
    assert process_results(expanded[0], ["unknown"])["em"] == 1.0
    assert process_results(expanded[0], [""])["em"] == 0.0


def test_history_uses_answer_not_evidence_span():
    expanded = _expanded()
    # Turn 1 history should show the answer "blue", never the evidence sentence.
    text = doc_to_text(expanded[1])
    assert "A: blue" in text
    assert "A: The sky is blue" not in text


def test_single_turn_conversation_has_no_history():
    conversation = {
        "id": "single_turn",
        "story": "The sky is blue.",
        "questions": {"input_text": ["What color?"]},
        "answers": {
            "span_start": [0],
            "span_end": [0],
            "input_text": ["blue"],
            "span_text": ["The sky is blue"],
        },
        "additional_answers": {},
    }
    expanded = process_docs(Dataset.from_list([conversation]))
    assert len(expanded) == 1
    assert expanded[0]["prev_questions"] == []
    assert expanded[0]["prev_answers"] == []
    assert doc_to_text(expanded[0]).rstrip().endswith("A:")


def test_many_turn_conversation_uses_free_form_answers():
    n = 8
    conversation = {
        "id": "many_turns",
        "story": "A long story.",
        "questions": {"input_text": [f"Q{i}?" for i in range(n)]},
        "answers": {
            "span_start": [0] * n,
            "span_end": [0] * n,
            "input_text": [f"A{i}" for i in range(n)],
            "span_text": [f"evidence {i}" for i in range(n)],
        },
        "additional_answers": {},
    }
    expanded = process_docs(Dataset.from_list([conversation]))
    assert len(expanded) == n
    assert expanded[3]["answer"] == "A3"
    assert expanded[3]["prev_answers"] == ["A0", "A1", "A2"]


def test_additional_answers_are_deduplicated():
    conversation = {
        "id": "multi_alt",
        "story": "The sky is blue.",
        "questions": {"input_text": ["What color?"]},
        "answers": {
            "span_start": [0],
            "span_end": [0],
            "input_text": ["blue"],
            "span_text": ["The sky is blue"],
        },
        "additional_answers": {
            "0": {"input_text": ["navy"], "span_text": ["evidence 0"]},
            "1": {"input_text": ["navy"], "span_text": ["evidence 1"]},
            "2": {"input_text": ["azure"], "span_text": ["evidence 2"]},
        },
    }
    expanded = process_docs(Dataset.from_list([conversation]))
    assert doc_to_target(expanded[0]) == ["blue", "navy", "azure"]


def test_empty_additional_answers_are_skipped():
    # Mirrors the train split, where additional_answers are empty placeholders.
    conversation = {
        "id": "train_placeholder",
        "story": "The sky is blue.",
        "questions": {"input_text": ["What color?"]},
        "answers": {
            "span_start": [0],
            "span_end": [0],
            "input_text": ["blue"],
            "span_text": ["The sky is blue"],
        },
        "additional_answers": {
            "0": {"input_text": [""], "span_text": [""]},
            "1": {"input_text": [""], "span_text": [""]},
        },
    }
    expanded = process_docs(Dataset.from_list([conversation]))
    assert doc_to_target(expanded[0]) == ["blue"]


def test_blank_prediction_scores_zero():
    doc = {
        "story": "The sky is blue.",
        "question": "What color?",
        "answer": "blue",
        "prev_questions": [],
        "prev_answers": [],
        "alt_answers": [],
    }
    scores = process_results(doc, [""])
    assert scores["em"] == 0.0
    assert scores["f1"] == 0.0


def test_answer_normalization_ignores_case_punctuation_articles():
    doc = {
        "story": "The sky is blue.",
        "question": "What color?",
        "answer": "the blue",
        "prev_questions": [],
        "prev_answers": [],
        "alt_answers": [],
    }
    assert process_results(doc, ["Blue!"])["em"] == 1.0
    assert process_results(doc, ["blue"])["em"] == 1.0


def test_leave_one_out_gives_partial_credit_with_inconsistent_annotators():
    # Real CoQA "unknown" questions sometimes have additional annotators who
    # answered something else. Leave-one-out gives "unknown" partial credit
    # (not full) and never rewards a blank prediction.
    doc = {
        "story": "A story.",
        "question": "Unanswerable question?",
        "answer": "unknown",
        "prev_questions": [],
        "prev_answers": [],
        "alt_answers": ["They took the note", "They took the note."],
    }
    scores = process_results(doc, ["unknown"])
    assert 0.0 < scores["em"] < 1.0
    assert process_results(doc, [""])["em"] == 0.0
