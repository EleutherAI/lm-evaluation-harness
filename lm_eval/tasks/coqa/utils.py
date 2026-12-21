"""Utilities for the CoQA (Conversational Question Answering) task.

CoQA is a multi-turn conversational QA benchmark. The official evaluation
(see the original ``evaluate-v1.0.py``) scores *every* turn, so we expand
each conversation into one example per turn: each example gets the story
plus the conversation history up to that turn as context, the current
question, and the current answer(s).
"""

from datasets import Dataset

from lm_eval.api.squad_metrics import compute_exact, compute_f1


def process_docs(dataset: Dataset) -> Dataset:
    """Expand each multi-turn conversation into one row per turn."""

    def _expand(doc: dict) -> list[dict]:
        questions = doc["questions"]["input_text"]
        answers = doc["answers"]["input_text"]
        additional = doc.get("additional_answers") or {}
        rows = []
        for turn in range(len(questions)):
            rows.append(
                {
                    "id": f"{doc['id']}_{turn}",
                    "story": doc["story"],
                    "question": questions[turn],
                    "answer": answers[turn],
                    "prev_questions": questions[:turn],
                    "prev_answers": answers[:turn],
                    "alt_answers": [
                        additional[k]["input_text"][turn]
                        for k in additional
                        if turn < len(additional[k]["input_text"])
                        and additional[k]["input_text"][turn].strip()
                    ],
                }
            )
        return rows

    return Dataset.from_list([row for doc in dataset for row in _expand(doc)])


def doc_to_text(doc: dict) -> str:
    text = doc["story"] + "\n\n"
    for q, a in zip(doc["prev_questions"], doc["prev_answers"], strict=True):
        text += f"Q: {q}\n\nA: {a}\n\n"
    text += f"Q: {doc['question']}\n\nA:"
    return text


def doc_to_target(doc: dict) -> list[str]:
    answers = [doc["answer"]]
    for alt in doc["alt_answers"]:
        if alt and alt.lower() not in [a.lower() for a in answers]:
            answers.append(alt)
    return answers


def compute_scores(gold_list: list[str], pred: str) -> dict:
    em_sum = 0.0
    f1_sum = 0.0
    if len(gold_list) > 1:
        for i in range(len(gold_list)):
            gold_answers = gold_list[:i] + gold_list[i + 1 :]
            em_sum += max(compute_exact(a, pred) for a in gold_answers)
            f1_sum += max(compute_f1(a, pred) for a in gold_answers)
    else:
        em_sum += max(compute_exact(a, pred) for a in gold_list)
        f1_sum += max(compute_f1(a, pred) for a in gold_list)
    return {
        "em": em_sum / max(1, len(gold_list)),
        "f1": f1_sum / max(1, len(gold_list)),
    }


def process_results(doc: dict, results: list[str]) -> dict:
    gold_list = doc_to_target(doc)
    pred = results[0].strip().split("\n")[0]
    return compute_scores(gold_list, pred)
