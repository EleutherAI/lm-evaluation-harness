from __future__ import annotations

import ast
import json
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    import datasets


def _parse_structured(val: Any) -> Any:
    if isinstance(val, (dict, list)):
        return val
    if isinstance(val, str):
        s = val.strip()
        if (s.startswith("{") and s.endswith("}")) or (
            s.startswith("[") and s.endswith("]")
        ):
            try:
                return ast.literal_eval(s)
            except (ValueError, SyntaxError):
                return json.loads(s)
    return val


def process_arc_challenge_tr(dataset: datasets.Dataset) -> datasets.Dataset:
    def _process_doc(doc: dict[str, Any]) -> dict[str, Any]:
        choices_obj = _parse_structured(doc["choices translated"])
        texts = [str(t).strip() for t in choices_obj["text"]]
        labels = [str(lbl).strip() for lbl in choices_obj["label"]]
        answer_key = str(doc["answerKey"]).strip()
        if answer_key not in labels:
            raise ValueError(
                f"ARC-Challenge-TR id={doc.get('id')}: answerKey={answer_key!r} not in labels={labels!r}"
            )
        return {
            "id": str(doc.get("id", "")),
            "question_tr": str(doc["question translated"]).strip(),
            "choices": texts,
            "labels": labels,
            "gold": labels.index(answer_key),
        }

    return dataset.map(_process_doc, remove_columns=dataset.column_names)


def process_arc_challenge_tr_mc(dataset: datasets.Dataset) -> datasets.Dataset:
    def _process_doc(doc: dict[str, Any]) -> dict[str, Any]:
        choices_obj = _parse_structured(doc["choices translated"])
        texts = [str(t).strip() for t in choices_obj["text"]]
        labels = [str(lbl).strip() for lbl in choices_obj["label"]]
        answer_key = str(doc["answerKey"]).strip()
        if answer_key not in labels:
            raise ValueError(
                f"ARC-Challenge-TR id={doc.get('id')}: answerKey={answer_key!r} not in labels={labels!r}"
            )
        opts_block = "\n".join(
            f"{lbl}. {txt}" for lbl, txt in zip(labels, texts, strict=True)
        )
        prompt = (
            f"Soru: {str(doc['question translated']).strip()}\n{opts_block}\nCevap:"
        )
        return {
            "id": str(doc.get("id", "")),
            "prompt": prompt,
            "choices": labels,
            "gold": labels.index(answer_key),
        }

    return dataset.map(_process_doc, remove_columns=dataset.column_names)


def process_hellaswag_tr(dataset: datasets.Dataset) -> datasets.Dataset:
    def _process_doc(doc: dict[str, Any]) -> dict[str, Any]:
        raw_choices = _parse_structured(doc["choices"])
        labels = [str(c["label"]).strip() for c in raw_choices]
        texts = [str(c["text"]).strip() for c in raw_choices]
        answer = str(doc["answer"]).strip()
        if answer not in labels:
            raise ValueError(
                f"Hellaswag-TR id={doc.get('id')}: answer={answer!r} not in labels={labels!r}"
            )
        return {
            "id": str(doc.get("id", "")),
            "query": str(doc["question"]).strip(),
            "choices": texts,
            "gold": labels.index(answer),
        }

    return dataset.map(_process_doc, remove_columns=dataset.column_names)


def process_piqa_tr(dataset: datasets.Dataset) -> datasets.Dataset:
    def _process_doc(doc: dict[str, Any]) -> dict[str, Any]:
        return {
            "goal_tr": str(doc["goal_tr"]).strip(),
            "choices": [str(doc["sol1_tr"]).strip(), str(doc["sol2_tr"]).strip()],
            "gold": int(str(doc["label"]).strip()),
        }

    return dataset.map(_process_doc, remove_columns=dataset.column_names)


def process_gsm8k_tr(dataset: datasets.Dataset) -> datasets.Dataset:
    def _process_doc(doc: dict[str, Any]) -> dict[str, Any]:
        return {
            "question_tr": str(doc["question translated"]).strip(),
            "answer_tr": str(doc["answer translated"]).strip(),
            "gold_answer": str(doc["gold_answer"]).strip(),
        }

    return dataset.map(_process_doc, remove_columns=dataset.column_names)
