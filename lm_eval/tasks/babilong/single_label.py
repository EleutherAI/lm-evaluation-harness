"""Single-answer BABILong tasks, following the reference compare_answers.

https://github.com/booydar/babilong/blob/7a6efee29f5cac03c3c410e6799c80fd2ffe3610/babilong/metrics.py
"""

import re


def _score(doc: dict, results: list[str], labels: tuple[str, ...]) -> dict[str, float]:
    # Stop before a second sentence or a new example. Some prompts (e.g. QA3)
    # require repeating a location from the question in the answer.
    answer = re.split(r"\.|<context>|<example>", results[0].lower(), maxsplit=1)[0]
    question = doc["question"].lower()
    candidates = {
        label for label in labels if label in answer and label not in question
    }
    return {"acc": float(candidates == {doc["target"].strip().lower()})}


def location(doc, results):
    return _score(
        doc, results, ("bathroom", "bedroom", "garden", "hallway", "kitchen", "office")
    )


def transfer(doc, results):
    return _score(
        doc, results, ("bill", "fred", "jeff", "mary", "apple", "football", "milk")
    )


def time_reasoning(doc, results):
    return _score(
        doc, results, ("bedroom", "cinema", "kitchen", "office", "park", "school")
    )


def animal(doc, results):
    return _score(doc, results, ("cat", "mouse", "sheep", "wolf"))


def color(doc, results):
    return _score(doc, results, ("gray", "green", "white", "yellow"))


def path(doc, results):
    # Each ordered pair is one label. The direction order matters.
    return _score(
        doc,
        results,
        (
            "e,e",
            "e,n",
            "e,s",
            "n,e",
            "n,n",
            "n,w",
            "s,e",
            "s,s",
            "s,w",
            "w,n",
            "w,s",
            "w,w",
        ),
    )


def motivation(doc, results):
    return _score(
        doc,
        results,
        ("bedroom", "bored", "garden", "hungry", "kitchen", "thirsty", "tired"),
    )
