"""Exact work-order grading for Workgrade's five changing-instructions prompts."""

import json
import re


def _unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate key")
    return obj


def _reject_constant(value):
    # The Python JSON decoder otherwise allows NaN and Infinity.
    raise ValueError(f"Invalid JSON number: {value}")


def grade_orders(response: str, key: dict) -> dict[str, bool]:
    """Match record, integer quantity (or null) and action for each order."""
    # Like the reference grader, allow one Markdown fence around the whole object.
    body = re.sub(
        r"^```(?:json)?\s*([\s\S]*?)\s*```$",
        r"\1",
        response.strip(),
        flags=re.IGNORECASE,
    )
    try:
        answers = json.loads(
            body, object_pairs_hook=_unique_keys, parse_constant=_reject_constant
        )
    except (ValueError, RecursionError):
        answers = {}
    if not isinstance(answers, dict) or answers.keys() - key.keys():
        answers = {}

    grades = {}
    for job, expected in key.items():
        row = answers.get(job)
        # Equality with the fixed key enforces the three fields, their order,
        # and integer-valued quantities. In Python, True == 1 and False == 0.
        grades[job] = row == expected and not isinstance(row[1], bool)
    return grades


def process_results(doc, results):
    """Give each of the 15 jobs in a prompt equal weight."""
    grades = grade_orders(results[0], json.loads(doc["expected_json"]))
    return {"work_order_accuracy": sum(grades.values()) / len(grades)}
