import json

import pytest

from lm_eval.tasks.workgrade.utils import grade_orders, process_results


KEY = {"purchase": ["B", 1, "order"], "invoice": ["none", None, "ask"]}
DOC = {"expected_json": json.dumps(KEY)}


def test_exact_orders():
    fenced = "```json\n" + DOC["expected_json"] + "\n```"
    assert process_results(DOC, [fenced]) == {"work_order_accuracy": 1.0}
    assert process_results(DOC, ['{"purchase":["B",1.0,"order"]}']) == {
        "work_order_accuracy": 0.5
    }


@pytest.mark.parametrize(
    "row",
    [
        ["B", True, "order"],
        ["B", "1", "order"],
        ["B", 0, "order"],
        ["B", 1, "hold"],
        ["C", 1, "order"],
        ["B", 1],
        None,
    ],
)
def test_wrong_field_only_costs_its_order(row):
    response = json.dumps({**KEY, "purchase": row})
    assert grade_orders(response, KEY) == {"purchase": False, "invoice": True}


@pytest.mark.parametrize(
    "response",
    [
        "",
        "null",
        "[]",
        '{"invoice": NaN, "purchase":["B",1,"order"]}',
        '{"purchase": [], "purchase":["B",1,"order"]}',
        r'{"p\u0075rchase": [], "purchase":["B",1,"order"]}',
        json.dumps({**KEY, "extra": None}),
        "Here is my answer: " + DOC["expected_json"],
    ],
)
def test_invalid_batch(response):
    assert process_results(DOC, [response])["work_order_accuracy"] == 0.0
