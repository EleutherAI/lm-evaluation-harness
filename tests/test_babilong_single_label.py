from pathlib import Path

import pytest

from lm_eval.tasks._yaml_loader import load_yaml


pytest.importorskip("transformers")

BABILONG = Path(__file__).parents[1] / "lm_eval" / "tasks" / "babilong"


@pytest.mark.parametrize(
    ("task", "target", "other"),
    [
        *[(n, "garden", "office") for n in (1, 2, 3, 4, 11, 12, 13)],
        (5, "Fred", "milk"),
        (14, "park", "school"),
        (15, "cat", "sheep"),
        (16, "white", "yellow"),
        (19, "s,e", "e,s"),
        (20, "tired", "thirsty"),
    ],
)
def test_babilong_single_label(task, target, other):
    score = load_yaml(BABILONG / f"babilong_qa{task}.yaml")["process_results"]
    doc = {"target": target, "question": "What is the answer?"}
    assert score(doc, [target.upper() + "."]) == {"acc": 1.0}
    assert score(doc, [other]) == {"acc": 0.0}
    assert score(doc, [f"{other} or {target}"]) == {"acc": 0.0}


@pytest.mark.parametrize(
    ("task", "question", "target", "response", "expected"),
    [
        (
            3,
            "Where was the apple before the kitchen?",
            "garden",
            "Before the kitchen it was in the garden.",
            1,
        ),
        (
            5,
            "Who did Mary give the apple to?",
            "Fred",
            "Mary gave the apple to Fred.",
            1,
        ),
        (1, "Where is John?", "office", "Garden. The office.", 0),
        (2, "Where is the milk?", "garden", "Office <context> garden", 0),
        (16, "What color is Lily?", "green", "Gray <example> green", 0),
        (19, "How do I get there?", "s,e", "e,s", 0),
    ],
)
def test_babilong_answer_boundaries(task, question, target, response, expected):
    score = load_yaml(BABILONG / f"babilong_qa{task}.yaml")["process_results"]
    assert score({"question": question, "target": target}, [response]) == {
        "acc": expected
    }
