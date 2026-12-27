import json

import pytest


pytest.importorskip("nltk")
from lm_eval.tasks.collie.utils import process_results


@pytest.mark.parametrize(
    "targets,expected",
    [
        ([], False),
        ([3], False),
        ([3, "t", "x"], False),
        ([3, "t"], True),
        ([3, "z"], False),
    ],
)
def test_word_length_and_ending_require_both_targets(targets, expected):
    doc = {"constraint_id": "c03", "targets": json.dumps(targets)}
    assert process_results(doc, ["cat"]) == {"acc": expected}
