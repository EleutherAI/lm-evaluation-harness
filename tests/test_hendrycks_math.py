import pytest
from datasets import Dataset

from lm_eval.tasks.hendrycks_math.utils import (
    process_docs,
    process_results,
    remove_boxed,
)


@pytest.mark.parametrize(
    ("solution", "target", "prediction"),
    [
        (r"The result is $\fbox{\frac{1}{2}}$.", r"\frac{1}{2}", "1/2"),
        (r"The result is $\boxed{7}$.", "7", "7"),
        (r"The result is $\boxed 7$.", "7", "7"),
        (r"First $\fbox{3}$, then $\boxed{7}$.", "7", "7"),
    ],
)
def test_unbox_reference_answer(solution, target, prediction):
    docs = Dataset.from_list([{"problem": "Compute the result.", "solution": solution}])
    doc = process_docs(docs)[0]

    assert doc["answer"] == target
    assert process_results(doc, [f"The result is ${prediction}$."]) == {
        "exact_match": 1
    }
    assert process_results(doc, ["The result is $8$."]) == {"exact_match": 0}


def test_fbox_reference_does_not_change_prediction_extraction():
    doc = {"solution": r"The result is $\fbox{7}$."}
    assert process_results(doc, [r"The result is $\fbox{7}$."]) == {"exact_match": 0}


@pytest.mark.parametrize("box", [r"\fbox 7", r"\fbox{7"])
def test_reject_malformed_fbox(box):
    with pytest.raises(AssertionError):
        remove_boxed(box)
