import pytest

from lm_eval.tasks.aime.utils import process_results


@pytest.mark.parametrize(
    "doc, response, expected",
    [
        ({"Answer": 33}, "So the final answer is $\\boxed{033}$.", 1),
        ({"Answer": "4"}, "The answer is $\\boxed{004}$.", 1),
        ({"answer": "70"}, "Therefore the answer is \\boxed{070}.", 1),
        ({"Answer": 0}, "So the final answer is $\\boxed{000}$.", 1),
        ({"Answer": "033"}, "So the final answer is $\\boxed{33}$.", 1),
        ({"Answer": 33}, "The answer is $033$.", 1),
        ({"Answer": 33}, "So the final answer is $\\boxed{33}$.", 1),
        ({"Answer": 33}, "So the final answer is $\\boxed{330}$.", 0),
        ({"Answer": 33}, "So the final answer is $\\boxed{034}$.", 0),
    ],
)
def test_aime_zero_padded_answers(doc, response, expected):
    assert process_results(doc, [response]) == {"exact_match": expected}
