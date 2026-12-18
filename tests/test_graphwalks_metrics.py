import pytest

from lm_eval.tasks.graphwalks.utils import process_results


@pytest.mark.parametrize(
    ("results", "strict", "flexible"),
    [
        (["Final Answer: []"], 1.0, 1.0),
        (["No nodes remain.\nFinal Answer: [ ]\n"], 1.0, 1.0),
        (["Final Answer: []\nExplanation follows."], 0.0, 1.0),
        (["Final Answer: [abc]\nFinal Answer: []"], 1.0, 1.0),
        (["Final Answer: []\nFinal Answer: [abc]"], 0.0, 0.0),
        (["Final Answer: []\nFinal Answer: ["], 0.0, 1.0),
        # Both extractors ignore empty comma-separated entries.
        (["Final Answer: [,]"], 1.0, 1.0),
        (["Final Answer: ["], 0.0, 0.0),
        (["Final Answer []"], 0.0, 0.0),
        (["Final Answer:"], 0.0, 0.0),
        (["[]"], 0.0, 0.0),
        (["No answer"], 0.0, 0.0),
        ([""], 0.0, 0.0),
        ([], 0.0, 0.0),
    ],
)
def test_empty_gold_requires_a_parsed_empty_answer(results, strict, flexible):
    assert process_results({"answer_nodes": []}, results) == {
        "f1": strict,
        "flexible_f1": flexible,
    }


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("Final Answer: []", 0.0),
        ("Final Answer: [ccc]", 0.0),
        ("Final Answer: [abc, abc]", 2 / 3),
        ("Final Answer: ['def', 'abc']", 1.0),
    ],
)
def test_nonempty_gold_still_uses_set_f1(response, expected):
    scores = process_results({"answer_nodes": ["abc", "def"]}, [response])
    assert scores == {"f1": expected, "flexible_f1": expected}
