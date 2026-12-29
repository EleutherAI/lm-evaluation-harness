from importlib.metadata import version

import pytest


pytest.importorskip("sympy")
pytest.importorskip("antlr4")
if version("antlr4-python3-runtime") != "4.11.0":
    pytest.skip("SCORE math requires ANTLR 4.11.0", allow_module_level=True)

utils_math = pytest.importorskip("lm_eval.tasks.score.math.utils_math")


@pytest.mark.parametrize(
    ("answer", "gold", "expected"),
    [
        ("1", "0,1", 0),
        ("13", "1,3", 0),
        ("3,57", "3,5,7", 0),
        ("1,23", "12,3", 0),
        ("1,2", "12", 0),
        ("1", "1,3", 0),
        ("1,3.0", "1,3", 1),
        ("1,000,000", "1000000", 1),
        ("-1,234.5", "-1234.5", 1),
        ("1{,}234", "1234", 1),
    ],
)
def test_score_math_comma_answers(answer, gold, expected):
    doc = {"answer": gold, "prompt_id": 0, "question_id": 0}
    result = utils_math.process_results(doc, [rf"\boxed{{{answer}}}"])
    assert result["0_accuracy"] == (0, expected)
