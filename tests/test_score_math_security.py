from pathlib import Path

from lm_eval.tasks.score.math import math_grader, utils_math


def test_math_grader_blocks_code_execution_payload(tmp_path: Path):
    marker = tmp_path / "pwned.txt"
    payload = f"__import__('pathlib').Path({str(marker)!r}).write_text('pwned')"
    completion = f"The final answer is $\\boxed{{{payload}}}$"
    doc = {"answer": "5", "prompt_id": 0, "question_id": 0}

    result = utils_math.process_results(doc, [completion])
    assert result["0_accuracy"] == (0, 0)
    assert not marker.exists()


def test_math_grader_blocks_dunder_attribute_gadget(tmp_path: Path):
    marker = tmp_path / "pwned_attr.txt"
    gadget = "().__class__.__bases__[0].__subclasses__()"
    assert math_grader.math_equal(gadget, "5") is False
    assert not marker.exists()


def test_math_grader_blocks_sympy_string_sympify_bypass(tmp_path: Path):
    marker = tmp_path / "pwned_str.txt"
    inner = f"__import__('pathlib').Path({str(marker)!r}).write_text('pwned')"
    for fn_name in ("S", "sin", "cos", "exp", "Abs", "floor"):
        payload = f"{fn_name}({inner!r})"
        completion = f"The final answer is $\\boxed{{{payload}}}$"
        doc = {"answer": "5", "prompt_id": 0, "question_id": 0}
        result = utils_math.process_results(doc, [completion])
        assert result["0_accuracy"] == (0, 0)
        assert not marker.exists()


def test_math_grader_preserves_symbolic_and_matrix_math():
    assert math_grader.math_equal("2*x + 1", "1 + 2*x") is True
    assert math_grader.math_equal("sqrt(2)/2", "\\frac{\\sqrt{2}}{2}") is True
    parsed = math_grader._safe_parse_expr("Matrix([[1, 2], [3, 4]])")
    assert parsed.shape == (2, 2)
