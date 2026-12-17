from importlib.metadata import version

import pytest


# SCORE checks the exact ANTLR version at grading time rather than import time.
pytest.importorskip("sympy", reason="SCORE math needs the [math] extra")
pytest.importorskip("antlr4", reason="SCORE math needs antlr4-python3-runtime==4.11.0")
if version("antlr4-python3-runtime") != "4.11.0":
    pytest.skip(
        "SCORE math needs antlr4-python3-runtime==4.11.0", allow_module_level=True
    )

utils_math = pytest.importorskip("lm_eval.tasks.score.math.utils_math")
math_grader = pytest.importorskip("lm_eval.tasks.score.math.math_grader")


@pytest.fixture
def no_python_parsing(monkeypatch):
    from sympy.parsing import sympy_parser
    from sympy.parsing.latex import parse_latex

    # Load SymPy's built-in constants before guarding model-answer parsing.
    parse_latex("1")

    def fail_if_called(*args, **kwargs):
        pytest.fail("Model answers must not reach Python expression parsing")

    monkeypatch.setattr(sympy_parser, "parse_expr", fail_if_called)
    monkeypatch.setattr(sympy_parser, "eval_expr", fail_if_called)


@pytest.mark.parametrize(
    "answer, gold",
    [
        ("answer['unknown']", "x"),
        ("Matrix([[unknown]])", r"\begin{pmatrix}5\end{pmatrix}"),
        ("Matrix([[1]])", r"\begin{pmatrix}5\end{pmatrix}"),
    ],
)
def test_boxed_answers_do_not_evaluate_python(
    answer, gold, no_python_parsing, monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    doc = {"answer": gold, "prompt_id": 0, "question_id": 0}
    result = utils_math.process_results(doc, [rf"The answer is \boxed{{{answer}}}."])

    assert result["0_accuracy"] == (0, 0)
    assert list(tmp_path.iterdir()) == []


def test_unparsed_answer_does_not_reach_sympy_numeric_evaluation(
    no_python_parsing, monkeypatch, tmp_path
):
    from sympy.parsing import latex

    def cannot_parse(*args, **kwargs):
        raise ValueError("Not a LaTeX expression")

    monkeypatch.setattr(latex, "parse_latex", cannot_parse)
    monkeypatch.chdir(tmp_path)
    assert not math_grader.math_equal(
        math_grader.extract_answer(r"\boxed{answer['unknown']}"), "5"
    )
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "answer, gold",
    [
        (r"\frac{1}{2}", "0.5"),
        ("x+x", "2x"),
        ("2.0", "2"),
    ],
)
def test_valid_boxed_answers_still_match(answer, gold):
    doc = {"answer": gold, "prompt_id": 0, "question_id": 0}
    result = utils_math.process_results(doc, [rf"\boxed{{{answer}}}"])
    assert result["0_accuracy"] == (0, 1)


@pytest.mark.parametrize(
    "answer, gold",
    [
        ("Matrix([[1, 2], [3, 4]])", r"\begin{pmatrix}1&2\\3&4\end{pmatrix}"),
        ("Matrix([[-1.5], [+2e-1]])", r"\begin{pmatrix}-1.5\\0.2\end{pmatrix}"),
    ],
)
def test_numeric_matrices_match_without_python_parsing(answer, gold, no_python_parsing):
    assert math_grader.math_equal(answer, gold)


@pytest.mark.parametrize(
    "answer",
    [
        "Matrix([[1, 2]])",  # Same entries, different shape.
        "Matrix([[1], [2]])extra",  # The entire expression must match.
        "Matrix([[1], [unknown]])",  # Every entry must be numeric.
    ],
)
def test_invalid_matrices_do_not_match(answer, no_python_parsing):
    assert not math_grader.math_equal(answer, r"\begin{pmatrix}1\\2\end{pmatrix}")


@pytest.mark.parametrize(
    "answer, gold",
    [
        ("5**2", "25"),
        ("2*10**3", "2000"),
        ("x**2+1", "x^2+1"),
        ("2**-1", r"\frac{1}{2}"),
        ("10^-3", "0.001"),
        ("4**(1/2)", "2"),
        ("2**3**2", "512"),
        ("sqrt(13)", r"\sqrt{13}"),
        ("2*sqrt(3)", r"2\sqrt{3}"),
        ("sqrt((x+1)*(x+2))", r"\sqrt{(x+1)(x+2)}"),
        ("sqrt(2+sqrt(3))", r"\sqrt{2+\sqrt{3}}"),
        ("(-sqrt(3),sqrt(3))", r"(-\sqrt{3},\sqrt{3})"),
        ("log(2)", r"\log 2"),
        ("sin(x)**2", r"\sin^2(x)"),
        ("asin(x)", r"\arcsin(x)"),
    ],
)
def test_plain_text_math_matches_latex(answer, gold):
    assert math_grader.math_equal(answer, gold)


@pytest.mark.parametrize(
    "answer, gold",
    [
        # parse_latex drops an exponent it cannot read, leaving only the base.
        ("5**2", "5"),
        ("x**2+1", "x"),
        ("2*10**3", "20"),
        ("10^-3", "10"),
        ("10^(1/2)", "10"),
        ("5**", "5"),
        ("5**'unknown'", "5"),
        ("sqrt(13", r"\sqrt{13}"),
    ],
)
def test_powers_are_not_truncated_to_their_base(answer, gold):
    assert not math_grader.math_equal(answer, gold)


@pytest.mark.parametrize("template", ["{}", "sqrt({})", "log({})", "2**({})"])
def test_plain_text_rewrite_does_not_execute_answers(template, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    payload = "__import__('pathlib').Path('executed').touch()"
    assert not math_grader.math_equal(template.format(payload), "5")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "prediction, reference",
    [
        ("3628801", "3628800"),
        ("10001", "10000"),
        ("9999", "10000"),
        ("1,000,001", "1000000"),
    ],
)
def test_integers_off_by_one_are_not_equal(prediction, reference):
    assert math_grader.math_equal(prediction, reference) is False


@pytest.mark.parametrize(
    "prediction, reference",
    [
        ("3628800", "3628800"),
        ("10000", "10000"),
        ("1,000,000", "1000000"),
    ],
)
def test_exact_integers_still_match(prediction, reference):
    assert math_grader.math_equal(prediction, reference) is True


@pytest.mark.parametrize(
    "prediction, reference",
    [
        ("1.0001", "1.0"),
        ("10000.5", "10000.0"),
    ],
)
def test_decimal_golds_keep_main_tolerance(prediction, reference):
    """Decimal golds keep main's rel_tol=1e-4; this PR changes integer golds only."""
    assert math_grader.math_equal(prediction, reference) is True
