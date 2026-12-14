import pytest

from lm_eval.tasks.score.math.math_grader import (
    _check_antlr_version,
    extract_answer,
    math_equal,
)


def _has_math_deps() -> bool:
    try:
        _check_antlr_version()
        import sympy  # noqa: F401
    except (ImportError, RuntimeError):
        return False
    return True


requires_math_deps = pytest.mark.skipif(
    not _has_math_deps(),
    reason="score math_equal requires sympy and antlr4-python3-runtime==4.11.0",
)


@requires_math_deps
@pytest.mark.parametrize(
    "prediction, reference",
    [
        pytest.param(r"\frac{1}{23}", r"\frac{12}{3}", id="fraction-brace-boundary"),
        pytest.param(r"\frac{11}{2}", r"\frac{1}{12}", id="hendrycks-frac-11-2-vs-1-12"),
        pytest.param(r"\frac{31}{6}", r"\frac{3}{16}", id="hendrycks-frac-31-6-vs-3-16"),
        pytest.param(r"\frac{33}{2}", r"\frac{3}{32}", id="hendrycks-frac-33-2-vs-3-32"),
        pytest.param("(x+1)*2", "x+1*2", id="operator-precedence-parens"),
        pytest.param("(1, 2)", "(1, 2]", id="open-vs-half-open-interval"),
        pytest.param("[1, 2]", "[1, 2)", id="closed-vs-half-open-interval"),
        pytest.param("(1, 2)", "[1, 2]", id="open-vs-closed-interval"),
        pytest.param("2, 1", "(1, 2)", id="bare-pair-wrong-order"),
        pytest.param("1, 2", "(1, 2]", id="bare-pair-vs-half-open"),
        pytest.param("1, 2", "[1, 2]", id="bare-pair-vs-closed-interval"),
        pytest.param(r"\sqrt{2}3", r"\sqrt{23}", id="sqrt-brace-boundary"),
        pytest.param("1/(x+2)", "1/x+2", id="denominator-parens"),
    ],
)
def test_math_equal_rejects_delimiter_mangled_non_equivalents(prediction, reference):
    assert not math_equal(prediction, reference)


@requires_math_deps
@pytest.mark.parametrize(
    "prediction, reference",
    [
        pytest.param(r"\frac{1}{2}", "0.5", id="fraction-decimal"),
        pytest.param("(x+1)*2", "2*x+2", id="algebraic-equivalent"),
        pytest.param("(1, 2)", "(1, 2)", id="same-open-interval"),
        pytest.param("[1, 2]", "[1, 2]", id="same-closed-interval"),
        pytest.param("9, 11", "(9, 11)", id="bare-pair-vs-tuple"),
        pytest.param("0.5, 1", r"(\frac12, 1)", id="bare-pair-symbolic-component"),
        pytest.param(r"\left(1, 2\right]", "(1, 2]", id="left-right-interval"),
        pytest.param("Interval.Lopen(1, 2)", "(1, 2]", id="sympy-interval-format"),
        pytest.param("(42)", "42", id="scalar-outer-parens"),
        pytest.param("[42]", "42", id="scalar-outer-brackets"),
    ],
)
def test_math_equal_accepts_true_equivalents(prediction, reference):
    assert math_equal(prediction, reference)


def test_extract_answer_supports_boxed_and_fbox():
    assert extract_answer(r"Therefore \boxed{42}.") == "42"
    assert extract_answer(r"Therefore \fbox{42}.") == "42"
    assert extract_answer(r"Answer: \fbox{\frac{3}{4}}") == r"\frac{3}{4}"
    assert (
        extract_answer(r"Draft \fbox{1}, final \boxed{\frac{1}{2}}") == r"\frac{1}{2}"
    )
    assert extract_answer("No boxed answer here") is None
