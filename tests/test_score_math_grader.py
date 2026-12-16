import pytest


# math_grader needs sympy and antlr4-python3-runtime==4.11.0 (the [math] extra).
pytest.importorskip("sympy", reason="needs the [math] extra")
pytest.importorskip("antlr4", reason="needs the [math] extra")

from lm_eval.tasks.score.math.math_grader import math_equal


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
    assert math_equal(prediction, reference) is False


@pytest.mark.parametrize(
    "prediction, reference",
    [
        ("3628800", "3628800"),
        ("10000", "10000"),
        ("1,000,000", "1000000"),
    ],
)
def test_exact_integers_still_match(prediction, reference):
    assert math_equal(prediction, reference) is True


@pytest.mark.parametrize(
    "prediction, reference",
    [
        ("1.0001", "1.0"),
        ("10000.5", "10000.0"),
    ],
)
def test_decimal_golds_keep_main_tolerance(prediction, reference):
    """Decimal golds keep main's rel_tol=1e-4; this PR changes integer golds only."""
    assert math_equal(prediction, reference) is True
