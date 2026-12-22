import pytest

from lm_eval.tasks.hrm8k.default import utils as ko_utils
from lm_eval.tasks.hrm8k.en import utils as en_utils


@pytest.mark.parametrize("utils", [ko_utils, en_utils])
@pytest.mark.parametrize(
    "response, expected",
    [
        # Two dollar spans on one line: the answer is the last span, not the
        # text from the first opening to the last closing dollar sign.
        ("넓이는 $12$이고 둘레는 $14$입니다.", "14"),
        ("The area is $12$ and the perimeter is $14$.", "14"),
        ("$x = 3$, so $y = 5$", "5"),
        # Display math reads as one span.
        ("The answer is $$42$$", "42"),
        # A single span is unchanged.
        ("The answer is $7$.", "7"),
        ("$\\frac{1}{2}$", "\\frac{1}{2}"),
        # An escaped dollar sign inside a span does not close it.
        ("She pays $\\$50$.", "\\$50"),
        ("The total is $x = \\$50$.", "\\$50"),
        # A span closes with the delimiter it opened with, so an unclosed $$
        # does not pair with the next single $.
        (
            (
                "$$Expanding gives $65(a^2+c^2) = 65(1+b^2)$. "
                "So $a^2 + c^2 = 1 + b^2$, and $a^2-b^2+c^2 = 1$."
            ),
            "1",
        ),
        # Display math may run over several lines.
        ("The answer is $$\n\\frac{1}{2}\n$$", "\\frac{1}{2}"),
        ("$$\nx = \\frac{1}{2}\n$$", "\\frac{1}{2}"),
        (
            "Expanding gives\n$$\na^2 + c^2 = 1 + b^2\n$$\nso the answer is $7$.",
            "7",
        ),
        # Inline math stays on one line, so currency on two lines is not read
        # as one span and falls back to the last number, as on main.
        ("Apples cost $3 each.\nShe pays $12 in total.", "$12"),
    ],
)
def test_last_dollar_span_is_the_answer(utils, response, expected):
    assert utils.parse_math_answer(response) == expected


@pytest.mark.parametrize("utils", [ko_utils, en_utils])
def test_last_dollar_span_scores_as_exact_match(utils):
    response = "넓이는 $12$이고 둘레는 $14$입니다."
    assert utils.process_results({"answer": 14}, [response]) == {"exact_match": 1}
    assert utils.process_results({"answer": 12}, [response]) == {"exact_match": 0}
    money = "She pays $\\$50$."
    assert utils.process_results({"answer": 50}, [money]) == {"exact_match": 1}


@pytest.mark.parametrize("utils", [ko_utils, en_utils])
def test_boxed_answer_is_unchanged(utils):
    response = "We get $12$ first, then $\\boxed{14}$."
    assert utils.parse_math_answer(response) == "14"
