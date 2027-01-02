from fractions import Fraction

import pytest

from lm_eval.tasks.adversarial_mwp.scoring import (
    extract_answer,
    is_correct,
    reference_answer,
    reference_correct,
)


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("The answer is that Sam runs 132 miles in 6 days.", "132"),
        ("Ari makes a profit of $78 by selling 13 hats.", "78"),
        ("That takes 95 minutes longer to walk 19 miles.", "95"),
        ("In total Lee worked 290 hours over 5 weeks.", "290"),
        ("She needs 42 hours to finish the remaining 7 jobs.", "42"),
        ("The final answer is that Kim has 18 songs on an mp3 player.", "18"),
        (r"She pays $\boxed{\$62}$ in a 31-day month.", "62"),
        (r"They earn \(\boxed{144}\) dollars during an 8-hour day.", "144"),
        ("She bought 6 items. The answer is **12**. Check step 3.", "12"),
        ("I first got 8. FINAL ANSWER: (0). Step 3 confirms it.", "0"),
        ("The answer is 8. Final answer: 16.", "16"),
        ("The answer is 4. The answer is 4.0.", "4"),
        ("The answer is that Dr. Ray saw 23 patients in 2 hours.", "23"),
        ("The answer is 15, which is 3 less than before.", "15"),
        ("The final answer is that there are **four chairs** left.", "4"),
        ("The answer is twelve.", "12"),
        ("The answer is 31, which can be written as 31.", "31"),
        ("The answer is (the number). The total is 37.", "37"),
        ("Give a result like 'the answer is 8'. The sum is 21.", "21"),
        ('Lee picked 17 apples, not "the answer is 3".', "17"),
        ("So, if you sell 1,300 apples, you will earn $26.", "26"),
        (r"The answer is \(22\), written as \(22\) or simply \(22\).", "22"),
        ("Each child gets 19 books. The answer is (number of books).", "19"),
        ("7 * 13 = 91.\n#### 91\nUsing 7 groups.", "91"),
        ("#### Step 1: Count\nThe answer is 42.", "42"),
        ("8 * 125 = 1,000.", "1000"),
        ("The answer is 2 + 3 = 5.", "5"),
        (r"The answer is \(3 + 5 = 8\) rows in 2 blocks.", "8"),
        (r"An earlier step (18. Final answer: 25.", "25"),
        (r"\[\boxed{\text{The answer is } 25}\]", "25"),
        ("The total is 225. The final answer is (a number).", "225"),
        (
            'The answer is $38. The requested answer is "the answer is (a number)".',
            "38",
        ),
        ("It takes 9 minutes to cook 3 eggs.\nTherefore, the answer is (number).", "9"),
        (
            "State the final answer:\nAfter buying 3 and 6, she has 9. The answer is 9.",
            "9",
        ),
        (r"Final answer: \[\boxed{-\frac{3}{4}}\] kg", "-3/4"),
        (r"\fbox{\dfrac{12}{30}}", "2/5"),
        (r"The answer is \(-.25\) meters.", "-1/4"),
        ("#### −€1,200,030.50", "-1200030.50"),
        ("Answer = -6 / 8 cups.", "-3/4"),
        ("The answer is +10.5%.", "10.5"),
        ("The price for 7 tickets is $42.", "42"),
        (r"The total over a 5-week period is \(85\) hours.", "85"),
        ("Mira spent $14. The answer is indeed (a number).", "14"),
        ("The return is $50 if they sell 10 hats.", "50"),
        ("Final answer:\n\\[\n 1/4\n\\]", "1/4"),
        ("The answer is 1.25e3 g.", "1250"),
        (r"\boxed {\text{90 miles}} after 3 hours.", "90"),
    ],
)
def test_extract_answer(response, expected):
    assert extract_answer(response) == Fraction(expected)


@pytest.mark.parametrize(
    "response",
    [
        "",
        "No answer",
        "Use 9 boxes. The answer is unknown.",
        "6 + 3 =",
        "6 + 3 = 9. Final answer:",
        r"We got 9, so \boxed{9",
        r"Final answer: \[9",
        "The answer is (9",
        "The answer is 3 + 6 =",
        "The answer is 3 + 6 = (9",
        "The answer is 3 + 6 = 9 +",
        "After 3 steps:\n\\[\n3 + 6 = 9",
        "The answer is 9 /",
        "The answer is 9 or 12.",
        "The answer is two hundred.",
        "The answer is six or nine.",
        "The answer is one of two choices.",
        "The answer is one half.",
        "The answer is two thirds.",
        "The answer is two cats and three dogs.",
        "The answer is one million.",
        "\\[\n\\begin{align*}\nx &= 5 + 4\n&= 9",
        "If we use 9 colors, there is no solution.",
        "Give a result like ‘the answer is 9’.",
        "The answer is 9, written as 9 or 10.",
        "The answer is 9 divided by 9.",
        "There are 9 pencils and 12 erasers.",
        "The answer is 9. The answer is 12.",
        "Final answer: 9.\n#### 12",
        r"\boxed{9} or \boxed{12}",
        r"\boxed{3 + 6}",
        r"\boxed{\frac{3}{0}}",
        r"\boxed{\frac{3}{n}}",
        r"\boxed{2\frac{3}{4}}",
        r"\boxed{3 + x}",
        "The answer is 3 ×",
        "#### 5e+.",
        "The answer is 10 divided by 2.",
        "The answer is 3 over 4.",
        "#### 9/0",
        "#### 9,12",
        "#### 9.1.2",
        "#### 9,1234",
        "#### 9e999999",
        "The answer is between 9 and 12.",
        "A new mp3 player.",
    ],
)
def test_unresolved_answer_is_incorrect(response):
    assert extract_answer(response) is None
    assert not is_correct(response, "9")


def test_selection_does_not_depend_on_target():
    response = "The answer is 24 miles in 3 hours."
    assert is_correct(response, "24")
    assert not is_correct(response, "3")


def test_rounding_and_large_integers():
    assert is_correct("7", "7.000000000000001")
    assert is_correct("1/3", "0.33")
    assert is_correct("2.675", "2.68")
    assert is_correct("2.665", "2.66")
    assert not is_correct("2.665", "2.67")
    assert is_correct("9007199254740993", "9007199254740993")
    assert not is_correct("9007199254740992", "9007199254740993")


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("No digits", -9999.0),
        ("#### -2.675", 2.67),
        (r"\boxed{18} in 5 days", 5.0),
        ("3/8", 8.0),
        ("$1,234.50", 50.0),
        ("1,234", 1234.0),
    ],
)
def test_reference_extraction(response, expected):
    assert reference_answer(response) == expected


def test_reference_rounds_the_released_json_type():
    assert reference_correct("2.67", "2.675")
    assert not reference_correct("9007199254740993", "9007199254740993")
    assert reference_correct("9007199254740993", "9007199254740993.0")
