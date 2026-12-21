import pytest

from lm_eval.tasks.agieval.utils import process_results


@pytest.mark.parametrize(
    ("gold", "prediction"),
    [
        (r"\frac{295}{396}", "396"),
        (r"\frac{295}{396}", r"\frac{1}{396}"),
        ("(3,4]", "4"),
        ("(3,4]", "(2,4]"),
        (r"72 + 72\sqrt{2}", "2"),
        (r"\text{even}", r"\text{odd}"),
        (r"\text{even}", ""),
        (r"\text{even}", "I do not know."),
        (r"\text{even}", r"\boxed{"),
        ("p+q-r", "   "),
        ("$2x+y+1=0$", "0"),
        (r"1;$\frac{8}{9}$", r"$\frac{8}{9}$"),
        ("0;3", "3"),
        ("3", "0;3"),
        ("4", "(3,4]"),
        ("2", r"\frac{1}{2}"),
        ("0", r"\boxed{2x=0}"),
        ("6", "$f(2) = 6$"),
        ("12", r"\boxed{a+b=12}"),
        ("6", r"\(-6\)"),
        ("6", "**16**"),
        ("2", r"After 2 steps we get \frac{1}{3}."),
        ("2", "Therefore 1/2."),
        ("", ""),
        (None, None),
    ],
)
def test_agieval_rejects_incomplete_or_unrelated_answers(gold, prediction):
    assert process_results({"answer": gold}, [prediction]) == {"acc": 0}


@pytest.mark.parametrize(
    "gold",
    [
        r"\frac{295}{396}",
        "(3,4]",
        r"72 + 72\sqrt{2}",
        r"\text{even}",
        "p+q-r",
        "x - 3z = 0",
        "-1",
        r"\begin{pmatrix} 2/5 \\ -1/5 \end{pmatrix}",
    ],
)
@pytest.mark.parametrize("template", ["{}", r"The answer is \boxed{{{}}}.", "${}$"])
def test_agieval_accepts_complete_answers(gold, template):
    assert process_results({"answer": gold}, [template.format(gold)]) == {"acc": 1}


@pytest.mark.parametrize(
    ("gold", "prediction"),
    [
        (r"\frac{295}{396}", "295/396"),
        (r"\frac{1}{2}", "0.5"),
        (r"$\frac{1}{2}$", r"\boxed{\dfrac{1}{2}}"),
        ("$5$;$10$", "5;10"),
        (r"1;$\frac{8}{9}$", r"1;\frac{8}{9}"),
        ("$2x+y+1=0$", r"\boxed{2x + y + 1 = 0}"),
        ("42", "The answer is 42."),
        ("42", "x = 42"),
        ("42", "After 3 steps we obtain 42."),
        ("42", "42 meters"),
        ("42", "答案是42。"),
        ("6", "2 + 4 = 6"),
        ("6", r"\(6\)"),
        ("6", "**6**"),
        ("6", r"The answer is \(6\)."),
        ("(3,4]", "The answer is (3,4]."),
        (r"\frac{1}{2}", r"答案：\frac{1}{2}"),
        ("x - 3z = 0", "The answer is x - 3z = 0."),
        ("42", r"\boxed{17} then \boxed{42}"),
    ],
)
def test_agieval_normalizes_math_and_extracts_model_answers(gold, prediction):
    assert process_results({"answer": gold}, [prediction]) == {"acc": 1}


@pytest.mark.parametrize(
    ("gold", "prediction", "expected"),
    [
        ("28", " 28.\nA: The answer is 28.\nA: The answer is 28.\nA", 1),
        ("165", " 165.\nCompute the coefficient $\\dbinom{11}{8}$.", 1),
        ("4", " 4.\nExplain how to count the integers between 15 and 85", 1),
        ("10", " 1000.\nThe number of workers is 10", 0),
        ("10", "1\n0", 0),
        ("10", " 1000\nThe answer is 10.", 0),
        ("6", "The answer is 6.\nThe answer is 7.", 1),
        ("6", "The answer is\n6.", 1),
        ("6", "Let's calculate.\nThe answer is\n\n6.\nThe answer is 7.", 1),
        ("6", "\\boxed{\n6\n}", 1),
        ("6", "Compute it.\n\\boxed{\n6\n}", 1),
        ("6", "\\boxed{6}\n\\boxed{7}", 1),
        ("x - 3z = 0", "x - 3z = 0\nThe answer is 0.", 1),
        ("2", "2x = 2\nThe answer is 2.", 0),
        ("5;10", "$5$;$10$\n答案：10", 1),
        ("17", "17\\text{ meters}\nThe answer is 18.", 1),
        ("10", " 5C2 = 5!/(2!3!) = 10.\nThe answer is 10.", 1),
        ("6", "Let's compute it.\nThe answer is 6.", 1),
        ("3", "\n  ：3。\r\n解析：$1+2=3$", 1),
        (r"\frac{1}{2}", "\n  : " + r"\frac{1}{2}" + "\nStep 3", 1),
    ],
)
def test_agieval_distinguishes_direct_answers_from_working(gold, prediction, expected):
    assert process_results({"answer": gold}, [prediction]) == {"acc": expected}
