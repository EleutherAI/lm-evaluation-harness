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
        ("(3,4]", "The answer is (3,4]."),
        (r"\frac{1}{2}", r"答案：\frac{1}{2}"),
        ("x - 3z = 0", "The answer is x - 3z = 0."),
        ("42", r"\boxed{17} then \boxed{42}"),
    ],
)
def test_agieval_normalizes_math_and_extracts_model_answers(gold, prediction):
    assert process_results({"answer": gold}, [prediction]) == {"acc": 1}
