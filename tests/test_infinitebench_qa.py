from pathlib import Path
from runpy import run_path

import pytest


utils = run_path(Path(__file__).parents[1] / "lm_eval/tasks/infinitebench/utils.py")


@pytest.mark.parametrize(
    ("prediction", "answers", "expected"),
    [
        ("A.J. Smith", ["AJ Smith"], 1.0),
        ("the A-Team", ["A-Team", "another title"], 1.0),
        ("Team", ["A-Team"], 0.0),
        ("A.J. Smith", ["AJ Jones"], 0.5),
    ],
)
def test_longbook_qa_en_removes_punctuation_before_articles(
    prediction, answers, expected
):
    score = utils["process_results_qa_en"]({"answer": answers}, [prediction])
    assert score["score"] == pytest.approx(expected)


@pytest.mark.parametrize(
    ("prediction", "answers", "expected"),
    [
        ("“长安”", ["长安"], 1.0),
        ("长安", ["南京", "‘长安’"], 1.0),
        ("‘长江’", ["“长安”"], 0.5),
        ("“春天”", ["“冬季”"], 0.0),
        ("“”", ["“”"], 0.0),
        # Lowercasing before punctuation removal preserves the final sigma.
        ("ΟΣ-Α", ["οςα"], 1.0),
    ],
)
def test_longbook_qa_chn_normalization(prediction, answers, expected):
    score = utils["process_results_qa_chn"]({"answer": answers}, [prediction])
    assert score["score"] == pytest.approx(expected)
