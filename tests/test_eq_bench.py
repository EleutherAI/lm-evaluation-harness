from pathlib import Path
from runpy import run_path

import pytest


score = run_path(Path(__file__).parents[1] / "lm_eval/tasks/eq_bench/utils.py")[
    "calculate_score_fullscale"
]

DOC = {
    "reference_answer_fullscale": repr(
        {
            "emotion1": "Remorseful",
            "emotion2": "Indifferent",
            "emotion3": "Affectionate",
            "emotion4": "Annoyed",
            "emotion1_score": 0,
            "emotion2_score": "6",
            "emotion3_score": 0,
            "emotion4_score": "7",
        }
    )
}


@pytest.mark.parametrize(
    "answer",
    [
        "Remorseful: 0\nIndifferent: 6\nAffectionate: 0\nAnnoyed: 7",
        "remorseful: 0\nINDIFFERENT: 6\nAffectionate: 0\nannoyed: 7",
        "Remorseful: #0\nIndifferent: #6\nAffectionate: #0\nAnnoyed: #7",
        "**Remorseful:** 0\n**Indifferent**: 6\nAffectionate: **0**\nAnnoyed: 7",
    ],
)
def test_eq_bench_accepts_reference_parser_formatting(answer):
    assert score(DOC, [answer]) == {"eqbench": 100, "percent_parseable": 100}


def test_eq_bench_scores_case_insensitive_labels():
    # Only the final rating differs, by 6 points on the linear branch.
    answer = "remorseful: 0\nindifferent: 6\naffectionate: 0\nannoyed: 1"
    assert score(DOC, [answer]) == {
        "eqbench": pytest.approx(55.138),
        "percent_parseable": 100,
    }


@pytest.mark.parametrize("last_label", ["Annoyance", "REMORSEFUL"])
def test_eq_bench_still_requires_four_distinct_reference_emotions(last_label):
    answer = f"Remorseful: 0\nIndifferent: 6\nAffectionate: 0\n{last_label}: 7"
    assert score(DOC, [answer]) == {"eqbench": 0, "percent_parseable": 0}
