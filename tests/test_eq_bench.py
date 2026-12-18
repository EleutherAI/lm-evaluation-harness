import pytest

from lm_eval.tasks.eq_bench.multilingual.utils import calculate_score_fullscale


@pytest.mark.parametrize("emotion", ["Rebel·lió", "Il·luminació"])
def test_catalan_middle_dot_in_emotion(emotion):
    reference = {
        "emotion1": emotion,
        "emotion1_score": 7,
        "emotion2": "Por",
        "emotion2_score": 2,
        "emotion3": "Alegria",
        "emotion3_score": 0,
        "emotion4": "Tristesa",
        "emotion4_score": 1,
    }
    doc = {"reference_answer_fullscale": repr(reference)}
    response = f"{emotion}: 7\nPor: 2\nAlegria: 0\nTristesa: 1"

    assert calculate_score_fullscale(doc, [response]) == {
        "eqbench": 100,
        "percent_parseable": 100,
    }
