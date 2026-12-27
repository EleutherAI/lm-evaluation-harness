from pathlib import Path

import pytest

from lm_eval.tasks._yaml_loader import load_yaml
from lm_eval.tasks.nq_open.utils import process_results


NQ_OPEN_CONFIG = (
    Path(__file__).parents[1] / "lm_eval" / "tasks" / "nq_open" / "nq_open.yaml"
)


@pytest.mark.parametrize(
    "answers, reply, expected",
    [
        # a dot or comma inside the answer
        (["R. H. Thomson"], "R. H. Thomson", 1),
        (["September 8, 2017"], "september 8, 2017.", 1),
        (["R. H. Thomson"], "R", 0),
        # models that go on after the answer
        (["Paris"], "Paris. It is the capital of France", 1),
        (["London", "London, United Kingdom"], "London, England", 1),
        # several accepted answers, articles and case
        (["the Dome of the Rock", "Mount Moriah"], "The dome of the rock", 1),
        (["Paris"], "Lyon, not Paris", 0),
        (["Paris"], "", 0),
    ],
)
def test_nq_open_reply(answers, reply, expected):
    assert process_results({"answer": answers}, [reply])["exact_match"] == expected


def test_nq_open_does_not_stop_inside_an_answer():
    config = load_yaml(NQ_OPEN_CONFIG, resolve_func=False)
    assert config["generation_kwargs"]["until"] == ["\n"]
