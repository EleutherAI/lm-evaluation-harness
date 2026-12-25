from pathlib import Path

import pytest

from lm_eval.filters.extraction import RegexFilter
from lm_eval.tasks._yaml_loader import load_yaml


KBL = Path(__file__).parents[1] / "lm_eval" / "tasks" / "kbl"


@pytest.mark.parametrize(
    "path", sorted(KBL.rglob("*_yaml")), ids=lambda p: p.parent.name
)
def test_kbl_extracts_choice_letters(path):
    step = load_yaml(path)["filter_list"][0]["filter"][0]
    filt = RegexFilter(regex_pattern=step["regex_pattern"])
    responses = [
        "Answer: B",
        "CCTV 영상입니다. 답변: B",
        "답변: A입니다.",
        "(B) 또는 A",
        "Cannot answer",
        "답변: ABC",
        "N/A",
        "E",
    ]
    # Only A and B are offered in reasoning tasks. Responsibility ends at D.
    last = "[invalid]" if path.parent.name in {"reasoning", "responsibility"} else "E"
    assert filt.apply([responses], [{}]) == [
        ["B", "B", "A", "B", "[invalid]", "[invalid]", "[invalid]", last]
    ]
    if path.parent.name == "reasoning":
        assert filt.apply([["E와 F의 진술입니다. 답변: B"]], [{}]) == [["B"]]
