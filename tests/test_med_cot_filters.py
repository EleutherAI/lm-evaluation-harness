"""Answer extraction for the MedQA and MedMCQA zero-shot CoT tasks.

Both tasks ask the model to end with ``Final Answer: X`` and score the letter
pulled out by the configured regex filter. These cases run the filter exactly
as each task YAML declares it.
"""

from pathlib import Path

import pytest

from lm_eval.filters.extraction import RegexFilter
from lm_eval.tasks._yaml_loader import load_yaml


TASKS_DIR = Path(__file__).resolve().parents[1] / "lm_eval" / "tasks"
COT_CONFIGS = [
    pytest.param(TASKS_DIR / "medqa" / "medqa_4options_cot.yaml", id="medqa"),
    pytest.param(TASKS_DIR / "medmcqa" / "medmcqa_cot.yaml", id="medmcqa"),
]


def build_filter(config_path: Path) -> RegexFilter:
    config = load_yaml(config_path, resolve_func=False)
    (pipeline,) = config["filter_list"]
    regex_step = pipeline["filter"][0]
    assert regex_step["function"] == "regex"
    kwargs = {k: v for k, v in regex_step.items() if k != "function"}
    return RegexFilter(**kwargs)


@pytest.mark.parametrize("config_path", COT_CONFIGS)
@pytest.mark.parametrize(
    "response, expected",
    [
        ("Reasoning.\nFinal Answer: B", "B"),
        ("Reasoning.\n**Final Answer:** C", "C"),
        ("Reasoning.\nFinal Answer: **C**", "C"),
        # Markdown bold that closes before the colon
        ("Reasoning.\n**Final Answer**: D", "D"),
        # Sentence case
        ("Reasoning.\nFinal answer: A", "A"),
        # Letter in parentheses
        ("Reasoning.\nFinal Answer: (B)", "B"),
        # The prompt asks for the answer at the end, so the last one counts
        ("Maybe Final Answer: A? No, A is ruled out.\nFinal Answer: D", "D"),
        # A word that starts with a letter is not an answer
        ("Final Answer: As discussed, none of these fit.", "[invalid]"),
        ("No answer given.", "[invalid]"),
    ],
)
def test_cot_answer_extraction(config_path, response, expected):
    assert build_filter(config_path).apply([[response]], [{}]) == [[expected]]
