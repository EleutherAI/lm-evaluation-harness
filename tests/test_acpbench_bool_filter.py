from pathlib import Path

import pytest

from lm_eval.filters.extraction import RegexFilter
from lm_eval.tasks._yaml_loader import load_yaml


BOOL_DIR = Path(__file__).parents[1] / "lm_eval/tasks/acpbench/boolq_cot_2shot"
BOOL_CONFIGS = sorted(BOOL_DIR.glob("*.yaml"))


def _extract(config_path: Path, response: str) -> str:
    """Run a response through the config's own `extract-yes-no` regex."""
    config = load_yaml(config_path, resolve_func=False)
    kwargs = dict(config["filter_list"][0]["filter"][0])
    assert kwargs.pop("function") == "regex"
    return RegexFilter(**kwargs).apply([[response]], [{}])[0][0].lower()


@pytest.mark.parametrize("config_path", BOOL_CONFIGS, ids=lambda path: path.stem)
@pytest.mark.parametrize(
    "ending", ["{}.", "{}", "{}\n", "**{}**", "{}. The state was checked."]
)
def test_final_answer_of_own_fewshot_examples(config_path, ending):
    """The final answer is read whole, whatever comes before or after it."""
    samples = load_yaml(config_path, resolve_func=False)["fewshot_config"]["samples"]
    assert len(samples) == 2
    for sample in samples:
        reasoning, answer = sample["answer"].split("**Final Answer**: ")
        answer = answer.strip(" .")
        response = f"There is no loop. {reasoning}**Final Answer**: " + ending
        assert _extract(config_path, response.format(answer)) == answer.lower()


@pytest.mark.parametrize(
    "response, expected",
    [
        # examples from ACPBench's GettingStarted.md that state a yes or no
        ("... Therefore, the answer is Yes", "yes"),
        ("... the answer is Yes", "yes"),
        ("Yes", "yes"),
        ("The answer is yes", "yes"),
        ("There is no loop. The final answer is $\\boxed{\\text{Yes}}$.", "yes"),
        ("There is no loop. Therefore, $\\boxed{Yes}$.", "yes"),
        ("There is no loop. Final Answer \u2014 Yes", "yes"),
        ("The ferry is empty, yes. The answer should be no.", "no"),
        ("There is no loop. Final Answer: Yes it is applicable.", "yes"),
        ("There is no loop. Final Answer: _YES_", "yes"),
        ("There is no loop. __Final Answer__: __Yes__.", "yes"),
        ("There is no loop. __Answer__: __Yes__.", "yes"),
        # the last stated answer wins
        ("The answer is no. Wait, c1 is on board. The answer is yes.", "yes"),
        # a yes/no that runs into other words is not an answer
        ("Final Answer: Yes.\n\nChecking the answer: no other block is on it.", "yes"),
        ("Final Answer: Yes. The answer is no longer in doubt.", "yes"),
        ("Final Answer: No.\nThe expected answer is yes/no.", "no"),
        ("Final Answer: Yes.\nAnswer: no-op.", "yes"),
        ("Final Answer: Yes.\nThe answer is no if c0 moves.", "yes"),
        ("Final Answer: No.\nThe answer is yes only if c0 moves.", "no"),
        ("Final Answer: No.\nThe answer would be yes if c0 moved.", "no"),
        ("The ferry is empty, yes, but the answer is no because it is at l1.", "no"),
        # without a stated answer, the first yes/no word
        ("No. The ferry is at l1, yes, but it is empty.", "no"),
        ("There is NO loop. Yes.", "yes"),
        ("I do not know.", "[invalid]"),
        ("Final Answer: " + r"\_" * 40, "[invalid]"),
    ],
)
def test_answer_phrases(response, expected):
    """Common ways to state the answer, and responses without one."""
    assert _extract(BOOL_CONFIGS[0], response) == expected
