from pathlib import Path

import datasets
import pytest

from lm_eval.api.task import ConfigurableTask
from lm_eval.tasks._yaml_loader import load_yaml


# Any of the generated `bigbench_*_generate_until` configs: they all include
# `generate_until_template_yaml`, which holds the scoring under test.
TASK_CONFIG = (
    Path(__file__).parents[1]
    / "lm_eval"
    / "tasks"
    / "bigbench"
    / "generate_until"
    / "simple_arithmetic_json.yaml"
)

# Rows shaped like hails/bigbench `simple_arithmetic_json_zero_shot`.
DOCS = [
    {
        "idx": 0,
        "inputs": "Q: 1 + 4 =",
        "targets": ["5"],
        "multiple_choice_targets": [],
        "multiple_choice_scores": [],
    },
    {
        "idx": 1,
        "inputs": "Q: 3 + 9 =",
        "targets": ["12"],
        "multiple_choice_targets": [],
        "multiple_choice_scores": [],
    },
]


@pytest.fixture(scope="module")
def task():
    config = load_yaml(TASK_CONFIG, resolve_func=False)
    config.pop("tag", None)
    config["custom_dataset"] = lambda **kwargs: datasets.DatasetDict(
        {"default": datasets.Dataset.from_list(DOCS)}
    )
    return ConfigurableTask(config=config)


def exact_match(task, doc, generation):
    return task.process_results(doc, [generation])["exact_match"]


def test_answer_in_the_fewshot_format_scores_full_marks(task):
    # A few-shot prompt shows each example's answer after target_delimiter
    # ("Q: 1 + 4 = 5"), so a model that follows the format answers " 5", not "5".
    prompt = task.fewshot_context(DOCS[0], num_fewshot=1)
    example = prompt.split(task.config.fewshot_delimiter)[0]
    shot = next(doc for doc in DOCS if example.startswith(doc["inputs"]))
    shown_answer = example[len(shot["inputs"]) :]
    assert shown_answer == " " + shot["targets"][0]
    assert exact_match(task, shot, shown_answer) == 1.0


@pytest.mark.parametrize("generation", ["12", " 12", " 12\n", "\n12 ", " 12."])
def test_whitespace_around_the_answer_is_ignored(task, generation):
    assert exact_match(task, DOCS[1], generation) == 1.0


@pytest.mark.parametrize("generation", [" 13", " 1 2", " 12 apples", " "])
def test_wrong_answers_still_score_zero(task, generation):
    assert exact_match(task, DOCS[1], generation) == 0.0
