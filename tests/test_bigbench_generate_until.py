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


# dyck_languages overrides the template's metric_list: its targets are closing
# brackets only, so it keeps punctuation.
DYCK_CONFIG = TASK_CONFIG.with_name("dyck_languages.yaml")

# Rows shaped like hails/bigbench `dyck_languages_zero_shot`.
DYCK_DOCS = [
    {
        "idx": 0,
        "inputs": "Complete the rest of the sequence, making sure that the "
        "parentheses are closed properly. \n\nInput: { [ [ ]\nOutput:",
        "targets": ["] }"],
        "multiple_choice_targets": [],
        "multiple_choice_scores": [],
    },
    {
        "idx": 1,
        "inputs": "Complete the rest of the sequence, making sure that the "
        "parentheses are closed properly. \n\nInput: ( [ ]\nOutput:",
        "targets": [")"],
        "multiple_choice_targets": [],
        "multiple_choice_scores": [],
    },
]


def load_task(config_path, docs):
    config = load_yaml(config_path, resolve_func=False)
    config.pop("tag", None)
    config["custom_dataset"] = lambda **kwargs: datasets.DatasetDict(
        {"default": datasets.Dataset.from_list(docs)}
    )
    return ConfigurableTask(config=config)


@pytest.fixture(scope="module")
def task():
    return load_task(TASK_CONFIG, DOCS)


@pytest.fixture(scope="module")
def dyck_task():
    return load_task(DYCK_CONFIG, DYCK_DOCS)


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


def dyck_doc(target):
    return next(doc for doc in DYCK_DOCS if doc["targets"] == [target])


@pytest.mark.parametrize(
    ("target", "generation"), [("] }", " ] }"), ("] }", "] }\n"), (")", " )")]
)
def test_dyck_languages_right_brackets_score_full_marks(dyck_task, target, generation):
    assert exact_match(dyck_task, dyck_doc(target), generation) == 1.0


# With punctuation ignored, the first two and the last two would score 1:
# "] }", "} >" and ") ]" all become " ", and ")", "]" and "" all become "".
@pytest.mark.parametrize(
    ("target", "generation"),
    [
        ("] }", " } >"),
        ("] }", " ) ]"),
        ("] }", " ]"),
        ("] }", " ] } )"),
        (")", " ]"),
        (")", ""),
    ],
)
def test_dyck_languages_wrong_brackets_score_zero(dyck_task, target, generation):
    assert exact_match(dyck_task, dyck_doc(target), generation) == 0.0
