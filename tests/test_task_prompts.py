from pathlib import Path

import pytest
from datasets import Dataset

from lm_eval.api.task import ConfigurableTask
from lm_eval.tasks._yaml_loader import load_yaml
from lm_eval.utils import apply_template


TASKS_DIR = Path(__file__).parents[1] / "lm_eval" / "tasks"


@pytest.mark.parametrize(
    "config_path, doc",
    [
        (
            "arc/arc_challenge_chat.yaml",
            {"question": "Q?", "choices": {"text": ["a", "b", "c", "d"]}},
        ),
        ("jsonschema_bench/jsonschema_bench_easy.yaml", {"json_schema": "{}"}),
        ("jsonschema_bench/jsonschema_bench_medium.yaml", {"json_schema": "{}"}),
        ("jsonschema_bench/jsonschema_bench_hard.yaml", {"json_schema": "{}"}),
    ],
)
def test_doc_to_text_renders_real_newlines(config_path, doc):
    r"""A single-quoted YAML '\n' reaches the model as a backslash and an 'n'."""
    config = load_yaml(TASKS_DIR / config_path, resolve_func=False)
    prompt = apply_template(config["doc_to_text"], doc)

    assert "\\n" not in prompt
    assert "\n" in prompt


def test_wsc273_preserves_the_suffix_after_the_pronoun():
    config = load_yaml(TASKS_DIR / "wsc273/default.yaml")
    text = "Sam thanked Jo because she helped."
    doc = {
        "text": text,
        "pronoun": "she",
        "pronoun_loc": text.index("she"),
        "options": ["Sam", "Jo"],
        "label": 1,
    }
    config["custom_dataset"] = lambda **kwargs: {"test": Dataset.from_list([doc])}
    task = ConfigurableTask(config=config)
    task.build_all_requests()

    assert [request.args for request in task.instances] == [
        ("Sam thanked Jo because Sam", " helped."),
        ("Sam thanked Jo because Jo", " helped."),
    ]
