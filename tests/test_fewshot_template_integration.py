"""Offline integration tests for few-shot template overrides and chat formatting."""

import datasets
import pytest

from lm_eval.api.task import ConfigurableTask


@pytest.fixture
def templated_task():
    def make_dataset(**kwargs):
        return {
            "train": datasets.Dataset.from_list(
                [
                    {
                        "question": "one plus one",
                        "answer": "2",
                        "category": "training",
                        "prefix": "Reason:",
                    }
                ]
            ),
            "test": datasets.Dataset.from_list(
                [
                    {
                        "question": "two plus two",
                        "answer": "4",
                        "category": "arithmetic",
                        "prefix": "Final:",
                    }
                ]
            ),
        }

    task = ConfigurableTask(
        config={
            "task": "fewshot_template_integration",
            "custom_dataset": make_dataset,
            "training_split": "train",
            "test_split": "test",
            "num_fewshot": 1,
            "output_type": "generate_until",
            "generation_kwargs": {"until": ["\n"]},
            "description": "Category: {{ category }}\n\n",
            "doc_to_text": "Question: {{ question }}",
            "doc_to_target": "{{ answer }}",
            "fewshot_config": {
                "split": "train",
                "doc_to_text": "Example: {{ question }}",
                "doc_to_target": "Result {{ answer }}",
                "gen_prefix": "{{ prefix }}",
                "target_delimiter": " => ",
                "fewshot_delimiter": "\n---\n",
            },
        }
    )
    task.set_fewshot_seed(42)
    return task


def test_fewshot_overrides_render_only_demonstrations(templated_task):
    doc = templated_task.eval_docs[0]
    context = templated_task.fewshot_context(
        doc, num_fewshot=1, system_instruction="Follow the format."
    )

    assert context == (
        "Follow the format.\n\nCategory: arithmetic\n\n"
        "Example: one plus one => Reason: Result 2\n---\n"
        "Question: two plus two"
    )


def test_zero_shot_uses_only_evaluation_template(templated_task):
    context = templated_task.fewshot_context(templated_task.eval_docs[0], num_fewshot=0)

    assert context == "Category: arithmetic\n\nQuestion: two plus two"


@pytest.mark.parametrize(
    ("multiturn", "expected_messages"),
    [
        (
            True,
            [
                {"role": "user", "content": "Example: one plus one"},
                {"role": "assistant", "content": "Reason: Result 2"},
                {"role": "user", "content": "Question: two plus two"},
            ],
        ),
        (
            False,
            [
                {
                    "role": "user",
                    "content": (
                        "Example: one plus one => Reason: Result 2\n---\n"
                        "Question: two plus two"
                    ),
                }
            ],
        ),
    ],
    ids=["multiturn", "singleturn"],
)
def test_chat_template_receives_rendered_fewshot_overrides(
    templated_task, multiturn, expected_messages
):
    captured = []

    def chat_template(messages, *, add_generation_prompt):
        captured.append((messages, add_generation_prompt))
        return "rendered chat"

    context = templated_task.fewshot_context(
        templated_task.eval_docs[0],
        num_fewshot=1,
        system_instruction="Follow the format.",
        apply_chat_template=True,
        fewshot_as_multiturn=multiturn,
        chat_template=chat_template,
    )

    assert context == "rendered chat"
    assert captured == [
        (
            [
                {
                    "role": "system",
                    "content": "Follow the format.\n\nCategory: arithmetic\n\n",
                },
                *expected_messages,
            ],
            True,
        )
    ]
