import json
import string
from collections import defaultdict
from pathlib import Path

import pytest
from datasets import Dataset, DatasetDict

from lm_eval.api.task import ConfigurableTask
from lm_eval.evaluator_utils import _compute_task_aggregations
from lm_eval.tasks._yaml_loader import load_yaml
from lm_eval.tasks.score.utils import (
    option_order_robustness_process_docs,
    options_consistency_rate,
)


def _results(tmp_path, num_labels, num_options, pick):
    labels = list(string.ascii_uppercase[:num_labels])
    template = tmp_path / "templates.json"
    template.write_text(
        json.dumps({"key": {"prompt": "", "options_format": ""}}), encoding="utf-8"
    )
    docs = Dataset.from_dict(
        {
            "question_id": list(range(num_options)),
            "options": [[f"o{i}" for i in range(num_options)]] * num_options,
            "answer_index": list(range(num_options)),
            "answer": labels[:num_options],
        }
    )
    copies = option_order_robustness_process_docs(docs, str(template), "key", labels)
    return [
        (
            doc["question_id"],
            doc["always_same_option"],
            pick(doc, labels),
            doc["original_answer_index"],
            (doc["answer_index"],),
        )
        for doc in copies
    ], labels


def _perfect(doc, labels):
    return labels[doc["answer_index"]]


def _same_wrong_option(doc, labels):
    gold = doc["original_answer_index"]
    wrong = f"o{(gold + 1) % len(doc['options'])}"
    return labels[doc["options"].index(wrong)]


def _original_gold_letter(doc, labels):
    return labels[doc["original_answer_index"]]


def test_consistency_accepts_legacy_unswapped_copies():
    # Older logs contain an unchanged copy for a label beyond the options.
    results = [(0, "B", "B", 0, (1,)), (0, "E", "A", 0, (0,))]
    assert options_consistency_rate(results, list("ABCDE")) == 1.0


@pytest.mark.parametrize(
    "num_labels,num_options", [(5, 5), (5, 4), (10, 10), (10, 8), (10, 4)]
)
@pytest.mark.parametrize("pick", [_perfect, _same_wrong_option])
def test_consistent_models_score_one(tmp_path, num_labels, num_options, pick):
    results, labels = _results(tmp_path, num_labels, num_options, pick)
    assert options_consistency_rate(results, labels) == pytest.approx(1.0)


@pytest.mark.parametrize("num_labels,num_options", [(5, 5), (10, 10), (10, 4), (10, 3)])
def test_position_bias_scores_zero(tmp_path, num_labels, num_options):
    results, labels = _results(tmp_path, num_labels, num_options, _original_gold_letter)
    assert options_consistency_rate(results, labels) == pytest.approx(0.0)


def test_mmlu_pro_scores_only_available_positions():
    path = (
        Path(__file__).parents[1]
        / "lm_eval/tasks/score/mmlu_pro/score_option_order_robustness_mmlu_pro.yaml"
    )
    config = load_yaml(path)
    docs = Dataset.from_list(
        [
            {
                "question_id": i,
                "question": "Pick the first number.",
                "options": [str(n) for n in range(size)],
                "answer_index": 0,
                "answer": "A",
                "category": "math",
            }
            for i, size in enumerate([4, 10])
        ]
    )
    config.update(
        custom_dataset=lambda **kwargs: DatasetDict(test=docs), validation_split=None
    )
    task = ConfigurableTask(config=config)
    raw_metrics = defaultdict(list)
    for doc in task.eval_docs:
        # Only the ten-choice question has a J position. Miss it deliberately.
        response = "A" if doc["answer"] == "J" else doc["answer"]
        for name, value in task.process_results(doc, [response]).items():
            raw_metrics[name, "none"].append(value)

    metrics, count = _compute_task_aggregations(task, raw_metrics, 0)
    assert metrics["per_option_macro_accuracy_J,none"] == 0.0
    assert count == 14
    for label in "ABCDEFGHIJ":
        assert len(raw_metrics[f"per_option_macro_accuracy_{label}", "none"]) == (
            2 if label in "ABCD" else 1
        )
    for doc in task.eval_docs:
        assert doc["answer"] == doc["always_same_option"]
        assert doc["options"][doc["answer_index"]] == "0"
