"""Metrics that return a dict, such as HF ``evaluate``'s ``bertscore`` (#1302)."""

import json

import numpy as np

import lm_eval
from lm_eval.api.task import _scalar_metric_values
from lm_eval.tasks import TaskManager


BERTSCORE_LIKE = {
    "precision": [0.5],
    "recall": [0.25],
    "f1": [0.75],
    "hashcode": "bert-base-uncased_L5_no-idf_version=0.3.10(hug_trans=4.10.3)",
}


def test_one_item_lists_are_unwrapped_and_text_is_dropped():
    assert _scalar_metric_values("bertscore", BERTSCORE_LIKE) == {
        "precision": 0.5,
        "recall": 0.25,
        "f1": 0.75,
    }


def test_plain_numbers_are_unchanged():
    values = {"f1": 0.5, "count": 3, "ok": True}
    assert _scalar_metric_values("m", values) == values


def test_numpy_values_are_unwrapped():
    out = _scalar_metric_values("m", {"a": np.array([0.5]), "b": [np.float32(0.25)]})
    assert out == {"a": 0.5, "b": 0.25}


def test_longer_lists_are_left_alone():
    values = {"counts": [1, 2, 3, 4]}
    assert _scalar_metric_values("m", values) == values


def _write_task(tmp_path, metric_name):
    (tmp_path / "data.jsonl").write_text(
        "\n".join(
            json.dumps({"question": f"q{i}", "answer": f"a{i}"}) for i in range(4)
        )
    )
    (tmp_path / "dict_metric.py").write_text(
        "def bertscore_like(references, predictions, **kwargs):\n"
        "    n = len(predictions)\n"
        '    return {"precision": [0.5] * n, "recall": [0.5] * n, "f1": [0.5] * n,\n'
        '            "hashcode": "model_L5_version=1"}\n'
    )
    (tmp_path / "dict_metric_task.yaml").write_text(
        "task: dict_metric_task\n"
        "dataset_path: json\n"
        "dataset_kwargs:\n"
        "  data_files:\n"
        f"    test: {tmp_path / 'data.jsonl'}\n"
        "test_split: test\n"
        "output_type: generate_until\n"
        'doc_to_text: "{{question}}"\n'
        'doc_to_target: "{{answer}}"\n'
        "generation_kwargs:\n"
        '  until: ["\\n"]\n'
        "metric_list:\n"
        f"  - metric: !function dict_metric.{metric_name}\n"
        "    aggregation: mean\n"
        "    higher_is_better: true\n"
        "metadata:\n"
        "  version: 0.0\n"
    )


def test_bertscore_like_metric_completes_an_evaluation(tmp_path):
    _write_task(tmp_path, "bertscore_like")
    results = lm_eval.simple_evaluate(
        model="dummy",
        tasks=["dict_metric_task"],
        task_manager=TaskManager(include_path=str(tmp_path)),
        limit=4,
        bootstrap_iters=0,
    )["results"]["dict_metric_task"]
    assert results["f1,none"] == 0.5
    assert results["precision,none"] == 0.5
    assert results["recall,none"] == 0.5
    assert not any(key.startswith("hashcode") for key in results)


def test_zero_dimensional_arrays_are_unwrapped():
    out = _scalar_metric_values("m", {"a": np.array(0.5), "b": np.array(True)})
    assert out == {"a": 0.5, "b": True}
