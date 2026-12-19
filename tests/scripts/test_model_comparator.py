import runpy
import sys

import pytest


pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("pandas")
import lm_eval.evaluator


def run_comparator(monkeypatch, hf, vllm):
    def evaluate(model, **kwargs):
        return {"results": {"hf": hf, "vllm": vllm}[model]}

    monkeypatch.setattr(lm_eval.evaluator, "simple_evaluate", evaluate)
    monkeypatch.setattr(sys, "argv", ["model_comparator.py", "--device", "cpu"])
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    return runpy.run_module("scripts.model_comparator", run_name="__main__")


def test_compare_by_task_name(monkeypatch):
    high = {"acc,none": 0.8, "acc_stderr,none": 0.03}
    low = {"acc,none": 0.7, "acc_stderr,none": 0.04}
    result = run_comparator(
        monkeypatch,
        hf={"arc_easy": high, "hellaswag": high},
        vllm={"hellaswag": high, "arc_easy": low},
    )
    table = result["df"].set_index("Task")
    assert table.loc["arc_easy", "Z-Score"] == pytest.approx(2)
    assert table.loc["arc_easy", "P-Value"] == pytest.approx(0.04550026)
    assert table.loc["hellaswag", "P-Value"] == pytest.approx(1)


def test_comparator_rejects_mismatched_tasks(monkeypatch):
    with pytest.raises(ValueError, match="hellaswag"):
        run_comparator(monkeypatch, hf={"arc_easy": {}}, vllm={"hellaswag": {}})
