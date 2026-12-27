"""Exercise SCROLLS metric selection without Hub access."""

from unittest.mock import Mock

import pytest
from datasets import Dataset


pytest.importorskip("transformers")

from lm_eval.tasks.scrolls import task


@pytest.fixture
def local_data(monkeypatch):
    def download(self, *args, **kwargs):
        question = "Which option?"
        answer = "Entailment"
        if self.DATASET_NAME == "quality":
            question += "\n\n(A) Left (B) Right (C) Both (D) Neither"
            answer = "Right"
        data = Dataset.from_list(
            [
                {
                    "id": "q",
                    "pid": "p",
                    "input": question + "\n\nThe passage",
                    "outputs": [answer],
                }
            ]
        )
        self.dataset = {"train": data, "validation": data}

    monkeypatch.setattr(task._SCROLLSTask, "download", download)


@pytest.mark.parametrize("task_class", [task.ContractNLI, task.QuALITY])
def test_local_multiple_choice_metrics_need_no_script(
    local_data, monkeypatch, task_class
):
    def unexpected_download():
        pytest.fail("A local multiple-choice score should not download a metric")

    monkeypatch.setattr(task, "_download_metric", unexpected_download)
    benchmark = task_class()
    doc = benchmark.eval_docs[0]
    requests = benchmark.construct_requests(doc, benchmark.doc_to_text(doc))
    results = [(-0.01 if req.idx == 1 else -10.0, False) for req in requests]
    scores = benchmark.process_results(doc, results)
    assert scores == {"acc": 1.0, "acc_norm": 1.0, "em": 100.0}
    assert {k: fn([scores[k]]) for k, fn in benchmark.aggregation().items()} == scores


@pytest.mark.parametrize("task_class", [task.Qasper, task.GovReport])
def test_generative_tasks_still_load_scrolls_metric(
    local_data, monkeypatch, task_class
):
    monkeypatch.setattr(task, "_download_metric", lambda: "metric.py")
    load = Mock()
    monkeypatch.setattr(task, "load", load)
    benchmark = task_class()
    load.assert_called_once_with("metric.py", config_name=benchmark.DATASET_NAME)
    assert benchmark.metric is load.return_value
