import pytest
from datasets import Dataset

from lm_eval.tasks.squad_completion.task import SQUADCompletion


DOC = {"text": "The capital of France is", "value": "Paris"}


@pytest.fixture
def task(monkeypatch):
    def download(self, dataset_kwargs=None, **kwargs):
        self.dataset = {"validation": Dataset.from_list([DOC])}

    monkeypatch.setattr(SQUADCompletion, "download", download)
    return SQUADCompletion()


def _request_kwargs(task):
    return task.construct_requests(DOC, DOC["text"])[0].arguments[1]


def test_requests_stop_at_newline_after_48_tokens_by_default(task):
    gen_kwargs = _request_kwargs(task)

    assert gen_kwargs["until"] == ["\n"]
    assert gen_kwargs["max_gen_toks"] == 48


def test_partial_override_keeps_other_task_defaults(task):
    task.set_config(key="generation_kwargs", value={"max_gen_toks": 96}, update=True)
    gen_kwargs = _request_kwargs(task)

    assert gen_kwargs["max_gen_toks"] == 96
    assert gen_kwargs["until"] == ["\n"]
    assert gen_kwargs["do_sample"] is False
