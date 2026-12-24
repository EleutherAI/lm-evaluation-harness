import pytest
from datasets import Dataset

from lm_eval.tasks.fda.task import FDA
from lm_eval.tasks.swde.task import SWDE


@pytest.mark.parametrize("task_cls", [FDA, SWDE])
def test_extraction_requests_honor_generation_overrides(task_cls, monkeypatch):
    doc = {"text": "Extract the amount.", "value": "42"}

    def download(self, dataset_kwargs=None):
        self.dataset = {"validation": Dataset.from_list([doc])}

    monkeypatch.setattr(task_cls, "download", download)
    task = task_cls()
    default = task.construct_requests(doc, "prompt")[0]
    assert default.arguments == ("prompt", {"until": ["\n"], "max_gen_toks": 48})

    task.set_config(key="generation_kwargs", value={"max_gen_toks": 96}, update=True)
    request = task.construct_requests(doc, "prompt")[0]
    assert request.arguments == ("prompt", {"until": ["\n"], "max_gen_toks": 96})

    request.arguments[1]["until"].append("stop")
    assert task.config.generation_kwargs["until"] == ["\n"]
