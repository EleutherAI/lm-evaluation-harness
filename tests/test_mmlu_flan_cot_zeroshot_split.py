"""Regression tests for the MMLU FLAN-CoT zero-shot split.

The ``mmlu_flan_cot_zeroshot`` variants inherited a template that declared
only ``validation_split`` and no ``test_split``. ``ConfigurableTask.eval_docs``
falls back to the validation split when ``test_split`` is unset, so these
tasks silently scored the small validation set (e.g. 14 anatomy documents)
instead of the full MMLU test set (135 documents). Every other MMLU variant
explicitly evaluates on ``test``.

These tests are fully offline: the dataset download is replaced with a tiny
in-memory stand-in.
"""

from pathlib import Path

import pytest

from lm_eval.api.task import ConfigurableTask
from lm_eval.tasks._yaml_loader import load_yaml


TASKS_DIR = Path(__file__).resolve().parents[1] / "lm_eval" / "tasks"
ZEROSHOT_DIR = TASKS_DIR / "mmlu" / "flan_cot_zeroshot"

MEDICAL_SUBJECTS = [
    "anatomy",
    "clinical_knowledge",
    "college_medicine",
    "medical_genetics",
    "nutrition",
    "professional_medicine",
]


class FakeDataset:
    """Minimal ``datasets.Dataset`` stand-in used by ``ConfigurableTask``."""

    def __init__(self, rows):
        self._rows = rows
        self.features = {key: None for key in rows[0]}

    def __len__(self):
        return len(self._rows)

    def __getitem__(self, index):
        return self._rows[index]

    def keys(self):
        return self._rows[0].keys()


def _mmlu_row(answer: int):
    return {
        "question": "Test question?",
        "choices": ["a first option", "b second", "c third", "d fourth"],
        "answer": answer,
    }


@pytest.mark.parametrize("subject", MEDICAL_SUBJECTS)
def test_medical_flan_cot_zeroshot_declares_test_split(subject):
    config = load_yaml(ZEROSHOT_DIR / f"mmlu_{subject}.yaml", resolve_func=False)
    assert config["test_split"] == "test"


def test_eval_docs_come_from_test_split(monkeypatch):
    config = load_yaml(ZEROSHOT_DIR / "mmlu_anatomy.yaml", resolve_func=False)

    test_rows = [_mmlu_row(i % 4) for i in range(3)]
    validation_rows = [_mmlu_row(0)]
    dev_rows = [_mmlu_row(0)]

    def fake_download(self, dataset_kwargs=None, **kwargs):
        self.dataset = {
            "test": FakeDataset(test_rows),
            "validation": FakeDataset(validation_rows),
            "dev": FakeDataset(dev_rows),
        }

    monkeypatch.setattr(ConfigurableTask, "download", fake_download)

    task = ConfigurableTask(config=config)

    assert task.has_test_docs() is True
    # Before the fix eval_docs fell back to validation (1 document).
    assert len(task.eval_docs) == len(test_rows)
    assert task.eval_docs[0]["question"] == test_rows[0]["question"]
