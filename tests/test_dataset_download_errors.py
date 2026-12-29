import datasets
import pytest

from lm_eval.api import task as task_module
from lm_eval.api.task import ConfigurableTask
from lm_eval.config.task import TaskConfig


def _task():
    # Bypass __init__ (which downloads): download() only needs config + paths.
    task = object.__new__(ConfigurableTask)
    task._config = TaskConfig(
        task="tmlu_AST_biology",
        dataset_path="miulab/tmlu",
        dataset_name="AST_biology",
    )
    task.DATASET_PATH = "miulab/tmlu"
    task.DATASET_NAME = "AST_biology"
    task.dataset = None
    return task


def test_inaccessible_dataset_raises_clear_unavailable_error(monkeypatch):
    """miulab/tmlu answers 401 (#3985); the error must name the task and say
    the dataset is unavailable instead of reading like a typo/auth issue.
    """

    def raise_not_found(**kwargs):
        raise datasets.exceptions.DatasetNotFoundError(
            "Dataset 'miulab/tmlu' doesn't exist on the Hub or cannot be accessed."
        )

    monkeypatch.setattr(task_module.datasets, "load_dataset", raise_not_found)

    with pytest.raises(
        RuntimeError, match="tmlu_AST_biology.*miulab/tmlu.*unavailable"
    ) as excinfo:
        _task().download()

    assert isinstance(excinfo.value.__cause__, datasets.exceptions.DatasetNotFoundError)


def test_successful_download_is_unchanged(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(task_module.datasets, "load_dataset", lambda **kwargs: sentinel)

    task = _task()
    task.download()

    assert task.dataset is sentinel


def test_other_download_errors_propagate_unwrapped(monkeypatch):
    def raise_value_error(**kwargs):
        raise ValueError("bad config")

    monkeypatch.setattr(task_module.datasets, "load_dataset", raise_value_error)

    with pytest.raises(ValueError, match="bad config"):
        _task().download()
