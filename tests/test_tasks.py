import os
from itertools import islice
from typing import cast

import datasets
import pytest

from lm_eval.api.task import ConfigurableTask
from lm_eval.tasks import TaskManager

from .utils import new_tasks


datasets.config.HF_DATASETS_TRUST_REMOTE_CODE = True
os.environ["TOKENIZERS_PARALLELISM"] = "false"
# Default Task
TASKS = ["arc_easy"]


def get_new_tasks_else_default():
    """
    Check if any modifications have been made to built-in tasks and return
    the list, otherwise return the default task list
    """
    # CI: new_tasks checks if any modifications have been made
    task_list = new_tasks()
    # Check if task_classes is empty
    return task_list or TASKS


def task_class(
    task_names: list[str], task_manager: TaskManager | None = None
) -> list[ConfigurableTask]:
    """
    Convert a list of task names to a list of ConfigurableTask instances
    """
    if task_manager is None:
        from lm_eval.tasks import TaskManager

        task_manager = TaskManager()

    res = task_manager.load(task_names)
    res = res["tasks"]

    return cast("list[ConfigurableTask]", res.values())


@pytest.fixture()
def limit() -> int:
    return 10


class BaseTasks:
    """
    Base class for testing tasks
    """

    def test_download(self, task_class: ConfigurableTask):
        # Pass the task's own dataset_kwargs, the same way __init__ does.
        # Without them a task that relies on e.g. data_files cannot be loaded.
        task_class.download(task_class.config.dataset_kwargs)
        assert task_class.dataset is not None

    def test_has_training_docs(self, task_class: ConfigurableTask):
        assert task_class.has_training_docs() in [True, False]

    def test_check_training_docs(self, task_class: ConfigurableTask):
        if task_class.has_training_docs():
            assert task_class._config["training_split"] is not None

    def test_has_validation_docs(self, task_class):
        assert task_class.has_validation_docs() in [True, False]

    def test_check_validation_docs(self, task_class):
        if task_class.has_validation_docs():
            assert task_class._config["validation_split"] is not None

    def test_has_test_docs(self, task_class):
        assert task_class.has_test_docs() in [True, False]

    def test_check_test_docs(self, task_class):
        task = task_class
        if task.has_test_docs():
            assert task._config["test_split"] is not None

    def test_should_decontaminate(self, task_class):
        task = task_class
        assert task.should_decontaminate() in [True, False]
        if task.should_decontaminate():
            assert task._config["doc_to_decontamination_query"] is not None

    def test_doc_to_text(self, task_class, limit):
        task = task_class
        arr = (
            list(islice(task.test_docs(), limit))
            if task.has_test_docs()
            else list(islice(task.validation_docs(), limit))
        )
        _array = [task.doc_to_text(doc) for doc in arr]
        # space convention; allow txt to have length 0 for perplexity-like tasks since the model tacks an <|endoftext|> on
        target_delimiter: str = task.config.target_delimiter
        if not task.multiple_input:
            for x in _array:
                assert isinstance(x, str)
                assert (
                    (x[-1].isspace() is False if len(x) > 0 else True)
                    if target_delimiter.isspace()
                    else True
                ), (
                    "doc_to_text ends in a whitespace and target delimiter also a whitespace"
                )
        else:
            pass

    def test_create_choices(self, task_class, limit):
        task = task_class
        arr = (
            list(islice(task.test_docs(), limit))
            if task.has_test_docs()
            else list(islice(task.validation_docs(), limit))
        )
        if "multiple_choice" in task._config.output_type:
            _array = [task.doc_to_choice(doc) for doc in arr]
            assert all(isinstance(x, list) for x in _array)
            assert all(isinstance(x[0], str) for x in _array)

    def test_doc_to_target(self, task_class, limit):
        task = task_class
        arr = (
            list(islice(task.test_docs(), limit))
            if task.has_test_docs()
            else list(islice(task.validation_docs(), limit))
        )
        _array_target = [task.doc_to_target(doc) for doc in arr]
        if task._config.output_type == "multiple_choice":
            # TODO<baber>: label can be string or int; add better test conditions
            for label in _array_target:
                if isinstance(label, list):
                    # tasks with multiple gold answers (e.g. webqs) return a list of indices
                    assert all(isinstance(x, int) for x in label)
                else:
                    assert isinstance(label, (int, str))

    def test_build_all_requests(self, task_class, limit):
        task_class.build_all_requests(rank=1, limit=limit, world_size=1)
        assert task_class.instances is not None

    # ToDO: Add proper testing
    def test_construct_requests(self, task_class, limit):
        task = task_class
        arr = (
            list(islice(task.test_docs(), limit))
            if task.has_test_docs()
            else list(islice(task.validation_docs(), limit))
        )
        # ctx is "" for multiple input tasks
        requests = [
            task.construct_requests(
                doc=doc, ctx="" if task.multiple_input else task.doc_to_text(doc)
            )
            for doc in arr
        ]
        assert len(requests) == limit if limit else True


@pytest.mark.parametrize(
    "task_class",
    task_class(get_new_tasks_else_default()),
    ids=lambda x: f"{x.config.task}",
)
class TestNewTasksElseDefault(BaseTasks):
    """
    Test class parameterized with a list of new/modified tasks
    (or a set of default tasks if none have been modified)
    """


@pytest.mark.parametrize(
    "task_cls_path",
    [
        "lm_eval.tasks.fda.task:FDA",
        "lm_eval.tasks.swde.task:SWDE",
        "lm_eval.tasks.squad_completion.task:SQUADCompletion",
    ],
    ids=["fda", "swde", "squad_completion"],
)
def test_strip_whitespace_in_target_and_metric(task_cls_path):
    """Regression test for the FDA/SWDE/SQuAD_completion whitespace strip.

    doc_to_text and doc_to_target strip surrounding whitespace, and
    process_results must route the gold answer through doc_to_target so the
    `contains` metric compares against the stripped target. Otherwise an
    otherwise-correct prediction misses on the surrounding whitespace.
    """
    import importlib

    module_path, cls_name = task_cls_path.split(":")
    cls = getattr(importlib.import_module(module_path), cls_name)
    task = cls()

    doc = {"text": "  prompt  ", "value": "  answer  "}

    assert task.doc_to_text(doc) == "prompt"
    assert task.doc_to_target(doc) == "answer"
    # The prediction has no surrounding whitespace; with the unstripped target
    # this would be {"contains": 0}.
    assert task.process_results(doc, ["answer"]) == {"contains": 1}


def test_template_decontamination_query_is_returned_as_text():
    task = ConfigurableTask(
        config={
            "task": "decontamination_query_template",
            "custom_dataset": lambda **kwargs: {
                "test": datasets.Dataset.from_list(
                    [{"question": "Why is the sky blue?", "answer": "Rayleigh"}]
                )
            },
            "test_split": "test",
            "output_type": "generate_until",
            "doc_to_text": "{{question}}",
            "doc_to_target": "{{answer}}",
            "generation_kwargs": {"until": ["\n"]},
            "should_decontaminate": True,
            "doc_to_decontamination_query": "Question: {{question}}\nAnswer:",
        }
    )
    doc = task.test_docs()[0]

    assert (
        task.doc_to_decontamination_query(doc)
        == "Question: Why is the sky blue?\nAnswer:"
    )
