import pytest
from datasets import Dataset, DatasetDict

from lm_eval.tasks import TaskManager

from .utils import parser, task_class


@pytest.fixture
def manager(tmp_path, monkeypatch):
    data = DatasetDict(test=Dataset.from_dict({"question": ["Q"], "answer": ["A"]}))
    monkeypatch.setattr("datasets.load_dataset", lambda *args, **kwargs: data)
    for name in ("first", "second"):
        (tmp_path / f"{name}.yaml").write_text(
            f"task: {name}\n"
            "dataset_path: synthetic\ntest_split: test\n"
            "output_type: generate_until\n"
            "doc_to_text: question\ndoc_to_target: answer\n",
            encoding="utf-8",
        )
    for name, members in {
        "child": "[first]",
        "parent": "[child, second]",
        "sibling": "[second]",
        "alternate": "[{task: first, doc_to_text: alternate_prompt}]",
    }.items():
        (tmp_path / f"{name}.yaml").write_text(
            f"group: {name}\ntask: {members}\n", encoding="utf-8"
        )
    return TaskManager(include_path=tmp_path, include_defaults=False)


def test_overlapping_changed_files_collect_each_task_once(tmp_path, manager):
    files = [
        str(tmp_path / f"{name}.yaml")
        for name in ("parent", "child", "first", "sibling")
    ]
    names = parser(files)
    with pytest.raises(ValueError, match="Duplicate task"):
        manager.load(names)

    for order in (names, names[::-1]):
        tasks = task_class(order, manager)
        assert [task.task_name for task in tasks] == ["first", "second"]


def test_group_override_is_a_separate_case(manager):
    tasks = task_class(["first", "alternate", "child"], manager)
    assert [task.config.doc_to_text for task in tasks] == [
        "alternate_prompt",
        "question",
    ]


def test_missing_task_still_fails_collection(manager):
    with pytest.raises(KeyError, match="unknown_task"):
        task_class(["first", "unknown_task"], manager)
