from lm_eval.tasks import TaskManager
from lm_eval.tasks._index import Kind


def test_mmlu_redux_spanish_group_has_every_subject(monkeypatch):
    """The humanities subgroup was commented out of the Spanish MMLU-Redux group."""
    task_manager = TaskManager()

    class OfflineTask:
        def __init__(self, config):
            self.task_name = config["task"]

    monkeypatch.setattr("lm_eval.tasks._factory.ConfigurableTask", OfflineTask)

    loaded = task_manager.load(["mmlu_redux_spanish_generative"])

    subjects = [
        name
        for name, entry in task_manager.task_index.items()
        if entry.kind == Kind.TASK
        and entry.yaml_path.parent.parts[-2:] == ("mmlu-redux-spanish", "generative")
    ]

    def leaf_names(node):
        if isinstance(node, OfflineTask):
            return [node.task_name]
        return [name for child in node for name in leaf_names(child)]

    group = loaded["groups"]["mmlu_redux_spanish_generative"]
    assert len(subjects) == 57
    assert sorted(leaf_names(group)) == sorted(subjects)
