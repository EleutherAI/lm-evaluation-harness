from pathlib import Path

from lm_eval.tasks._yaml_loader import load_yaml


FLAN_HELD_IN_CONFIG = (
    Path(__file__).parents[1]
    / "lm_eval"
    / "tasks"
    / "benchmarks"
    / "flan"
    / "flan_held_in.yaml"
)


def test_rte_prompt_names_match_aliases():
    """Every RTE prompt has the unique task name implied by its alias."""
    config = load_yaml(FLAN_HELD_IN_CONFIG, resolve_func=False)
    rte_group = next(item for item in config["task"] if item.get("group") == "rte_flan")
    aliases = [item["task_alias"] for item in rte_group["task"]]
    task_names = [item["task"] for item in rte_group["task"]]

    assert aliases == [f"prompt-{index}" for index in range(9)]
    assert task_names == [f"rte_{alias}" for alias in aliases]


def test_flan_held_in_loads_all_prompts(monkeypatch):
    """Load the actual group offline and render one example for each prompt."""
    import datasets

    from lm_eval.tasks import TaskManager

    examples = {
        ("facebook/anli", None): {"premise": "A", "hypothesis": "B", "label": 0},
        ("aps/super_glue", "boolq"): {"passage": "A", "question": "B", "label": 1},
        ("nyu-mll/glue", "rte"): {"sentence1": "A", "sentence2": "B", "label": 0},
    }
    for name in ("ARC-Easy", "ARC-Challenge"):
        examples["allenai/ai2_arc", name] = {
            "question": "A",
            "choices": {"label": ["1", "2"], "text": ["B", "C"]},
            "answerKey": "1",
        }

    def load_dataset(path, name=None, **kwargs):
        dataset = datasets.Dataset.from_list([examples[path, name]])
        if path == "facebook/anli":
            return {
                f"{split}_r{i}": dataset
                for split in ("train", "dev")
                for i in (1, 2, 3)
            }
        return {"train": dataset, "validation": dataset}

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)
    manager = TaskManager(
        include_path=FLAN_HELD_IN_CONFIG.parent, include_defaults=False
    )
    result = manager.load(["flan_held_in"])

    assert len(result["tasks"]) == 60
    scores = {}
    for name, task in result["tasks"].items():
        doc = task.eval_docs[0]
        assert task.doc_to_text(doc)
        target = task.doc_to_target(doc)
        assert target
        score = task.process_results(doc, [target])["exact_match"]
        scores[name] = {"exact_match,none": score, "sample_len": 1}

    groups = result["groups"]["flan_held_in"].child_names
    assert len(groups) == 7
    for name in groups:
        assert result["groups"][name].aggregate(scores)["exact_match,none"] == 1.0
