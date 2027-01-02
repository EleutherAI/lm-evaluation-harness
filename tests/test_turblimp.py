from pathlib import Path

import datasets

from lm_eval.tasks._yaml_loader import load_yaml
from lm_eval.tasks.turblimp.utils import process_docs


TURBLIMP_DIR = Path(__file__).parents[1] / "lm_eval" / "tasks" / "turblimp"


def test_process_docs_drops_pairs_with_identical_sentences():
    # The second row is like the 20 pairs in juletxara/turblimp whose two sentences
    # are the same string: both choices tie and the tie counts as correct.
    dataset = datasets.Dataset.from_dict(
        {
            "sentence_good": [
                "Ali kitabı okudu.",
                "Anne annem fırsattan istifade çanta baktı.",
                "İpek işe geç kaldı.",
            ],
            "sentence_bad": [
                "Ali kitabı okudum.",
                "Anne annem fırsattan istifade çanta baktı.",
                "İpek işe geç kaldım.",
            ],
        }
    )

    kept = process_docs(dataset)

    assert kept["sentence_good"] == ["Ali kitabı okudu.", "İpek işe geç kaldı."]
    assert all(
        good != bad
        for good, bad in zip(kept["sentence_good"], kept["sentence_bad"], strict=True)
    )


def test_every_turblimp_task_filters_its_docs():
    task_files = sorted(
        path for path in TURBLIMP_DIR.glob("*.yaml") if path.stem != "turblimp_group"
    )
    assert len(task_files) == 16

    for path in task_files:
        config = load_yaml(path)
        assert callable(config["process_docs"]), path.name
        assert config["process_docs"].__name__ == "process_docs", path.name
        assert config["metadata"]["version"] == 1.0, path.name
