import json
from pathlib import Path

import pytest
from datasets import DownloadManager

from lm_eval.tasks import TaskManager
from lm_eval.tasks.adversarial_mwp_m3.task import process_results


@pytest.mark.parametrize("source", ["gsm8k", "multiArith"])
def test_limit_keeps_both_prompts(tmp_path, monkeypatch, source):
    data = {
        "10": {
            "orig_index": "12",
            "Originals": ["Later question", 4],
            "M3": [["Later edit", 4]],
        },
        "2": {
            "orig_index": "42",
            "Originals": ["Add 2 and 3", 5],
            "M3": [["Add 2 and 4", 6.0], ["Add 2 and 5", 7]],
        },
    }
    path = tmp_path / f"{source}.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    def download(self, url):
        assert url.endswith(f"/{path.name}")
        return path

    monkeypatch.setattr(DownloadManager, "download", download)
    task_dir = Path(__file__).parents[1] / "lm_eval/tasks/adversarial_mwp_m3"
    manager = TaskManager(include_path=task_dir, include_defaults=False)
    name = f"adversarial_mwp_m3_{source.lower()}"
    task = manager.load([name])["tasks"][name]
    task.build_all_requests(
        limit=1,
        apply_chat_template=True,
        system_instruction="Solve carefully.",
        chat_template=lambda messages, **kwargs: "|".join(
            m["content"] for m in messages
        ),
    )
    original, variant = task.instances
    assert original.doc_id == variant.doc_id == 0
    assert (original.idx, variant.idx) == (0, 1)
    assert original.doc["orig_index"] == "42"
    assert task.doc_to_target(original.doc) == ["5", "6.0"]
    assert original.args[0].startswith("Solve carefully.")
    assert "Add 2 and 3" in original.args[0]
    assert variant.args[0] == original.args[0].replace("Add 2 and 3", "Add 2 and 4")
    assert original.args[1] is not variant.args[1]
    assert task.process_results(original.doc, ["5", "6"])["variant_acc"] == 1
    with pytest.raises(ValueError, match="two prompts"):
        task.construct_requests(original.doc, "single prompt")


@pytest.mark.parametrize(
    ("responses", "expected"),
    [
        (["50 * 20 = 1,000.", "The answer is 6.0"], (1, 1, 0, 0)),
        (["1000", "no answer"], (1, 0, 1, 0)),
        (["-1000", "6"], (0, 1, 0, 1)),
        (["\N{MINUS SIGN}1000", "6"], (0, 1, 0, 1)),
        (["6", "1000"], (0, 0, 0, 0)),
    ],
)
def test_pair_scores(responses, expected):
    original, variant, lost, gained = expected
    assert process_results({"answers": ["1000", "6.0"]}, responses) == {
        "original_acc": original,
        "variant_acc": variant,
        "correct_to_wrong": lost,
        "wrong_to_correct": gained,
    }
