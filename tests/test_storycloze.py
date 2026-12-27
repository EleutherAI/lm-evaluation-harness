import csv
from pathlib import Path

import pytest

from lm_eval.tasks import TaskManager


TASK_DIR = Path(__file__).parents[1] / "lm_eval" / "tasks" / "storycloze"


@pytest.fixture
def manager(tmp_path):
    return TaskManager(
        include_defaults=False,
        include_path=TASK_DIR,
        metadata={"data_dir": str(tmp_path)},
    )


def test_storycloze_local_files(manager, tmp_path):
    for filename, story_id, answer in [
        ("cloze_test_val__spring2016 - cloze_test_ALL_val.csv", "val", 1),
        ("cloze_test_test__spring2016 - cloze_test_ALL_test.csv", "0016", 2),
        ("cloze_test_val__winter2018-cloze_test_ALL_val - 1 - 1.csv", "0018", 1),
    ]:
        with (tmp_path / filename).open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Id", "S1", "S2", "S3", "S4", "End1", "End2", "Answer"])
            writer.writerow([story_id, "A, B.", "C.", "D.", "E.", "F.", "G.", answer])
            writer.writerow([])
            writer.writerow(["incomplete"])

    tasks = manager.load("storycloze")["tasks"]
    assert tasks["storycloze_2016"].validation_docs()[0]["story_id"] == "val"
    for name, story_id, target in [
        ("storycloze_2016", "0016", 1),
        ("storycloze_2018", "0018", 0),
    ]:
        task = tasks[name]
        [doc] = task.eval_docs
        assert doc["story_id"] == story_id
        assert task.doc_to_text(doc) == "A, B. C. D. E."
        assert task.doc_to_choice(doc) == ["F.", "G."]
        assert task.doc_to_target(doc) == target


def test_storycloze_missing_csv(manager):
    with pytest.raises(FileNotFoundError, match="winter2018.*--metadata"):
        manager.load("storycloze_2018")


def test_storycloze_no_usable_rows(manager, tmp_path):
    path = tmp_path / "cloze_test_val__winter2018-cloze_test_ALL_val - 1 - 1.csv"
    path.write_text("header\nincomplete,row\n", encoding="utf-8")
    with pytest.raises(ValueError, match="eight-column.*winter2018"):
        manager.load("storycloze_2018")
