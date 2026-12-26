from pathlib import Path

import datasets

from lm_eval.tasks import TaskManager


RACE_DIR = Path(__file__).parents[1] / "lm_eval" / "tasks" / "race"


def test_race_middle_scores_the_last_question_per_article(monkeypatch, tmp_path):
    rows = [
        {
            "example_id": "middle1.txt",
            "article": "A short passage.",
            "question": "Who came first?",
            "answer": "B",
            "options": ["Ana", "Bob", "Cal", "Dan"],
        },
        {
            "example_id": "middle2.txt",
            "article": "Another passage.",
            "question": "What time was it?",
            "answer": "D",
            "options": ["One", "Two", "Three", "Four"],
        },
        {
            "example_id": "middle1.txt",
            "article": "A short passage.",
            "question": "Where did they go?",
            "answer": "C",
            "options": ["Home", "Work", "School", "The park"],
        },
    ]

    def load_dataset(path, name):
        assert (path, name) == ("ehovy/race", "middle")
        return {
            "test": datasets.Dataset.from_generator(
                lambda: iter(rows), cache_dir=str(tmp_path)
            )
        }

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)
    manager = TaskManager(include_path=RACE_DIR, include_defaults=False)
    task = manager.load(["race_middle"])["tasks"]["race_middle"]
    first, second = task.test_docs()

    assert task.doc_to_text(first) == (
        "Article: A short passage.\n\nQuestion: Who came first?\n"
        "Answer: Bob\nWhere did they go?"
    )
    assert task.doc_to_choice(first) == rows[2]["options"]
    assert task.doc_to_target(first) == 2
    assert task.doc_to_text(second) == "Article: Another passage.\n\nWhat time was it?"
    assert task.doc_to_target(second) == 3
