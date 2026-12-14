"""Helpers for DziriEval, a multiple-choice benchmark written in Algerian Darja.

The dataset (`algerian-nlp/DziriEval`) has one `train` split of 1,000 rows that
is meant to be used entirely as an evaluation set. Each row carries:

    id, category, domain, question, choices ({"A": ..., "B": ..., "C": ..., "D": ...}),
    answer ("A".."D"), explanation

`category` holds one of the five macro-categories listed in `CATEGORIES`. The
per-category tasks are the same dataset filtered on that column, which is what
`build_dataset` does: the category is passed through the task's `metadata`.
"""

import datasets


LETTERS = ["A", "B", "C", "D"]

# The exact `category` values in the dataset, in the order they are reported.
CATEGORIES = {
    "culture": "Culture Populaire, Art & Médias (3 domaines)",
    "geography": "Géographie & Identité Locale (4 domaines)",
    "history": "Histoire & Mémoire (4 domaines)",
    "language": "Maîtrise de la Langue & Lexique (6 domaines)",
    "daily_life": "Vie Quotidienne & Sens Commun (3 domaines)",
}

DATASET_REPO = "algerian-nlp/DziriEval"


def build_dataset(*args, **kwargs) -> dict:
    """Load DziriEval, optionally keeping a single macro-category.

    The CLI form is `--metadata '{"category": "history"}'`. Without a category
    the whole 1,000-row evaluation set is returned.
    """
    repo = kwargs.get("dataset_repo_name", DATASET_REPO)
    category = kwargs.get("category")

    if category is not None and category not in CATEGORIES.values():
        raise ValueError(
            f"Unknown DziriEval category {category!r}. Expected one of: "
            + ", ".join(sorted(CATEGORIES.values()))
        )

    dataset = datasets.load_dataset(repo, split="train")
    if category is not None:
        dataset = dataset.filter(lambda row: row["category"] == category)
    return {"train": dataset}


def doc_to_text(doc) -> str:
    options = "\n".join(
        f"{letter}. {doc['choices'][letter].strip()}" for letter in LETTERS
    )
    return f"{doc['question'].strip()}\n{options}\nالإجابة:"


def doc_to_choice(doc) -> list:
    return [doc["choices"][letter].strip() for letter in LETTERS]


def doc_to_target(doc) -> int:
    return LETTERS.index(doc["answer"].strip())
