from typing import Any

from datasets import Dataset


def process_xsum(dataset: Dataset) -> Dataset:
    return dataset.filter(lambda source: source == "xsum", input_columns=["dataset"])


def process_cnn_dm(dataset: Dataset) -> Dataset:
    return dataset.filter(lambda source: source == "cnn_dm", input_columns=["dataset"])


def doc_to_choice(doc: dict[str, Any]) -> list[str]:
    # Preserve source whitespace and add a boundary before unspaced summaries.
    return [
        choice if choice[:1].isspace() else f" {choice}"
        for choice in doc["list_choices"]
    ]
