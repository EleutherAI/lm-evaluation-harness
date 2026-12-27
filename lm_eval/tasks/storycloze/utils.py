import csv
from pathlib import Path

import datasets


_FEATURES = datasets.Features(
    {
        "story_id": datasets.Value("string"),
        "input_sentence_1": datasets.Value("string"),
        "input_sentence_2": datasets.Value("string"),
        "input_sentence_3": datasets.Value("string"),
        "input_sentence_4": datasets.Value("string"),
        "sentence_quiz1": datasets.Value("string"),
        "sentence_quiz2": datasets.Value("string"),
        "answer_right_ending": datasets.Value("int32"),
    }
)


def load_storycloze(data_files: dict[str, str], data_dir: str = ".", **kwargs):
    """Read the manually downloaded Story Cloze CSVs without a Hub dataset script."""
    dataset = datasets.DatasetDict()
    for split, filename in data_files.items():
        path = Path(data_dir).expanduser() / filename
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing Story Cloze file: {path}. Download the CSVs from "
                "https://cs.rochester.edu/nlp/rocstories/ and pass "
                """--metadata '{"data_dir": "/path/to/storycloze"}'."""
            )
        with path.open(encoding="utf-8", newline="") as f:
            reader = csv.reader(f, skipinitialspace=True)
            next(reader, None)  # header
            # The original LSDSem/story_cloze loader maps by position and skips
            # rows that don't have all eight fields.
            rows = [
                dict(zip(_FEATURES, row, strict=True))
                for row in reader
                if len(row) == len(_FEATURES)
            ]
        if not rows:
            raise ValueError(f"No eight-column Story Cloze examples found in {path}")
        dataset[split] = datasets.Dataset.from_list(rows, features=_FEATURES)
    return dataset
