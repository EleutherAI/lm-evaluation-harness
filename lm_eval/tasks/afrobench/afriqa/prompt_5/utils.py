import json
import re
import string
from collections import Counter

import datasets


def load_afriqa(lang, **kwargs):
    """Load one language as the Hub's masakhane/afriqa-gold-passages script did.

    `datasets` no longer runs loading scripts. Its JSON loader cannot replace this one,
    because some answers are numbers and others are strings.
    """
    base_url = (
        "https://raw.githubusercontent.com/masakhane-io/afriqa/"
        "5c29933753692c28773c34ac1f68482007f1d2bb/data/gold_passages"
    )
    pivot = "fr" if lang == "fon" else "en"
    # Swahili has no training data.
    splits = ["test"] if lang == "swa" else ["train", "test"]
    columns = ["question_lang", "question_translated", "context", "title"]

    dataset = {}
    for split in splits:
        path = datasets.DownloadManager().download(
            f"{base_url}/{lang}/gold_span_passages.afriqa.{lang}.{pivot}.{split}.json"
        )
        with open(path, encoding="utf-8-sig") as f:
            rows = [json.loads(line) for line in f]
        dataset[split] = datasets.Dataset.from_list(
            [
                {column: row[column] for column in columns}
                | {"answer_pivot": str(row["answer_pivot"]["text"][0])}
                for row in rows
                if row["context"] and row["answer_pivot"]["answer_start"]
            ]
        )
    return dataset


def normalize_answer(s):
    """
    Taken from the official evaluation script for v1.1 of the SQuAD dataset.
    Lower text and remove punctuation, articles and extra whitespace.
    """

    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def f1(items):
    """
    Taken from the official evaluation script for v1.1 of the SQuAD dataset.
    """

    unzipped_list = list(zip(*items, strict=True))
    golds = unzipped_list[0]
    preds = unzipped_list[1]

    f1_list = []

    for i in range(len(golds)):
        prediction_tokens = normalize_answer(preds[i]).split()
        references_tokens = normalize_answer(golds[i]).split()
        common = Counter(prediction_tokens) & Counter(references_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            f1_score = 0
        else:
            precision = 1.0 * num_same / len(prediction_tokens)
            recall = 1.0 * num_same / len(references_tokens)
            f1_score = (2 * precision * recall) / (precision + recall)

        f1_list.append(f1_score)

    return sum(f1_list) / len(f1_list)
