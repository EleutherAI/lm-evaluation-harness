import math
from pathlib import Path
from zipfile import ZipFile

import pytest

from lm_eval.tasks import TaskManager
from lm_eval.tasks._yaml_loader import load_yaml


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_wikitext_text_loader_preserves_paragraphs_and_metrics(tmp_path, newline):
    config = load_yaml(
        Path(__file__).resolve().parents[1]
        / "lm_eval/tasks/french_bench/french_bench_wikitext_fr.yaml"
    )
    # Distinct splits catch swapped filenames; blank lines, Unicode, whitespace,
    # and a final unterminated line exercise the original readlines() contract.
    paragraphs = {
        "train": [
            "\n",
            "  café @-@ thé  \n",
            "ligne\x85interne\u2028suite\vici\n",
            "\n",
            "fin",
        ],
        "validation": ["e\u0301té\t : oui \n", "\n", " suite\n"],
        "test": [" é @-@ x \n", "\n", "fin"],
    }
    members = {
        "train": "wiki.train.tokens",
        "validation": "wiki.valid.tokens",
        "test": "wiki.test.tokens",
    }
    archive = tmp_path / "wiki.zip"
    with ZipFile(archive, "w") as zipped:
        for split, member in members.items():
            zipped.writestr(member, "".join(paragraphs[split]).replace("\n", newline))

    kwargs = config["dataset_kwargs"]
    kwargs["data_file"] = str(archive)
    kwargs["cache_dir"] = str(tmp_path / "cache")
    # TaskManager also passes task metadata (such as config_source) to the
    # custom loader; it must not leak into the text builder's configuration.
    task = TaskManager(include_defaults=False).load(config)["tasks"][
        "french_bench_wikitext_fr"
    ]

    assert set(task.dataset) == set(paragraphs)
    for split, docs in (
        ("train", task.training_docs()),
        ("validation", task.validation_docs()),
        ("test", task.test_docs()),
    ):
        assert docs.column_names == ["paragraph"]
        assert list(docs["paragraph"]) == paragraphs[split]

    docs = list(task.test_docs())
    assert [task.doc_to_target(doc) for doc in docs] == [" é-x\n", "\n", "fin"]
    assert all(task.doc_to_text(doc) == "" for doc in docs)
    # Counts are from the original tokenized text, including leading/trailing
    # whitespace and the blank line, not from the detokenized targets.
    results = [task.process_results(doc, [-1.0]) for doc in docs]
    assert [r["word_perplexity"] for r in results] == [(-1.0, 5), (-1.0, 2), (-1.0, 1)]
    assert [r["byte_perplexity"] for r in results] == [(-1.0, 11), (-1.0, 1), (-1.0, 3)]
    assert [r["bits_per_byte"] for r in results] == [(-1.0, 11), (-1.0, 1), (-1.0, 3)]
    expected = {
        "word_perplexity": math.exp(3 / 8),
        "byte_perplexity": math.exp(3 / 15),
        "bits_per_byte": 3 / 15 / math.log(2),
    }
    for metric, aggregation in task.aggregation().items():
        assert aggregation([r[metric] for r in results]) == pytest.approx(
            expected[metric]
        )
