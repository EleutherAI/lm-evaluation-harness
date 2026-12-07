import json

import pytest


pytest.importorskip("jsonlines")
zstandard = pytest.importorskip("zstandard")

from lm_eval.decontamination import decontaminate


@pytest.mark.parametrize("task_name", ["sample", "nested/task"])
def test_overlap_detection_creates_all_cache_parents(tmp_path, monkeypatch, task_name):
    monkeypatch.chdir(tmp_path)
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "info.json").write_text(json.dumps({"ngram_size": 2}), encoding="utf-8")
    (corpus / "ngrams.sorted.zst").write_bytes(
        zstandard.ZstdCompressor().compress(b"alpha beta 0\n")
    )
    documents = {(task_name, "test"): ["alpha beta", "other document"]}

    assert decontaminate.get_train_overlap(documents, str(corpus), 2) == {
        task_name: {0}
    }
    assert (tmp_path / "data" / task_name).is_dir()
    assert decontaminate.get_train_overlap(documents, str(corpus), 2) == {
        task_name: {0}
    }


def test_existing_cache_directory_is_reused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "sample").mkdir(parents=True)
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "info.json").write_text(json.dumps({"ngram_size": 2}), encoding="utf-8")

    assert decontaminate.get_train_overlap(
        {("sample", "test"): ["alpha beta"]}, str(corpus), 1
    ) == {"sample": set()}
