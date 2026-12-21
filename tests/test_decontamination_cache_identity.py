import json
import os
import shutil

import pytest


pytest.importorskip("jsonlines")
zstandard = pytest.importorskip("zstandard")

from lm_eval.decontamination.decontaminate import get_train_overlap


pytestmark = pytest.mark.skipif(shutil.which("zstd") is None, reason="requires zstd")


def _corpus(root, name, ngram):
    directory = root / name
    directory.mkdir(exist_ok=True)
    (directory / "info.json").write_text(json.dumps({"ngram_size": 2}))
    shard = directory / "ngrams_0.sorted.zst"
    shard.write_bytes(zstandard.ZstdCompressor().compress(f"{ngram} 0\n".encode()))
    return directory


@pytest.fixture
def cache_root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "task").mkdir(parents=True)
    return tmp_path


def _overlap(corpus, documents):
    return get_train_overlap({("task", "test"): documents}, str(corpus), limit=10)


def test_distinct_training_corpora_do_not_share_overlap_results(cache_root):
    matching = _corpus(cache_root, "matching", "alpha beta")
    different = _corpus(cache_root, "different", "gamma delta")
    assert _overlap(matching, ["alpha beta"]) == {"task": {0}}
    assert _overlap(different, ["alpha beta"]) == {"task": set()}
    assert _overlap(matching, ["alpha beta"]) == {"task": {0}}


def test_changed_documents_rebuild_lookups_and_overlaps(cache_root):
    corpus = _corpus(cache_root, "corpus", "alpha beta")
    assert _overlap(corpus, ["alpha beta"]) == {"task": {0}}
    assert _overlap(corpus, ["gamma delta"]) == {"task": set()}
    assert _overlap(corpus, ["gamma delta", "alpha beta"]) == {"task": {1}}


def test_document_order_is_part_of_cache_identity(cache_root):
    corpus = _corpus(cache_root, "corpus", "alpha beta")
    assert _overlap(corpus, ["alpha beta", "gamma delta"]) == {"task": {0}}
    assert _overlap(corpus, ["gamma delta", "alpha beta"]) == {"task": {1}}


def test_replaced_training_shard_invalidates_overlap_results(cache_root):
    corpus = _corpus(cache_root, "corpus", "alpha beta")
    shard = corpus / "ngrams_0.sorted.zst"
    original_mtime = shard.stat().st_mtime_ns
    assert _overlap(corpus, ["alpha beta"]) == {"task": {0}}
    _corpus(cache_root, "corpus", "gamma delta")
    os.utime(shard, ns=(original_mtime + 1_000_000_000,) * 2)
    assert _overlap(corpus, ["alpha beta"]) == {"task": set()}


def test_unchanged_inputs_use_cached_overlaps(cache_root, monkeypatch):
    corpus = _corpus(cache_root, "corpus", "alpha beta")
    assert _overlap(corpus, ["alpha beta"]) == {"task": {0}}

    def unexpected_scan(_reader):
        pytest.fail("unchanged training shards should not be decompressed again")

    monkeypatch.setattr(
        "lm_eval.decontamination.decontaminate.ZStdTextReader.read_tqdm",
        unexpected_scan,
    )
    assert _overlap(corpus, ["alpha beta"]) == {"task": {0}}
