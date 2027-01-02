import os

import pytest

from lm_eval.caching import cache


def test_save_to_cache_creates_missing_parent_directories(tmp_path, monkeypatch):
    nested_cache = tmp_path / "missing-parent" / "cache"
    monkeypatch.setattr(cache, "PATH", str(nested_cache))

    cache.save_to_cache("nested-key", {"ok": True})

    assert nested_cache.is_dir()
    assert cache.load_from_cache("nested-key", cache=True) == {"ok": True}


def test_long_cache_keys_are_hashed_below_filesystem_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "PATH", str(tmp_path))

    long_model_name = "tokenizer" + "very-long-model-name/" * 30
    cache_key = f"requests-mmlu-5shot-rank0-world_size1-chat_template-{long_model_name}"

    cache.save_to_cache(cache_key, {"ok": True})

    cache_files = os.listdir(tmp_path)
    assert len(cache_files) == 1
    assert len(cache_files[0].encode("utf-8")) <= cache.MAX_CACHE_FILENAME_BYTES
    assert cache.load_from_cache(cache_key, cache=True) == {"ok": True}


def test_short_cache_keys_keep_readable_name(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "PATH", str(tmp_path))

    cache_key = "requests-sciq-0shot-rank0-world_size1-tokenizergpt2"
    cache.save_to_cache(cache_key, ["cached"])

    cache_files = os.listdir(tmp_path)
    assert cache_files == [f"{cache_key}{cache.FILE_SUFFIX}"]
    assert cache.load_from_cache(cache_key, cache=True) == ["cached"]


def test_delete_cache_is_idempotent_when_directory_absent(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "PATH", str(tmp_path / "never-created"))

    cache.delete_cache()

    assert not (tmp_path / "never-created").exists()


def test_delete_cache_raises_when_path_is_a_regular_file(tmp_path, monkeypatch):
    file_path = tmp_path / "not-a-dir"
    file_path.write_text("data")
    monkeypatch.setattr(cache, "PATH", str(file_path))

    try:
        cache.delete_cache()
    except NotADirectoryError:
        pass
    else:
        pytest.fail("expected NotADirectoryError when PATH is a regular file")


def test_delete_cache_removes_only_own_suffix_files(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "PATH", str(tmp_path))

    cache.save_to_cache("requests-task-key", {"ok": True})
    (tmp_path / "unrelated.txt").write_text("keep me")

    cache.delete_cache()

    assert (tmp_path / "unrelated.txt").exists()
    assert os.listdir(tmp_path) == ["unrelated.txt"]


def test_path_separator_keys_do_not_collide_with_underscores(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "PATH", str(tmp_path))

    slash_key = "requests-mmlu-tokenizer-openai/gpt"
    underscore_key = "requests-mmlu-tokenizer-openai_gpt"

    cache.save_to_cache(slash_key, {"source": "slash"})
    cache.save_to_cache(underscore_key, {"source": "underscore"})

    assert len(os.listdir(tmp_path)) == 2
    assert cache.load_from_cache(slash_key, cache=True) == {"source": "slash"}
    assert cache.load_from_cache(underscore_key, cache=True) == {"source": "underscore"}


def test_delete_cache_removes_exact_slash_key_without_touching_siblings(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(cache, "PATH", str(tmp_path))

    target_key = "openai/gpt"
    sibling_slash = "openai/gpt/v2"
    sibling_underscore = "openai_gpt"
    sibling_underscore_child = "openai_gpt_v2"

    for k in (target_key, sibling_slash, sibling_underscore, sibling_underscore_child):
        cache.save_to_cache(k, {"key": k})

    cache.delete_cache(target_key)

    assert cache.load_from_cache(target_key, cache=True) is None
    assert cache.load_from_cache(sibling_slash, cache=True) == {"key": sibling_slash}
    assert cache.load_from_cache(sibling_underscore, cache=True) == {
        "key": sibling_underscore
    }
    assert cache.load_from_cache(sibling_underscore_child, cache=True) == {
        "key": sibling_underscore_child
    }


def test_delete_cache_removes_long_hashed_key_and_supports_prefix(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(cache, "PATH", str(tmp_path))

    long_key = "requests-mmlu-" + "segment-" * 40 + "end"
    other_key = "requests-hellaswag-0shot"

    cache.save_to_cache(long_key, {"ok": True})
    cache.save_to_cache(other_key, {"ok": True})

    cache.delete_cache(long_key)
    assert cache.load_from_cache(long_key, cache=True) is None
    assert cache.load_from_cache(other_key, cache=True) == {"ok": True}

    cache.save_to_cache("requests-mmlu-a", {"a": 1})
    cache.save_to_cache("requests-mmlu-b", {"b": 2})
    cache.delete_cache("requests-mmlu-")

    assert cache.load_from_cache("requests-mmlu-a", cache=True) is None
    assert cache.load_from_cache("requests-mmlu-b", cache=True) is None
    assert cache.load_from_cache(other_key, cache=True) == {"ok": True}
