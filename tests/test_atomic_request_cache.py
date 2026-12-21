from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from lm_eval.caching import cache


class Unserializable:
    def __reduce__(self):
        raise RuntimeError("serialization interrupted")


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "PATH", str(tmp_path))
    return tmp_path


def test_failed_refresh_preserves_previous_cache(cache_dir):
    cache.save_to_cache("requests", {"prompt": "original"})
    original_files = list(cache_dir.iterdir())
    original_bytes = original_files[0].read_bytes()

    with pytest.raises(RuntimeError, match="serialization interrupted"):
        cache.save_to_cache("requests", Unserializable())

    assert cache.load_from_cache("requests", cache=True) == {"prompt": "original"}
    assert list(cache_dir.iterdir()) == original_files
    assert original_files[0].read_bytes() == original_bytes


def test_failed_first_write_leaves_no_cache_entry(cache_dir):
    with pytest.raises(RuntimeError, match="serialization interrupted"):
        cache.save_to_cache("requests", Unserializable())

    assert list(cache_dir.iterdir()) == []


def test_readers_keep_complete_cache_during_refresh(cache_dir, monkeypatch):
    cache.save_to_cache("requests", {"version": 1})
    started = Event()
    finish = Event()
    serialize = cache.dill.dumps

    def delayed_serialize(obj):
        started.set()
        assert finish.wait(timeout=5)
        return serialize(obj)

    monkeypatch.setattr(cache.dill, "dumps", delayed_serialize)
    with ThreadPoolExecutor(max_workers=1) as executor:
        writer = executor.submit(cache.save_to_cache, "requests", {"version": 2})
        try:
            assert started.wait(timeout=5)
            assert cache.load_from_cache("requests", cache=True) == {"version": 1}
        finally:
            finish.set()
            writer.result(timeout=5)

    assert cache.load_from_cache("requests", cache=True) == {"version": 2}
    assert len(list(cache_dir.iterdir())) == 1


def test_successful_refresh_retains_serialization_format(cache_dir):
    cache.save_to_cache("requests", {"version": 1})
    payload = {"version": 2, "contexts": ["hello", "世界"]}
    cache.save_to_cache("requests", payload)

    files = list(cache_dir.iterdir())
    assert len(files) == 1
    assert files[0].read_bytes() == cache.dill.dumps(payload)
    assert cache.load_from_cache("requests", cache=True) == payload
    assert files[0] == Path(cache._cache_file_path("requests"))
