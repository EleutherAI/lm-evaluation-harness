from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import EntryPoint
from pathlib import Path
from threading import Event

import lm_eval.api.registry as registry_module
from lm_eval.api.registry import Registry, load_plugins


def test_concurrent_discovery_waits_for_complete_registration(monkeypatch):
    group = "lm_eval.test.concurrent"
    registry = Registry("test")
    entered = Event()
    release = Event()
    second_entered = Event()
    lookup_finished = Event()
    calls = []

    def entry_points(*, group):
        calls.append(group)
        entered.set()
        assert release.wait(timeout=5)
        return [EntryPoint(name="join", value="os.path:join", group=group)]

    monkeypatch.setattr(registry_module, "_loaded_plugin_groups", set())
    monkeypatch.setattr(registry_module.md, "entry_points", entry_points)

    def second_lookup():
        second_entered.set()
        try:
            load_plugins(group, registry)
            return registry.get("join")("folder", "file")
        finally:
            lookup_finished.set()

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(load_plugins, group, registry)
        assert entered.wait(timeout=5)
        second = executor.submit(second_lookup)
        assert second_entered.wait(timeout=5)
        try:
            # A second caller must not see "already loaded" while metadata is
            # still being discovered and the registry has no plugin entries.
            assert not lookup_finished.wait(timeout=0.1)
        finally:
            release.set()
        assert first.result(timeout=5) == ["join"]
        assert second.result(timeout=5) == str(Path("folder") / "file")

    assert calls == [group]


def test_repeated_discovery_is_still_a_noop(monkeypatch):
    registry = Registry("test")
    group = "lm_eval.test.repeated"
    calls = []

    def entry_points(*, group):
        calls.append(group)
        return [EntryPoint(name="join", value="os.path:join", group=group)]

    monkeypatch.setattr(registry_module, "_loaded_plugin_groups", set())
    monkeypatch.setattr(registry_module.md, "entry_points", entry_points)
    assert load_plugins(group, registry) == ["join"]
    assert load_plugins(group, registry) == []
    assert calls == [group]
