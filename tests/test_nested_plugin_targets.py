import importlib
import importlib.metadata as md
import sys
from types import ModuleType

import pytest

from lm_eval.api.registry import Registry, _materialise_placeholder


@pytest.fixture(autouse=True)
def clear_materialization_cache():
    _materialise_placeholder.cache_clear()
    yield
    _materialise_placeholder.cache_clear()


@pytest.mark.parametrize("entry_point", [False, True])
@pytest.mark.parametrize("decorated", [False, True])
def test_nested_plugin_target_materializes_and_upgrades(
    tmp_path, monkeypatch, entry_point, decorated
):
    registry = Registry("nested-plugin")
    context = ModuleType("nested_plugin_test_context")
    context.registry = registry
    monkeypatch.setitem(sys.modules, context.__name__, context)
    name = f"nested_plugin_{entry_point}_{decorated}"
    decorator = '    @registry.register("nested")\n' if decorated else ""
    (tmp_path / f"{name}.py").write_text(
        "from nested_plugin_test_context import registry\n"
        "class Outer:\n" + decorator + "    class Inner:\n        pass\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, name, raising=False)
    target = f"{name}:Outer.Inner"
    placeholder = (
        md.EntryPoint(name="nested", value=target, group="test.plugins")
        if entry_point
        else target
    )
    registry.register("nested", target=placeholder)
    try:
        resolved = registry.get("nested")
        assert resolved is importlib.import_module(name).Outer.Inner
        assert registry.get("nested") is resolved
    finally:
        sys.modules.pop(name, None)


def test_top_level_string_target_still_resolves():
    registry = Registry("top-level")
    registry.register("registry", target="lm_eval.api.registry:Registry")
    assert registry.get("registry") is Registry


def test_missing_nested_attribute_keeps_original_error():
    registry = Registry("missing")
    registry.register("missing", target="lm_eval.api.registry:Registry.not_present")
    with pytest.raises(AttributeError):
        registry.get("missing")
