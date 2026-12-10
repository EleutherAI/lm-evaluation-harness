import pytest

from lm_eval.api.registry import Registry


class Candidate:
    pass


class Existing:
    pass


def test_conflicting_alias_does_not_publish_earlier_aliases():
    registry = Registry("model")
    registry.register("taken")(Existing)

    with pytest.raises(ValueError, match="already registered"):
        registry.register("new-model", "new-alias", "taken")(Candidate)

    assert set(registry.keys()) == {"taken"}
    assert registry.get("taken") is Existing
    registry.register("new-model")(Existing)
    assert registry.get("new-model") is Existing


def test_conflicting_alias_does_not_upgrade_a_lazy_placeholder():
    registry = Registry("model")
    target = f"{Candidate.__module__}:{Candidate.__name__}"
    registry.register("candidate", target=target)
    registry.register("taken")(Existing)

    with pytest.raises(ValueError, match="already registered"):
        registry.register("candidate", "taken")(Candidate)

    assert dict(registry.items()) == {"candidate": target, "taken": Existing}


def test_successful_alias_registration_still_upgrades_placeholders():
    registry = Registry("model")
    registry.register(
        "candidate", target=f"{Candidate.__module__}:{Candidate.__name__}"
    )

    assert registry.register("candidate", "short-name")(Candidate) is Candidate
    assert registry.get("candidate") is registry.get("short-name") is Candidate


def test_failed_registration_keeps_frozen_registry_frozen():
    registry = Registry("model")
    registry.register("taken")(Existing)
    registry.freeze()

    with pytest.raises(TypeError):
        registry.register("candidate")(Candidate)
    with pytest.raises(TypeError):
        registry.register("another")(Candidate)
    assert dict(registry.items()) == {"taken": Existing}
