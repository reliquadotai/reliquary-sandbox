"""`episode_env_package_pins`: an env served under the identity its operator pinned, so a gateway fix that leaves
grading unchanged keeps the identity open orders and validators allow-list."""

import dataclasses

import pytest

from reliquary_sandbox_service.episodes.pins import PinnedRegistry, pinned_registry
from reliquary_sandbox_service.episodes.registry import TaskRegistry, task_fingerprint

PIN = "pydantic==2.0.0+g0123456789abcdef"


def registry():
    return TaskRegistry({"pkg": "pydantic:BaseModel", "fake-env": "fake_episode_env:sandbox_task"})


def test_no_pins_leaves_the_registry_as_is():
    plain = registry()
    assert pinned_registry(plain, {}) is plain


def test_a_pinned_env_reports_and_resolves_under_its_pin():
    plain = registry()
    pinned = pinned_registry(plain, {"pkg": PIN})
    assert pinned.versions() == {**plain.versions(), "pkg": PIN}
    assert pinned.code_versions() == plain.versions()


def test_resolved_tasks_carry_the_pin_and_their_fingerprint_follows_it():
    plain = TaskRegistry({"fake-env": "fake_episode_env:sandbox_task"})
    pin = "fake_episode_env==unpackaged+g0123456789abcdef"
    pinned = PinnedRegistry(plain, {"fake-env": pin})
    resolved = pinned.resolve("fake-env", "train", 3)
    assert resolved.env_package == pin
    original = plain.resolve("fake-env", "train", 3)
    assert task_fingerprint(resolved) == task_fingerprint(dataclasses.replace(original, env_package=pin))


def test_unpinned_envs_resolve_as_before():
    plain = registry()
    pinned = pinned_registry(plain, {"pkg": PIN})
    assert pinned.resolve("fake-env", "train", 3).env_package == plain.resolve("fake-env", "train", 3).env_package


def test_other_registry_members_pass_through():
    plain = registry()
    pinned = pinned_registry(plain, {"pkg": PIN})
    assert pinned.options_digests() == plain.options_digests()


@pytest.mark.parametrize("pins", [
    {"absent": PIN},                                       # an env the gateway does not serve
    {"pkg": "httpx==0.1+g0123456789abcdef"},              # another distribution than the code's
    {"pkg": "pydantic==2.0.0"},                            # no digest
    {"pkg": "pydantic==2.0.0+g0123"},                      # a digest of the wrong length
])
def test_a_pin_that_cannot_name_the_served_code_is_refused(pins):
    with pytest.raises(ValueError):
        pinned_registry(registry(), pins)


def test_the_gateway_serves_its_pins(tmp_path):
    from episode_fixtures import episode_settings

    from reliquary_sandbox_service.episodes.factory import build_episode_manager
    from reliquary_sandbox_service.episodes.store import EpisodeStore
    from reliquary_sandbox_service.store import Store

    class Boxes:
        def preflight(self, **_):
            return {}

    pin = "fake_episode_env==unpackaged+g0123456789abcdef"
    settings, _validator = episode_settings(tmp_path, episode_env_package_pins={"fake-env": pin})
    (tmp_path / "store").mkdir()
    (tmp_path / "state").mkdir()
    store = EpisodeStore(Store(tmp_path / "store"))
    manager = build_episode_manager(settings, backend=None, store=store, boxes=Boxes())
    assert manager.registry.versions()["fake-env"] == pin
    assert manager.registry.resolve("fake-env", "train", 0).env_package == pin


def test_settings_refuse_a_pin_for_an_env_not_served(tmp_path):
    from episode_fixtures import episode_settings

    with pytest.raises(ValueError, match="episode_env_package_pins"):
        episode_settings(tmp_path, episode_env_package_pins={"absent": "fake_episode_env==unpackaged+g0123456789abcdef"})
