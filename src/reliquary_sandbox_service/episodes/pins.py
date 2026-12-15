"""Pinned env identities (`episode_env_package_pins`).

An env's identity (`distribution==version+g<digest>`, record 0 and the capacity report) digests every `.py` file of
the distribution that declares it. For an env declared by this gateway's own distribution (the customer entry), any
gateway fix moves it, and every open order pinned to the old identity loses its gateways. A pin keeps the identity
the operator names for an env while the code underneath changes: the operator pins only across changes that leave
grading as it was, and drops the pin (a new identity) when grading changes. The code's own identity stays readable
(`code_versions`) and is logged at start.
"""

from __future__ import annotations

import dataclasses
import logging
import re
from collections.abc import Mapping
from typing import Any

_log = logging.getLogger(__name__)

PIN = re.compile(r"(?P<dist>[A-Za-z0-9][A-Za-z0-9._-]*)==[A-Za-z0-9.!_-]+\+g[0-9a-f]{16}(\.[A-Za-z0-9]+)*")
"""What an env identity reads (`registry.env_package_of`, optionally `.vfb<n>`)."""


def _distribution(identity: str) -> str:
    return identity.split("==", 1)[0]


class PinnedRegistry:
    """A `TaskRegistry` whose pinned envs report and resolve under their pins."""

    def __init__(self, registry: Any, pins: Mapping[str, str]):
        code = registry.versions()
        for env, pin in pins.items():
            if env not in code:
                raise ValueError(f"episode_env_package_pins[{env!r}]: this gateway serves no such env")
            if not PIN.fullmatch(pin):
                raise ValueError(f"episode_env_package_pins[{env!r}] must read '<distribution>==<version>+g<16 hex>'")
            if _distribution(pin) != _distribution(code[env]):
                raise ValueError(f"episode_env_package_pins[{env!r}] names {_distribution(pin)}, "
                                 f"but the env is served by {_distribution(code[env])}")
        self._registry = registry
        self._pins = dict(pins)

    def versions(self) -> dict[str, str]:
        return {**self._registry.versions(), **self._pins}

    def code_versions(self) -> dict[str, str]:
        """The identities the served code has, pins aside."""
        return self._registry.versions()

    def resolve(self, env: str, split: str, index: int) -> Any:
        resolved = self._registry.resolve(env, split, index)
        pin = self._pins.get(env)
        return resolved if pin is None else dataclasses.replace(resolved, env_package=pin)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._registry, name)


def pinned_registry(registry: Any, pins: Mapping[str, str]) -> Any:
    """`registry` itself without pins, else a `PinnedRegistry` (refused when a pin cannot name the served code)."""
    if not pins:
        return registry
    pinned = PinnedRegistry(registry, pins)
    code = pinned.code_versions()
    for env, pin in sorted(pins.items()):
        level = logging.INFO if pin == code[env] else logging.WARNING
        _log.log(level, "env %s served under its pinned identity %s (its code reads %s)", env, pin, code[env])
    return pinned
