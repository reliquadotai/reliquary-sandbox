"""The customer env versions a gateway serves: the frozen files of each, written by the subnet's qualification.

`<root>/<account>/<name>/<sha256>/record.json` (the version's record: status, kind, `image_digest`, `prompt_set`
with the sha256 of `tasks.jsonl`, optional `control_tools` and `grading_sha256`), `tasks.jsonl` (one task declaration per
line) and, when the record names its sha256, `grading.tar.gz` (the package's grading files, kept out of its image:
staged by the gateway for grading and for the task's tools). Standard library only: the
service approves the versions' images (`approved_images`) without the verifiers extra; the serving entry is
`reliquary_sandbox_verifiers.customer`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path

from reliquary_sandbox.control_tools import check_control_tools

CUSTOMER_IMAGE_PREFIX = "registry.reliqua.ai/customer-envs/"
# A Harbor version (record `format: "harbor"`) names one image per task: the task's own environment, mirrored or
# built into our registry under this prefix. Its record names none.
HARBOR_IMAGE_PREFIX = "registry.reliqua.ai/harbor/"
# An OpenEnv server version's image (a task declaration of format "openenv"): built from its repository by us.
ENVS_IMAGE_PREFIX = "registry.reliqua.ai/envs/"
_DIGEST = re.compile(r"[^@\s]+@sha256:[0-9a-f]{64}")
VERSION = re.compile(r"(?P<account>[A-Za-z0-9][A-Za-z0-9_-]{0,127})/(?P<name>[a-z0-9][a-z0-9-]{0,62})"
                     r"@(?P<sha256>[0-9a-f]{64})")
MAX_TASKS_BYTES = 256 * 1024 * 1024
MAX_GRADING_BYTES = 32 * 1024 * 1024
IMAGES_TTL_S = 60.0


class CustomerVersionError(ValueError):
    """The version is not served here (absent, not qualified, not ours, altered)."""


class CustomerVersions:
    """The frozen versions under `root` (`<account>/<name>/<sha256>/{record.json,tasks.jsonl}`), each read once
    and checked: its image under `CUSTOMER_IMAGE_PREFIX`, `tasks.jsonl` matching the record's sha256."""

    def __init__(self, root: str | os.PathLike) -> None:
        self.root = Path(root)
        self._lock = threading.Lock()
        self._loaded: dict[str, tuple[str, list[dict]]] = {}
        self._control: dict[str, tuple[str, ...] | None] = {}
        self._grading: dict[str, bytes | None] = {}

    def _dir(self, version: str) -> Path:
        match = VERSION.fullmatch(version)
        if match is None:
            raise CustomerVersionError("a customer split is <account>/<name>@<sha256>")
        return self.root / match["account"] / match["name"] / match["sha256"]

    @staticmethod
    def _image(record: dict) -> str | None:
        """The version's image, None for a Harbor or OpenEnv version (each task names its own)."""
        if record.get("format") in ("harbor", "openenv"):
            return None
        image = record.get("image_digest")
        if (not isinstance(image, str) or not image.startswith(CUSTOMER_IMAGE_PREFIX)
                or not _DIGEST.fullmatch(image)):
            raise CustomerVersionError("the version's image is not one of our customer images")
        return image

    @staticmethod
    def task_image(declared: dict, field: str = "image") -> str:
        image = declared.get(field) if isinstance(declared, dict) else None
        openenv = isinstance(declared, dict) and declared.get("format") == "openenv"
        prefix = ENVS_IMAGE_PREFIX if openenv else HARBOR_IMAGE_PREFIX
        if not isinstance(image, str) or not image.startswith(prefix) or not _DIGEST.fullmatch(image):
            if openenv:
                raise CustomerVersionError(f"an OpenEnv task's {field} is not one of our env server images")
            raise CustomerVersionError(f"a Harbor task's {field} is not one of our mirrored task images")
        return image

    @classmethod
    def task_images(cls, declared: dict) -> list[str]:
        """A Harbor task's images: its own, and its verifier's when it has one."""
        images = [cls.task_image(declared)]
        if isinstance(declared, dict) and declared.get("verifier_image") is not None:
            images.append(cls.task_image(declared, "verifier_image"))
        return images

    def load(self, version: str) -> tuple[str | None, list[dict]]:
        """The version's image (None for a Harbor version) and its declarations; a session's task index is a
        position in this list."""
        with self._lock:
            if version in self._loaded:
                return self._loaded[version]
        image, tasks, control, grading = self._read(version)
        with self._lock:
            self._loaded[version] = (image, tasks)
            self._control[version] = control
            self._grading[version] = grading
        return image, tasks

    def _read(self, version: str) -> tuple[str | None, list[dict], tuple[str, ...] | None, bytes | None]:
        """The version's image, declarations, control tools and grading files, read and checked (nothing kept)."""
        folder = self._dir(version)
        try:
            record = json.loads((folder / "record.json").read_bytes())
            body = (folder / "tasks.jsonl").read_bytes()
        except (OSError, ValueError) as exc:
            raise CustomerVersionError(f"customer version {version} is not on this machine: {exc}") from None
        if record.get("status") != "qualified" or record.get("kind") != "agentic":
            raise CustomerVersionError(f"customer version {version} is not a qualified agentic version")
        if f"{record.get('account')}/{record.get('name')}@{record.get('sha256')}" != version:
            raise CustomerVersionError(f"the record under {version} is another version's")
        if len(body) > MAX_TASKS_BYTES or hashlib.sha256(body).hexdigest() != (record.get("prompt_set") or {}).get(
                "sha256"):
            raise CustomerVersionError(f"customer version {version}: tasks.jsonl is not the qualified one")
        image = self._image(record)
        try:
            control = check_control_tools(record.get("control_tools"))
        except ValueError as exc:
            raise CustomerVersionError(f"customer version {version}: {exc}") from None
        tasks = [json.loads(line) for line in body.splitlines() if line.strip()]
        if image is None:
            for declared in tasks:
                self.task_image(declared)
        grading = None
        if record.get("grading_sha256") is not None:
            try:
                grading = (folder / "grading.tar.gz").read_bytes()
            except OSError as exc:
                raise CustomerVersionError(f"customer version {version}: its grading files are not here: {exc}") from None
            if len(grading) > MAX_GRADING_BYTES or hashlib.sha256(grading).hexdigest() != record["grading_sha256"]:
                raise CustomerVersionError(f"customer version {version}: grading.tar.gz is not the qualified one")
        return image, tasks, control, grading

    def grading(self, version: str) -> bytes | None:
        """The version's grading files (a gzip tar), None when its package names none."""
        self.load(version)
        with self._lock:
            return self._grading[version]

    def control_tools(self, version: str) -> tuple[str, ...] | None:
        """The control tools the version's record names (None: it names none, the default applies)."""
        self.load(version)
        with self._lock:
            return self._control[version]

    def images(self, memo: dict[str, frozenset[str]] | None = None) -> list[str]:
        """The images of every qualified agentic version here (what the machine approves and pulls).

        With `memo` (sha256 of a record.json -> its version's images), a version already listed is not read
        again and its declarations are not kept: the record pins tasks.jsonl by sha256. Entries of records no
        longer here are dropped."""
        found: set[str] = set()
        seen: set[str] = set()
        for record_path in sorted(self.root.glob("*/*/*/record.json")):
            try:
                raw = record_path.read_bytes()
                record = json.loads(raw)
                if record.get("status") != "qualified" or record.get("kind") != "agentic":
                    continue
                version = f"{record.get('account')}/{record.get('name')}@{record.get('sha256')}"
                if memo is None:
                    image, tasks = self.load(version)
                    found.update([image] if image else (i for t in tasks for i in self.task_images(t)))
                    continue
                key = hashlib.sha256(raw).hexdigest()
                listed = memo.get(key)
                if listed is None:
                    image, tasks, _, _ = self._read(version)
                    listed = frozenset([image] if image else (i for t in tasks for i in self.task_images(t)))
                    memo[key] = listed
                seen.add(key)
                found.update(listed)
            except (OSError, ValueError, CustomerVersionError):
                continue
        if memo is not None:
            for key in memo.keys() - seen:
                del memo[key]
        return sorted(found)


_IMAGES: dict[str, tuple[float, list[str]]] = {}
_IMAGES_LOCK = threading.Lock()
_LISTING_LOCK = threading.Lock()
"""One listing at a time: callers that find the list stale wait for it, not each parse every version."""
_VERSION_IMAGES: dict[str, dict[str, frozenset[str]]] = {}
"""Per root, each listed version's images by record sha256 (held under _LISTING_LOCK)."""


def approved_images(root: str | os.PathLike | None, *, clock=time.monotonic) -> list[str]:
    """The images of the qualified agentic versions under `root` (none without one), listed at most every
    `IMAGES_TTL_S`; a listing reads only the versions it has not seen."""
    if not root:
        return []
    key = str(root)

    def fresh() -> list[str] | None:
        with _IMAGES_LOCK:
            cached = _IMAGES.get(key)
            if cached is not None and clock() - cached[0] < IMAGES_TTL_S:
                return list(cached[1])
        return None

    listed = fresh()
    if listed is not None:
        return listed
    with _LISTING_LOCK:
        listed = fresh()
        if listed is not None:
            return listed
        images = CustomerVersions(root).images(_VERSION_IMAGES.setdefault(key, {}))
        with _IMAGES_LOCK:
            _IMAGES[key] = (clock(), images)
    return list(images)


__all__ = ["CUSTOMER_IMAGE_PREFIX", "ENVS_IMAGE_PREFIX", "HARBOR_IMAGE_PREFIX", "CustomerVersionError", "CustomerVersions", "VERSION", "approved_images"]
