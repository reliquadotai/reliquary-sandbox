"""Cathedral task images, snapshots and the pool of ready forks.

Every approved image is imported (Cathedral's prefetch, needed for multi-GB images): a box can
start from the import (a cold start, ~1 min, our helpers installed on the way). The images used
most recently, as many as the account's snapshot quota allows, also get a snapshot: the image
booted once, given our root-owned helpers under /.reliquary/bin, then snapshotted. A box of
such an image is a fork of it: a fresh copy of that disk in ~3-12 s. The pool keeps forks
booted ahead of demand so an open takes one without waiting."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .cathedral_client import TERMINAL_STATES, CathedralClient, CathedralError

_log = logging.getLogger(__name__)

# (template, vCPUs, memory GiB, $ per hour), from GET /v1/sandboxes/catalog (2026-11-29).
SIZES = (("sealed-1x2", 1, 2, 0.005), ("sealed-2x4", 2, 4, 0.01),
         ("sealed-4x8", 4, 8, 0.02), ("sealed-8x16", 8, 16, 0.04))
HOURLY = {name: rate for name, _, _, rate in SIZES}
HELPER_DIR = "/.reliquary/bin"
MAX_LIFETIME_S = 86_400
REFRESH_FRACTION = 0.2
"""A snapshot with less than this fraction of its TTL left is rebuilt."""


def template_for(nano_cpus: int, memory_bytes: int) -> str:
    """The smallest size that holds the box's CPUs and memory."""
    for name, cpus, gib, _ in SIZES:
        if nano_cpus <= cpus * 1_000_000_000 and memory_bytes <= gib * 1024**3:
            return name
    raise ValueError("No Cathedral size holds the box's CPUs and memory")


def spend_cap(template: str, lifetime_s: float) -> str:
    """max_spend_usd: Cathedral requires at least the hourly rate times the lifetime."""
    return f"{HOURLY[template] * lifetime_s / 3600 * 1.25 + 0.001:.4f}"


# Codes Cathedral answers when the sealed pool has no place now: a fork falls back to a cold start.
CAPACITY_CODES = frozenset({"sealed_pool_unavailable", "sealed_capacity_unavailable", "capacity_unavailable",
                            "no_capacity", "sold_out"})


def capacity_refusal(exc: BaseException) -> bool:
    """A create Cathedral refused (or a room it failed) for lack of a place, never the box's fault."""
    code = str(getattr(exc, "code", "") or "")
    return code in CAPACITY_CODES or "capacity" in code or "pool_unavailable" in code


CREDIT_CODES = frozenset({"insufficient_credits", "insufficient_balance", "key_budget_exceeded",
                          "allowance_exhausted"})
"""402s: the account cannot cover the create's hold. Retrying does nothing until credit is added."""


def credit_refusal(exc: BaseException) -> bool:
    return str(getattr(exc, "code", "") or "") in CREDIT_CODES


POOL_SPARE_S = 600
"""A ready fork lives this much past `cathedral_pool_idle_s` (when the pool deletes it): Cathedral holds rate x
lifetime from the balance at create, so a short lifetime keeps the hold small. A taken fork is renewed."""


SNAPSHOT_GONE_CODES = frozenset({"snapshot_not_ready", "snapshot_not_found", "snapshot_expired"})
"""The snapshot no longer forks (its sealed host dropped it, or it is gone): rebuild it, start cold meanwhile."""


def _setting(settings: Any, name: str, default: Any) -> Any:
    value = getattr(settings, name, default)
    return default if value is None else value


def _key(image: str, template: str) -> str:
    return f"{template}|{image}"


class SnapshotCatalog:
    """Imports by image and snapshots by (image, size), persisted so a restart reuses them."""

    def __init__(self, client: CathedralClient, settings: Any, *, namespace: str,
                 helpers: dict[str, Path], state_path: Path):
        self.client = client
        self.settings = settings
        self.namespace = namespace
        self.helpers = helpers  # name under HELPER_DIR -> local file
        self.state_path = state_path
        self.imports_path = state_path.with_name(state_path.stem + "-imports.json")
        self._lock = threading.Lock()
        self._building: dict[str, threading.Lock] = {}
        self._failures: dict[str, float] = {}
        self._pending: set[str] = set()
        self._jobs = ThreadPoolExecutor(max(1, int(settings.cathedral_snapshot_parallel)),
                                        thread_name_prefix="cathedral-images")
        self._entries: dict[str, dict[str, Any]] = self._load(self.state_path)
        self._imports: dict[str, dict[str, Any]] = self._load(self.imports_path)
        self._uses: dict[str, dict[str, float]] = {}  # key -> {"n": uses, "at": last use}
        for key, entry in self._entries.items():
            self._uses[key] = {"n": float(entry.get("uses") or 0),
                               "at": float(entry.get("used_at") or 0)}

    # -- state ------------------------------------------------------------------

    @staticmethod
    def _load(path: Path) -> dict[str, dict[str, Any]]:
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError):
            return {}

    def _save(self) -> None:
        for key, entry in self._entries.items():
            used = self._uses.get(key)
            if used:
                entry["uses"], entry["used_at"] = int(used["n"]), used["at"]
        for path, data in ((self.state_path, self._entries), (self.imports_path, self._imports)):
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
            os.replace(tmp, path)

    def touch(self, image: str, template: str) -> None:
        """A box of (image, template) was created: it ranks the image for a snapshot."""
        with self._lock:
            used = self._uses.setdefault(_key(image, template), {"n": 0, "at": 0})
            used["n"] += 1
            used["at"] = time.time()

    def imported(self, image: str) -> str | None:
        with self._lock:
            found = self._imports.get(image)
            return found["image_id"] if found else None

    def forget_import(self, image: str) -> None:
        with self._lock:
            if self._imports.pop(image, None) is not None:
                self._save()

    def _fresh(self, entry: dict[str, Any] | None) -> bool:
        if not entry or entry.get("state") != "ready":
            return False
        ttl = float(entry.get("ttl_s") or 0)
        return float(entry.get("expires_at") or 0) - time.time() > ttl * REFRESH_FRACTION

    def ready(self, image: str, template: str) -> dict[str, Any] | None:
        with self._lock:
            entry = self._entries.get(_key(image, template))
            return dict(entry) if self._fresh(entry) else None

    def usable(self, image: str, template: str) -> dict[str, Any] | None:
        """A snapshot that still forks (unexpired), even when it is due for a rebuild."""
        with self._lock:
            entry = self._entries.get(_key(image, template))
            if entry and entry.get("state") == "ready" and float(entry.get("expires_at") or 0) > time.time() + 60:
                return dict(entry)
        return None

    def forget(self, image: str, template: str, snapshot_id: str) -> None:
        """Cathedral says this snapshot no longer forks: drop it, so `maintain` builds a new one."""
        with self._lock:
            entry = self._entries.get(_key(image, template))
            if entry is None or entry.get("snapshot_id") != snapshot_id:
                return
            del self._entries[_key(image, template)]
            self._save()
        _log.warning("cathedral: snapshot %s of %s (%s) no longer forks; rebuilt at the next upkeep",
                     snapshot_id, image, template)
        self._delete_quietly(snapshot_id)

    def images_ready(self, template: str) -> set[str]:
        """Images a box can start from: a usable snapshot (fast) or an import (cold start)."""
        with self._lock:
            snapped = {entry["image"] for entry in self._entries.values()
                       if entry.get("template") == template and entry.get("state") == "ready"
                       and float(entry.get("expires_at") or 0) > time.time() + 60}
            return snapped | set(self._imports)

    def count(self) -> int:
        with self._lock:
            return len(self._entries)

    def imports_count(self) -> int:
        with self._lock:
            return len(self._imports)

    # -- building ---------------------------------------------------------------

    def ensure(self, image: str, template: str) -> dict[str, Any]:
        """A fresh snapshot for (image, template), built now if needed (minutes for a new image)."""
        key = _key(image, template)
        with self._lock:
            gate = self._building.setdefault(key, threading.Lock())
        with gate:
            found = self.ready(image, template)
            if found:
                return found
            old = self._entries.get(key)
            entry = self._build(image, template)
            with self._lock:
                self._entries[key] = entry
                self._save()
            if old and old.get("snapshot_id") and old["snapshot_id"] != entry["snapshot_id"]:
                self._delete_quietly(old["snapshot_id"])
            return entry

    def import_now(self, image: str) -> str:
        """Import `image` (or find its earlier import) and record its id."""
        imported = self.client.import_image(image)
        image_id = imported.get("image_id")
        deadline = time.monotonic() + self.settings.cathedral_import_timeout_s
        while imported.get("state") != "ready":
            if imported.get("state") in ("failed", "error") or time.monotonic() > deadline:
                raise CathedralError(None, "import_failed", f"{image}: {imported.get('state')}")
            time.sleep(3)
            imported = self.client.get_image(image_id) or {}
        with self._lock:
            self._imports[image] = {"image_id": image_id, "imported_at": time.time()}
            self._save()
        return image_id

    def _build(self, image: str, template: str) -> dict[str, Any]:
        started = time.monotonic()
        image_id = self.imported(image) or self.import_now(image)
        lifetime = 3600
        room = self.client.create({
            "template": template, "image_id": image_id, "required_hardware": "amd_sev_snp",
            "network": "deny_all", "lifetime_seconds": lifetime,
            "max_spend_usd": spend_cap(template, lifetime),
            "labels": {"rq-ns": self.namespace, "rq-src": "1"}})
        sandbox_id = room["id"]
        try:
            room = self.client.wait_running(sandbox_id, self.settings.cathedral_create_timeout_s)
            self.install_helpers(sandbox_id)
            ttl = int(self.settings.cathedral_snapshot_ttl_s)
            snap = self.client.snapshot(sandbox_id, ttl, {"rq-ns": self.namespace})
            snapshot_id = snap["id"]
            deadline = time.monotonic() + 600
            while snap.get("state") == "creating" and time.monotonic() < deadline:
                time.sleep(1)
                snap = self.client.get_snapshot(snapshot_id) or {}
            if snap.get("state") != "ready":
                self._delete_quietly(snapshot_id)
                raise CathedralError(None, "snapshot_failed", f"{image}: {snap.get('state')}")
        finally:
            try:
                self.client.delete(sandbox_id)
            except CathedralError:
                _log.warning("cathedral: source room %s of %s not deleted", sandbox_id, image)
        _log.info("cathedral snapshot %s of %s (%s) ready in %.0f s on %s", snapshot_id, image,
                  template, time.monotonic() - started, room.get("hotel"))
        return {"image": image, "template": template, "snapshot_id": snapshot_id,
                "image_id": image_id, "hotel": room.get("hotel"), "state": "ready", "ttl_s": ttl,
                "expires_at": time.time() + ttl, "built_at": time.time()}

    def install_helpers(self, sandbox_id: str) -> None:
        """Our helpers, root-owned under HELPER_DIR, checked by digest: one upload each, then
        one exec with the image's own sh (our busybox is not there yet)."""
        digests, moves = {}, []
        for name, local in self.helpers.items():
            data = local.read_bytes()
            digests[f"{HELPER_DIR}/{name}"] = hashlib.sha256(data).hexdigest()
            staged = f"/work/.rq-helper-{name}"
            self.client.put_file(sandbox_id, staged, data)
            moves += [staged, f"{HELPER_DIR}/{name}"]
        result = self.client.exec(sandbox_id, {"timeout_seconds": 40, "command": [
            "sh", "-c", 'd=$1; shift; mkdir -p "$d" || exit 1\n'
                        'while [ $# -gt 1 ]; do mv -f "$1" "$2" && chown 0:0 "$2" && chmod 0555 "$2" '
                        '|| exit 1; shift 2; done\nchmod 0755 "$d" && "$d/busybox" sha256sum "$d"/*',
            "install", HELPER_DIR, *moves]})
        if result.get("exit_code") not in (0, None) or result.get("timed_out"):
            raise CathedralError(None, "helper_install_failed", str(result.get("stderr"))[:300])
        found = {}
        for line in str(result.get("stdout") or "").splitlines():
            digest, _, path = line.partition("  ")
            found[path.strip()] = digest
        if any(found.get(path) != digest for path, digest in digests.items()):
            raise CathedralError(None, "helper_install_failed", "a helper's digest does not match")

    def _delete_quietly(self, snapshot_id: str) -> None:
        try:
            self.client.delete_snapshot(snapshot_id)
        except CathedralError:
            _log.warning("cathedral: snapshot %s not deleted", snapshot_id)

    # -- maintenance ------------------------------------------------------------

    def wanted(self, images: list[str], template: str) -> list[str]:
        """The images that keep a snapshot, at most `cathedral_max_snapshots`: those used at
        least `cathedral_snapshot_min_uses` times, most recent first, then the approved order
        (a fresh gateway snapshots its first images before any use)."""
        cap = int(self.settings.cathedral_max_snapshots)
        floor = int(getattr(self.settings, "cathedral_snapshot_min_uses", 2))
        approved = list(dict.fromkeys(images))
        with self._lock:
            uses = {image: self._uses.get(_key(image, template), {"n": 0, "at": 0})
                    for image in approved}
        hot = sorted((image for image in approved if uses[image]["n"] >= floor),
                     key=lambda image: -uses[image]["at"])
        cold = [image for image in approved if uses[image]["n"] < floor]
        return (hot + cold)[:cap]

    def maintain(self, images: list[str], template: str) -> None:
        """Import every approved image; keep snapshots of `wanted` ones (building missing or
        ageing ones, deleting the others); drop what is no longer approved. Work runs on the
        catalog's own threads and never blocks this call; a failure backs off for 10 minutes."""
        approved = set(images)
        wanted = self.wanted(images, template)
        with self._lock:
            evicted = [key for key, entry in self._entries.items()
                       if entry.get("template") == template and entry["image"] not in wanted
                       and key not in self._pending]
            dropped = [self._entries.pop(key)["snapshot_id"] for key in evicted]
            unlisted = [image for image in self._imports if image not in approved]
            for image in unlisted:
                del self._imports[image]
            if dropped or unlisted:
                self._save()
        for snapshot_id in dropped:
            self._delete_quietly(snapshot_id)
        now = time.monotonic()

        def due(key: str) -> bool:
            return key not in self._pending and now - self._failures.get(key, -1e9) > 600

        for image in wanted:  # snapshots first: they also import
            key = _key(image, template)
            if not self.ready(image, template) and due(key):
                self._submit(key, self.ensure, image, template)
        for image in images:
            key = "import|" + image
            if self.imported(image) is None and due(key):
                self._submit(key, self.import_now, image)

    def _submit(self, key: str, work: Any, *args: Any) -> None:
        with self._lock:
            if key in self._pending:
                return
            self._pending.add(key)

        def run() -> None:
            try:
                work(*args)
            except Exception:
                self._failures[key] = time.monotonic()
                _log.warning("cathedral: %s failed", key, exc_info=True)
            finally:
                with self._lock:
                    self._pending.discard(key)

        self._jobs.submit(run)

    def close(self) -> None:
        self._jobs.shutdown(wait=False, cancel_futures=True)


class ForkPool:
    """Booted forks ready to be taken, per (image, size)."""

    def __init__(self, client: CathedralClient, catalog: SnapshotCatalog, settings: Any, *,
                 namespace: str):
        self.client = client
        self.catalog = catalog
        self.settings = settings
        self.namespace = namespace
        self._ready: dict[str, deque[tuple[str, float]]] = {}
        self._inflight: dict[str, int] = {}
        self._misses: dict[str, int] = {}     # misses since the last refill, per key
        self._burst_at: dict[str, float] = {}  # when the key's last burst was asked
        self._batch_ok = True
        self.paused_until = 0.0
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.fallbacks = 0

    def _pause(self, exc: BaseException) -> None:
        """No credit for a hold: no pool fork is asked for `cathedral_credit_backoff_s` (402s are never retried)."""
        backoff = float(_setting(self.settings, "cathedral_credit_backoff_s", 300))
        with self._lock:
            first = time.monotonic() >= self.paused_until
            self.paused_until = time.monotonic() + backoff
            self._misses.clear()
        if first:
            _log.warning("cathedral: %s; the pool asks for no fork for %.0f s",
                         getattr(exc, "code", exc), backoff)

    def paused(self) -> bool:
        return time.monotonic() < self.paused_until

    def fork(self, image: str, template: str, *, labels: dict[str, str], lifetime_s: float,
             timeout_s: float | None = None, spend_s: float | None = None) -> str:
        """A running fork of the image's snapshot (raises CathedralError). `spend_s`: the lifetime its spend cap
        covers, renewals included (the lifetime by default)."""
        snap = self.catalog.usable(image, template)
        if snap is None:
            raise CathedralError(None, "no_snapshot", f"{image} has no ready snapshot")
        lifetime = int(min(MAX_LIFETIME_S, max(600, lifetime_s)))
        cap = int(min(MAX_LIFETIME_S, max(lifetime, spend_s or 0)))
        try:
            room = self.client.create({
                "snapshot_id": snap["snapshot_id"], "required_hardware": "amd_sev_snp",
                "network": "deny_all", "lifetime_seconds": lifetime,
                "max_spend_usd": spend_cap(template, cap), "labels": labels})
        except CathedralError as exc:
            if exc.code in SNAPSHOT_GONE_CODES:
                self.catalog.forget(image, template, snap["snapshot_id"])
            if credit_refusal(exc):
                self._pause(exc)
            raise
        sandbox_id = room["id"]
        try:
            self.client.wait_running(sandbox_id, timeout_s or self.settings.cathedral_create_timeout_s)
        except Exception:
            try:
                self.client.delete(sandbox_id)
            except CathedralError:
                pass
            raise
        return sandbox_id

    def open(self, image: str, template: str, *, labels: dict[str, str], lifetime_s: float) -> tuple[str, str]:
        """A running room for a box: a fork of the image's snapshot when there is one, else a cold start. A fork
        refused for lack of a place, or not running within `cathedral_fork_fallback_s`, is abandoned for a cold
        start (as fast once the image is on the host); so is one whose snapshot Cathedral no longer holds (dropped, to be
        rebuilt). Answers (sandbox_id, "fork" | "cold" | "fallback")."""
        if self.catalog.usable(image, template) is None:
            return self.cold(image, template, labels=labels, lifetime_s=lifetime_s), "cold"
        wait = float(_setting(self.settings, "cathedral_fork_fallback_s", 60))
        try:
            return self.fork(image, template, labels=labels, lifetime_s=lifetime_s, timeout_s=wait), "fork"
        except CathedralError as exc:
            if not (capacity_refusal(exc) or exc.code == "create_timeout" or exc.code in SNAPSHOT_GONE_CODES):
                raise
            with self._lock:
                self.fallbacks += 1
            _log.warning("cathedral: fork of %s %s (%s): cold start instead", image, template, exc.code)
        return self.cold(image, template, labels=labels, lifetime_s=lifetime_s), "fallback"

    def batch_fork(self, image: str, template: str, count: int, *, labels: dict[str, str], lifetime_s: float,
                   timeout_s: float | None = None, spend_s: float | None = None) -> list[str]:
        """`count` running forks of the image's snapshot in one batch create (Cathedral books them in the
        background, ~5-6 a second a host). Rooms not running in time, or failed, are deleted; the ones that run are
        answered (possibly fewer than asked). Falls back to parallel single forks where the batch call is refused."""
        snap = self.catalog.usable(image, template)
        if snap is None or count <= 0:
            return []
        if not self._batch_ok:
            return self._parallel_forks(image, template, count, labels=labels, lifetime_s=lifetime_s,
                                        timeout_s=timeout_s, spend_s=spend_s)
        lifetime = int(min(MAX_LIFETIME_S, max(600, lifetime_s)))
        cap = int(min(MAX_LIFETIME_S, max(lifetime, spend_s or 0)))
        body = {"snapshot_id": snap["snapshot_id"], "required_hardware": "amd_sev_snp", "network": "deny_all",
                "lifetime_seconds": lifetime, "max_spend_usd": spend_cap(template, cap), "labels": labels,
                "count": int(count)}
        try:
            answer = self.client.create_batch(body)
        except CathedralError as exc:
            if exc.code in SNAPSHOT_GONE_CODES:
                self.catalog.forget(image, template, snap["snapshot_id"])
                return []
            if credit_refusal(exc):
                self._pause(exc)
                raise
            if exc.infra or capacity_refusal(exc):
                raise
            # Refused for what the call is (sealed pools refuse batch forks: unsupported_on_sealed_pool):
            # remembered, so later groups go straight to single forks.
            self._batch_ok = False
            _log.warning("cathedral: batch create refused (%s): single forks from now on", exc.code)
            return self._parallel_forks(image, template, count, labels=labels, lifetime_s=lifetime_s,
                                        timeout_s=timeout_s, spend_s=spend_s)
        ids = list(answer.get("sandbox_ids") or [])
        deadline = time.monotonic() + float(timeout_s or self.settings.cathedral_create_timeout_s)
        running: list[str] = []
        pending = list(ids)
        while pending:
            still: list[str] = []
            for sandbox_id in pending:
                room = self.client.get(sandbox_id)
                state = (room or {}).get("state")
                if state == "running":
                    running.append(sandbox_id)
                elif room is None or state in TERMINAL_STATES:
                    self._delete(sandbox_id)
                else:
                    still.append(sandbox_id)
            pending = still
            if pending and time.monotonic() >= deadline:
                for sandbox_id in pending:
                    self._delete(sandbox_id)
                break
            if pending:
                time.sleep(1.0)
        if len(running) < len(ids):
            _log.warning("cathedral: batch of %d forks of %s: %d running", len(ids), image, len(running))
        return running

    def _parallel_forks(self, image: str, template: str, count: int, *, labels: dict[str, str],
                        lifetime_s: float, timeout_s: float | None, spend_s: float | None = None) -> list[str]:
        """Single forks a few at a time; the ones not yet sent are dropped once Cathedral refuses for credit."""
        def one() -> str | None:
            if self.paused():
                return None
            return self.fork(image, template, labels=labels, lifetime_s=lifetime_s, timeout_s=timeout_s,
                             spend_s=spend_s)

        out: list[str] = []
        with ThreadPoolExecutor(max(1, min(4, count))) as workers:
            futures = [workers.submit(one) for _ in range(count)]
            for future in futures:
                try:
                    sandbox_id = future.result()
                except CathedralError as exc:
                    if not credit_refusal(exc):
                        _log.warning("cathedral: fork of %s failed: %s", image, exc.code)
                    continue
                except Exception:
                    _log.warning("cathedral: fork of %s failed", image, exc_info=True)
                    continue
                if sandbox_id is not None:
                    out.append(sandbox_id)
        return out

    def cold(self, image: str, template: str, *, labels: dict[str, str], lifetime_s: float,
             timeout_s: float | None = None) -> str:
        """A running room started from the image's import (no snapshot): slower, ~1 min, and
        given our helpers before it is handed out (raises CathedralError)."""
        lifetime = int(min(MAX_LIFETIME_S, max(600, lifetime_s)))
        for attempt in range(2):
            image_id = self.catalog.imported(image) or self.catalog.import_now(image)
            try:
                room = self.client.create({
                    "template": template, "image_id": image_id,
                    "required_hardware": "amd_sev_snp", "network": "deny_all",
                    "lifetime_seconds": lifetime, "max_spend_usd": spend_cap(template, lifetime),
                    "labels": labels})
                break
            except CathedralError as exc:
                if credit_refusal(exc):
                    self._pause(exc)
                if attempt or exc.infra or credit_refusal(exc):
                    raise
                self.catalog.forget_import(image)  # the import is gone: import it again
        sandbox_id = room["id"]
        try:
            self.client.wait_running(sandbox_id, timeout_s or self.settings.cathedral_create_timeout_s)
            self.catalog.install_helpers(sandbox_id)
        except Exception:
            try:
                self.client.delete(sandbox_id)
            except CathedralError:
                pass
            raise
        return sandbox_id

    def take(self, image: str, template: str) -> str | None:
        key = _key(image, template)
        with self._lock:
            queue = self._ready.get(key)
            if queue:
                self.hits += 1
                return queue.popleft()[0]
            self.misses += 1
            self._misses[key] = self._misses.get(key, 0) + 1
        return None

    def size(self) -> int:
        with self._lock:
            return sum(len(queue) for queue in self._ready.values())

    def refill(self, images: list[str], template: str, *, executor: ThreadPoolExecutor) -> None:
        """Keep `cathedral_pool_per_image` booted forks per ready image, and after a miss ask once for the rest of
        its group: `cathedral_pool_burst` minus the boxes that already missed (they opened their own rooms), at
        most one burst per image per `cathedral_pool_idle_s`. Never more than `cathedral_pool_max_rooms` ready or
        booting in all, nothing while Cathedral refuses for credit, and forks idle past `cathedral_pool_idle_s`
        are deleted."""
        target = int(self.settings.cathedral_pool_per_image)
        idle = float(self.settings.cathedral_pool_idle_s)
        now = time.monotonic()
        expired: list[str] = []
        with self._lock:
            for queue in self._ready.values():
                while queue and now - queue[0][1] > idle:
                    expired.append(queue.popleft()[0])
        for sandbox_id in expired:
            executor.submit(self._delete, sandbox_id)
        burst = int(_setting(self.settings, "cathedral_pool_burst", 0))
        batch_min = int(_setting(self.settings, "cathedral_pool_batch_min", 4))
        room_cap = int(_setting(self.settings, "cathedral_pool_max_rooms", 32))
        if (target <= 0 and burst <= 0) or self.paused():
            with self._lock:
                self._misses.clear()
            return
        with self._lock:
            held = sum(len(queue) for queue in self._ready.values()) + sum(self._inflight.values())
        for image in images:
            if self.catalog.usable(image, template) is None:
                continue
            key = _key(image, template)
            with self._lock:
                missed = self._misses.pop(key, 0)
                owed = 0
                if burst > 0 and missed and now - self._burst_at.get(key, -1e18) > idle:
                    owed = max(0, burst - missed)
                    self._burst_at[key] = now
                have = len(self._ready.get(key, ())) + self._inflight.get(key, 0)
                need = min(max(0, target - have) + owed, max(0, room_cap - held))
                if need > 0:
                    self._inflight[key] = self._inflight.get(key, 0) + need
                    held += need
            if need >= batch_min:
                executor.submit(self._add_batch, image, template, key, need)
            else:
                for _ in range(max(0, need)):
                    executor.submit(self._add, image, template, key)

    def _add(self, image: str, template: str, key: str) -> None:
        try:
            if self.paused():
                return
            sandbox_id = self.fork(image, template, lifetime_s=self._pool_lifetime(), spend_s=MAX_LIFETIME_S,
                                   labels={"rq-ns": self.namespace, "rq-pool": "1"})
        except CathedralError as exc:
            if not credit_refusal(exc):
                _log.warning("cathedral: pool fork of %s failed: %s", image, exc.code)
            return
        except Exception:
            _log.warning("cathedral: pool fork of %s failed", image, exc_info=True)
            return
        finally:
            with self._lock:
                self._inflight[key] = max(0, self._inflight.get(key, 0) - 1)
        with self._lock:
            self._ready.setdefault(key, deque()).append((sandbox_id, time.monotonic()))

    def _add_batch(self, image: str, template: str, key: str, count: int) -> None:
        try:
            rooms = [] if self.paused() else self.batch_fork(
                image, template, count, lifetime_s=self._pool_lifetime(), spend_s=MAX_LIFETIME_S,
                labels={"rq-ns": self.namespace, "rq-pool": "1"})
        except Exception:
            _log.warning("cathedral: pool batch of %d forks of %s failed", count, image, exc_info=True)
            rooms = []
        finally:
            with self._lock:
                self._inflight[key] = max(0, self._inflight.get(key, 0) - count)
        now = time.monotonic()
        with self._lock:
            self._ready.setdefault(key, deque()).extend((sandbox_id, now) for sandbox_id in rooms)

    def _pool_lifetime(self) -> int:
        return int(float(self.settings.cathedral_pool_idle_s) + POOL_SPARE_S)

    def _delete(self, sandbox_id: str) -> None:
        try:
            self.client.delete(sandbox_id)
        except CathedralError:
            _log.warning("cathedral: pooled room %s not deleted", sandbox_id)

    def drain(self) -> None:
        with self._lock:
            rooms = [sid for queue in self._ready.values() for sid, _ in queue]
            self._ready.clear()
        for sandbox_id in rooms:
            self._delete(sandbox_id)
