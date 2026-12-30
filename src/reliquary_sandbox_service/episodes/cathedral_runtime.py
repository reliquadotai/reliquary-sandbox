"""Task boxes on Cathedral confidential rooms instead of local Docker + gVisor.

Every box is a fork of its image's snapshot (cathedral_pool). The helpers, framing and
fault rules of TaskBoxRuntime are kept: only the Docker layer is replaced. Each exec runs
EXEC_WRAP under our busybox as root; it drops to the call's uid with rq-setuid, carries
binary stdin and output as base64 (Cathedral's exec API is text only) and appends the
command's exit status and the room's CPU counter."""

from __future__ import annotations

import base64
import binascii
import errno
import hashlib
import json
import logging
import math
import os
import re
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from ..settings import approved_episode_images
from ..task_runtime import (
    HELPER,
    MIN_HELPER_VERSION,
    TOOLS_DIR,
    BoxFault,
    BoxSpec,
    ExecResult,
    InfraFault,
    InfraUnavailable,
    RuntimeOperationError,
    TaskBoxRuntime,
    _bounded,
    _cut_by_budget,
    _framed,
    _script,
)
from .cathedral_client import CathedralClient, CathedralError
from .cathedral_pool import HELPER_DIR, SIZES, ForkPool, SnapshotCatalog, template_for

_log = logging.getLogger(__name__)

SETUID = HELPER_DIR + "/rq-setuid"
SYNC_MAX_S = 40.0
"""Longest plain call sent as one sync exec (Cathedral waits 45 s)."""
STOP_SLACK_S = 5
"""Seconds added to a sync exec that stops the box's processes after its command."""
WAIT_MAX_S = 35.0
"""Longest wait of one exec on a detached call; longer calls wait again in further execs."""
STDIN_INLINE = 900_000
"""Base64 characters sent inline as the exec's stdin (Cathedral takes 1 MiB of text); larger
input is uploaded to /work first."""
UPLOAD_CHUNK = 64 * 1024**2
"""Bytes of one Files API upload: the proxy in front of Cathedral refuses a request body past ~100 MiB (413)."""
CLK_TCK = 100
ARCHIVE_DIR = HELPER_DIR + "/out"
"""Where an archive is written in the box before it is read back in chunks (root's, sticky, unlistable)."""
ARCHIVE_CHUNK = 8 * 1024**2
"""Bytes of archive per exec: base64 in a sync exec's stdout, which Cathedral cuts at 16 MiB."""
ARCHIVE_DIR_MAKE = _script(f'@B@ mkdir -p -m 1733 {ARCHIVE_DIR} && exec @B@ chmod 1733 {ARCHIVE_DIR}')
ARCHIVE_WRITE = _script('umask 077; f=$1; shift; cd / || exit 2; @B@ tar -cf "$f" -- "$@" || exit $?; '
                        '@B@ wc -c < "$f" && exec @B@ sha256sum "$f"')
ARCHIVE_READ = _framed('exec @B@ dd if="$1" bs="$2" skip="$3" count=1 2>/dev/null')
ARCHIVE_REMOVE = _script('exec @B@ rm -f -- "$1"')
UPLOAD_APPEND = _script('@B@ cat -- "$1" >> "$2" || exit $?; exec @B@ rm -f -- "$1"')
NOCWD = b"OCI runtime exec failed: failed to find initial working directory\n"
_NO_DOCKER = object()

# A new box's tools directory and workdir are made by its first exec, as root ($6 / $7).
PREPARE = (r"""
if [ "$p" != - ]; then $B mkdir -p -m 1777 @T@ && $B chmod 1777 @T@ && $B mkdir -p -- "$p" \
  || { printf 'RQX-PREP'; exit 0; }; fi
if [ "$w" != - ] && ! cd -- "$w" 2>/dev/null; then printf 'RQX-NOCWD'; exit 0; fi
""").replace("@T@", TOOLS_DIR)
# The script in $ra (STOP_PROCESSES), as root, once the command ended; " <status>" in $z.
_AFTER = r"""
z=; if [ "${ra:--}" != - ]; then $B sh -c "$ra" after </dev/null >/dev/null 2>&1; z=" $?"; fi
"""
# $1 nonce, $2 uid ("-": stay root), $3 gid, $4 workdir ("-": /), $5 stdin ("-" none,
# "@" base64 on our stdin, else a staged file), $6 the workdir to prepare ("-": none), $7 a
# script run as root once the command ended ("-": none; its status ends the trailer), then
# the command. The command's stdout and stderr come back base64 between markers the command
# cannot forge (its own output is encoded), with its exit status and the room's busy CPU
# jiffies.
EXEC_WRAP = _script(r"""
t=/dev/shm/.rq-x.$1; u=$2; g=$3; w=$4; i=$5; p=$6; ra=$7; shift 7
B=@B@
run() { if [ "$u" = - ]; then "$@"; else @S@ "$u" "$g" "$@"; fi; }
""" + PREPARE + r"""
read -r _ us ni sy _ _ irq sirq st _ < /proc/stat; c0=$((us + ni + sy + irq + sirq + st))
{ case $i in
    -) run "$@" </dev/null 2>"$t.e" ;;
    @) $B base64 -d | run "$@" 2>"$t.e" ;;
    *) run "$@" <"$i" 2>"$t.e" ;;
  esac; echo $? > "$t.s"; } | $B base64 -w 0
""" + _AFTER + r"""
printf '\nRQX-ERR '; $B base64 -w 0 "$t.e" 2>/dev/null
s=-1; [ -f "$t.s" ] && read -r s < "$t.s"
read -r _ us ni sy _ _ irq sirq st _ < /proc/stat
printf '\nRQX-END %s %s %s%s\n' "$s" "$c0" $((us + ni + sy + irq + sirq + st)) "$z"
$B rm -f "$t.e" "$t.s"; case $i in -|@) ;; *) $B rm -f "$i" ;; esac
""").replace("@S@", SETUID)
# SIGKILL everything except PID 1 (the room's `sleep infinity`), this shell's ancestors and
# the other children of the EXEC_WRAP running it (its base64 encoder). Cathedral starts each
# exec from outside the room (parent pid 0), so the agent's leftovers are all the rest.
BOOT_CHILD_TICKS = 100
"""A child of PID 1 started within this many clock ticks (CLK_TCK) of it is the image's own command under an init
such as tini, which exits, the room with it, when that child dies: STOP_PROCESSES keeps it. A process the agent
leaves behind is reparented to PID 1 long after the room booted, and is killed."""
STOP_PROCESSES = _script(
    'B=@B@; ppid() { q=; while read -r k v; do [ "$k" = PPid: ] && q=$v && break; done '
    '< "/proc/$1/status"; echo "$q"; }; '
    'keep=" 1 $$ "; chain="$$"; p=$$; while :; do q=$(ppid "$p"); '
    '[ -n "$q" ] && [ "$q" != 0 ] || break; keep="$keep$q "; chain="$q $chain"; p=$q; done; '
    'set -- $chain; wrap=${2:-}; '
    'if [ -n "$wrap" ]; then for d in /proc/[0-9]*; do c=${d#/proc/}; '
    '[ "$(ppid "$c" 2>/dev/null)" = "$wrap" ] && keep="$keep$c "; done; fi; '
    'read -r s < /proc/1/stat; set -- ${s##*) }; boot=${20}; '
    'round=0; while [ "$round" -lt 20 ]; do round=$((round+1)); killed=0; '
    'for d in /proc/[0-9]*; do p=${d#/proc/}; case "$keep" in *" $p "*) continue;; esac; '
    'read -r s < "$d/stat" 2>/dev/null || continue; set -- ${s##*) }; [ "$1" = Z ] && continue; '
    '[ "$2" = 1 ] && [ $((${20} - boot)) -le @W@ ] && continue; '
    '$B kill -s KILL "$p" 2>/dev/null && killed=1; done; '
    '[ "$killed" = 0 ] && exit 0; $B sleep 0.05; done; exit 3').replace("@W@", str(BOOT_CHILD_TICKS))
# A call that may outlive one exec runs detached: DETACH_WRAP starts JOB in its own session
# (it survives the exec), then waits for it like WAIT_JOB, which later execs repeat. JOB
# writes the encoded stdout, at most $5 bytes of each stream, and publishes the status last.
JOB = _script(r"""
t=$1; u=$2; g=$3; i=$4; n=$5; shift 5
B=@B@
run() { if [ "$u" = - ]; then "$@"; else @S@ "$u" "$g" "$@"; fi; }
$B mkfifo "$t.f" || exit 1
( $B head -c "$n" > "$t.e"; $B cat > /dev/null ) < "$t.f" &
{ run "$@" < "$i" 2> "$t.f"; echo $? > "$t.c"; } | { $B head -c "$n"; $B cat > /dev/null; } \
  | $B base64 -w 0 > "$t.o"
wait
$B mv "$t.c" "$t.s"
""".replace("@S@", SETUID))
# Wait up to $k tenths of a second for the job, by the clock (on a busy room each round takes
# longer than its sleep, and Cathedral cuts the exec 8 s after the wait); print RQX-WAIT if it
# still runs, else its output and trailer (status 137 when the job was killed before it
# finished).
_WAIT = r"""
q=$($B cat "$t.p" 2>/dev/null)
alive() { [ -n "$q" ] && read -r x < "/proc/$q/stat" 2>/dev/null && set -- ${x##*) } \
  && [ "$1" != Z ]; }
cs() { read -r c _ < /proc/uptime; c=${c%.*}${c#*.}; echo "${c#0}"; }
e=$(( $(cs) + k * 10 ))
while [ ! -f "$t.s" ] && [ "$(cs)" -lt "$e" ] && alive; do $B sleep 0.1; done
if [ -f "$t.s" ]; then read -r s < "$t.s"; elif alive; then printf 'RQX-WAIT'; exit 0; else s=137; fi
""" + _AFTER + r"""
$B cat "$t.o" 2>/dev/null
printf '\nRQX-ERR '; $B base64 -w 0 "$t.e" 2>/dev/null
read -r _ us ni sy _ _ irq sirq st _ < /proc/stat
c0=$($B cat "$t.0" 2>/dev/null)
printf '\nRQX-END %s %s %s%s\n' "$s" "${c0:-0}" $((us + ni + sy + irq + sirq + st)) "$z"
$B rm -f "$t.o" "$t.e" "$t.c" "$t.s" "$t.f" "$t.p" "$t.i" "$t.0"
case $i in /work/.rq-in.*) $B rm -f "$i" ;; esac
"""
# $1 JOB, $2 nonce, $3 uid, $4 gid, $5 workdir, $6 stdin, $7 workdir to prepare, $8 byte cap,
# $9 wait (tenths), $10 the script run after the job (as EXEC_WRAP's $7), then the command.
DETACH_WRAP = _script(r"""
J=$1; t=/dev/shm/.rq-x.$2; u=$3; g=$4; w=$5; i=$6; p=$7; n=$8; k=$9; ra=${10}; shift 10
B=@B@
""" + PREPARE + r"""
case $i in -) i=/dev/null ;; @) $B base64 -d > "$t.i" || exit 1; i=$t.i ;; esac
read -r _ us ni sy _ _ irq sirq st _ < /proc/stat; echo $((us + ni + sy + irq + sirq + st)) > "$t.0"
$B setsid $B sh -c "$J" job "$t" "$u" "$g" "$i" "$n" "$@" < /dev/null > /dev/null 2>&1 &
echo $! > "$t.p"
""" + _WAIT)
# $1 nonce, $2 wait (tenths), $3 the staged stdin file ("-": none), $4 the script run after.
WAIT_JOB = _script(r"""
t=/dev/shm/.rq-x.$1; k=$2; i=$3; ra=$4
B=@B@
""" + _WAIT)
KILL_JOB = _script(r"""
B=@B@; q=$($B cat "/dev/shm/.rq-x.$1.p" 2>/dev/null)
[ -n "$q" ] && { $B kill -s KILL -- "-$q" 2>/dev/null || $B kill -s KILL "$q" 2>/dev/null; }; exit 0
""")
# CLEAR_ROOT then TAR_EXTRACT ($1 root, $2 extraction directory); rm failing exits 4.
RESTORE_ROOT = _script('[ -L "$1" ] && exit 3; @B@ rm -rf -- "$1" || exit 4; '
                       '@B@ mkdir -p -- "$2" && cd -- "$2" && exec @B@ tar -xof -')
_STOPPED = re.compile(r"\bcontainer [0-9a-f]+ is not running\b")
"""Cathedral's answer to an exec in a room whose container has stopped."""
_END = re.compile(r"\nRQX-ERR ([A-Za-z0-9+/=]*)\nRQX-END (-?\d+) (\d+) (\d+)(?: (\d+))?\n?\Z")


def _waiting(reply: dict[str, Any]) -> bool:
    """The job still runs: our wait said so, or Cathedral cut the wait exec with no output (the
    detached job outlives it; the next wait reads its result)."""
    out = reply.get("stdout") or ""
    return out.startswith("RQX-WAIT") or (bool(reply.get("timed_out")) and not out)


def _b64(text: str) -> bytes:
    text = text[: len(text) - len(text) % 4]
    try:
        return base64.b64decode(text)
    except (binascii.Error, ValueError):
        return b""


class CathedralBoxRuntime(TaskBoxRuntime):
    FUSED_STOP = True
    NS = "rq-ns"
    BOX = "rq-box"
    EPISODE = "rq-ep"

    def __init__(self, settings: Any, *, namespace: str, client: CathedralClient | None = None,
                 catalog: SnapshotCatalog | None = None, pool: ForkPool | None = None):
        super().__init__(settings, client=None, namespace=namespace, exec_transport=_NO_DOCKER)
        if client is None:
            key = Path(settings.cathedral_key_file).read_text().strip()
            client = CathedralClient(settings.cathedral_api_url, key,
                                     retry_window_s=settings.cathedral_retry_window_s)
        self.api = client
        state_dir = Path(settings.state_dir)
        state_dir.mkdir(parents=True, exist_ok=True)
        self.template = settings.cathedral_template
        # Sizes that keep snapshots and ready forks: the default one first, then any lighter or larger extra.
        self.templates = list(dict.fromkeys([self.template, *(getattr(settings, "cathedral_extra_templates",
                                                                       None) or [])]))
        self.catalog = catalog or SnapshotCatalog(
            client, settings, namespace=namespace, state_path=state_dir / "cathedral-snapshots.json",
            helpers={"busybox": Path(settings.episode_helper_busybox),
                     "rq-setuid": Path(settings.cathedral_setuid_helper)})
        self.pool = pool or ForkPool(client, self.catalog, settings, namespace=namespace)
        self._state_path = state_dir / "cathedral-boxes.json"
        self._state_lock = threading.Lock()
        self._rooms: dict[str, dict[str, Any]] = self._load()
        self._ids_cache: dict[tuple[str, str], tuple[str, str]] = {}
        self._cpu_at: dict[str, float] = {}
        self._maintenance: threading.Thread | None = None
        self._stop = threading.Event()
        self._workers = ThreadPoolExecutor(max(2, int(settings.cathedral_snapshot_parallel)),
                                           thread_name_prefix="cathedral")

    # -- persisted box records --------------------------------------------------

    def _load(self) -> dict[str, dict[str, Any]]:
        try:
            return json.loads(self._state_path.read_text())
        except (OSError, ValueError):
            return {}

    def _save(self) -> None:
        tmp = self._state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._rooms, sort_keys=True))
        os.replace(tmp, self._state_path)

    def _record(self, box_id: str) -> dict[str, Any]:
        with self._state_lock:
            record = self._rooms.get(box_id)
        if record is None:
            try:
                rooms = self.api.list(f"{self.BOX}={box_id}")
            except CathedralError as exc:
                raise InfraFault("Cathedral is unreachable") from exc
            live = [r for r in rooms if (r.get("labels") or {}).get(self.NS) == self.namespace
                    and r.get("state") not in ("deleted", "deleting")]
            if not live:
                raise InfraFault("The box no longer exists")
            record = {"sandbox_id": live[0]["id"], "env": {}, "workdir": "/", "user": None}
            _log.warning("box %s: record rebuilt from its labels (its env is lost)", box_id)
            with self._state_lock:
                self._rooms[box_id] = record
                self._save()
        return record

    # -- host checks --------------------------------------------------------------

    def images_present(self) -> list[str]:
        ready = self.catalog.images_ready(self.template)
        return [image for image in approved_episode_images(self.settings) if image in ready]

    def image_present(self, image: str) -> bool:
        return image in self.catalog.images_ready(self.template)

    def invalidate_images(self) -> None:
        pass

    def image_inventory_age_s(self) -> float | None:
        return 0.0

    def _check_setuid(self) -> Path:
        path = Path(self.settings.cathedral_setuid_helper)
        pinned = self.settings.cathedral_setuid_helper_sha256
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != pinned:
            raise InfraUnavailable("rq-setuid is missing or does not match its pinned sha256")
        return path

    def preflight(self, *, probe: bool = True) -> dict[str, Any]:
        helper = self._check_helper()
        self._check_setuid()
        try:
            version = self._helper_version(helper)
        except Exception as exc:
            raise InfraUnavailable("The helper busybox version could not be read") from exc
        if version[:2] < MIN_HELPER_VERSION:
            raise InfraUnavailable("The helper busybox is too old")
        if not self.api.ping():
            raise InfraUnavailable("Cathedral is unreachable")
        approved = approved_episode_images(self.settings)
        if probe and not self.images_present() and approved:
            self.catalog.ensure(approved[0], self.template)  # at least one image serves at start
        self.start_maintenance()
        present = self.images_present()
        if not present:
            raise InfraUnavailable("No approved image has a ready Cathedral snapshot")
        cpus = next(c for name, c, _, _ in SIZES if name == self.template)
        return {"runtime": "cathedral", "images": present, "disk_quota": "cathedral",
                "runsc_version": None, "busybox_version": ".".join(map(str, version)),
                "host_cpus": cpus * int(self.settings.episode_capacity) * 2,
                "cpu_overcommitted": False, "pool": self.pool.size(),
                "snapshots": self.catalog.count(),
                "imports": getattr(self.catalog, "imports_count", lambda: None)()}

    def start_maintenance(self) -> None:
        if self._maintenance is not None:
            return

        def loop() -> None:
            while not self._stop.is_set():
                images = approved_episode_images(self.settings)
                try:
                    for template in self.templates:
                        self.catalog.maintain(images, template)
                        ready = self.catalog.images_ready(template)
                        self.pool.refill([image for image in images if image in ready], template,
                                         executor=self._workers)
                except Exception:
                    _log.warning("cathedral maintenance failed", exc_info=True)
                self._stop.wait(float(self.settings.cathedral_maintenance_s))

        self._maintenance = threading.Thread(target=loop, name="cathedral-maintenance", daemon=True)
        self._maintenance.start()

    def close(self) -> None:
        self._stop.set()
        self.pool.drain()
        closing = getattr(self.catalog, "close", None)
        if closing is not None:
            closing()

    def unavailable(self) -> str | None:
        """Why no box can open now: Cathedral refused a hold for credit (until the pool's backoff ends)."""
        return "cathedral_no_credit" if self.pool.paused() else None

    def disk_free_bytes(self) -> int:
        return 1 << 50  # each room has its own disk

    def daemon_reachable(self) -> bool:
        return self.api.ping()

    def pids_exhausted(self, box_id: str) -> bool:
        return False  # a room is a VM: no pids cgroup to read from here

    # -- lifecycle ------------------------------------------------------------------

    def _network(self, spec: BoxSpec) -> tuple[str, list[str]]:
        if spec.network is None:
            return "deny_all", []
        mode = self.settings.cathedral_egress
        if mode == "none":
            raise InfraUnavailable("Online boxes need cathedral_egress on this gateway")
        return mode, list(self.settings.cathedral_egress_allowlist)

    def create(self, box_id: str, episode_id: str, spec: BoxSpec) -> str:
        self._name(box_id)  # validates the id
        if spec.image not in approved_episode_images(self.settings):
            raise ValueError("The task image is not approved")
        if spec.services:
            raise InfraUnavailable("Task services are not supported on Cathedral boxes")
        network, allow = self._network(spec)
        template = template_for(spec.nano_cpus, spec.memory_bytes)
        labels = {self.NS: self.namespace, self.BOX: box_id, self.EPISODE: episode_id[:63]}
        sandbox_id = self.pool.take(spec.image, template) if template in self.templates else None
        if sandbox_id is not None:
            # A ready fork lives only a little past the pool's idle limit (a small hold): push its deadline
            # back to the episode's before handing it out; a fork that cannot be renewed is dropped.
            try:
                self.api.set_labels(sandbox_id, labels)
                self.api.renew(sandbox_id, int(spec.lifetime_s + 900))
            except CathedralError as exc:
                _log.warning("box %s: pool room %s not renewed (%s); opening another", box_id, sandbox_id, exc.code)
                self._delete_room(sandbox_id)
                sandbox_id = None
        try:
            if sandbox_id is not None:
                path = "pool"
            else:
                sandbox_id, path = self.pool.open(spec.image, template, labels=labels,
                                                  lifetime_s=spec.lifetime_s + 900)
            _log.info("box %s: %s room %s (%s)", box_id, path, sandbox_id, template)
            if network != "deny_all":
                self.api.set_network(sandbox_id, network, allow)
            self.catalog.touch(spec.image, template)
        except CathedralError as exc:
            if sandbox_id is not None:
                self._delete_room(sandbox_id)
            raise InfraFault(f"The task box could not be created: {exc.code}") from exc
        with self._state_lock:
            self._rooms[box_id] = {"sandbox_id": sandbox_id, "env": dict(spec.env),
                                   "workdir": spec.workdir, "user": spec.user,
                                   "episode": episode_id, "prepare": spec.workdir}
            self._save()
        try:
            uid, gid = self._ids(box_id, self._rooms[box_id], spec.user)
            self._box_users[box_id] = (spec.user, "0:0" if uid == "-" else f"{uid}:{gid}")
        except Exception as exc:
            self.remove(box_id)
            if isinstance(exc, InfraFault):
                raise
            raise InfraFault("The task box failed to start") from exc
        return sandbox_id

    def _delete_room(self, sandbox_id: str) -> None:
        try:
            self.api.delete(sandbox_id)
        except CathedralError:
            _log.warning("cathedral: room %s not deleted (the reaper retries)", sandbox_id)

    def status(self, box_id: str) -> str:
        with self._state_lock:
            record = self._rooms.get(box_id)
        if record is None:
            return "deleted"
        try:
            room = self.api.get(record["sandbox_id"])
        except CathedralError as exc:
            raise InfraFault("Cathedral is unreachable") from exc
        state = (room or {}).get("state")
        if room is None or state in ("deleted", "deleting"):
            return "deleted"
        return {"running": "running", "creating": "created"}.get(state, "exited")

    def remove(self, box_id: str) -> None:
        """Forget the box now and delete its room in the background (a delete takes 1-2 s).
        A delete that fails puts the record back, so the reaper's next pass retries."""
        with self._state_lock:
            record = self._rooms.pop(box_id, None)
            self._save()
        if record is None:
            try:
                rooms = self.api.list(f"{self.BOX}={box_id}")
            except CathedralError as exc:
                raise InfraFault("Cathedral is unreachable") from exc
            for room in rooms:
                if ((room.get("labels") or {}).get(self.NS) == self.namespace
                        and room.get("state") not in ("deleted", "deleting")):
                    self._workers.submit(self._delete_later, box_id, {"sandbox_id": room["id"]})
        else:
            self._workers.submit(self._delete_later, box_id, record)
        self._cpu_last.pop(box_id, None)
        self._cpu_at.pop(box_id, None)
        self._box_users.pop(box_id, None)
        self._helper_retries.pop(box_id, None)

    def _delete_later(self, box_id: str, record: dict[str, Any]) -> None:
        try:
            self.api.delete(record["sandbox_id"])
        except CathedralError:
            _log.warning("box %s: room %s not deleted (the reaper retries)", box_id,
                         record["sandbox_id"])
            with self._state_lock:
                self._rooms.setdefault(box_id, record)
                self._save()

    def managed(self) -> dict[str, str]:
        rooms = self.api.list(f"{self.NS}={self.namespace}")
        found = {}
        for room in rooms:
            labels = room.get("labels") or {}
            if self.BOX in labels and room.get("state") not in ("deleted", "deleting"):
                found[labels[self.BOX]] = labels.get(self.EPISODE, "")
        with self._state_lock:
            for box_id, record in self._rooms.items():
                found.setdefault(box_id, record.get("episode", ""))
        return found

    # -- faults ---------------------------------------------------------------------

    def classify_failure(self, box_id: str, what: str, cause: BaseException | None = None,
                         *, start_failed: bool = False) -> RuntimeOperationError:
        """A room that is gone, failed or unreachable is ours (InfraFault), as is any
        Cathedral API error; a helper that failed on a room that still runs is the box's."""
        with self._state_lock:
            record = self._rooms.get(box_id)
        if record is None:
            return InfraFault(f"{what}: the box no longer exists")
        try:
            room = self.api.get(record["sandbox_id"])
        except CathedralError:
            return InfraFault(f"{what}: Cathedral is unreachable")
        if room is None:
            return InfraFault(f"{what}: the box no longer exists")
        if room.get("state") != "running":
            return InfraFault(f"{what}: the room is {room.get('state')} "
                              f"({room.get('error_code') or 'no code'})")
        if cause is not None:
            if not isinstance(cause, CathedralError):
                _log.error("unexpected %s on a Cathedral box: our bug", type(cause).__name__,
                           exc_info=cause)
            fault: RuntimeOperationError = InfraFault(f"{what}: the Cathedral API failed")
        else:
            fault = BoxFault(f"{what}: the box is running")
        fault.__cause__ = cause
        return fault

    def _settled(self, container: Any) -> bool | None:
        time.sleep(float(getattr(self.settings, "episode_fault_settle_s", 1.0)))
        return True

    def _alive(self, box_id: str) -> bool:
        if self._probe(box_id):
            return True
        time.sleep(float(getattr(self.settings, "episode_fault_settle_s", 1.0)))
        return self._probe(box_id)

    # -- execution ------------------------------------------------------------------

    def _ids(self, box_id: str, record: dict[str, Any], user: str | None) -> tuple[str, str]:
        """(uid, gid) for EXEC_WRAP, ("-", "-") for root. Names are looked up once, as root,
        with the helper (only `create` passes one, before any agent code ran)."""
        if user is None:
            user = record.get("user")
        if user in (None, "", "root", "0", "0:0"):
            return "-", "-"
        found = re.fullmatch(r"(\d+)(?::(\d+))?", user)
        if found:
            uid, gid = found.group(1), found.group(2) or "0"
            return ("-", "-") if uid == "0" and gid == "0" else (uid, gid)
        cached = self._ids_cache.get((box_id, user))
        if cached:
            return cached
        result = self.exec(box_id, [HELPER, "sh", "-c", '@B@ id -u "$1" && @B@ id -g "$1"'
                                    .replace("@B@", HELPER), "ids", user],
                           timeout_s=15, output_limit=1024, user="0", workdir="/")
        if result.exit_code == 127 and result.stderr == NOCWD:
            raise InfraFault("The task box could not prepare its workdir")
        lines = result.stdout.decode(errors="replace").split()
        if result.exit_code != 0 or len(lines) != 2 or not all(x.isdigit() for x in lines):
            raise InfraFault(f"The box user {user!r} does not exist in the image")
        self._ids_cache[(box_id, user)] = (lines[0], lines[1])
        return self._ids_cache[(box_id, user)]

    def exec(self, box_id: str, argv: list[str], *, timeout_s: float, output_limit: int,
             stdin: bytes | None = None, env: dict[str, str] | None = None,
             workdir: str | None = None, user: str | None = None,
             on_timeout: Callable[[], None] | None = None, drain_s: float = 0.0,
             stop_after: bool = False) -> ExecResult:
        """`stop_after`: STOP_PROCESSES runs as root in the same exec once the command ended
        (one Cathedral call instead of two); `ExecResult.stopped` says whether it succeeded,
        None when it did not run (the output was lost or the job could not be killed)."""
        if not argv or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("A command and a positive finite timeout are required")
        record = self._record(box_id)
        sandbox_id = record["sandbox_id"]
        uid, gid = self._ids(box_id, record, user)
        nonce = secrets.token_hex(8)
        prepare = record.get("prepare") or "-"
        after = STOP_PROCESSES if stop_after else "-"
        mode, inline = "-", None
        try:
            if stdin is not None:
                encoded = base64.b64encode(stdin).decode()
                if len(encoded) <= STDIN_INLINE:
                    mode, inline = "@", encoded
                else:  # Files API uploads (raw bytes, /work only), removed after the call
                    mode = f"/work/.rq-in.{nonce}"
                    self._upload(sandbox_id, mode, stdin)
            env_all = {**record.get("env", {}), **(env or {})}
            if timeout_s <= SYNC_MAX_S and on_timeout is None:
                body: dict[str, Any] = {
                    "command": [HELPER, "sh", "-c", EXEC_WRAP, "rqx", nonce, uid, gid,
                                workdir or "-", mode, prepare, after, *argv],
                    "env": env_all,
                    "timeout_seconds": max(1, math.ceil(timeout_s) + (STOP_SLACK_S if stop_after else 0))}
                if inline is not None:
                    body["stdin"] = inline
                reply = self.api.exec(sandbox_id, body)
                timed_out = bool(reply.get("timed_out"))
            else:
                reply, timed_out = self._detached(
                    sandbox_id, nonce, mode, timeout_s, on_timeout, drain_s, env_all, inline,
                    [JOB, nonce, uid, gid, workdir or "-", mode, prepare, str(output_limit + 1)],
                    argv, after)
            if prepare != "-" and not (reply.get("stdout") or "").startswith("RQX-PREP"):
                with self._state_lock:
                    if box_id in self._rooms:
                        self._rooms[box_id].pop("prepare", None)
                        self._save()
            return self._result(box_id, reply, output_limit, timed_out)
        except CathedralError as exc:
            raise self.classify_failure(box_id, "Box execution failed", exc) from exc

    def _upload(self, sandbox_id: str, path: str, data: bytes) -> None:
        """`data` at `path` in one upload, or past UPLOAD_CHUNK in pieces appended there one by one."""
        if len(data) <= UPLOAD_CHUNK:
            self.api.put_file(sandbox_id, path, data)
            return
        piece = f"{path}.p"
        for start in range(0, len(data), UPLOAD_CHUNK):
            self.api.put_file(sandbox_id, piece, data[start:start + UPLOAD_CHUNK])
            reply = self.api.exec(sandbox_id, {"command": [HELPER, "sh", "-c", UPLOAD_APPEND, "append", piece, path],
                                               "env": {}, "timeout_seconds": 40})
            if reply.get("exit_code") != 0:
                raise InfraFault(f"The box could not join an uploaded input (exit {reply.get('exit_code')})")

    def _detached(self, sandbox_id: str, nonce: str, mode: str, timeout_s: float,
                  on_timeout: Callable[[], None] | None, drain_s: float, env: dict[str, str],
                  inline: str | None, head: list[str], argv: list[str],
                  after: str = "-") -> tuple[dict, bool]:
        """A call that may outlive one exec, or must be stoppable: one exec starts it detached
        and waits up to WAIT_MAX_S, later ones wait again. At our deadline `on_timeout` stops
        it, the drain is waited for, then the job is killed. Most calls take one exec."""
        deadline = time.monotonic() + timeout_s

        def tenths(seconds: float) -> int:
            return max(1, math.ceil(min(seconds, WAIT_MAX_S) * 10))

        def sync(command: list[str], wait: int, stdin: str | None = None) -> dict[str, Any]:
            body: dict[str, Any] = {"command": [HELPER, "sh", "-c", *command], "env": env,
                                    "timeout_seconds": math.ceil(wait / 10) + 8}
            if stdin is not None:
                body["stdin"] = stdin
            return self.api.exec(sandbox_id, body)

        def again(seconds: float) -> dict[str, Any]:
            wait = tenths(seconds)
            return sync([WAIT_JOB, "rqw", nonce, str(wait), mode, after], wait)

        reply = sync([DETACH_WRAP, "rqd", *head, str(tenths(timeout_s)), after, *argv],
                     tenths(timeout_s), inline)
        while _waiting(reply) and time.monotonic() < deadline:
            reply = again(deadline - time.monotonic())
        if not _waiting(reply):
            return reply, False
        if on_timeout is not None:
            on_timeout()
            end = time.monotonic() + drain_s
            reply = again(max(0.1, drain_s))
            while _waiting(reply) and time.monotonic() < end:
                reply = again(end - time.monotonic())
        if _waiting(reply):
            sync([KILL_JOB, "rqk", nonce], 1)
            reply = again(3)
        if _waiting(reply):
            return {"stdout": "RQX-WAIT"}, True
        return reply, True

    def _result(self, box_id: str, reply: dict[str, Any], output_limit: int,
                timed_out: bool) -> ExecResult:
        out = reply.get("stdout")
        if out is None and reply.get("output_evicted"):
            raise self.classify_failure(box_id, "Box execution failed: the output was evicted")
        out = out or ""
        if out.startswith("RQX-PREP"):
            raise InfraFault("The task box could not prepare its tools directory")
        if out.startswith("RQX-WAIT"):  # a job that could not be killed
            return ExecResult(b"", b"", -1, True, False)
        if out.startswith("RQX-NOCWD"):
            return ExecResult(b"", NOCWD, 127, False, False)
        found = _END.search(out)
        if found is None:
            if timed_out:
                data = _b64(out.split("\nRQX-ERR ", 1)[0])
                return ExecResult(data[:output_limit], b"", -1, True, len(data) > output_limit)
            if not out and _STOPPED.search(reply.get("stderr") or ""):
                # The room runs but its container does not: PID 1 (the image's ENTRYPOINT, given
                # `sleep infinity`) exited. Every later exec fails the same way.
                raise self.classify_failure(box_id, "Box execution failed: the box's container stopped "
                                                    "(its entrypoint exited)")
            raise self.classify_failure(box_id, "Box execution failed: the output was lost")
        stdout, stderr = _b64(out[:found.start()]), _b64(found.group(1))
        self._cpu_seen(box_id, int(found.group(3)), int(found.group(4)))
        truncated = len(stdout) > output_limit or len(stderr) > output_limit
        code = -1 if timed_out else int(found.group(2))
        stopped = None if found.group(5) is None else found.group(5) == "0"
        return ExecResult(stdout[:output_limit], stderr[:output_limit], code, timed_out, truncated,
                          stopped)

    def tar_create(self, box_id: str, members: list[str], max_bytes: int, *,
                   user: str | None = None, timeout_s: float | None = None) -> bytes:
        """As TaskBoxRuntime's, but the tar is written in the box (as `user`) and read back in
        ARCHIVE_CHUNK pieces checked against its sha256: one exec's stdout cannot carry more
        than Cathedral's cap (a larger archive lost its output and failed the box)."""
        if not members:
            raise ValueError("nothing to archive")
        deadline = time.monotonic() + (300 if timeout_s is None else timeout_s)

        def left(fixed: float) -> float:
            return max(1.0, min(fixed, deadline - time.monotonic()))

        uid = self._numeric_user(box_id, user)
        made = self.exec(box_id, [HELPER, "sh", "-c", ARCHIVE_DIR_MAKE, "outdir"], timeout_s=left(30),
                         output_limit=4096, user="0", workdir="/")
        self._check_helper_result(box_id, made, "Preparing the archive directory")
        if made.exit_code != 0:
            raise InfraFault("The task box could not prepare its archive directory")
        path = f"{ARCHIVE_DIR}/{secrets.token_hex(12)}.tar"
        try:
            wrote = self.exec(box_id, [HELPER, "sh", "-c", ARCHIVE_WRITE, "archive", path, *members],
                              timeout_s=left(300), output_limit=4096, user=uid, workdir="/")
            self._check_helper_result(box_id, wrote, "Archiving the state", budget=timeout_s is not None)
            if wrote.exit_code != 0:
                raise OSError(errno.EIO, "tar failed: " + wrote.stderr[-300:].decode("utf-8", "replace"))
            facts = wrote.stdout.decode("ascii", "replace").split()
            if len(facts) < 2 or not facts[0].isdigit() or not re.fullmatch(r"[0-9a-f]{64}", facts[1]):
                raise OSError(errno.EIO, "the archive's size and digest could not be read")
            size, digest = int(facts[0]), facts[1]
            if size > max_bytes:
                raise ValueError(f"the archive exceeds {max_bytes} bytes")
            chunks = []
            for index in range(-(-size // ARCHIVE_CHUNK)):
                piece = self._framed_exec(box_id, ARCHIVE_READ, "read", [path, str(ARCHIVE_CHUNK), str(index)],
                                          "Reading the archive", fixed=120, timeout_s=left(120),
                                          output_limit=ARCHIVE_CHUNK, user=uid)
                if piece.exit_code != 0 or piece.truncated:
                    raise OSError(errno.EIO, "the archive could not be read back")
                chunks.append(piece.stdout)
            data = b"".join(chunks)
            if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
                raise OSError(errno.EIO, "the archive read back differs from the one written")
            return data
        finally:
            try:
                self.exec(box_id, [HELPER, "sh", "-c", ARCHIVE_REMOVE, "rm", path], timeout_s=left(30),
                          output_limit=1024, user=uid, workdir="/")
            except Exception as exc:  # noqa: BLE001 - the box is discarded after grading anyway
                _log.warning("box %s: the archive %s was not removed: %s", box_id, path, exc)

    def restore_root(self, box_id: str, root: str, data: bytes, dest_root: str, *,
                     user: str | None = None, timeout_s: Callable[[], float | None] | None = None
                     ) -> None:
        """clear_root then tar_extract in one exec (each call costs a round trip here)."""
        left = (timeout_s or (lambda: None))()
        result = self.exec(box_id, [HELPER, "sh", "-c", RESTORE_ROOT, "restore", root, dest_root],
                           timeout_s=_bounded(420, left), output_limit=4096, stdin=data,
                           workdir="/", user=self._numeric_user(box_id, user))
        self._check_helper_result(box_id, result, "Restoring the state",
                                  budget=_cut_by_budget(420, left))
        if result.exit_code == 3:
            raise InfraFault(f"The restore root {root} is a symlink in the image")
        if result.exit_code != 0:
            if b"No space left" in result.stderr:
                raise OSError(errno.ENOSPC, "No space left on device", dest_root)
            what = "rm" if result.exit_code == 4 else "tar"
            raise OSError(errno.EIO, f"{what} failed: "
                          + result.stderr[-300:].decode("utf-8", "replace"))

    def stop_processes(self, box_id: str, *, timeout_s: float) -> None:
        result = self.exec(box_id, [HELPER, "sh", "-c", STOP_PROCESSES, "stop"],
                           timeout_s=_bounded(30, timeout_s), output_limit=4096, user="0",
                           workdir="/")
        self._check_helper_result(box_id, result, "Stopping the agent's processes",
                                  budget=_cut_by_budget(30, timeout_s))
        if result.exit_code != 0:
            raise self.classify_failure(box_id, "Stopping the agent's processes")

    # -- accounting -----------------------------------------------------------------

    def _cpu_seen(self, box_id: str, start: int, end: int) -> None:
        """The room's counter counts its boot and its idle time in the pool: the box's CPU is
        what it used from the start of its first exec (that start is kept as its base)."""
        with self._state_lock:
            record = self._rooms.get(box_id)
            if record is None:
                return
            if "cpu_base" not in record:
                record["cpu_base"] = start
                self._save()
            base = record["cpu_base"]
        self._cpu_last[box_id] = max(0, end - base) * (1_000_000_000 // CLK_TCK)
        self._cpu_at[box_id] = time.monotonic()

    def cpu_ns(self, box_id: str) -> int:
        """The box's busy CPU since its first exec (its room is its VM), read at the end of
        every exec; a reading older than 2 s costs one more exec, a box that never ran an
        exec used none. A room that stopped reports its last reading."""
        seen = self._cpu_at.get(box_id)
        if seen is not None and time.monotonic() - seen < 2.0:
            return self._cpu_last[box_id]
        with self._state_lock:
            fresh = box_id in self._rooms and "cpu_base" not in self._rooms[box_id]
        if fresh:
            return 0
        try:
            self.exec(box_id, [HELPER, "true"], timeout_s=20, output_limit=64, user="0",
                      workdir="/")
        except BoxFault:
            return self._dead_box_cpu(box_id)
        return self._cpu_last[box_id]
