"""Warm Cathedral rooms that grade single-turn answers with the envs' own packages.

Every room boots the grader image (``images/single-turn-grader``: the env packages and their pinned data, no
network needed) with no network, starts ``room_grader.py serve`` once and is ready when it answers a ping. A batch
is one sync exec: its answers go in as the exec's stdin (base64 of gzip, under ``stdin_limit``), the rewards come
back on stdout. Measured on sealed-2x4 rooms (2026-12-07, 10 rooms, 8 320 answers, every reward the local one):
boot 0.4 s, ready ~21 s, a batch of 128 IF or logic answers ~2 s, 32 code answers ~15 s.

``grade`` spreads the batches over the rooms, ``per_room`` at a time each. A batch that fails (the exec timed out,
the room answered garbage or missed an answer, Cathedral refused) is retried once, then split in halves; an answer
that still cannot be graded comes back as ``{"id", "infra": "..."}``: ours, never the miner's. An env's exception
on an answer is its verdict and comes back as ``{"id", "error"}``. A room that fails twice in a row, or nears the
end of its lifetime, is replaced. Rooms carry ``rq-ns=<namespace>`` and ``rq-role=single-turn-grader``: ``start``
deletes those a previous process left behind.
"""
from __future__ import annotations

import base64
import gzip
import json
import logging
import queue
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from reliquary_sandbox_service.episodes.cathedral_client import CathedralError
from reliquary_sandbox_service.episodes.cathedral_pool import spend_cap

_log = logging.getLogger(__name__)

GRADER = "/opt/grader/room_grader.py"
SOCKET = "/tmp/rq-grader.sock"
ROLE = "single-turn-grader"
DEFAULT_BATCH = 128
# Code answers run their tests: 32 take ~15 s on two vCPUs, well inside one sync exec.
BATCH_ANSWERS = {"reliquary_code": 32}


@dataclass(frozen=True)
class Answer:
    """One answer to grade: ``text`` as the env grades it (chat terminators already stripped)."""

    id: str
    env: str
    index: int
    text: str

    def line(self) -> bytes:
        return json.dumps({"id": self.id, "env": self.env, "index": self.index, "text": self.text},
                          sort_keys=True).encode() + b"\n"


@dataclass
class Batch:
    env: str
    answers: list[Answer]
    attempts: int = 0


def encode(answers: Iterable[Answer]) -> str:
    return base64.b64encode(gzip.compress(b"".join(a.line() for a in answers), 6)).decode()


def plan(answers: Sequence[Answer], *, batch_answers: Mapping[str, int], default_batch: int,
         stdin_limit: int) -> list[Batch]:
    """One env per batch, at most its answer count, each under ``stdin_limit`` once encoded (halved until it
    fits; a single answer over it stays alone and fails as ours)."""
    by_env: dict[str, list[Answer]] = {}
    for a in answers:
        by_env.setdefault(a.env, []).append(a)
    out: list[Batch] = []

    def fit(chunk: list[Answer]) -> None:
        if len(chunk) > 1 and len(encode(chunk)) > stdin_limit:
            half = len(chunk) // 2
            fit(chunk[:half])
            fit(chunk[half:])
        else:
            out.append(Batch(chunk[0].env, chunk))

    for env, items in by_env.items():
        size = max(1, int(batch_answers.get(env, default_batch)))
        for i in range(0, len(items), size):
            fit(items[i:i + size])
    return out


class RoomFault(Exception):
    """The room, not the answers: retry elsewhere."""


@dataclass
class Room:
    id: str
    opened_at: float
    strikes: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)


class GraderRooms:
    """``client``: a ``CathedralClient`` (or a stand-in with the same calls). ``image``: the grader image,
    ``repo@sha256:...``."""

    def __init__(self, client: Any, image: str, *, rooms: int, namespace: str, template: str = "sealed-2x4",
                 per_room: int = 2, batch_answers: Mapping[str, int] | None = None,
                 default_batch: int = DEFAULT_BATCH, stdin_limit: int = 900_000, exec_timeout_s: int = 44,
                 ready_timeout_s: float = 240.0, create_attempts: int = 8, retry_wait_s: float = 30.0,
                 lifetime_s: int = 3600, renew_before_s: float = 600.0, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        if "@sha256:" not in image:
            raise ValueError("the grader image is pinned by digest")
        self.client, self.image, self.size, self.namespace = client, image, rooms, namespace
        self.template, self.per_room = template, per_room
        self.batch_answers = dict(BATCH_ANSWERS if batch_answers is None else batch_answers)
        self.default_batch, self.stdin_limit, self.exec_timeout_s = default_batch, stdin_limit, exec_timeout_s
        self.ready_timeout_s, self.create_attempts, self.retry_wait_s = ready_timeout_s, create_attempts, retry_wait_s
        self.lifetime_s, self.renew_before_s = lifetime_s, renew_before_s
        self.clock, self.sleep = clock, sleep
        self.rooms: list[Room] = []
        self._image_id: str | None = None

    # -- rooms -------------------------------------------------------------------

    @property
    def labels(self) -> dict[str, str]:
        return {"rq-ns": self.namespace, "rq-role": ROLE}

    def start(self) -> int:
        """Delete our leftovers, import the image, open the rooms. The number open; RuntimeError if none."""
        for room in self.client.list(f"rq-ns={self.namespace}"):
            if (room.get("labels") or {}).get("rq-role") == ROLE and room.get("state") not in ("deleted", "deleting"):
                self.client.delete(room["id"])
        imported = self.client.import_image(self.image)
        self._image_id = imported.get("image_id") or imported.get("id")
        deadline = self.clock() + self.ready_timeout_s
        while (imported or {}).get("state") != "ready":
            if (imported or {}).get("state") in ("failed", "error") or self.clock() > deadline:
                raise RuntimeError(f"the grader image is not importable: {imported}")
            self.sleep(2)
            imported = self.client.get_image(self._image_id)
        with ThreadPoolExecutor(self.size) as pool:
            opened = [r for r in pool.map(lambda _: self._open_or_none(), range(self.size)) if r is not None]
        self.rooms = opened
        if not opened:
            raise RuntimeError("no grading room could be opened")
        _log.info("single-turn grading: %d of %d rooms ready", len(opened), self.size)
        return len(opened)

    def _open_or_none(self) -> Room | None:
        try:
            return self._open()
        except Exception as exc:  # noqa: BLE001 - one room short is reported by start's count
            _log.warning("single-turn grading: a room did not open (%s)", exc)
            return None

    def _open(self) -> Room:
        last: Exception | None = None
        for attempt in range(1, self.create_attempts + 1):
            sandbox_id = None
            try:
                created = self.client.create({
                    "template": self.template, "image_id": self._image_id, "required_hardware": "amd_sev_snp",
                    "network": "deny_all", "lifetime_seconds": self.lifetime_s,
                    "max_spend_usd": spend_cap(self.template, self.lifetime_s), "labels": self.labels})
                sandbox_id = created["id"]
                self.client.wait_running(sandbox_id, timeout_s=self.ready_timeout_s)
                opened_at = self.clock()
                self.client.exec(sandbox_id, {"command": [
                    "sh", "-c", f"cd /opt/grader && (setsid nohup python {GRADER} serve {SOCKET} "
                    "> /tmp/rq-grader.log 2>&1 < /dev/null &)"], "timeout_seconds": 30})
                self._wait_ready(sandbox_id)
                return Room(sandbox_id, opened_at)
            except (CathedralError, RoomFault) as exc:
                last = exc
                if sandbox_id is not None:
                    self._delete(sandbox_id)
                _log.info("single-turn grading: room attempt %d failed (%s)", attempt, exc)
                if attempt < self.create_attempts:
                    self.sleep(self.retry_wait_s)
        raise RoomFault(f"no room after {self.create_attempts} attempts: {last}")

    def _wait_ready(self, sandbox_id: str) -> None:
        deadline = self.clock() + self.ready_timeout_s
        while True:
            reply = self.client.exec(sandbox_id, {"command": ["python", GRADER, "ping", SOCKET, "40"],
                                                  "timeout_seconds": self.exec_timeout_s})
            if reply.get("exit_code") == 0 and '"ok": true' in (reply.get("stdout") or ""):
                return
            if self.clock() > deadline:
                raise RoomFault(f"the grader never answered: {(reply.get('stderr') or '')[-300:]}")
            self.sleep(2)

    def _delete(self, sandbox_id: str) -> None:
        try:
            self.client.delete(sandbox_id)
        except Exception as exc:  # noqa: BLE001 - the room expires on its own at its lifetime
            _log.warning("single-turn grading: room %s not deleted (%s)", sandbox_id, exc)

    def _renew(self, room: Room, why: str) -> bool:
        """Replace ``room`` in place (its lock held). False when no room could be opened instead."""
        _log.info("single-turn grading: replacing room %s (%s)", room.id, why)
        self._delete(room.id)
        try:
            fresh = self._open()
        except RoomFault as exc:
            _log.error("single-turn grading: room %s lost, none opened instead (%s)", room.id, exc)
            return False
        room.id, room.opened_at, room.strikes = fresh.id, fresh.opened_at, 0
        return True

    def close(self) -> None:
        for room in self.rooms:
            self._delete(room.id)
        self.rooms = []

    def __enter__(self) -> GraderRooms:
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # -- grading -----------------------------------------------------------------

    def _run(self, room: Room, batch: Batch) -> list[dict]:
        try:
            reply = self.client.exec(room.id, {"command": ["python", GRADER, "pipe", SOCKET],
                                               "stdin": encode(batch.answers),
                                               "timeout_seconds": self.exec_timeout_s})
        except CathedralError as exc:
            raise RoomFault(str(exc)) from exc
        if reply.get("timed_out") or reply.get("exit_code") != 0:
            raise RoomFault(f"exec {'timed out' if reply.get('timed_out') else reply.get('exit_code')}: "
                            f"{(reply.get('stderr') or '')[-300:]}")
        try:
            results = json.loads(reply.get("stdout") or "")["results"]
        except (ValueError, KeyError, TypeError) as exc:
            raise RoomFault(f"unreadable answer: {(reply.get('stdout') or '')[:200]!r}") from exc
        if sorted(r.get("id") for r in results) != sorted(a.id for a in batch.answers):
            raise RoomFault("the room answered other answers than it was given")
        return results

    def grade(self, answers: Sequence[Answer]) -> dict[str, dict]:
        """Every answer's result by id: ``{"id", "reward"}``, ``{"id", "error"}`` (the env raised) or
        ``{"id", "infra"}`` (ours: no room could grade it)."""
        if len({a.id for a in answers}) != len(answers):
            raise ValueError("answer ids are unique")
        if not self.rooms:
            raise RuntimeError("no grading room is open (start first)")
        todo: queue.Queue[Batch] = queue.Queue()
        batches = plan(answers, batch_answers=self.batch_answers, default_batch=self.default_batch,
                       stdin_limit=self.stdin_limit)
        # Slowest envs first (a smaller batch size means slower answers): they would otherwise be the tail.
        for batch in sorted(batches, key=lambda b: self.batch_answers.get(b.env, self.default_batch)):
            todo.put(batch)
        results: dict[str, dict] = {}
        state = {"in_flight": 0}
        lock = threading.Lock()

        def give_up(batch: Batch, why: str) -> None:
            with lock:
                for a in batch.answers:
                    results[a.id] = {"id": a.id, "infra": why}

        def failed(batch: Batch, why: str) -> None:
            batch.attempts += 1
            if batch.attempts < 2:
                todo.put(batch)
            elif len(batch.answers) > 1:
                half = len(batch.answers) // 2
                todo.put(Batch(batch.env, batch.answers[:half], attempts=1))
                todo.put(Batch(batch.env, batch.answers[half:], attempts=1))
            else:
                give_up(batch, why)

        def work(room: Room) -> None:
            while True:
                try:
                    batch = todo.get(timeout=0.2)
                except queue.Empty:
                    with lock:
                        if state["in_flight"] == 0 and todo.empty():
                            return
                    continue
                with lock:
                    state["in_flight"] += 1
                try:
                    with room.lock:
                        alive = True
                        if self.clock() - room.opened_at > self.lifetime_s - self.renew_before_s:
                            alive = self._renew(room, "lifetime")
                        sandbox = room.id
                    if not alive:
                        todo.put(batch)
                        return
                    try:
                        got = self._run(room, batch)
                    except RoomFault as exc:
                        failed(batch, str(exc))
                        with room.lock:
                            if room.id == sandbox:
                                room.strikes += 1
                                if room.strikes >= 2 and not self._renew(room, f"failed twice: {exc}"):
                                    return
                        continue
                    with room.lock:
                        if room.id == sandbox:
                            room.strikes = 0
                    with lock:
                        for r in got:
                            results[r["id"]] = r
                finally:
                    with lock:
                        state["in_flight"] -= 1

        with ThreadPoolExecutor(len(self.rooms) * self.per_room) as pool:
            list(pool.map(work, [room for room in self.rooms for _ in range(self.per_room)]))
        while not todo.empty():                            # every room was lost on the way
            give_up(todo.get_nowait(), "no grading room left")
        return {a.id: results[a.id] for a in answers}


__all__ = ["Answer", "BATCH_ANSWERS", "Batch", "GraderRooms", "RoomFault", "encode", "plan"]
