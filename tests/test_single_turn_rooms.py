"""Single-turn grading rooms: the in-room grader for real, the pool over an in-memory Cathedral."""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import os
import subprocess
import sys
import threading

import pytest

from reliquary_sandbox_service.episodes.cathedral_client import CathedralError
from reliquary_sandbox_service.single_turn import room_grader
from reliquary_sandbox_service.single_turn.rooms import Answer, GraderRooms, encode, plan

IMAGE = "registry.example/grader@sha256:" + "a" * 64
TOY_ENV = '''
class Parity:
    def grade(self, index, text):
        if text == "boom":
            raise ValueError("the env refuses this answer")
        return {"reward": float((index + len(text)) % 2)}
'''


def reward(answer: Answer) -> float:
    return float((answer.index + len(answer.text)) % 2)


def answers(n: int, env: str = "toy", text: str = "x") -> list[Answer]:
    return [Answer(f"{env}-{i}", env, i, text * (1 + i % 3)) for i in range(n)]


# -- the grader inside the room, run for real ---------------------------------------------------------------

def test_the_room_grader_serves_batches_warm_and_concurrently(tmp_path):
    (tmp_path / "toy_env.py").write_text(TOY_ENV)
    (tmp_path / "envs.json").write_text(json.dumps({"toy": "toy_env:Parity"}))
    sock = str(tmp_path / "g.sock")
    env = {**os.environ, "RQ_GRADER_ENVS": str(tmp_path / "envs.json"),
           "PYTHONPATH": f"{tmp_path}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"}
    grader = room_grader.__file__
    server = subprocess.Popen([sys.executable, grader, "serve", sock], env=env, cwd=tmp_path)
    try:
        ping = subprocess.run([sys.executable, grader, "ping", sock, "60"], env=env, capture_output=True, text=True,
                              check=True)
        assert json.loads(ping.stdout)["ok"] is True
        batch = answers(40) + [Answer("bad", "toy", 0, "boom"), Answer("lost", "nowhere", 0, "x")]

        def pipe(items):
            out = subprocess.run([sys.executable, grader, "pipe", sock], env=env, input=encode(items),
                                 capture_output=True, text=True, check=True)
            return {r["id"]: r for r in json.loads(out.stdout)["results"]}

        got = {}
        threads = [threading.Thread(target=lambda part=part: got.update(pipe(part)))
                   for part in (batch[:21], batch[21:])]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert {a.id: got[a.id]["reward"] for a in batch[:40]} == {a.id: reward(a) for a in batch[:40]}
        assert got["bad"]["error"] == "ValueError: the env refuses this answer"
        assert got["lost"]["error"].startswith("LookupError: no env 'nowhere'")
    finally:
        server.kill()
        server.wait()


# -- planning ------------------------------------------------------------------------------------------------

def test_batches_hold_one_env_at_most_its_count_and_fit_the_stdin_limit():
    items = answers(70, "code") + answers(10, "if")
    batches = plan(items, batch_answers={"code": 32}, default_batch=128, stdin_limit=900_000)
    assert [(b.env, len(b.answers)) for b in batches] == [("code", 32), ("code", 32), ("code", 6), ("if", 10)]
    big = [Answer(str(i), "math", i, os.urandom(3000).hex()) for i in range(40)]
    small = plan(big, batch_answers={}, default_batch=128, stdin_limit=50_000)
    assert len(small) > 1 and all(len(encode(b.answers)) <= 50_000 for b in small)
    assert [a for b in small for a in b.answers] == big


# -- the pool over an in-memory Cathedral --------------------------------------------------------------------

class FakeCathedral:
    """Rooms that grade with the toy env in process. ``refuse_creates``: the next creates answered 503 (sold
    out); ``broken``: rooms whose execs time out."""

    def __init__(self):
        self.rooms: dict[str, dict] = {}
        self.created = 0
        self.deleted: list[str] = []
        self.refuse_creates = 0
        self.broken: set[str] = set()
        self.execs: dict[str, int] = {}
        self.lock = threading.Lock()
        self.leftover = {"id": "old-1", "state": "running", "labels": {"rq-ns": "t", "rq-role": "single-turn-grader"}}

    def list(self, label):
        assert label == "rq-ns=t"
        return [self.leftover, {"id": "other", "state": "running", "labels": {"rq-ns": "t", "rq-role": "box"}}]

    def import_image(self, reference):
        assert reference == IMAGE
        return {"image_id": "img-1", "state": "importing"}

    def get_image(self, image_id):
        return {"image_id": image_id, "state": "ready"}

    def create(self, body):
        with self.lock:
            if self.refuse_creates:
                self.refuse_creates -= 1
                raise CathedralError(503, "sealed_capacity_unavailable", "sold out")
            assert body["network"] == "deny_all" and body["labels"]["rq-role"] == "single-turn-grader"
            sid = f"room-{self.created}"
            self.created += 1
            self.rooms[sid] = {"serving": False}
            return {"id": sid, "state": "creating"}

    def wait_running(self, sid, timeout_s, poll_s=1.0):
        return {"id": sid, "state": "running"}

    def delete(self, sid):
        self.deleted.append(sid)
        self.rooms.pop(sid, None)

    def exec(self, sid, body):
        with self.lock:
            self.execs[sid] = self.execs.get(sid, 0) + 1
        if sid not in self.rooms:
            raise CathedralError(404, "not_found", "no such room")
        command = body["command"]
        if command[0] == "sh":
            self.rooms[sid]["serving"] = True
            return {"exit_code": 0, "stdout": ""}
        if sid in self.broken:
            return {"exit_code": None, "timed_out": True, "stdout": ""}
        if command[2] == "ping":
            return {"exit_code": 0, "stdout": json.dumps({"ok": True}) + "\n"}
        lines = gzip.decompress(base64.b64decode(body["stdin"])).splitlines()
        results = []
        for line in lines:
            item = json.loads(line)
            results.append({"id": item["id"], "reward": float((item["index"] + len(item["text"])) % 2)})
        return {"exit_code": 0, "stdout": json.dumps({"results": results}) + "\n"}


def pool(api, **kwargs):
    return GraderRooms(api, IMAGE, rooms=3, namespace="t", sleep=lambda s: None,
                       batch_answers={"code": 8}, **kwargs)


def test_rooms_open_after_our_leftovers_go_and_grade_every_answer():
    api = FakeCathedral()
    api.refuse_creates = 2                                  # sold out twice, then rooms come
    rooms = pool(api)
    assert rooms.start() == 3 and api.deleted == ["old-1"]
    items = answers(50, "code") + answers(300, "if")
    got = rooms.grade(items)
    assert {k: v["reward"] for k, v in got.items()} == {a.id: reward(a) for a in items}
    rooms.close()
    assert not api.rooms


def test_a_room_that_fails_is_replaced_and_its_batches_graded_elsewhere():
    api = FakeCathedral()
    rooms = pool(api)
    rooms.start()
    api.broken.add("room-0")
    items = answers(64, "code")
    got = rooms.grade(items)
    assert {k: v["reward"] for k, v in got.items()} == {a.id: reward(a) for a in items}
    assert "room-0" in api.deleted and "room-0" not in [r.id for r in rooms.rooms] and len(rooms.rooms) == 3


def test_answers_no_room_can_grade_come_back_as_ours():
    api = FakeCathedral()
    rooms = pool(api, create_attempts=1)
    rooms.start()
    api.broken.update(api.rooms)
    api.refuse_creates = 10**6                              # no replacement either
    got = rooms.grade(answers(20, "code"))
    assert all("infra" in r and "reward" not in r for r in got.values()) and len(got) == 20


def test_an_old_room_is_renewed_before_its_lifetime_ends():
    api, now = FakeCathedral(), [0.0]
    rooms = GraderRooms(api, IMAGE, rooms=1, namespace="t", sleep=lambda s: None, clock=lambda: now[0],
                        lifetime_s=3600, renew_before_s=600)
    rooms.start()
    first = rooms.rooms[0].id
    now[0] = 3100.0
    rooms.grade(answers(3))
    assert rooms.rooms[0].id != first and first in api.deleted


def test_a_tag_is_refused_and_ids_must_be_unique():
    with pytest.raises(ValueError, match="digest"):
        GraderRooms(FakeCathedral(), "registry.example/grader:latest", rooms=1, namespace="t")
    rooms = pool(FakeCathedral())
    rooms.start()
    with pytest.raises(ValueError, match="unique"):
        rooms.grade([Answer("a", "toy", 0, "x")] * 2)


def test_the_room_grader_reports_what_is_installed_without_importing_it(tmp_path):
    (tmp_path / "toy_env").mkdir()
    (tmp_path / "toy_env" / "__init__.py").write_text("raise SystemExit('imported')\n")
    artifact = {"schema": "x", "environment": "toy", "files": {"b": "2", "a": "1"}, "note": "é"}
    (tmp_path / "toy_env" / "artifact.json").write_text(json.dumps(artifact, indent=2))
    (tmp_path / "toy_env-0.3.dist-info").mkdir()
    (tmp_path / "toy_env-0.3.dist-info" / "METADATA").write_text("Metadata-Version: 2.1\nName: toy-env\nVersion: 0.3\n")
    source = {"toy": {"repo": "https://github.com/reliquadotai/reliquary-environments.git", "commit": "c" * 40,
                      "subdirectory": "environments/x/toy_env", "wheel_sha256": "d" * 64}}
    (tmp_path / "provenance.json").write_text(json.dumps(source))
    env = {**os.environ, "RQ_GRADER_PROVENANCE": str(tmp_path / "provenance.json"),
           "PYTHONPATH": f"{tmp_path}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"}

    def run(resource):
        return subprocess.run([sys.executable, room_grader.__file__, "manifest", "toy-env", resource], env=env,
                              capture_output=True, text=True, cwd=tmp_path)

    out = run("toy_env/artifact.json")
    assert out.returncode == 0, out.stderr
    got = json.loads(out.stdout)
    canonical = json.dumps(artifact, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    assert got == {"distribution": "toy-env", "version": "0.3", "provenance": source,
                   "artifact_sha256": hashlib.sha256(canonical.encode()).hexdigest()}
    for bad in ("../etc/artifact.json", "artifact.json", "toy_env/missing.json"):
        assert run(bad).returncode != 0
