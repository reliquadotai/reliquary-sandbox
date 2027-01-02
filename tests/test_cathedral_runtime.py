"""CathedralBoxRuntime over a fake Cathedral API that really runs EXEC_WRAP with a local busybox."""

from __future__ import annotations

import hashlib
import os
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from reliquary_sandbox_service.episodes import cathedral_runtime as cr
from reliquary_sandbox_service.episodes.cathedral_client import CathedralClient, CathedralError
from reliquary_sandbox_service.episodes.cathedral_pool import spend_cap, template_for
from reliquary_sandbox_service.task_runtime import BoxFault, BoxSpec, InfraFault

BUSYBOX = shutil.which("busybox")
IMAGE = "registry.example/task@sha256:" + "b" * 64
pytestmark = pytest.mark.skipif(BUSYBOX is None, reason="needs a local busybox")


class FakeCathedral:
    """Rooms are dicts; execs run locally with the room paths mapped under `root`."""

    def __init__(self, root: Path):
        self.root = root
        self.rooms: dict[str, dict] = {}
        self.execs: dict[str, dict] = {}
        self.calls: list[tuple] = []
        self.created = 0
        self.stdout_override: str | None = None
        self.stdout_cap = 16 * 1024**2  # Cathedral cuts a sync exec's stdout there (stdout_truncated)
        self.upload_cap = 100 * 1024**2  # its proxy refuses a larger request body (413)
        setuid = root / "rq-setuid"
        setuid.write_text('#!/bin/sh\nshift 2\nexec "$@"\n')  # ids ignored: tests run unprivileged
        setuid.chmod(0o755)
        (root / "work").mkdir()

    def _map(self, text: str) -> str:
        if text.startswith("/work/"):  # a room's /work, where uploads land
            text = f"{self.root}{text}"
        return (text.replace(cr.ARCHIVE_DIR, str(self.root / "rq-out")).replace(cr.HELPER, BUSYBOX)
                .replace(cr.SETUID, str(self.root / "rq-setuid")))

    def _run(self, body: dict, timeout: float) -> subprocess.Popen:
        argv = [self._map(arg) for arg in body["command"]]
        return subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, start_new_session=True,
                                env={"PATH": "/usr/bin:/bin", **body["env"]})

    @staticmethod
    def _reply(proc: subprocess.Popen, stdin: str | None, timeout: float) -> dict:
        try:
            out, err = proc.communicate((stdin or "").encode(), timeout=timeout)
            return {"stdout": out.decode(errors="replace"), "stderr": err.decode(errors="replace"),
                    "exit_code": proc.returncode, "state": "exited"}
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            out, err = proc.communicate()
            return {"stdout": out.decode(errors="replace"), "stderr": "", "exit_code": 124,
                    "timed_out": True, "state": "exited"}

    # rooms
    def create(self, body):
        self.created += 1
        sid = f"room-{self.created}"
        self.rooms[sid] = {"id": sid, "state": "running", "labels": dict(body.get("labels") or {}),
                           "body": body}
        self.calls.append(("create", body))
        return {"id": sid, "state": "creating"}

    def get(self, sid):
        return self.rooms.get(sid)

    def delete(self, sid):
        self.calls.append(("delete", sid))
        if sid in self.rooms:
            self.rooms[sid]["state"] = "deleted"

    def list(self, label):
        key, _, value = label.partition("=")
        return [r for r in self.rooms.values() if r["labels"].get(key) == value]

    def set_labels(self, sid, labels):
        self.calls.append(("labels", sid, labels))
        self.rooms[sid]["labels"] = dict(labels)

    def set_network(self, sid, network, allow=None):
        self.calls.append(("network", sid, network, allow))

    def renew(self, sid, extend_by_s):
        self.calls.append(("renew", sid, extend_by_s))
        if getattr(self, "refuse_renew", None):
            raise CathedralError(409, self.refuse_renew, "cannot renew")
        return self.rooms[sid]

    def wait_running(self, sid, timeout_s, poll_s=1.0):
        return self.rooms[sid]

    def ping(self):
        return True

    def put_file(self, sid, path, data):
        if len(data) > self.upload_cap:
            raise CathedralError(413, "http_error", "Payload Too Large")
        Path(self._map(path)).write_bytes(data)

    # execs
    def exec(self, sid, body):
        if self.rooms[sid]["state"] != "running":
            raise CathedralError(409, "sandbox_not_running", "gone")
        reply = self._reply(self._run(body, 0), body.get("stdin"), body["timeout_seconds"])
        if self.stdout_override is not None:
            reply["stdout"] = self.stdout_override
        if len(reply["stdout"]) > self.stdout_cap:
            reply["stdout"], reply["stdout_truncated"] = reply["stdout"][:self.stdout_cap], True
        return reply

    def start_exec(self, sid, body):
        proc = self._run(body, 0)
        exec_id = f"x{len(self.execs)}"
        record = {"exec_id": exec_id, "state": "running"}
        self.execs[exec_id] = record

        def wait():
            record.update(self._reply(proc, body.get("stdin"), body["timeout_seconds"]))

        record["proc"], record["thread"] = proc, threading.Thread(target=wait, daemon=True)
        record["thread"].start()
        return {"exec_id": exec_id, "state": "running"}

    def get_exec(self, sid, exec_id, wait_s=0):
        record = self.execs[exec_id]
        record["thread"].join(min(wait_s, 25))
        return {k: v for k, v in record.items() if k not in ("proc", "thread")}

    def kill_exec(self, sid, exec_id):
        record = self.execs[exec_id]
        os.killpg(record["proc"].pid, signal.SIGKILL)
        record["thread"].join(5)
        record["state"] = "killed"
        return {k: v for k, v in record.items() if k not in ("proc", "thread")}


class FakeCatalog:
    def __init__(self):
        self.ready_images = {IMAGE}

    def images_ready(self, template):
        return set(self.ready_images)

    def usable(self, image, template):
        return {"snapshot_id": "snap-1"} if image in self.ready_images else None

    def ensure(self, image, template):
        raise CathedralError(None, "no_snapshot", image)

    def count(self):
        return len(self.ready_images)

    def touch(self, image, template):
        self.touched = getattr(self, "touched", []) + [image]


class FakePool:
    def __init__(self, api):
        self.api = api
        self.ready: list[str] = []

    def take(self, image, template):
        return self.ready.pop() if self.ready else None

    def paused(self):
        return getattr(self, "broke", False)

    def fork(self, image, template, *, labels, lifetime_s, timeout_s=None):
        return self.api.create({"snapshot_id": "snap-1", "labels": labels})["id"]

    def open(self, image, template, *, labels, lifetime_s):
        return self.fork(image, template, labels=labels, lifetime_s=lifetime_s), "fork"

    def size(self):
        return len(self.ready)

    def drain(self):
        pass

    def refill(self, *a, **k):
        pass


@pytest.fixture
def setup(tmp_path):
    api = FakeCathedral(tmp_path)
    settings = SimpleNamespace(
        episode_images=[IMAGE], episode_customer_dir=None, state_dir=tmp_path / "state",
        episode_helper_busybox=Path(BUSYBOX),
        episode_helper_busybox_sha256=hashlib.sha256(Path(BUSYBOX).read_bytes()).hexdigest(),
        cathedral_setuid_helper=tmp_path / "rq-setuid", cathedral_setuid_helper_sha256="0" * 64,
        cathedral_template="sealed-2x4", cathedral_egress="none", cathedral_egress_allowlist=[],
        cathedral_snapshot_parallel=2, cathedral_maintenance_s=3600, cathedral_pool_per_image=0,
        episode_capacity=2, episode_fault_settle_s=0.0)
    catalog, pool = FakeCatalog(), FakePool(api)
    runtime = cr.CathedralBoxRuntime(settings, namespace="ns1", client=api, catalog=catalog, pool=pool)
    (tmp_path / "wd").mkdir()
    spec = BoxSpec(image=IMAGE, workdir=str(tmp_path / "wd"), env={"TASK": "t1"}, user=None,
                   memory_bytes=4 * 1024**3, nano_cpus=2_000_000_000, pids=256,
                   disk_bytes=1024**3, lifetime_s=600)
    return api, runtime, pool, spec


def _box(runtime, spec, box="box1"):
    runtime.create(box, "ep-1", spec)
    return box


def test_exec_carries_binary_output_stderr_status_and_env(setup):
    api, runtime, _, spec = setup
    box = _box(runtime, spec)
    result = runtime.exec(box, ["sh", "-c", "printf '\\377\\000ok'; echo e >&2; echo $TASK$X >&2; exit 5"],
                          timeout_s=10, output_limit=100, env={"X": "x"})
    assert result.stdout == b"\xff\x00ok"
    assert result.stderr == b"e\nt1x\n"
    assert (result.exit_code, result.timed_out, result.truncated) == (5, False, False)
    calls = []
    real = api.exec
    api.exec = lambda sid, body: calls.append(body) or real(sid, body)
    assert runtime.cpu_ns(box) >= 0 and calls == []  # read from the trailer, no extra exec


def test_exec_binary_stdin_inline_and_uploaded(setup, monkeypatch):
    api, runtime, _, spec = setup
    box = _box(runtime, spec)
    data = bytes(range(256)) * 10
    assert runtime.exec(box, ["cat"], timeout_s=10, output_limit=10_000, stdin=data).stdout == data
    monkeypatch.setattr(cr, "STDIN_INLINE", 16)
    assert runtime.exec(box, ["cat"], timeout_s=10, output_limit=10_000, stdin=data).stdout == data
    assert not list((api.root / "work").glob(".rq-in.*"))  # the upload is removed


def test_stdin_past_the_upload_cap_arrives_whole(setup, monkeypatch):
    api, runtime, _, spec = setup
    box = _box(runtime, spec)
    monkeypatch.setattr(cr, "STDIN_INLINE", 16)
    monkeypatch.setattr(cr, "UPLOAD_CHUNK", 1000)
    api.upload_cap = 1500  # one upload of the whole input would be refused
    data = os.urandom(4321)
    result = runtime.exec(box, ["cat"], timeout_s=10, output_limit=10_000, stdin=data)
    assert result.exit_code == 0 and result.stdout == data
    assert not list((api.root / "work").glob(".rq-in.*"))  # every piece and the joined input are removed


def test_output_limit_truncates(setup):
    _, runtime, _, spec = setup
    box = _box(runtime, spec)
    result = runtime.exec(box, ["sh", "-c", "head -c 5000 /dev/zero"], timeout_s=10, output_limit=100)
    assert len(result.stdout) == 100 and result.truncated


def test_sync_timeout(setup):
    _, runtime, _, spec = setup
    box = _box(runtime, spec)
    result = runtime.exec(box, ["sleep", "5"], timeout_s=1, output_limit=100)
    assert result.timed_out and result.exit_code == -1


def test_killable_sync_exec_calls_on_timeout_and_keeps_output(setup):
    _, runtime, _, spec = setup
    box = _box(runtime, spec)
    marker = Path(spec.workdir) / "pid"
    killed = []

    def on_timeout():
        killed.append(True)
        subprocess.run(["sh", "-c", f"kill $(cat {marker})"], check=False)

    result = runtime.exec(box, ["sh", "-c", f"echo before; echo $$ > {marker}; exec sleep 30"],
                          timeout_s=1, output_limit=100, on_timeout=on_timeout, drain_s=2)
    assert killed and result.timed_out and result.stdout == b"before\n"


def test_detached_calls_outlive_one_exec(setup, monkeypatch):
    api, runtime, _, spec = setup
    box = _box(runtime, spec)
    monkeypatch.setattr(cr, "SYNC_MAX_S", 0.5)
    monkeypatch.setattr(cr, "WAIT_MAX_S", 0.3)
    calls = []
    real = api.exec
    api.exec = lambda sid, body: calls.append(body) or real(sid, body)
    result = runtime.exec(box, ["sh", "-c", "sleep 1; printf '\\377late'; echo e >&2; exit 4"],
                          timeout_s=10, output_limit=100, stdin=b"x")
    assert (result.stdout, result.stderr, result.exit_code, result.timed_out) == (
        b"\xfflate", b"e\n", 4, False)
    assert len(calls) >= 3  # one start, then waits
    before = set(Path("/dev/shm").glob(".rq-x.*"))
    fast = runtime.exec(box, ["cat"], timeout_s=10, output_limit=100, stdin=b"in\x00")
    assert fast.stdout == b"in\x00" and set(Path("/dev/shm").glob(".rq-x.*")) == before
    capped = runtime.exec(box, ["sh", "-c", "head -c 5000 /dev/zero; echo done >&2"],
                          timeout_s=10, output_limit=100)
    assert len(capped.stdout) == 100 and capped.truncated and capped.exit_code == 0


def test_detached_timeout_kills_the_job(setup, monkeypatch):
    _, runtime, _, spec = setup
    box = _box(runtime, spec)
    monkeypatch.setattr(cr, "SYNC_MAX_S", 0.5)
    monkeypatch.setattr(cr, "WAIT_MAX_S", 0.3)
    marker = Path(spec.workdir) / "pid"
    slow = runtime.exec(box, ["sh", "-c", f"echo $$ > {marker}; echo early; exec sleep 30"],
                        timeout_s=1, output_limit=100)
    assert slow.timed_out and slow.exit_code == -1  # a hard kill may lose buffered output
    pid = int(marker.read_text())
    time.sleep(0.2)
    assert not Path(f"/proc/{pid}").exists() or "Z" in Path(f"/proc/{pid}/stat").read_text().split(")")[-1][:3]


def test_detached_on_timeout_then_drain(setup, monkeypatch):
    _, runtime, _, spec = setup
    box = _box(runtime, spec)
    monkeypatch.setattr(cr, "WAIT_MAX_S", 0.3)
    marker = Path(spec.workdir) / "pid2"
    killed = []

    def on_timeout():
        killed.append(True)
        subprocess.run(["sh", "-c", f"kill $(cat {marker})"], check=False)

    result = runtime.exec(box, ["sh", "-c", f"echo before; echo $$ > {marker}; exec sleep 30"],
                          timeout_s=1, output_limit=100, on_timeout=on_timeout, drain_s=2)
    assert killed and result.timed_out and result.stdout == b"before\n"


def test_missing_workdir_reads_like_the_runtime(setup):
    _, runtime, _, spec = setup
    box = _box(runtime, spec)
    result = runtime.exec(box, ["true"], timeout_s=5, output_limit=100, workdir="/nonexistent-dir")
    assert result.exit_code == 127 and result.stderr == cr.NOCWD


def test_lost_output_is_the_box_on_a_live_room_and_ours_on_a_dead_one(setup):
    api, runtime, _, spec = setup
    box = _box(runtime, spec)
    api.stdout_override = "garbage"
    with pytest.raises(BoxFault):
        runtime.exec(box, ["true"], timeout_s=5, output_limit=100)
    api.rooms[runtime._rooms[box]["sandbox_id"]]["state"] = "failed"
    api.stdout_override = None
    with pytest.raises(InfraFault):
        runtime.exec(box, ["true"], timeout_s=5, output_limit=100)


def test_a_stopped_container_is_named_not_read_as_lost_output(setup):
    """A room whose PID 1 exited (an image ENTRYPOINT that does not stay up) still runs; Cathedral answers each exec
    with the daemon's error and no stdout."""
    api, runtime, _, spec = setup
    box = _box(runtime, spec)
    stopped = {"stdout": "", "exit_code": 1, "timed_out": False,
               "stderr": "Error response from daemon: container 896c3f357f6a is not running\n"}
    api.exec = lambda sid, body: dict(stopped)
    with pytest.raises(BoxFault, match="container stopped"):
        runtime.exec(box, ["true"], timeout_s=5, output_limit=100)
    with pytest.raises(BoxFault, match="container stopped"):
        runtime.exec(box, ["true"], timeout_s=60, output_limit=100)   # the detached path too


def test_create_takes_a_pooled_fork_and_relabels_it(setup):
    api, runtime, pool, spec = setup
    pooled = api.create({"labels": {"rq-ns": "ns1", "rq-pool": "1"}})["id"]
    pool.ready.append(pooled)
    assert runtime.create("box9", "ep-9", spec) == pooled
    assert ("labels", pooled, {"rq-ns": "ns1", "rq-box": "box9", "rq-ep": "ep-9"}) in api.calls
    assert ("renew", pooled, int(spec.lifetime_s + 900)) in api.calls   # its short pool lifetime is pushed back
    assert runtime.managed() == {"box9": "ep-9"}
    assert runtime.box_user("box9") is not None


def test_a_pooled_fork_that_cannot_be_renewed_is_dropped_for_a_fresh_room(setup):
    api, runtime, pool, spec = setup
    pooled = api.create({"labels": {"rq-ns": "ns1", "rq-pool": "1"}})["id"]
    pool.ready.append(pooled)
    api.refuse_renew = "sandbox_lifetime_ending"
    got = runtime.create("box9", "ep-9", spec)
    assert got != pooled and api.rooms[pooled]["state"] == "deleted"


def test_create_refuses_services_and_offline_only_gateways(setup):
    _, runtime, _, spec = setup
    from dataclasses import replace
    with pytest.raises(Exception, match="services"):
        runtime.create("b1", "e", replace(spec, services=(object(),)))
    with pytest.raises(Exception, match="cathedral_egress"):
        runtime.create("b2", "e", replace(spec, network="egress"))


def test_create_failure_deletes_the_room(setup):
    api, runtime, _, spec = setup
    from dataclasses import replace
    api.stdout_override = "garbage"  # the user lookup loses its output
    with pytest.raises(InfraFault):
        runtime.create("box1", "ep-1", replace(spec, user="nobody"))
    runtime._workers.shutdown(wait=True)  # the delete runs in the background
    assert any(call[0] == "delete" for call in api.calls)
    assert runtime.status("box1") == "deleted"


def test_root_and_numeric_users_cost_no_exec_and_the_first_exec_prepares_the_box(setup):
    api, runtime, _, spec = setup
    from dataclasses import replace
    workdir = Path(spec.workdir) / "made-later"
    calls = []
    real = api.exec
    api.exec = lambda sid, body: calls.append(body) or real(sid, body)
    runtime.create("b1", "e", replace(spec, workdir=str(workdir)))
    runtime.create("b2", "e", replace(spec, user="1000:1001"))
    assert calls == [] and runtime.box_user("b1") == "0:0" and runtime.box_user("b2") == "1000:1001"
    assert runtime.exec("b1", ["pwd"], timeout_s=5, output_limit=200,
                        workdir=str(workdir)).stdout == f"{workdir}\n".encode()
    assert Path(cr.TOOLS_DIR).is_dir() and "prepare" not in runtime._rooms["b1"]


def test_named_user_lookup_runs_once_and_prepares_the_box(setup):
    _, runtime, _, spec = setup
    from dataclasses import replace
    runtime.create("b1", "e", replace(spec, user="nobody"))
    uid = subprocess.run(["id", "-u", "nobody"], capture_output=True, text=True).stdout.strip()
    assert runtime.box_user("b1").startswith(uid + ":")
    assert "prepare" not in runtime._rooms["b1"]


def test_remove_and_status(setup):
    api, runtime, _, spec = setup
    box = _box(runtime, spec)
    assert runtime.status(box) == "running"
    runtime.remove(box)
    assert runtime.status(box) == "deleted"
    assert runtime.managed() == {}


def test_records_survive_a_restart(setup):
    api, runtime, pool, spec = setup
    box = _box(runtime, spec)
    again = cr.CathedralBoxRuntime(runtime.settings, namespace="ns1", client=api,
                                   catalog=runtime.catalog, pool=pool)
    again.restore_user(box, "0:0")
    assert again.exec(box, ["sh", "-c", "echo $TASK"], timeout_s=5, output_limit=10).stdout == b"t1\n"


def test_template_and_spend_cap():
    assert template_for(2_000_000_000, 4 * 1024**3) == "sealed-2x4"
    assert template_for(1_000_000_000, 3 * 1024**3) == "sealed-2x4"
    assert template_for(8_000_000_000, 16 * 1024**3) == "sealed-8x16"
    with pytest.raises(ValueError):
        template_for(16_000_000_000, 1024**3)
    assert float(spend_cap("sealed-2x4", 3600)) >= 0.01


def test_client_retries_keyed_writes_and_reports_codes():
    seen = []

    def handler(request):
        seen.append(request.headers.get("Idempotency-Key"))
        if len(seen) == 1:
            return httpx.Response(503, json={"error": "sold out"})
        if request.url.path.endswith("/missing"):
            return httpx.Response(404, json={})
        return httpx.Response(422, json={"detail": {"error": "unknown_sealed_template"},
                                         "public_message": "bad"})

    client = CathedralClient("https://example.test", "k", retries=2,
                             session=httpx.Client(transport=httpx.MockTransport(handler)))
    time_sleep = time.sleep
    try:
        time.sleep = lambda s: None
        with pytest.raises(CathedralError) as info:
            client.create({"template": "x"})
    finally:
        time.sleep = time_sleep
    assert info.value.code == "unknown_sealed_template" and not info.value.infra
    assert seen[0] == seen[1]  # the retry reused the key


def test_cpu_counts_from_the_first_exec(setup):
    api, runtime, _, spec = setup
    box = _box(runtime, spec)
    calls = []
    real = api.exec
    api.exec = lambda sid, body: calls.append(body) or real(sid, body)
    assert runtime.cpu_ns(box) == 0 and calls == []  # a fresh box used nothing: no exec
    runtime.exec(box, ["sh", "-c", "i=0; while [ $i -lt 200000 ]; do i=$((i+1)); done"],
                 timeout_s=30, output_limit=10)
    used = runtime.cpu_ns(box)
    assert 0 < used < 60 * 10**9  # the host's whole counter would be far larger
    assert runtime._rooms[box]["cpu_base"] > 0


def test_restore_root_clears_and_extracts_in_one_exec(setup):
    import io
    import tarfile
    api, runtime, _, spec = setup
    box = _box(runtime, spec)
    root = Path(spec.workdir) / "state"
    (root / "old").mkdir(parents=True)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        info = tarfile.TarInfo("state/new.txt")
        info.size = 2
        tar.addfile(info, io.BytesIO(b"hi"))
    calls = []
    real = api.exec
    api.exec = lambda sid, body: calls.append(body) or real(sid, body)
    runtime.restore_root(box, str(root), buf.getvalue(), spec.workdir, timeout_s=lambda: 60)
    assert len(calls) == 1 and not (root / "old").exists()
    assert (root / "new.txt").read_bytes() == b"hi"
    link = Path(spec.workdir) / "link"
    link.symlink_to(root)
    with pytest.raises(InfraFault, match="symlink"):
        runtime.restore_root(box, str(link), buf.getvalue(), spec.workdir, timeout_s=lambda: 60)


def test_calls_as_another_user_go_through_rq_setuid(setup, monkeypatch):
    api, runtime, _, spec = setup
    box = _box(runtime, spec)
    for script in (cr.EXEC_WRAP, cr.JOB):
        assert "@S@" not in script and cr.SETUID in script
    seen = []
    real = api._run
    api._run = lambda body, timeout: seen.append(body["command"]) or real(body, timeout)
    plain = runtime.exec(box, ["sh", "-c", "echo hi"], timeout_s=5, output_limit=100, user="1000:1000")
    monkeypatch.setattr(cr, "SYNC_MAX_S", 0.5)
    detached = runtime.exec(box, ["sh", "-c", "echo hi"], timeout_s=5, output_limit=100,
                            user="1000:1000")
    assert plain.stdout == detached.stdout == b"hi\n" and plain.exit_code == 0
    assert all("1000" in command for command in seen)


@pytest.mark.parametrize("sync_max", [40.0, 0.0])
def test_stop_after_runs_in_the_same_exec_once_the_command_ended(setup, monkeypatch, sync_max):
    api, runtime, _, spec = setup
    box = _box(runtime, spec)
    monkeypatch.setattr(cr, "SYNC_MAX_S", sync_max)  # 0: the detached path
    seen = Path(spec.workdir) / "seen"
    # Never the real STOP_PROCESSES here: it would signal the test host's processes.
    monkeypatch.setattr(cr, "STOP_PROCESSES", f"cat {spec.workdir}/done > {seen}")
    execs = []
    real = api.exec
    api.exec = lambda sid, body: execs.append(body) or real(sid, body)
    result = runtime.exec(box, ["sh", "-c", f"echo out; echo err >&2; echo ran > {spec.workdir}/done; exit 4"],
                          timeout_s=10, output_limit=100, stop_after=True)
    assert (result.stdout, result.stderr, result.exit_code) == (b"out\n", b"err\n", 4)
    assert result.stopped is True and seen.read_text() == "ran\n"
    assert len(execs) == 1


def test_stop_after_reports_a_failed_stop_and_is_off_by_default(setup, monkeypatch):
    _, runtime, _, spec = setup
    box = _box(runtime, spec)
    monkeypatch.setattr(cr, "STOP_PROCESSES", "exit 3")
    assert runtime.exec(box, ["true"], timeout_s=10, output_limit=100, stop_after=True).stopped is False
    monkeypatch.setattr(cr, "STOP_PROCESSES", f"touch {spec.workdir}/stopped")
    assert runtime.exec(box, ["true"], timeout_s=10, output_limit=100).stopped is None
    assert not (Path(spec.workdir) / "stopped").exists()


def test_run_program_stops_in_its_exec_on_cathedral(setup, monkeypatch):
    api, runtime, _, spec = setup
    box = _box(runtime, spec)
    monkeypatch.setattr(cr, "STOP_PROCESSES", "true")
    execs = []
    real = api.exec
    api.exec = lambda sid, body: execs.append(body) or real(sid, body)
    result = runtime.run_program(box, ["sh", "-c", "echo hi"], timeout_s=10, output_limit=100,
                                 env={}, workdir=spec.workdir, user=None, stop_after=True)
    assert (result.stdout, result.stopped, len(execs)) == (b"hi\n", True, 1)


def test_client_retries_within_its_window(monkeypatch):
    seen = []

    def handler(request):
        seen.append(request.headers.get("Idempotency-Key"))
        return httpx.Response(502 if len(seen) < 8 else 200, json={"ok": len(seen)})

    clock = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    session = httpx.Client(transport=httpx.MockTransport(handler))
    assert CathedralClient("https://example.test", "k", retries=2, retry_window_s=60,
                           session=session).create({}) == {"ok": 8}
    assert len(set(seen)) == 1  # one key for every attempt
    seen.clear()
    clock[0] = 0.0
    with pytest.raises(CathedralError) as info:
        CathedralClient("https://example.test", "k", retries=2, retry_window_s=0,
                        session=session).create({})
    assert info.value.status == 502 and len(seen) == 3


def test_a_long_detached_call_waits_in_each_exec_instead_of_polling(setup, monkeypatch):
    api, runtime, _, spec = setup
    box = _box(runtime, spec)
    monkeypatch.setattr(cr, "SYNC_MAX_S", 0.0)
    monkeypatch.setattr(cr, "WAIT_MAX_S", 1.0)
    execs = []
    real = api.exec
    api.exec = lambda sid, body: execs.append(body) or real(sid, body)
    result = runtime.exec(box, ["sh", "-c", "sleep 3; echo done"], timeout_s=20, output_limit=100)
    assert result.stdout == b"done\n" and result.exit_code == 0
    assert len(execs) <= 5  # about one per WAIT_MAX_S, not one per round trip


def test_a_wait_exec_cut_by_cathedral_waits_again_instead_of_losing_the_output(setup, monkeypatch):
    api, runtime, _, spec = setup
    box = _box(runtime, spec)
    monkeypatch.setattr(cr, "SYNC_MAX_S", 0.0)
    monkeypatch.setattr(cr, "WAIT_MAX_S", 1.0)
    cut = []
    real = api.exec

    def exec_(sid, body):
        if body["command"][3] == cr.WAIT_JOB and not cut:  # Cathedral's own timeout: no output
            cut.append(True)
            return {"stdout": "", "stderr": "", "exit_code": 124, "timed_out": True}
        return real(sid, body)

    api.exec = exec_
    result = runtime.exec(box, ["sh", "-c", "sleep 2; echo done"], timeout_s=20, output_limit=100)
    assert cut and result.stdout == b"done\n" and result.exit_code == 0


def test_the_runtime_says_why_no_box_can_open_while_credit_is_refused(setup):
    _, runtime, pool, _ = setup
    assert runtime.unavailable() is None
    pool.broke = True
    assert runtime.unavailable() == "cathedral_no_credit"


def _members(data: bytes) -> dict[str, bytes]:
    import io
    import tarfile

    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        return {m.name: archive.extractfile(m).read() for m in archive.getmembers() if m.isfile()}


def test_an_archive_past_cathedrals_output_cap_arrives_whole(setup, tmp_path, monkeypatch):
    api, runtime, _, spec = setup
    box = _box(runtime, spec)
    monkeypatch.setattr(cr, "ARCHIVE_CHUNK", 16 * 1024)
    api.stdout_cap = 64 * 1024  # a single exec could carry ~48 KiB of the tar
    state = tmp_path / "state-dir"
    state.mkdir()
    blob = os.urandom(300 * 1024)
    (state / "big.bin").write_bytes(blob)
    member = str(state).lstrip("/")
    data = runtime.tar_create(box, [member], 10 * 1024**2)
    assert _members(data)[f"{member}/big.bin"] == blob
    assert not list((api.root / "rq-out").iterdir())  # the box's copy is removed


def test_a_large_archive_past_max_bytes_is_refused(setup, tmp_path, monkeypatch):
    api, runtime, _, spec = setup
    box = _box(runtime, spec)
    monkeypatch.setattr(cr, "ARCHIVE_CHUNK", 16 * 1024)
    state = tmp_path / "state-dir"
    state.mkdir()
    (state / "big.bin").write_bytes(os.urandom(200 * 1024))
    with pytest.raises(ValueError):
        runtime.tar_create(box, [str(state).lstrip("/")], 100 * 1024)
    assert not list((api.root / "rq-out").iterdir())


def test_a_missing_member_fails_the_archive_as_before(setup, tmp_path):
    _, runtime, _, spec = setup
    box = _box(runtime, spec)
    with pytest.raises(OSError):
        runtime.tar_create(box, [str(tmp_path / "absent").lstrip("/")], 1024**2)


def _pid_namespace() -> list[str] | None:
    """A command prefix that runs its command as PID 1 of a fresh PID namespace, or None."""
    for prefix in (["unshare", "-rpf", "--mount-proc"], ["sudo", "-n", "unshare", "-pf", "--mount-proc"]):
        try:
            if subprocess.run([*prefix, "true"], capture_output=True, timeout=10).returncode == 0:
                return prefix
        except (OSError, subprocess.TimeoutExpired):
            continue
    return None


@pytest.mark.skipif(_pid_namespace() is None, reason="needs a PID namespace (unshare)")
def test_stopping_the_agent_keeps_the_boot_child_of_an_init_and_kills_its_orphans(tmp_path):
    # A box whose PID 1 is an init such as tini runs the image's command as its child, and exits (the room with it)
    # when that child dies; a process the agent left behind is reparented to PID 1 later, and must not survive.
    script = cr.STOP_PROCESSES.replace(cr.HELPER, BUSYBOX)
    (tmp_path / "stop.sh").write_text(script)
    init = f"""
B={BUSYBOX}
$B sleep 1000 & boot=$!
$B sleep 2
( $B sleep 1000 & echo $! > {tmp_path}/orphan )
$B sleep 0.3
$B sh {tmp_path}/stop.sh stop; echo stop=$?
if $B kill -0 $boot 2>/dev/null; then echo boot=alive; else echo boot=dead; fi
if $B kill -0 $($B cat {tmp_path}/orphan) 2>/dev/null; then echo orphan=alive; else echo orphan=dead; fi
$B kill $boot 2>/dev/null
"""
    out = subprocess.run([*_pid_namespace(), BUSYBOX, "sh", "-c", init], capture_output=True, text=True,
                         timeout=60).stdout.split()
    assert out == ["stop=0", "boot=alive", "orphan=dead"]
