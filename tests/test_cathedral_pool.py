"""SnapshotCatalog and ForkPool over an in-memory Cathedral: imports, ranked snapshots, cold starts."""

from __future__ import annotations

import hashlib
import time
from types import SimpleNamespace

import pytest

from reliquary_sandbox_service.episodes.cathedral_client import CathedralError
from reliquary_sandbox_service.episodes.cathedral_pool import HELPER_DIR, ForkPool, SnapshotCatalog


def image(n: int) -> str:
    return f"registry.example/task{n}@sha256:" + f"{n:064x}"


class FakeApi:
    def __init__(self):
        self.imports: dict[str, str] = {}
        self.rooms: dict[str, dict] = {}
        self.snapshots: dict[str, str] = {}
        self.files: dict[tuple[str, str], bytes] = {}
        self.calls: list[tuple] = []
        self.lost_imports: set[str] = set()

    def import_image(self, reference):
        self.calls.append(("import", reference))
        image_id = "img-" + hashlib.sha256(reference.encode()).hexdigest()[:8]
        self.imports[image_id] = reference
        self.lost_imports.discard(image_id)
        return {"image_id": image_id, "state": "ready"}

    def get_image(self, image_id):
        return {"image_id": image_id, "state": "ready"}

    def create(self, body):
        if body.get("image_id") in self.lost_imports:
            raise CathedralError(422, "unknown_image", "gone")
        sid = f"room-{len(self.rooms)}"
        self.rooms[sid] = {"id": sid, "state": "running", "body": body}
        self.calls.append(("create", "snapshot" if "snapshot_id" in body else "image"))
        return {"id": sid, "state": "creating"}

    def wait_running(self, sid, timeout_s, poll_s=1.0):
        return self.rooms[sid]

    def put_file(self, sid, path, data):
        self.files[(sid, path)] = data

    def exec(self, sid, body):
        command = body["command"]
        moves = command[5:]
        lines = []
        for staged, target in zip(moves[::2], moves[1::2]):
            data = self.files[(sid, staged)]
            lines.append(f"{hashlib.sha256(data).hexdigest()}  {target}")
        return {"exit_code": 0, "stdout": "\n".join(lines) + "\n"}

    def snapshot(self, sid, ttl_s, labels):
        snap = f"snap-{len(self.snapshots)}"
        self.snapshots[snap] = sid
        return {"id": snap, "state": "ready"}

    def get_snapshot(self, snap):
        return {"id": snap, "state": "ready"}

    def delete_snapshot(self, snap):
        self.calls.append(("delete_snapshot", snap))
        self.snapshots.pop(snap, None)

    def delete(self, sid):
        self.rooms.get(sid, {})["state"] = "deleted"


@pytest.fixture
def catalog(tmp_path):
    helpers = {}
    for name in ("busybox", "rq-setuid"):
        helpers[name] = tmp_path / name
        helpers[name].write_bytes(name.encode() * 10)
    settings = SimpleNamespace(cathedral_snapshot_parallel=2, cathedral_max_snapshots=2,
                               cathedral_snapshot_min_uses=2, cathedral_import_timeout_s=60,
                               cathedral_create_timeout_s=60, cathedral_snapshot_ttl_s=86_400,
                               cathedral_pool_per_image=0, cathedral_pool_idle_s=600)
    api = FakeApi()
    made = SnapshotCatalog(api, settings, namespace="ns", helpers=helpers,
                           state_path=tmp_path / "snapshots.json")
    yield api, made, settings
    made.close()


def settle(catalog, timeout=10.0):
    end = time.monotonic() + timeout
    while catalog._pending and time.monotonic() < end:
        time.sleep(0.02)
    assert not catalog._pending


def test_every_image_is_imported_and_served_the_first_ones_snapshotted(catalog):
    api, cat, _ = catalog
    images = [image(n) for n in range(5)]
    cat.maintain(images, "sealed-2x4")
    settle(cat)
    cat.maintain(images, "sealed-2x4")  # the imports queued behind the snapshots
    settle(cat)
    assert cat.imports_count() == 5 and cat.count() == 2
    assert cat.images_ready("sealed-2x4") == set(images)
    assert cat.usable(images[0], "sealed-2x4") and cat.usable(images[1], "sealed-2x4")
    assert cat.usable(images[4], "sealed-2x4") is None


def test_used_images_take_the_snapshots_and_the_rest_are_evicted(catalog):
    api, cat, _ = catalog
    images = [image(n) for n in range(5)]
    cat.maintain(images, "sealed-2x4")
    settle(cat)
    for _ in range(2):
        cat.touch(images[4], "sealed-2x4")
    cat.touch(images[3], "sealed-2x4")  # once: below the floor, no snapshot yet
    assert cat.wanted(images, "sealed-2x4") == [images[4], images[0]]
    cat.maintain(images, "sealed-2x4")
    settle(cat)
    assert cat.usable(images[4], "sealed-2x4") and cat.usable(images[0], "sealed-2x4")
    assert cat.usable(images[1], "sealed-2x4") is None  # evicted
    assert any(call[0] == "delete_snapshot" for call in api.calls)


def test_unlisted_images_are_dropped_and_state_survives_a_restart(catalog, tmp_path):
    api, cat, settings = catalog
    images = [image(n) for n in range(3)]
    cat.maintain(images, "sealed-2x4")
    settle(cat)
    cat.maintain(images, "sealed-2x4")
    settle(cat)
    cat.touch(images[2], "sealed-2x4")
    cat.maintain(images[:2], "sealed-2x4")
    settle(cat)
    assert images[2] not in cat.images_ready("sealed-2x4")
    again = SnapshotCatalog(api, settings, namespace="ns", helpers=cat.helpers,
                            state_path=cat.state_path)
    try:
        assert again.images_ready("sealed-2x4") == set(images[:2]) and again.count() == 2
    finally:
        again.close()


def test_cold_start_installs_the_helpers_and_reimports_a_lost_import(catalog):
    api, cat, settings = catalog
    pool = ForkPool(api, cat, settings, namespace="ns")
    target = image(7)
    image_id = cat.import_now(target)
    api.lost_imports.add(image_id)
    sid = pool.cold(target, "sealed-2x4", labels={"rq-ns": "ns"}, lifetime_s=600)
    assert api.rooms[sid]["body"]["image_id"] == image_id
    assert [c for c in api.calls if c[0] == "import"] == [("import", target)] * 2
    assert (sid, "/work/.rq-helper-busybox") in api.files
    api.exec = lambda sid, body: {"exit_code": 0, "stdout": f"bad  {HELPER_DIR}/busybox\n"}
    with pytest.raises(CathedralError, match="digest"):
        pool.cold(target, "sealed-2x4", labels={"rq-ns": "ns"}, lifetime_s=600)
    assert sum(1 for r in api.rooms.values() if r["state"] == "deleted") == 1
