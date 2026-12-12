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


# -- a full pool or a slow fork falls back to a cold start; a group's forks come in one batch ----------------------

class BusyApi(FakeApi):
    """Forks refused for lack of a place (`refuse`), or never running (`stall`); batch creates answered with
    `batch_running` of `count` rooms running, the rest failed."""

    def __init__(self):
        super().__init__()
        self.refuse = None
        self.stall = False
        self.batch_running = None
        self.batches: list[dict] = []
        self.deleted: list[str] = []

    def create(self, body):
        if "snapshot_id" in body and self.refuse:
            raise CathedralError(503, self.refuse, "the sealed pool is full")
        answer = super().create(body)
        if "snapshot_id" in body and self.stall:
            self.rooms[answer["id"]]["state"] = "creating"
        return answer

    def wait_running(self, sid, timeout_s, poll_s=1.0):
        if self.rooms[sid]["state"] != "running":
            raise CathedralError(None, "create_timeout", "the room is still creating")
        return self.rooms[sid]

    def create_batch(self, body):
        self.batches.append(body)
        ids = []
        for n in range(body["count"]):
            sid = f"room-{len(self.rooms)}"
            running = self.batch_running is None or n < self.batch_running
            self.rooms[sid] = {"id": sid, "state": "running" if running else "failed", "body": body}
            ids.append(sid)
        return {"batch_id": "b" * 10, "count": body["count"], "state": "booking", "sandbox_ids": ids}

    def get(self, sid):
        return self.rooms.get(sid)

    def delete(self, sid):
        self.deleted.append(sid)
        super().delete(sid)


def snapped(catalog_fixture, api):
    _, cat, settings = catalog_fixture
    cat.client = api
    img = image(0)
    cat.maintain([img], "sealed-2x4")
    settle(cat)
    assert cat.usable(img, "sealed-2x4")
    return cat, settings, img


@pytest.mark.parametrize("code", ["sealed_pool_unavailable", "sealed_capacity_unavailable"])
def test_a_full_pool_falls_back_to_a_cold_start(catalog, code):
    api = BusyApi()
    cat, settings, img = snapped(catalog, api)
    api.refuse = code
    pool = ForkPool(api, cat, settings, namespace="ns")
    sid, path = pool.open(img, "sealed-2x4", labels={"rq-ns": "ns"}, lifetime_s=600)
    assert path == "fallback" and api.rooms[sid]["body"].get("image_id") and pool.fallbacks == 1


def test_a_fork_still_booting_after_the_fallback_wait_is_abandoned_for_a_cold_start(catalog):
    api = BusyApi()
    cat, settings, img = snapped(catalog, api)
    api.stall = True
    settings.cathedral_fork_fallback_s = 5
    pool = ForkPool(api, cat, settings, namespace="ns")
    sid, path = pool.open(img, "sealed-2x4", labels={"rq-ns": "ns"}, lifetime_s=600)
    stalled = [r for r, room in api.rooms.items() if "snapshot_id" in room["body"]]
    assert path == "fallback" and stalled and stalled[-1] in api.deleted and "image_id" in api.rooms[sid]["body"]


@pytest.mark.parametrize("code", ["snapshot_not_ready", "snapshot_not_found"])
def test_a_snapshot_its_host_dropped_is_forgotten_and_the_box_starts_cold(catalog, code):
    """409 snapshot_not_ready: the sealed host no longer holds the snapshot. The box starts cold, the snapshot
    leaves the catalog (the next upkeep rebuilds it) and the pool's batch refill asks nothing of it."""
    api = BusyApi()
    cat, settings, img = snapped(catalog, api)
    gone = cat.usable(img, "sealed-2x4")["snapshot_id"]
    api.refuse = code
    pool = ForkPool(api, cat, settings, namespace="ns")
    sid, path = pool.open(img, "sealed-2x4", labels={"rq-ns": "ns"}, lifetime_s=600)
    assert path == "fallback" and "image_id" in api.rooms[sid]["body"]
    assert cat.usable(img, "sealed-2x4") is None and ("delete_snapshot", gone) in api.calls
    api.refuse = None
    cat.maintain([img], "sealed-2x4")
    settle(cat)
    assert cat.usable(img, "sealed-2x4") is not None                      # rebuilt


def test_a_batch_on_a_dropped_snapshot_forgets_it(catalog):
    api = BusyApi()
    cat, settings, img = snapped(catalog, api)

    def gone(body):
        raise CathedralError(409, "snapshot_not_ready", "the sealed host no longer holds this snapshot")
    api.create_batch = gone
    pool = ForkPool(api, cat, settings, namespace="ns")
    assert pool.batch_fork(img, "sealed-2x4", 4, labels={"rq-ns": "ns"}, lifetime_s=600) == []
    assert cat.usable(img, "sealed-2x4") is None


def test_other_failures_are_not_hidden_by_the_fallback(catalog):
    api = BusyApi()
    cat, settings, img = snapped(catalog, api)
    api.refuse = "invalid_snapshot"
    pool = ForkPool(api, cat, settings, namespace="ns")
    with pytest.raises(CathedralError, match="invalid_snapshot"):
        pool.open(img, "sealed-2x4", labels={"rq-ns": "ns"}, lifetime_s=600)
    sid, path = pool.open(image(7), "sealed-2x4", labels={"rq-ns": "ns"}, lifetime_s=600)
    assert path == "cold"                                   # no snapshot: a cold start, as before


def test_a_group_of_forks_comes_in_one_batch_and_the_failed_ones_are_deleted(catalog):
    api = BusyApi()
    cat, settings, img = snapped(catalog, api)
    api.batch_running = 14
    pool = ForkPool(api, cat, settings, namespace="ns")
    rooms = pool.batch_fork(img, "sealed-2x4", 16, labels={"rq-ns": "ns"}, lifetime_s=600, timeout_s=5)
    assert len(api.batches) == 1 and api.batches[0]["count"] == 16 and api.batches[0]["snapshot_id"]
    batch = [s for s, room in api.rooms.items() if room["body"] is api.batches[0]]
    assert len(rooms) == 14 and sorted(set(batch) - set(rooms)) == sorted(s for s in api.deleted if s in batch)
    assert len([s for s in api.deleted if s in batch]) == 2


def test_a_miss_asks_once_for_the_rest_of_its_group_in_one_batch(catalog):
    from concurrent.futures import ThreadPoolExecutor

    api = BusyApi()
    cat, settings, img = snapped(catalog, api)
    settings.cathedral_pool_burst, settings.cathedral_pool_batch_min = 16, 4
    pool = ForkPool(api, cat, settings, namespace="ns")
    with ThreadPoolExecutor(2) as ex:
        pool.refill([img], "sealed-2x4", executor=ex)       # no miss yet: nothing is kept ready
    assert pool.size() == 0 and not api.batches
    assert pool.take(img, "sealed-2x4") is None             # the group's first box misses
    with ThreadPoolExecutor(2) as ex:
        pool.refill([img], "sealed-2x4", executor=ex)
    assert len(api.batches) == 1 and api.batches[0]["count"] == 15 and pool.size() == 15
    taken = [pool.take(img, "sealed-2x4") for _ in range(15)]
    assert all(taken) and pool.size() == 0
    with ThreadPoolExecutor(2) as ex:
        pool.refill([img], "sealed-2x4", executor=ex)       # taken forks are not replaced
    assert [b["count"] for b in api.batches] == [15] and pool.size() == 0
    assert pool.take(img, "sealed-2x4") is None             # a straggler within the idle window: no new burst
    with ThreadPoolExecutor(2) as ex:
        pool.refill([img], "sealed-2x4", executor=ex)
    assert [b["count"] for b in api.batches] == [15]


def test_a_burst_counts_the_boxes_that_already_missed_and_the_pool_cap(catalog):
    from concurrent.futures import ThreadPoolExecutor

    api = BusyApi()
    cat, settings, img = snapped(catalog, api)
    settings.cathedral_pool_burst, settings.cathedral_pool_batch_min = 16, 4
    settings.cathedral_pool_max_rooms = 8
    pool = ForkPool(api, cat, settings, namespace="ns")
    for _ in range(4):                                      # 4 of the group arrived together, all opened rooms
        assert pool.take(img, "sealed-2x4") is None
    with ThreadPoolExecutor(2) as ex:
        pool.refill([img], "sealed-2x4", executor=ex)
    assert [b["count"] for b in api.batches] == [8]         # 12 owed, capped at 8 rooms in all


def test_pool_forks_hold_a_short_lifetime_but_may_be_renewed(catalog):
    from concurrent.futures import ThreadPoolExecutor

    api = BusyApi()
    cat, settings, img = snapped(catalog, api)
    settings.cathedral_pool_per_image = 1
    pool = ForkPool(api, cat, settings, namespace="ns")
    with ThreadPoolExecutor(2) as ex:
        pool.refill([img], "sealed-2x4", executor=ex)
    (sid,) = [s for s, room in api.rooms.items() if room["body"].get("labels", {}).get("rq-pool")]
    body = api.rooms[sid]["body"]
    assert body["lifetime_seconds"] == settings.cathedral_pool_idle_s + 600
    assert float(body["max_spend_usd"]) >= 0.01 * 24                # the cap covers a renewal to 24 h


def test_a_credit_refusal_pauses_the_pool_and_is_never_retried(catalog):
    from concurrent.futures import ThreadPoolExecutor

    api = BusyApi()
    cat, settings, img = snapped(catalog, api)
    settings.cathedral_pool_burst, settings.cathedral_pool_batch_min = 16, 4
    settings.cathedral_credit_backoff_s = 300
    calls = []

    def broke(body):
        calls.append(body)
        raise CathedralError(402, "insufficient_credits", "Your balance does not cover this request.")
    api.create_batch = broke
    api.create = broke
    pool = ForkPool(api, cat, settings, namespace="ns")
    assert pool.take(img, "sealed-2x4") is None
    with ThreadPoolExecutor(2) as ex:
        pool.refill([img], "sealed-2x4", executor=ex)
    assert len(calls) == 1 and pool.paused() and pool.size() == 0   # no single-fork storm after the batch 402
    assert pool.take(img, "sealed-2x4") is None
    with ThreadPoolExecutor(2) as ex:
        pool.refill([img], "sealed-2x4", executor=ex)
    assert len(calls) == 1                                          # paused: nothing asked


def test_a_batch_refused_on_sealed_is_not_asked_again(catalog):
    api = BusyApi()
    cat, settings, img = snapped(catalog, api)
    refused = []

    def unsupported(body):
        refused.append(body)
        raise CathedralError(422, "unsupported_on_sealed_pool", "Sealed sandboxes do not support snapshot_id.")
    api.create_batch = unsupported
    pool = ForkPool(api, cat, settings, namespace="ns")
    assert len(pool.batch_fork(img, "sealed-2x4", 3, labels={"rq-ns": "ns"}, lifetime_s=600, timeout_s=5)) == 3
    assert len(pool.batch_fork(img, "sealed-2x4", 3, labels={"rq-ns": "ns"}, lifetime_s=600, timeout_s=5)) == 3
    assert len(refused) == 1


def test_a_refused_batch_call_falls_back_to_single_forks(catalog):
    api = BusyApi()
    cat, settings, img = snapped(catalog, api)

    def refuse(body):
        raise CathedralError(404, "not_found", "no batch here")

    api.create_batch = refuse
    pool = ForkPool(api, cat, settings, namespace="ns")
    rooms = pool.batch_fork(img, "sealed-2x4", 5, labels={"rq-ns": "ns"}, lifetime_s=600, timeout_s=5)
    assert len(rooms) == 5 and all("snapshot_id" in api.rooms[r]["body"] for r in rooms)
