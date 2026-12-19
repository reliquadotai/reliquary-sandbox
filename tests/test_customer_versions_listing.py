"""approved_images re-lists the versions every minute without re-reading the ones it has seen."""

import hashlib
import json
import threading
import time

from reliquary_sandbox import customer_versions
from reliquary_sandbox.customer_versions import CustomerVersions, approved_images

IMAGE = "registry.reliqua.ai/harbor/tb3/fix-bug@sha256:" + "c" * 64
OTHER = "registry.reliqua.ai/harbor/tb3/other@sha256:" + "e" * 64


def write_version(root, images, name="tb3", **record):
    body = b"".join(json.dumps({"format": "harbor", "image": i}).encode() + b"\n" for i in images)
    sha = hashlib.sha256(body + name.encode()).hexdigest()
    folder = root / "acct" / name / sha
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "tasks.jsonl").write_bytes(body)
    base = {"account": "acct", "name": name, "sha256": sha, "status": "qualified", "kind": "agentic",
            "format": "harbor", "prompt_set": {"sha256": hashlib.sha256(body).hexdigest()}}
    (folder / "record.json").write_text(json.dumps({**base, **record}))
    return folder


def counting_reads(monkeypatch, delay_s=0.0):
    reads = []
    real = CustomerVersions._read

    def read(self, version):
        reads.append(version)
        time.sleep(delay_s)
        return real(self, version)

    monkeypatch.setattr(CustomerVersions, "_read", read)
    return reads


def test_a_listing_reads_only_the_versions_it_has_not_seen(tmp_path, monkeypatch):
    reads = counting_reads(monkeypatch)
    now = [0.0]
    write_version(tmp_path, [IMAGE])
    assert approved_images(tmp_path, clock=lambda: now[0]) == [IMAGE]
    assert len(reads) == 1
    now[0] += customer_versions.IMAGES_TTL_S + 1
    assert approved_images(tmp_path, clock=lambda: now[0]) == [IMAGE]
    assert len(reads) == 1  # unchanged record: its images are remembered
    second = write_version(tmp_path, [OTHER], name="tb4")
    now[0] += customer_versions.IMAGES_TTL_S + 1
    assert approved_images(tmp_path, clock=lambda: now[0]) == sorted([IMAGE, OTHER])
    assert len(reads) == 2
    record = json.loads((second / "record.json").read_text())
    (second / "record.json").write_text(json.dumps({**record, "status": "withdrawn"}))
    now[0] += customer_versions.IMAGES_TTL_S + 1
    assert approved_images(tmp_path, clock=lambda: now[0]) == [IMAGE]
    assert len(customer_versions._VERSION_IMAGES[str(tmp_path)]) == 1  # the withdrawn record's entry is gone


def test_concurrent_callers_share_one_listing(tmp_path, monkeypatch):
    reads = counting_reads(monkeypatch, delay_s=0.2)
    write_version(tmp_path, [IMAGE])
    results = []
    threads = [threading.Thread(target=lambda: results.append(approved_images(tmp_path))) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results == [[IMAGE]] * 8
    assert len(reads) == 1


def test_images_without_a_memo_still_loads_every_version(tmp_path):
    write_version(tmp_path, [IMAGE, OTHER])
    versions = CustomerVersions(tmp_path)
    assert versions.images() == sorted([IMAGE, OTHER])
    assert len(versions._loaded) == 1
