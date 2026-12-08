"""The grader inside a single-turn grading room: the envs' own packages, warm, on every CPU.

    python room_grader.py serve SOCKET     the warm process (started once per room, detached)
    python room_grader.py pipe SOCKET      one batch: stdin is base64 of gzip of JSON lines, stdout the results
    python room_grader.py ping SOCKET      exit 0 once the warm process answers
    python room_grader.py manifest DIST RESOURCE
                                           what is installed: the digest of DIST's artifact RESOURCE (as Catalyst
                                           checks an external package before importing it) and the image's
                                           provenance (PROVENANCE_FILE: where each env package was built from)

The envs come from ENVS_FILE (``{"env name": "module:Class"}``, the packages' replay entrypoints). Every worker
process loads all of them before the socket opens, so the first batch pays no import. A batch line is
``{"id", "env", "index", "text"}`` (the text as the env grades it: terminators already stripped); a result
``{"id", "reward", "ms"}``, or ``{"id", "error", "ms"}`` when the env raised. Requests are served concurrently:
a slow batch delays no other. Standard library only, besides the env packages: this file is copied into the
grader image (``images/single-turn-grader``).
"""
from __future__ import annotations

import base64
import gzip
import importlib
import json
import os
import socket
import sys
import threading
import time

ENVS_FILE = os.environ.get("RQ_GRADER_ENVS", "/opt/grader/envs.json")
PROVENANCE_FILE = os.environ.get("RQ_GRADER_PROVENANCE", "/opt/grader/provenance.json")
CONNECT_S = 120.0
_backends: dict = {}
_pool = None


def _load_all() -> None:
    with open(ENVS_FILE, encoding="utf-8") as f:
        envs = json.load(f)
    for env, entrypoint in envs.items():
        module, _, name = entrypoint.partition(":")
        _backends[env] = getattr(importlib.import_module(module), name)()


def grade_lines(lines: list[str]) -> list[dict]:
    if not _backends:
        _load_all()
    out = []
    for line in lines:
        item = json.loads(line)
        t = time.perf_counter()
        try:
            backend = _backends.get(item["env"])
            if backend is None:
                raise LookupError(f"no env {item['env']!r} in this room")
            raw = backend.grade(int(item["index"]), item["text"])
            out.append({"id": item["id"], "reward": float(raw["reward"]),
                        "ms": round((time.perf_counter() - t) * 1000, 2)})
        except Exception as exc:  # noqa: BLE001 - the env's verdict on this answer, reported per answer
            out.append({"id": item["id"], "error": f"{type(exc).__name__}: {exc}"[:300],
                        "ms": round((time.perf_counter() - t) * 1000, 2)})
    return out


def grade_file(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]
    if _pool is None or len(lines) < 2:
        return grade_lines(lines)
    workers = _pool._max_workers
    parts = [lines[i::workers] for i in range(workers)]
    results = {}
    for part in _pool.map(grade_lines, [p for p in parts if p]):
        for r in part:
            results[r["id"]] = r
    return [results[json.loads(line)["id"]] for line in lines]


def _answer(conn: socket.socket) -> None:
    with conn:
        request = b""
        while not request.endswith(b"\n"):
            chunk = conn.recv(65536)
            if not chunk:
                return
            request += chunk
        ask = json.loads(request)
        t = time.perf_counter()
        body = {"ok": True} if ask.get("ping") else {"results": grade_file(ask["batch"])}
        body["server_ms"] = round((time.perf_counter() - t) * 1000, 1)
        try:
            conn.sendall(json.dumps(body).encode() + b"\n")
        except OSError:
            pass                                       # the caller gave up (its exec timed out)


def _started(_: int) -> None:
    return None


def serve(path: str) -> None:
    global _pool
    from concurrent.futures import ProcessPoolExecutor

    workers = len(os.sched_getaffinity(0)) or 1
    _pool = ProcessPoolExecutor(max_workers=workers, initializer=_load_all)
    list(_pool.map(_started, range(workers * 4)))     # every worker started and loaded before we answer
    if os.path.exists(path):
        os.unlink(path)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(path + ".tmp")
    os.rename(path + ".tmp", path)                     # the socket appears only once it is listening
    server.listen(64)
    while True:
        conn, _ = server.accept()
        threading.Thread(target=_answer, args=(conn,), daemon=True).start()


def _ask(path: str, request: dict, connect_s: float = CONNECT_S) -> bytes:
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    deadline = time.monotonic() + connect_s
    while True:
        try:
            conn.connect(path)
            break
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.1)
    conn.sendall(json.dumps(request).encode() + b"\n")
    answer = b""
    while not answer.endswith(b"\n"):
        chunk = conn.recv(1 << 20)
        if not chunk:
            break
        answer += chunk
    return answer


def manifest(distribution: str, resource: str) -> dict:
    """``{"distribution", "version", "artifact_sha256", "provenance"}``. The digest is sha256 of the artifact's
    canonical JSON, Catalyst's ``environment_manifest_sha256`` (``agentic.external.verify_external_artifact``);
    nothing of the package is imported."""
    import hashlib
    import importlib.metadata
    from pathlib import Path, PurePosixPath

    dist = importlib.metadata.distribution(distribution)
    root = Path(dist.locate_file("")).resolve()
    rel = PurePosixPath(resource)
    if rel.is_absolute() or ".." in rel.parts or len(rel.parts) < 2:
        raise ValueError("the artifact resource is package-relative")
    path = Path(dist.locate_file(str(rel)))
    if path.is_symlink() or root not in path.resolve().parents or not path.is_file():
        raise ValueError(f"{distribution} has no artifact {resource}")
    artifact = json.loads(path.read_text(encoding="utf-8"))
    canonical = json.dumps(artifact, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    try:
        with open(PROVENANCE_FILE, encoding="utf-8") as f:
            provenance = json.load(f)
    except FileNotFoundError:
        provenance = None
    return {"distribution": distribution, "version": dist.version,
            "artifact_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(), "provenance": provenance}


def main(argv: list[str]) -> int:
    mode, path = argv[1], argv[2]
    if mode == "manifest":
        sys.stdout.write(json.dumps(manifest(argv[2], argv[3]), sort_keys=True) + "\n")
        return 0
    if mode == "serve":
        serve(path)
    elif mode == "ping":
        sys.stdout.write(_ask(path, {"ping": True}, connect_s=float(argv[3]) if len(argv) > 3 else 30).decode())
    elif mode == "pipe":
        data = gzip.decompress(base64.b64decode(sys.stdin.read()))
        batch = f"/dev/shm/rq-batch-{os.getpid()}-{threading.get_ident()}.jsonl"
        with open(batch, "wb") as f:
            f.write(data)
        try:
            sys.stdout.write(_ask(path, {"batch": batch}).decode())
        finally:
            os.unlink(batch)
    else:
        raise SystemExit(f"unknown mode {mode!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
