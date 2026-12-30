"""CathedralClient over a mock transport: listing pages by offset, renewal."""

from __future__ import annotations

import json

import httpx

from reliquary_sandbox_service.episodes.cathedral_client import CathedralClient


def test_list_pages_by_offset_and_renew_extends():
    rooms = [{"id": f"r{n}"} for n in range(230)]
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/lifetime"):
            seen.append(("renew", json.loads(request.content), request.headers.get("Idempotency-Key")))
            return httpx.Response(200, json={"id": "r0"})
        offset, limit = int(request.url.params["offset"]), int(request.url.params["limit"])
        seen.append(("list", offset, limit, request.url.params["label"]))
        page = rooms[offset:offset + limit]
        return httpx.Response(200, json={"sandboxes": page, "has_more": offset + limit < len(rooms)})

    session = httpx.Client(transport=httpx.MockTransport(handler))
    client = CathedralClient("https://cathedral.test", "k", session=session)
    assert [r["id"] for r in client.list("rq-ns=x")] == [r["id"] for r in rooms]
    assert [s[1] for s in seen] == [0, 100, 200] and all(s[2] == 100 for s in seen)
    client.renew("r0", 5)
    assert seen[-1][0] == "renew" and seen[-1][1] == {"extend_by_seconds": 60} and seen[-1][2]


def test_an_empty_argument_never_reaches_cathedral_and_still_reaches_the_command():
    """Cathedral hangs on an exec whose command holds an empty argument (until its proxy's 502): the client
    sends such a command through a shell that restores it, and any other command as it was."""
    import shutil
    import subprocess

    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["command"])
        return httpx.Response(200, json={"exit_code": 0, "stdout": "", "stderr": ""})

    client = CathedralClient("https://cathedral.test", "k", session=httpx.Client(transport=httpx.MockTransport(handler)))
    plain = ["/.reliquary/bin/busybox", "sh", "-c", 'printf "[%s]" "$@"', "x", "a"]
    client.exec("r0", {"command": plain, "env": {}, "timeout_seconds": 5})
    client.start_exec("r0", {"command": ["sh", "-c", "true", "x", ""], "env": {}})
    client.exec("r0", {"command": ["/.reliquary/bin/busybox", "sh", "-c", 'printf "[%s]" "$@"', "x", "", "_b", ""],
                       "env": {}, "timeout_seconds": 5})
    assert sent[0] == plain
    assert all("" not in command for command in sent)
    assert sent[1][:2] == ["sh", "-c"] and sent[2][:3] == ["/.reliquary/bin/busybox", "sh", "-c"]
    # Run here by a real shell (busybox is the box's): the command gets back its arguments, empty ones included.
    run = ["sh", *sent[2][2:]]
    run[run.index("_/.reliquary/bin/busybox")] = "_" + shutil.which("sh")
    run.remove("_sh")
    out = subprocess.run(run, capture_output=True, text=True, check=True).stdout
    assert out == "[][_b][]"
