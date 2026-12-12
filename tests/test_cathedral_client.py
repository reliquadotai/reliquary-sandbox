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
