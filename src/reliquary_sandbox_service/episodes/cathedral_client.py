"""A small blocking client for Cathedral's confidential sandbox API (https://cathedral.computer/v1).

Only the calls the Cathedral box backend needs: rooms (create, read, list by label, delete),
sync and background execs, files, network, image imports and snapshots. Every mutating call
carries an Idempotency-Key, reused on retries, so a retried create never books two rooms."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any

import httpx

_log = logging.getLogger(__name__)

RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
TERMINAL_STATES = frozenset({"failed", "stopped", "deleted", "deleting", "expired", "error"})


class CathedralError(Exception):
    def __init__(self, status: int | None, code: str, message: str):
        super().__init__(f"Cathedral {status}: {code}: {message}")
        self.status = status
        self.code = code
        self.message = message

    @property
    def infra(self) -> bool:
        """Cathedral's or the network's failure, never the box's."""
        return self.status is None or self.status in RETRY_STATUSES or self.status >= 500


# Cathedral never answers an exec whose command holds an empty argument (measured 2026-12-30: the request
# hangs until the proxy's 502, about 120 s later, for a sync or a background exec alike). Such a command is
# sent through a shell that is given every argument behind one `_` and strips it before exec'ing the command.
NONEMPTY_ARGS = 'n=$#; for a do set -- "$@" "${a#_}"; done; shift "$n"; exec "$@"'


def without_empty_args(command: list[str]) -> list[str]:
    """`command`, or, when one of its arguments is empty, the same command run through NONEMPTY_ARGS by the
    box's busybox when it is the program (our helper), else by `sh`."""
    if "" not in command[1:]:
        return command
    shell = [command[0], "sh"] if command[0].endswith("/busybox") else ["sh"]
    return [*shell, "-c", NONEMPTY_ARGS, "rqa", *("_" + arg for arg in command)]


def _sendable(body: dict[str, Any]) -> dict[str, Any]:
    command = body.get("command")
    if isinstance(command, list) and command and all(isinstance(a, str) for a in command):
        return {**body, "command": without_empty_args(command)}
    return body


def _error(status: int, body: Any) -> CathedralError:
    code, message = "http_error", str(body)[:300]
    if isinstance(body, dict):
        detail = body.get("detail") if isinstance(body.get("detail"), dict) else {}
        error = body.get("error")
        if isinstance(error, dict):
            code, message = error.get("code", code), error.get("message", message)
        else:
            code = detail.get("error") or body.get("error_code") or code
            message = body.get("public_message") or (error if isinstance(error, str) else message)
    return CathedralError(status, str(code), str(message))


class CathedralClient:
    def __init__(self, base_url: str, key: str, *, timeout_s: float = 60.0, retries: int = 4,
                 retry_window_s: float = 0.0, session: httpx.Client | None = None,
                 user_agent: str = "reliquary-sandbox"):
        """A failed call that is safe to repeat is retried `retries` times, then on while it is
        younger than `retry_window_s` (Cathedral's 502/503 bursts last a minute or two)."""
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.retries = retries
        self.retry_window_s = retry_window_s
        self.session = session or httpx.Client(follow_redirects=False)
        self.session.headers.update({"Authorization": "Bearer " + key, "User-Agent": user_agent})

    # -- transport -------------------------------------------------------------

    def request(self, method: str, path: str, body: Any = None, *, params: dict | None = None,
                data: bytes | None = None, idempotent: bool = False, timeout_s: float | None = None,
                ok_missing: bool = False) -> Any:
        headers = {"Idempotency-Key": uuid.uuid4().hex} if idempotent else {}
        if data is not None:
            headers["Content-Type"] = "application/octet-stream"
        delay = 0.5
        started = time.monotonic()
        attempt = -1
        while True:
            attempt += 1
            last = attempt >= self.retries and (
                time.monotonic() - started + delay > self.retry_window_s)
            try:
                response = self.session.request(
                    method, self.base_url + path, json=body if data is None else None,
                    content=data, params=params, headers=headers,
                    timeout=timeout_s or self.timeout_s)
            except httpx.HTTPError as exc:
                if last:
                    raise CathedralError(None, "unreachable", str(exc)) from exc
            else:
                if response.status_code == 404 and ok_missing:
                    return None
                if response.status_code < 400:
                    if not response.content:
                        return {}
                    try:
                        return response.json()
                    except ValueError:
                        return {"raw": response.content}
                try:
                    payload = response.json()
                except ValueError:
                    payload = response.text[:300]
                error = _error(response.status_code, payload)
                # Only a call that is safe to repeat is retried: reads and keyed writes.
                if response.status_code not in RETRY_STATUSES or last or (
                        method != "GET" and not idempotent):
                    raise error
                retry_after = response.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    delay = max(delay, min(float(retry_after), 30.0))
            _log.debug("cathedral %s %s: retrying (attempt %d)", method, path, attempt + 1)
            time.sleep(delay)
            delay = min(delay * 2, 8.0)

    # -- rooms -----------------------------------------------------------------

    def create(self, body: dict[str, Any]) -> dict[str, Any]:
        return self.request("POST", "/v1/sandboxes", body, idempotent=True)

    def create_batch(self, body: dict[str, Any]) -> dict[str, Any]:
        """``body`` is a create body plus ``count`` (1 to 1000): every room is booked in the background and the
        answer names them all (``sandbox_ids``, in batch order). A full pool stops the batch: the rooms not yet
        sent fail unbilled with ``sealed_capacity_unavailable``."""
        return self.request("POST", "/v1/sandboxes/batch", body, idempotent=True)

    def get(self, sandbox_id: str) -> dict[str, Any] | None:
        return self.request("GET", f"/v1/sandboxes/{sandbox_id}", ok_missing=True)

    def delete(self, sandbox_id: str) -> None:
        self.request("DELETE", f"/v1/sandboxes/{sandbox_id}", idempotent=True, ok_missing=True)

    def list(self, label: str) -> list[dict[str, Any]]:
        """Every listed room carrying `label` (`key=value`). The API pages by `offset` (100 a page at most)."""
        rooms: list[dict[str, Any]] = []
        for _ in range(1000):
            page = self.request("GET", "/v1/sandboxes",
                                params={"label": label, "limit": 100, "offset": len(rooms)})
            found = page.get("sandboxes") or []
            rooms.extend(found)
            if not page.get("has_more") or not found:
                return rooms
        return rooms

    def renew(self, sandbox_id: str, extend_by_s: int) -> dict[str, Any]:
        """Push the room's deadline back by `extend_by_s` (60 to 86400 s); holds that much more credit."""
        extend = int(min(86_400, max(60, extend_by_s)))
        return self.request("POST", f"/v1/sandboxes/{sandbox_id}/lifetime",
                            {"extend_by_seconds": extend}, idempotent=True)

    def set_labels(self, sandbox_id: str, labels: dict[str, str]) -> dict[str, Any]:
        return self.request("PATCH", f"/v1/sandboxes/{sandbox_id}", {"labels": labels},
                            idempotent=True)

    def set_network(self, sandbox_id: str, network: str, allow: list[str] | None = None) -> None:
        body: dict[str, Any] = {"network": network}
        if network == "allowlist":
            body["egress_allowlist"] = list(allow or [])
        self.request("PUT", f"/v1/sandboxes/{sandbox_id}/network", body, idempotent=True)

    def wait_running(self, sandbox_id: str, timeout_s: float, poll_s: float = 1.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        while True:
            room = self.get(sandbox_id)
            state = (room or {}).get("state")
            if state == "running":
                return room
            if room is None or state in TERMINAL_STATES:
                raise CathedralError(503, (room or {}).get("error_code") or "room_failed",
                                     (room or {}).get("error") or f"the room is {state}")
            if time.monotonic() >= deadline:
                raise CathedralError(None, "create_timeout", f"the room is still {state}")
            time.sleep(poll_s)

    # -- execs -----------------------------------------------------------------

    def exec(self, sandbox_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Sync exec (at most 45 s). Keyed, so a retry returns the first result."""
        wait = float(body.get("timeout_seconds") or 45)
        return self.request("POST", f"/v1/sandboxes/{sandbox_id}/exec", _sendable(body), idempotent=True,
                            timeout_s=wait + 30)

    def start_exec(self, sandbox_id: str, body: dict[str, Any]) -> dict[str, Any]:
        return self.request("POST", f"/v1/sandboxes/{sandbox_id}/execs", _sendable(body), idempotent=True)

    def get_exec(self, sandbox_id: str, exec_id: str, wait_s: float = 0) -> dict[str, Any]:
        params = {"wait": int(min(25, max(0, wait_s)))} if wait_s >= 1 else None
        return self.request("GET", f"/v1/sandboxes/{sandbox_id}/execs/{exec_id}", params=params,
                            timeout_s=self.timeout_s + 30)

    def kill_exec(self, sandbox_id: str, exec_id: str) -> dict[str, Any]:
        return self.request("DELETE", f"/v1/sandboxes/{sandbox_id}/execs/{exec_id}",
                            idempotent=True, ok_missing=True) or {}

    def put_file(self, sandbox_id: str, path: str, data: bytes) -> None:
        self.request("PUT", f"/v1/sandboxes/{sandbox_id}/files", params={"path": path}, data=data,
                     idempotent=True, timeout_s=300)

    # -- images and snapshots --------------------------------------------------

    def import_image(self, reference: str) -> dict[str, Any]:
        return self.request("POST", "/v1/images/import", {"image": reference}, idempotent=True)

    def get_image(self, image_id: str) -> dict[str, Any] | None:
        return self.request("GET", f"/v1/images/{image_id}", ok_missing=True)

    def snapshot(self, sandbox_id: str, ttl_s: int, labels: dict[str, str]) -> dict[str, Any]:
        return self.request("POST", f"/v1/sandboxes/{sandbox_id}/snapshots",
                            {"ttl_seconds": ttl_s, "labels": labels}, idempotent=True)

    def get_snapshot(self, snapshot_id: str) -> dict[str, Any] | None:
        return self.request("GET", f"/v1/snapshots/{snapshot_id}", ok_missing=True)

    def delete_snapshot(self, snapshot_id: str) -> None:
        self.request("DELETE", f"/v1/snapshots/{snapshot_id}", idempotent=True, ok_missing=True)

    def ping(self) -> bool:
        try:
            self.request("GET", "/v1/sandboxes", params={"label": "rq-ping=1"}, timeout_s=10)
            return True
        except CathedralError:
            return False
