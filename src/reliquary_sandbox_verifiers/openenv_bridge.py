"""The bridge between an OpenEnv server and the gateway, run inside the env's own box (``python3 -I``).

The server (openenv-core) holds an episode only over one ``/ws`` session, and a tool call is one short command
in the box. So ``serve`` starts once, at prepare: it connects to the server's ``/ws``, listens on a unix socket,
and forwards one request per connection (``reset``, ``step``, ``state``); ``call`` is the command a tool call
runs. Every reset and step is appended to the trajectory file before its answer is returned, so the rewards
survive the processes ``extract`` stops: ``extract`` reads that file, which nothing the agent controls can write
(the agent has the ``step`` tool only, no shell).

Standard library plus ``websockets`` (the server's own dependency through openenv-core). Our code: never the
env's, never imported by it.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import sys
import time

TRAJECTORY = "trajectory.jsonl"
MAX_LINE = 16 * 1024 * 1024


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _connect(port: int, deadline: float):
    from websockets.sync.client import connect

    last = None
    while time.monotonic() < deadline:
        try:
            return connect(f"ws://127.0.0.1:{port}/ws", open_timeout=10, max_size=MAX_LINE)
        except Exception as exc:  # the server is still starting
            last = exc
            time.sleep(0.2)
    raise SystemExit(f"bridge: the env server did not open /ws on port {port}: {last}")


def _ask(ws, kind: str, data, timeout: float) -> dict:
    ws.send(json.dumps({"type": kind} if data is None else {"type": kind, "data": data}))
    message = json.loads(ws.recv(timeout=timeout))
    if not isinstance(message, dict):
        raise ValueError("the server answered something other than an object")
    return message


def _answer(message: dict) -> dict:
    """The server's answer as the bridge reports it: an observation, a state, or an error with its code."""
    kind = message.get("type")
    data = message.get("data")
    if kind == "observation" and isinstance(data, dict) and isinstance(data.get("observation"), dict):
        reward = data.get("reward")
        if reward is not None and (isinstance(reward, bool) or not isinstance(reward, (int, float))):
            return {"error": "garbled", "message": "a reward is a number or null"}
        return {"observation": data["observation"], "reward": reward, "done": bool(data.get("done", False))}
    if kind == "state" and isinstance(data, dict):
        return {"state": data}
    if kind == "error" and isinstance(data, dict):
        return {"error": str(data.get("code", "")), "message": str(data.get("message", ""))[:2000]}
    return {"error": "garbled", "message": f"unexpected answer {kind!r}"}


def serve(port: int, sock_path: str, directory: str, ready_s: float, step_s: float) -> None:
    os.makedirs(directory, exist_ok=True)
    trajectory = os.path.join(directory, TRAJECTORY)
    ws = _connect(port, time.monotonic() + ready_s)
    if os.path.exists(sock_path):
        os.unlink(sock_path)
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(sock_path)
    os.chmod(sock_path, 0o600)
    listener.listen(1)
    done = False
    with open(trajectory, "ab", buffering=0) as log:
        while True:
            conn, _ = listener.accept()
            with conn:
                raw = b""
                while not raw.endswith(b"\n") and len(raw) <= MAX_LINE:
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    raw += chunk
                try:
                    request = json.loads(raw)
                    op, data = request["op"], request.get("data")
                    if op not in ("reset", "step", "state"):
                        raise ValueError(op)
                except (ValueError, KeyError, TypeError):
                    conn.sendall(_canonical({"error": "bad_request"}) + b"\n")
                    continue
                if op == "step" and done:
                    answer = {"error": "episode_over", "message": "the episode is over"}
                else:
                    try:
                        answer = _answer(_ask(ws, op, None if op == "state" else (data or {}), step_s))
                    except TimeoutError:
                        answer = {"error": "timeout", "message": f"no answer within {step_s} s"}
                    except Exception as exc:  # the session broke: every later call is refused too
                        answer = {"error": "closed", "message": str(exc)[:500]}
                    if op in ("reset", "step") and "observation" in answer:
                        done = answer["done"]
                        log.write(_canonical({"op": op, "reward": answer["reward"], "done": done,
                                              "observation_sha256": hashlib.sha256(
                                                  _canonical(answer["observation"])).hexdigest()}) + b"\n")
                        os.fsync(log.fileno())
                conn.sendall(_canonical(answer) + b"\n")


def call(sock_path: str, op: str, encoded: str) -> int:
    data = json.loads(base64.b64decode(encoded)) if encoded else None
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        client.connect(sock_path)
    except OSError as exc:
        sys.stdout.write(json.dumps({"error": "bridge_down", "message": str(exc)}) + "\n")
        return 3
    with client:
        client.sendall(_canonical({"op": op, "data": data}) + b"\n")
        raw = b""
        while not raw.endswith(b"\n"):
            chunk = client.recv(65536)
            if not chunk:
                break
            raw += chunk
    sys.stdout.write(raw.decode("utf-8", "replace"))
    answer = json.loads(raw or b"{}")
    return 0 if "error" not in answer else (1 if answer["error"] in ("VALIDATION_ERROR", "episode_over") else 2)


def main(argv: list[str]) -> int:
    if argv[:1] == ["serve"]:
        serve(int(argv[1]), argv[2], argv[3], float(argv[4]), float(argv[5]))
        return 0
    if argv[:1] == ["call"]:
        return call(argv[1], argv[2], argv[3] if len(argv) > 3 else "")
    sys.stderr.write("usage: serve <port> <socket> <dir> <ready_s> <step_s> | call <socket> <op> [<base64 json>]\n")
    return 64


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
