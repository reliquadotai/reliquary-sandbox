"""An OpenEnv server task of a version (declaration ``format: "openenv"``), played over the server's ``/ws``.

The env is a server in its own image (openenv-core 0.3); a task is one ``reset`` of it, frozen with the
observation it answers (``observation_sha256``). The agent's box is that image:

* prepare: the bridge (``openenv_bridge``) is written into the box, the server started with its declared command,
  the bridge connected to its ``/ws``, and the task's ``reset`` sent; an initial observation other than the frozen
  one aborts (the env is not the qualified one, or not deterministic: ours, never the agent's). Record 0 signs the
  declaration's ``content_sha256``.
* the agent's only tool is ``step`` (tools version ``reliquary-tools/2``): its arguments are the action, sent as
  one step; the tool output is the server's answer (observation, reward, done) as canonical JSON. No shell: the
  agent reaches the env through its actions alone.
* extract: the trajectory the bridge appended before answering each step (rewards, done, observation digests).
* grade: from that trajectory alone (``aggregate``: the sum, the last or the best reward), in [0, 1]; a reward
  outside [0, 1] grades 0 ``reward_out_of_range``. Nothing runs in the grading box.

A reset, a step that reaches the server and the server's answers are the env's code; the bridge and the commands
here are ours, run as the box user.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import shlex
from pathlib import Path
from typing import Any

from reliquary_sandbox.episode_task import EnvInfraError, GradeResult, SandboxTask, TaskLimits

from .declaration import TaskDeclarationError

BRIDGE_DIR = "/tmp/reliquary-openenv"
BRIDGE = f"{BRIDGE_DIR}/bridge.py"
SOCKET = f"{BRIDGE_DIR}/bridge.sock"
TRAJECTORY = f"{BRIDGE_DIR}/trajectory.jsonl"
STEP_TOOL = "step"
TOOLS = (STEP_TOOL,)
AGGREGATES = ("sum", "last", "max")
MAX_TRAJECTORY_BYTES = 8 * 1024 * 1024
READY_S = 120.0
STEP_S = 300.0


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def bridge_source() -> bytes:
    return (Path(__file__).with_name("openenv_bridge.py")).read_bytes()


def step_command(arguments: dict) -> str:
    """The command a ``step`` call runs in the box: the bridge's client, the action as base64 JSON."""
    encoded = base64.b64encode(_canonical(arguments)).decode()
    return f"python3 -I {BRIDGE} call {SOCKET} step {encoded}"


def _declared(declared: dict) -> dict:
    if not isinstance(declared, dict) or declared.get("format") != "openenv":
        raise TaskDeclarationError("not an OpenEnv declaration")
    content = declared.get("content_sha256")
    if not isinstance(content, str) or len(content) != 64:
        raise TaskDeclarationError("a declaration carries its content_sha256")
    body = {k: v for k, v in declared.items() if k != "content_sha256"}
    if hashlib.sha256(_canonical(body)).hexdigest() != content:
        raise TaskDeclarationError("the declaration does not hash to its content_sha256")
    command = declared.get("command")
    if not isinstance(command, list) or not command or not all(isinstance(c, str) and c for c in command):
        raise TaskDeclarationError("command is the server's argv")
    port = declared.get("port")
    if isinstance(port, bool) or not isinstance(port, int) or not 1024 <= port <= 65535:
        raise TaskDeclarationError("port is the server's unprivileged port")
    if not isinstance(declared.get("reset"), dict):
        raise TaskDeclarationError("reset is the keyword arguments of the task's reset")
    sha = declared.get("observation_sha256")
    if not isinstance(sha, str) or len(sha) != 64:
        raise TaskDeclarationError("observation_sha256 is the frozen initial observation's digest")
    if declared.get("aggregate", "sum") not in AGGREGATES:
        raise TaskDeclarationError(f"aggregate is one of {AGGREGATES}")
    workdir = declared.get("workdir") or "/app"
    if not isinstance(workdir, str) or not workdir.startswith("/"):
        raise TaskDeclarationError("workdir is absolute")
    return {**declared, "workdir": workdir}


def reward_of(trajectory: bytes, aggregate: str) -> GradeResult:
    """The episode's reward from the bridge's trajectory: no step taken grades 0; ``sum`` of the rewards, the
    ``last`` one or the ``max``; null rewards count as 0."""
    steps = []
    for line in trajectory.splitlines():
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            raise EnvInfraError("the bridge's trajectory does not read") from None
        steps.append(entry)
    rewards = [float(s["reward"] or 0.0) for s in steps if s.get("op") == "step"]
    facts = {"steps": len(rewards), "done": bool(steps and steps[-1].get("done"))}
    if not rewards:
        return GradeResult(0.0, {**facts, "no_step": True})
    if any(not math.isfinite(r) for r in rewards):
        return GradeResult(0.0, {**facts, "reward_not_finite": True})
    total = {"sum": sum(rewards), "last": rewards[-1], "max": max(rewards)}[aggregate]
    if not 0.0 <= total <= 1.0:
        return GradeResult(0.0, {**facts, "reward_out_of_range": total})
    return GradeResult(total, facts)


def task_from_openenv(declared: dict) -> SandboxTask:
    """The SandboxTask serving one frozen OpenEnv declaration (TaskDeclarationError when it cannot be)."""
    from reliquary_sandbox.customer_versions import CustomerVersionError, CustomerVersions

    declared = _declared(declared)
    try:
        image = CustomerVersions.task_image(declared)
    except CustomerVersionError as exc:
        raise TaskDeclarationError(str(exc)) from None
    aggregate = declared.get("aggregate", "sum")
    reset = base64.b64encode(_canonical(declared["reset"])).decode()
    server = " ".join(shlex.quote(c) for c in declared["command"])
    limits_in = declared.get("limits") or {}
    try:
        limits = TaskLimits(**{k: v for k, v in limits_in.items() if k in TaskLimits.__dataclass_fields__})
    except (TypeError, ValueError) as exc:
        raise TaskDeclarationError(f"limits: {exc}") from None

    async def prepare(runtime: Any) -> str:
        await runtime.prepare_setup()
        await runtime.run(["mkdir", "-p", BRIDGE_DIR], {})
        await runtime.write(BRIDGE, bridge_source())
        await runtime.prepare_execution([])
        started = await runtime.run(["sh", "-c",
                                     f"cd {shlex.quote(declared['workdir'])} && nohup {server} "
                                     f"> {BRIDGE_DIR}/server.log 2>&1 &"], dict(declared.get("env") or {}))
        if started.exit_code:
            raise EnvInfraError(f"the env server did not start (exit {started.exit_code})")
        bridged = await runtime.run(["sh", "-c",
                                     f"nohup python3 -I {BRIDGE} serve {declared['port']} {SOCKET} {BRIDGE_DIR} "
                                     f"{READY_S} {STEP_S} > {BRIDGE_DIR}/bridge.log 2>&1 & "
                                     f"for i in $(seq 1 {int(READY_S * 5)}); do [ -S {SOCKET} ] && exit 0; "
                                     "sleep 0.2; done; exit 1"], {})
        if bridged.exit_code:
            raise EnvInfraError("the env server's /ws did not open in time")
        answer = await runtime.run(["python3", "-I", BRIDGE, "call", SOCKET, "reset", reset], {})
        try:
            body = json.loads(answer.stdout)
        except ValueError:
            raise EnvInfraError("the bridge answered the reset with garbage") from None
        if "observation" not in body:
            raise EnvInfraError(f"the reset failed: {body.get('error')} {str(body.get('message'))[:300]}")
        if hashlib.sha256(_canonical(body["observation"])).hexdigest() != declared["observation_sha256"]:
            raise EnvInfraError("the reset's observation is not the frozen one (another env, or not deterministic)")
        return json.dumps({"openenv": declared["content_sha256"]}, sort_keys=True, separators=(",", ":"))

    async def extract(runtime: Any) -> bytes:
        try:
            return await runtime.read(TRAJECTORY, MAX_TRAJECTORY_BYTES)
        except FileNotFoundError:
            raise EnvInfraError("the bridge's trajectory is missing") from None

    async def grade(runtime: Any, state: bytes) -> GradeResult:
        return reward_of(state, aggregate)

    return SandboxTask(image=image, workdir=declared["workdir"], tools=TOOLS, prepare=prepare, extract=extract,
                       grade=grade, env=dict(declared.get("env") or {}), max_state_bytes=MAX_TRAJECTORY_BYTES,
                       prepare_timeout_s=READY_S + 60, grading_timeout_s=60, limits=limits,
                       content_sha256=declared["content_sha256"])


__all__ = ["AGGREGATES", "STEP_TOOL", "TOOLS", "bridge_source", "reward_of", "step_command", "task_from_openenv"]
