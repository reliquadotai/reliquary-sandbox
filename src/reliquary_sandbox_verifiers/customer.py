"""Serve a customer's agentic environment: its code runs only in the task's own boxes.

One `episode_envs` entry serves every customer version (a Harbor version's tasks: `customer_harbor`):

    RELIQUARY_SANDBOX_EPISODE_ENVS='{"customer": "reliquary_sandbox_verifiers.customer:sandbox_task"}'
    RELIQUARY_SANDBOX_EPISODE_CUSTOMER_DIR=/var/lib/reliquary-sandbox/customer-envs

A session names the version in its split (`<account>/<name>@<sha256>`) and the task by its position in
`tasks.jsonl` (the tasks qualification declared, in order). The version's
qualification froze, in `<dir>/<account>/<name>/<sha256>/`:

* `record.json`: the version's record (its `image_digest` under `CUSTOMER_IMAGE_PREFIX`, its `prompt_set` with
  the sha256 of `tasks.jsonl`), and
* `tasks.jsonl`: one declaration per task (Catalyst `reliquary.customer_env.episode.declaration`): its prompt and
  the raw `TaskData` fields its sandbox needs.

Nothing of the customer is imported here. The three hooks run the image's own runner in the box
(`python -I -m reliquary.customer_env.episode <hook> <key>`), which loads the customer's task there and answers
one JSON line on its own descriptor (stdout; the customer's prints go to stderr):

* prepare (agent's box): `setup`; anything but `done` fails the open (ours);
* extract (agent's box): `finalize`, every process stopped, then the declared artifact roots with the sandbox's
  `archive` (the bridge's state encoding); a finalize that did not return, or a runner that did not answer (the
  agent acted in that box), is graded 0 `extract_failed`;
* grade (a pristine box of the image): `grading_setup` (ours if it fails: nothing of the agent is in the box),
  the absent roots cleared, the present ones restored (`contained_links`), `score`, `stop_processes`; a reward
  that is not a finite number in [0, 1] is graded 0, a runner that did not score is `grading_failed`.

The reward runs in the box with the agent's restored state, as Harbor's `test.sh` does through the bridge.
Limits and timeouts come from the declaration through the bridge's own rules (`declaration`).

A version whose package names grading files (record `grading_sha256`, `grading.tar.gz` beside `tasks.jsonl`,
never in its image) has them staged as root at `GRADING_DIR` (`RELIQUARY_GRADING_DIR` in the hooks' env): in the
grading box before `grading_setup`, readable; in the agent's box only when the task has tools of its own, owned by
`GRADER_USER` with no access for anyone else. A task's own tools (its declaration's `tools`) are functions routed
`task`: the runner's `tool` command, run in the agent's box as `GRADER_USER` (`SandboxTask.tool_command`).
"""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import io
import json
import logging
import os
import re
import tarfile
from types import SimpleNamespace
from typing import Any

from reliquary_sandbox.customer_versions import (
    CUSTOMER_IMAGE_PREFIX,
    CustomerVersionError,
    CustomerVersions,
)
from reliquary_sandbox.episode_task import EnvInfraError, GradeResult, SandboxTask

from .bridge import clearing_commands, decode_state, encode_state
from .declaration import (
    DEFAULT_TOOLS,
    BridgeDefaults,
    TaskDeclarationError,
    artifact_roots,
    grading_timeout_s,
    prepare_timeout_s,
    task_limits,
)

_log = logging.getLogger(__name__)

__all__ = ["CUSTOMER_IMAGE_PREFIX", "CustomerVersions", "RUNNER", "approved_images", "sandbox_task",
           "task_from_declaration"]

RUNNER = ("python", "-I", "-m", "reliquary.customer_env.episode")
MAX_RESULT_BYTES = 1024 * 1024
GRADING_DIR = "/opt/reliquary/grading"
GRADING_DIR_ENV = "RELIQUARY_GRADING_DIR"
AGENT_USER = "65534:65534"
"""The agent's user: the one reliquary-envhub sets in every customer image (`USER 65534:65534`). Named, not left
to the image: Cathedral runs a box as root whatever the image says, and a task tool then refuses to run (its
files would be the agent's to change)."""
GRADER_USER = "65533:65533"
"""The uid a task's own tools run as in the agent's box: not the agent's (the image's 65534), not root."""
MAX_GRADING_FILES = 64
MAX_GRADING_MEMBERS = 1024
MAX_GRADING_BYTES = 32 * 1024 * 1024
MAX_TOOL_ARGUMENT_BYTES = 64 * 1024
_SHA = re.compile(r"[0-9a-f]{64}")


class _Failed(Exception):
    """The runner ran the hook and it failed (the customer's code raised, or it named no such task)."""


def _parse(stdout: str) -> dict:
    """The runner's last line, or EnvInfraError: no line is our runner failing, never the agent."""
    lines = [line for line in stdout.splitlines() if line.strip()]
    if not lines:
        raise EnvInfraError("the in-box runner wrote no result")
    try:
        result = json.loads(lines[-1])
    except ValueError:
        raise EnvInfraError("the in-box runner's result is not JSON") from None
    if not isinstance(result, dict) or not isinstance(result.get("ok"), bool):
        raise EnvInfraError("the in-box runner's result is not one")
    return result


async def _run_hook(runtime: Any, hook: str, key: str, env: dict[str, str]) -> dict:
    done = await runtime.run([*RUNNER, hook, key], dict(env))
    result = _parse(done.stdout)
    if not result["ok"]:
        kind, detail = result.get("kind"), str(result.get("detail", ""))[:500]
        if kind == "load_failed":
            raise EnvInfraError(f"the customer's taskset did not load in the box: {detail}")
        raise _Failed(f"{hook} {kind}: {detail}")
    return result


def _grade(result: dict) -> GradeResult:
    if result.get("result") != "scored":
        raise EnvInfraError("the in-box runner did not score")
    rewards = result.get("rewards")
    facts: dict[str, Any] = {"rewards": {}, "metrics": {}}
    for name, value in (rewards or {}).items() if isinstance(rewards, dict) else ():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            facts["rewards"][str(name)[:200]] = float(value)
    metrics = result.get("metrics")
    for name, value in (metrics or {}).items() if isinstance(metrics, dict) else ():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            facts["metrics"][str(name)[:200]] = float(value)
    if not isinstance(rewards, dict) or not rewards or any(v is None for v in rewards.values()):
        return GradeResult(0.0, {**facts, "grading_failed": "no reward, or a reward function did not run"})
    total = result.get("reward")
    if isinstance(total, bool) or not isinstance(total, (int, float)) or not 0.0 <= total <= 1.0:
        return GradeResult(0.0, {**facts, "reward_out_of_range": str(result.get("reward_repr"))[:200]})
    return GradeResult(float(total), facts)


def grading_tar(bundle: bytes) -> bytes:
    """A version's grading files (the gzip tar qualification froze) rebuilt as a plain tar: regular files and
    directories under normal relative paths, every parent listed, owners and times dropped, modes 0644/0755.
    Nothing else of it reaches a box (TaskDeclarationError)."""
    files: dict[str, bytes] = {}
    total = members = 0
    try:
        with tarfile.open(fileobj=io.BytesIO(bundle), mode="r:gz") as source:
            for info in source:
                members += 1
                if members > MAX_GRADING_MEMBERS:
                    raise TaskDeclarationError(f"the grading files have over {MAX_GRADING_MEMBERS} entries")
                parts = info.name.split("/")
                if (info.name.startswith("/") or any(p in ("", ".", "..") for p in parts)
                        or any(ord(c) < 32 for c in info.name) or len(info.name) > 255):
                    raise TaskDeclarationError(f"a grading file has an unsafe path: {info.name[:200]!r}")
                if info.isdir():
                    continue
                if not info.isfile():
                    raise TaskDeclarationError(f"a grading file is not a regular file: {info.name!r}")
                total += info.size
                if len(files) >= MAX_GRADING_FILES or total > MAX_GRADING_BYTES or info.name in files:
                    raise TaskDeclarationError("the grading files are over their bounds, or repeat a path")
                files[info.name] = source.extractfile(info).read()
    except (tarfile.TarError, OSError, EOFError) as exc:
        raise TaskDeclarationError(f"the grading files do not read: {exc}") from None
    dirs = sorted({"/".join(name.split("/")[:i]) for name in files for i in range(1, name.count("/") + 1)})
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for name in dirs:
            info = tarfile.TarInfo(name)
            info.type, info.mode = tarfile.DIRTYPE, 0o755
            tar.addfile(info)
        for name in sorted(files):
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(files[name]), 0o644
            tar.addfile(info, io.BytesIO(files[name]))
    return out.getvalue()


def _tool_command(key: str) -> Any:
    def command(name: str, arguments: Any) -> list[str]:
        """The runner's `tool` command for one call; ValueError when its arguments cannot go on a command line."""
        raw = json.dumps(arguments, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        encoded = base64.b64encode(raw.encode("utf-8")).decode("ascii")
        if len(encoded) > MAX_TOOL_ARGUMENT_BYTES:
            raise ValueError(f"the arguments are over {MAX_TOOL_ARGUMENT_BYTES * 3 // 4} bytes")
        return [*RUNNER, "tool", key, name, encoded]

    return command


def _data(declared: dict) -> Any:
    """The declaration's TaskData fields as the bridge's rules read them (`declaration`)."""
    from verifiers.v1.task import TaskResources, TaskTimeout
    from verifiers.v1.utils.artifacts import Artifact

    def strict(model, value):
        if not isinstance(value, dict) or set(value) - set(model.model_fields):
            raise ValueError(f"{model.__name__} takes only {sorted(model.model_fields)}")
        return model(**value)

    artifacts = declared.get("artifacts") or []
    if not isinstance(artifacts, list):
        raise ValueError("artifacts is a list")
    workdir = declared.get("workdir")
    if workdir is not None and not isinstance(workdir, str):
        raise ValueError("the workdir is a string")
    return SimpleNamespace(workdir=workdir, resources=strict(TaskResources, declared["resources"]),
                           timeout=strict(TaskTimeout, declared["timeout"]),
                           artifacts=[strict(Artifact, a) for a in artifacts])


def task_from_declaration(declared: dict, *, image: str, defaults: BridgeDefaults = BridgeDefaults(),
                          tools: tuple[str, ...] = DEFAULT_TOOLS, grading: bytes | None = None) -> SandboxTask:
    """The SandboxTask serving one frozen declaration in `image` (TaskDeclarationError when it cannot be);
    `grading`: its version's grading files (`CustomerVersions.grading`), None when it has none."""
    if not isinstance(declared, dict) or not isinstance(declared.get("key"), str):
        raise TaskDeclarationError("a declaration names its task key")
    if not _SHA.fullmatch(str(declared.get("content_sha256"))):
        raise TaskDeclarationError("a declaration carries its content_sha256")
    env = declared.get("runtime_env") or {}
    if not isinstance(env, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in env.items()):
        raise TaskDeclarationError("the runtime env is a mapping of strings")
    try:
        data = _data(declared)
    except (KeyError, TypeError, ValueError) as exc:
        raise TaskDeclarationError(f"the declaration's task data does not read: {exc}") from None
    key = declared["key"]
    own_tools = declared.get("tools") or []
    if not isinstance(own_tools, list):
        raise TaskDeclarationError("a declaration's tools are a list")
    staged = grading_tar(grading) if grading is not None else None
    hook_env = {**env, GRADING_DIR_ENV: GRADING_DIR} if staged is not None else dict(env)
    workdir = data.workdir or defaults.workdir
    if not workdir.startswith("/"):
        raise TaskDeclarationError(f"the workdir {workdir!r} is not absolute")
    roots = artifact_roots(SimpleNamespace(data=data), workdir)
    limits = task_limits(data, defaults)
    scoring_s = grading_timeout_s(data, defaults)
    setup_s = prepare_timeout_s(data, defaults)
    max_state_bytes = defaults.max_artifact_bytes + 64 * 1024 + 64

    async def prepare(runtime: Any) -> str:
        await runtime.prepare_setup()
        if staged is not None and own_tools:  # only the task's tools reach them here, as GRADER_USER
            await runtime.stage_files(staged, GRADING_DIR, owner=GRADER_USER)
        try:
            await _run_hook(runtime, "setup", key, hook_env if own_tools else env)
        except _Failed as exc:
            raise EnvInfraError(f"the task's setup failed: {exc}") from None
        await runtime.prepare_execution([])
        return json.dumps({"customer": declared["content_sha256"]}, sort_keys=True, separators=(",", ":"))

    async def extract(runtime: Any) -> bytes:
        broken = None
        try:
            await _run_hook(runtime, "finalize", key, hook_env if own_tools else env)
        except EnvInfraError as exc:
            broken = str(exc)
        finally:
            await runtime.stop_processes()  # nothing finalize or the agent started rewrites the artifacts
        if broken is not None:
            # The agent acted in this box: a runner it broke is its outcome (graded 0), never a void. Raised
            # outside the except block, so no EnvInfraError is in its chain.
            raise _Failed(f"finalize: {broken}")
        present, missing = [], []
        for root in roots:
            if await runtime.exists(root.path):
                present.append(root.path)
            elif root.required:
                missing.append(root.path)
        archive = await runtime.archive(present, defaults.max_artifact_bytes) if present else b""
        return encode_state(present, missing, archive)

    async def grade(runtime: Any, state: bytes) -> GradeResult:
        present, missing, archive = decode_state(state, roots)
        if missing:
            return GradeResult(0.0, {"missing_artifacts": missing})
        if staged is not None:
            await runtime.stage_files(staged, GRADING_DIR, owner=None)
        try:
            await _run_hook(runtime, "grading_setup", key, hook_env)
        except _Failed as exc:  # nothing of the agent is in the box yet: ours
            raise EnvInfraError(f"preparing the grading box failed: {exc}") from None
        for argv in clearing_commands([r.path for r in roots if r.path not in present], workdir):
            cleared = await runtime.run(argv, {})
            if cleared.exit_code:
                raise EnvInfraError(f"the absent artifacts could not be cleared: {argv}")
        if present:
            await runtime.restore_archive(archive, present, contained_links=True)
        await runtime.prepare_execution([])
        try:
            result = await _run_hook(runtime, "score", key, hook_env)
        except _Failed as exc:
            return GradeResult(0.0, {"grading_failed": str(exc)[:500]})
        except EnvInfraError as exc:
            # The agent's state is in the box: a runner that cannot answer now is graded, never voided.
            return GradeResult(0.0, {"grading_failed": str(exc)[:500]})
        finally:
            try:
                await runtime.stop_processes()
            except Exception:
                pass
        return _grade(result)

    return SandboxTask(image=image, workdir=workdir, tools=tuple(tools), prepare=prepare, extract=extract,
                       grade=grade, env=dict(env), user=AGENT_USER, max_state_bytes=max_state_bytes,
                       prepare_timeout_s=setup_s,
                       grading_timeout_s=scoring_s, limits=limits,
                       content_sha256=hashlib.sha256(f"{image}|{declared['content_sha256']}".encode()).hexdigest(),
                       **({"tool_command": _tool_command(key), "tool_user": GRADER_USER,
                           "tool_env": hook_env} if own_tools else {}))


_VERSIONS: CustomerVersions | None = None


def _versions() -> CustomerVersions:
    global _VERSIONS
    root = os.environ.get("RELIQUARY_SANDBOX_EPISODE_CUSTOMER_DIR")
    if not root:
        raise TaskDeclarationError("RELIQUARY_SANDBOX_EPISODE_CUSTOMER_DIR is not set: this machine "
                                   "serves no customer version")
    if _VERSIONS is None or str(_VERSIONS.root) != root:
        _VERSIONS = CustomerVersions(root)
    return _VERSIONS


def approved_images() -> list[str]:
    """The customer images this machine approves (none without RELIQUARY_SANDBOX_EPISODE_CUSTOMER_DIR)."""
    from reliquary_sandbox.customer_versions import approved_images as listed

    return listed(os.environ.get("RELIQUARY_SANDBOX_EPISODE_CUSTOMER_DIR"))


def sandbox_task(split: str, index: int) -> SandboxTask:
    """The `episode_envs` factory: task `index` of the customer version named by `split`."""
    try:
        image, tasks = _versions().load(split)
        control_tools = _versions().control_tools(split)
        grading = _versions().grading(split)
    except CustomerVersionError as exc:
        raise TaskDeclarationError(str(exc)) from None
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(tasks):
        raise TaskDeclarationError(f"customer version {split} serves no task {index}")
    if image is None and tasks[index].get("format") == "openenv":  # an env server, played over its /ws
        from .customer_openenv import task_from_openenv

        task = task_from_openenv(tasks[index])
    elif image is None:  # a Harbor version: each task names its image and grades with its own tests
        from .customer_harbor import task_from_harbor

        task = task_from_harbor(tasks[index])
    else:
        task = task_from_declaration(tasks[index], image=image, grading=grading)
    if control_tools is not None:
        task = dataclasses.replace(task, control_tools=control_tools)
    return _with_env_spec(task, tasks[index], f"{split}[{index}]")


def _with_env_spec(task: SandboxTask, declared: dict, where: str) -> SandboxTask:
    """`task` with the env spec a reliquary-tools/3 session signs, without the task's control tools; unchanged
    when it has none (never raises: the client's build bounds and catches its customer input)."""
    from reliquary_sandbox.env_spec_build import build_env_spec_explained

    built, reason = build_env_spec_explained(declared, tools=task.tools, control_tools=task.control_tools)
    if built is None:
        _log.warning("customer task %s has no env spec (reliquary-tools/3 refused): %s", where, reason)
        return task
    env_spec, routes = built
    return dataclasses.replace(task, env_spec=env_spec, function_routes=routes)
