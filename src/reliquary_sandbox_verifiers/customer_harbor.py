"""A Harbor task of a customer version (record `format: "harbor"`), served from its frozen declaration.

A Harbor task is files, not code: its `task.toml`, its instruction, its environment (an image, here mirrored or
built into our registry and pinned per task) and its `tests/` (a `test.sh` that writes
`/logs/verifier/reward.json` or `reward.txt`). Qualification freezes each task as a declaration (Catalyst
`reliquary.customer_env.harbor`) that carries its `tests/` as a gzipped tar. The hooks follow verifiers' Harbor
taskset (`verifiers.v1.tasksets.harbor.HarborTask`), with the bridge's separation of the agent's box from a
pristine grading box:

* prepare (agent's box): nothing to run; record 0 signs the declaration's `content_sha256`;
* extract (agent's box): the task's collect commands, every process stopped, then the declared artifact roots
  with the sandbox's `archive` (the bridge's state encoding); a collect command that fails grades 0
  `extract_failed`;
* grade (a pristine box of the task's image): `/tests` staged from the declaration and the reward files removed
  before anything of the agent is in the box (a failure there is ours), the absent roots cleared and the present
  ones restored (`contained_links`), `bash /tests/test.sh` with the verifier's literal environment, every process
  stopped, then the reward: `reward.json` (a number, `{"reward": x}`, or several rewards summed as verifiers
  does), else `reward.txt`, else 0. A reward outside [0, 1] grades 0 `reward_out_of_range`.

No code of the version runs outside its boxes, and none of ours runs in them but the image's own `sh`, `tar` and
`bash`. A root may not cover `/tests` or `/logs/verifier`: the agent's state never reaches the files grading reads.
"""

from __future__ import annotations

import base64
import binascii
import json
import math
import posixpath
from types import SimpleNamespace
from typing import Any

from reliquary_sandbox.episode_task import EnvInfraError, GradeResult, SandboxTask, TaskNetwork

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

__all__ = ["MAX_TESTS_BYTES", "REWARD_JSON", "REWARD_TXT", "task_from_harbor"]

REWARD_JSON = "/logs/verifier/reward.json"
REWARD_TXT = "/logs/verifier/reward.txt"
MAX_TESTS_BYTES = 16 * 1024 * 1024
MAX_REWARD_BYTES = 64 * 1024
STAGE_TESTS = ("rm -rf /tests && rm -f /logs/verifier/reward.json /logs/verifier/reward.txt && "
               "mkdir -p /logs/verifier /tests && tar -xzf /tmp/reliquary-tests.tgz -C /tests && "
               "rm -f /tmp/reliquary-tests.tgz")
_RESERVED = ("/tests", "/logs/verifier")


class _CollectFailed(Exception):
    """A collect command failed in the agent's box: graded 0 `extract_failed`."""


def _literal_env(value: Any, field: str) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in value.items()):
        raise TaskDeclarationError(f"{field} is a mapping of strings")
    if any("${" in v for v in value.values()):
        raise TaskDeclarationError(f"{field} holds a template: only literal values are served")
    return dict(value)


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def reward_of(json_body: bytes | None, txt_body: bytes | None) -> GradeResult:
    """The grade from Harbor's reward files, as verifiers' HarborTask reads them."""
    if json_body is not None:
        try:
            value = json.loads(json_body)
        except ValueError:
            value = None
        facts: dict[str, Any] = {}
        total = None
        if _number(value) is not None:
            total = _number(value)
        elif isinstance(value, dict) and value:
            numbers = {str(k)[:200]: _number(v) for k, v in value.items()}
            if all(v is not None for v in numbers.values()):
                if "reward" in numbers:
                    total = numbers["reward"]
                    facts["metrics"] = {k: v for k, v in numbers.items() if k != "reward"}
                else:
                    total = sum(numbers.values())
                    facts["rewards"] = numbers
        if total is not None:
            if not 0.0 <= total <= 1.0:
                return GradeResult(0.0, {**facts, "reward_out_of_range": repr(total)[:200]})
            return GradeResult(total, facts)
    if txt_body is not None:
        try:
            total = float(txt_body.decode().strip() or 0)
        except (UnicodeDecodeError, ValueError):
            return GradeResult(0.0, {"reward_unreadable": True})
        if not math.isfinite(total) or not 0.0 <= total <= 1.0:
            return GradeResult(0.0, {"reward_out_of_range": repr(total)[:200]})
        return GradeResult(total, {})
    return GradeResult(0.0, {"no_reward": True})


def _data(declared: dict) -> Any:
    from verifiers.v1.task import TaskResources, TaskTimeout
    from verifiers.v1.utils.artifacts import Artifact

    def strict(model, value):
        if not isinstance(value, dict) or set(value) - set(model.model_fields):
            raise ValueError(f"{model.__name__} takes only {sorted(model.model_fields)}")
        return model(**value)

    artifacts = declared.get("artifacts") or []
    workdir = declared.get("workdir")
    if not isinstance(artifacts, list) or (workdir is not None and not isinstance(workdir, str)):
        raise ValueError("artifacts is a list and the workdir a string")
    return SimpleNamespace(workdir=workdir, resources=strict(TaskResources, declared["resources"]),
                           timeout=strict(TaskTimeout, declared["timeout"]),
                           artifacts=[strict(Artifact, a) for a in artifacts])


def _network(value: Any) -> TaskNetwork | None:
    """The declaration's network plan (Catalyst `harbor.task_network`): None offline, else the egress profile and
    the phases it is online in. A gateway that does not offer the profile for the env refuses the task."""
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != {"profile", "agent", "grading"}:
        raise TaskDeclarationError("network is {profile, agent, grading}")
    try:
        return TaskNetwork(profile=value["profile"], agent=value["agent"], grading=value["grading"])
    except ValueError as exc:
        raise TaskDeclarationError(f"network: {exc}") from None


def _overlaps(root: str, reserved: str) -> bool:
    root, reserved = posixpath.normpath(root), posixpath.normpath(reserved)
    return root == reserved or root == "/" or reserved.startswith(root.rstrip("/") + "/") \
        or root.startswith(reserved + "/")


def task_from_harbor(declared: dict, *, defaults: BridgeDefaults = BridgeDefaults(),
                     tools: tuple[str, ...] = DEFAULT_TOOLS) -> SandboxTask:
    """The SandboxTask serving one frozen Harbor declaration (TaskDeclarationError when it cannot be)."""
    from reliquary_sandbox.customer_versions import CustomerVersionError, CustomerVersions

    if not isinstance(declared, dict) or declared.get("format") != "harbor":
        raise TaskDeclarationError("not a Harbor declaration")
    try:
        image = CustomerVersions.task_image(declared)
    except CustomerVersionError as exc:
        raise TaskDeclarationError(str(exc)) from None
    content = declared.get("content_sha256")
    if not isinstance(content, str) or len(content) != 64:
        raise TaskDeclarationError("a declaration carries its content_sha256")
    try:
        tests = base64.b64decode(declared.get("tests_tgz_b64") or "", validate=True)
    except (binascii.Error, ValueError):
        raise TaskDeclarationError("tests_tgz_b64 is not base64") from None
    if not tests or len(tests) > MAX_TESTS_BYTES or tests[:2] != b"\x1f\x8b":
        raise TaskDeclarationError(f"the task's tests are a gzipped tar of at most {MAX_TESTS_BYTES} bytes")
    env = _literal_env(declared.get("env"), "env")
    verifier_env = _literal_env(declared.get("verifier_env"), "verifier_env")
    collect = declared.get("collect") or []
    network = _network(declared.get("network"))
    if not isinstance(collect, list) or not all(isinstance(c, str) and c for c in collect):
        raise TaskDeclarationError("collect is a list of shell commands")
    try:
        data = _data(declared)
    except (KeyError, TypeError, ValueError) as exc:
        raise TaskDeclarationError(f"the declaration's task data does not read: {exc}") from None
    workdir = data.workdir or defaults.workdir
    if not workdir.startswith("/"):
        raise TaskDeclarationError(f"the workdir {workdir!r} is not absolute")
    roots = artifact_roots(SimpleNamespace(data=data), workdir)
    if any(_overlaps(root.path, reserved) for root in roots for reserved in _RESERVED):
        raise TaskDeclarationError("an artifact root covers /tests or /logs/verifier, which grading reads")
    limits = task_limits(data, defaults)
    scoring_s = grading_timeout_s(data, defaults)
    setup_s = prepare_timeout_s(data, defaults)
    max_state_bytes = defaults.max_artifact_bytes + 64 * 1024 + 64

    async def prepare(runtime: Any) -> str:
        await runtime.prepare_setup()
        await runtime.prepare_execution([])
        return json.dumps({"harbor": content}, sort_keys=True, separators=(",", ":"))

    async def extract(runtime: Any) -> bytes:
        failed = None
        try:
            for command in collect:
                done = await runtime.run(["sh", "-c", command], {})
                if done.exit_code:
                    failed = f"collect command failed (exit {done.exit_code}): {command[:200]}"
                    break
        finally:
            await runtime.stop_processes()
        if failed is not None:
            raise _CollectFailed(failed)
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
        # Ours, before anything of the agent is in the box: the tests and no reward file.
        await runtime.write("/tmp/reliquary-tests.tgz", tests)
        staged = await runtime.run(["sh", "-c", STAGE_TESTS], {})
        if staged.exit_code:
            raise EnvInfraError(f"staging the task's tests failed (exit {staged.exit_code})")
        for argv in clearing_commands([r.path for r in roots if r.path not in present], workdir):
            cleared = await runtime.run(argv, {})
            if cleared.exit_code:
                raise EnvInfraError(f"the absent artifacts could not be cleared: {argv}")
        if present:
            await runtime.restore_archive(archive, present, contained_links=True)
        await runtime.prepare_execution([])
        try:
            await runtime.run(["bash", "/tests/test.sh"], dict(verifier_env))
        finally:
            await runtime.stop_processes()  # nothing test.sh started rewrites the reward

        async def read(path: str) -> bytes | None:
            try:
                return await runtime.read(path, MAX_REWARD_BYTES)
            except (FileNotFoundError, OSError):
                return None

        return reward_of(await read(REWARD_JSON), await read(REWARD_TXT))

    return SandboxTask(image=image, workdir=workdir, tools=tuple(tools), prepare=prepare, extract=extract,
                       grade=grade, env=env, max_state_bytes=max_state_bytes, prepare_timeout_s=setup_s,
                       grading_timeout_s=scoring_s, limits=limits, content_sha256=content, network=network)
