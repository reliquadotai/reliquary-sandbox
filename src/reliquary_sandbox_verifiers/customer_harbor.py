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

A `shared` task (`verifier_mode`, Harbor's `[verifier].environment_mode`: its tests read the agent's box as it was
left) carries the agent's whole filesystem instead, as reliquary-environments' Terminal-Bench task does:

* prepare marks the time the agent's work starts (`SHARED_MARK`);
* extract, after the collect commands and every process stopped, tars every file, link and directory whose inode
  changed since the mark (`find -cnewer`: ctime, which a restored mtime cannot hide) and lists every path (so
  deletions travel too), both under `/logs/artifacts`, the only root then;
* grade lists the pristine box's paths before the state arrives, deletes what the agent deleted, unpacks its
  files over `/`, then stages the tests again and removes the reward files, so nothing the state carried is read
  as a verdict. A process the agent left running does not travel: such a task fails qualification.

Trust there is Harbor's same-box grading: the agent's files land as root over the whole filesystem.

A task's health check (`healthcheck`, Harbor's `[environment.healthcheck]`) runs in the agent's box before the agent
starts, as Harbor runs it: the command, under `timeout`, until it exits 0; failures in its start period do not
count, `retries` consecutive ones fail the open (Harbor's HealthcheckError). Datasets use it as the task's setup (a
data download, a one-time install), so a shared task marks the agent's start before it: what it leaves travels.

A separate task whose verifier is an image of its own (`verifier_image`, Harbor's `[verifier].environment` or
`tests/Dockerfile`) grades in a box of that image (`SandboxTask.grading_image`), at `verifier_workdir` when
declared; the agent's image never runs there.

No code of the version runs outside its boxes, and none of ours runs in them but shell commands of the image's
own tools (`sh`, `bash`, `tar`, and for a shared task `find`, `sort`, `comm`, `gzip`, `xargs`). A root may not cover `/tests` or `/logs/verifier`: the agent's state never reaches the files grading reads.
"""

from __future__ import annotations

import base64
import binascii
import json
import math
import posixpath
import re
from types import SimpleNamespace
from typing import Any

from verifiers.v1.utils.artifacts import ARTIFACTS_DIR

from reliquary_sandbox.episode_task import EnvInfraError, GradeResult, SandboxTask, TaskNetwork

from .bridge import clearing_commands, decode_state, encode_state
from .declaration import (
    DEFAULT_TOOLS,
    ArtifactRoot,
    BridgeDefaults,
    TaskDeclarationError,
    artifact_roots,
    grading_timeout_s,
    prepare_timeout_s,
    task_limits,
)

__all__ = ["MAX_TESTS_BYTES", "RESTAGE_TESTS", "REWARD_JSON", "REWARD_TXT", "STAGE_TESTS", "task_from_harbor"]

REWARD_JSON = "/logs/verifier/reward.json"
REWARD_TXT = "/logs/verifier/reward.txt"
MAX_TESTS_BYTES = 16 * 1024 * 1024
MAX_REWARD_BYTES = 64 * 1024
STAGE_TESTS = ("rm -f /logs/verifier/reward.json /logs/verifier/reward.txt && "
               "mkdir -p /logs/verifier /tests && tar -xzf /tmp/reliquary-tests.tgz -C /tests && "
               "rm -f /tmp/reliquary-tests.tgz")
"""The tests over the pristine box's own ``/tests``, as Harbor uploads them: a verifier image may bake data there
(Terminal-Bench Science's verifiers download their inputs into ``/tests/assets`` at build)."""
RESTAGE_TESTS = "rm -rf /tests && " + STAGE_TESTS
"""After a shared task's state is applied: ``/tests`` from the declaration alone, whatever the state carried."""
_RESERVED = ("/tests", "/logs/verifier")

SHARED_DIR = "/var/lib/reliquary-harbor"
SHARED_MARK = f"{SHARED_DIR}/work-start"
SHARED_GRADE_DIR = "/var/lib/reliquary-harbor-grade"
SHARED_STATE = "/logs/artifacts/harbor-state.tar.gz"
SHARED_PATHS = "/logs/artifacts/harbor-paths.gz"
SHARED_MAX_STATE_BYTES = 512 * 1024**2
"""The captured files, compressed (a toolchain the agent installs can be a few hundred MB)."""
_PRUNED = ("./proc", "./sys", "./dev", "./run", "./logs", "./tests", "." + SHARED_DIR, "." + SHARED_GRADE_DIR)
_WALK = ("walk() { cd / && find . -mindepth 1 \\( " + " -o ".join(f"-path {p}" for p in _PRUNED)
         + ' -o -path "./${work#/}" \\) -prune -o \\( -type f -o -type l -o -type d \\) "$@" -print0; }\n')
"""Every regular file, link and directory below `/`, less the pseudo filesystems, Harbor's `/logs` and `/tests`
and our marks. Sockets, FIFOs and devices never travel."""
SHARED_MARK_SCRIPT = f"mkdir -p -- {SHARED_DIR} && rm -f -- {SHARED_MARK} && : > {SHARED_MARK}"
SHARED_CAPTURE_SCRIPT = "set -u\nmax=$1\n" + _WALK + f"""for d in /logs /logs/artifacts; do
  if [ -L "$d" ] || {{ [ -e "$d" ] && [ ! -d "$d" ]; }}; then rm -f -- "$d" || exit 90; fi
  mkdir -p -- "$d" || exit 90
done
rm -rf -- {SHARED_STATE} {SHARED_PATHS} || exit 90
[ -f {SHARED_MARK} ] && [ ! -L {SHARED_MARK} ] || exit 3
work=$(mktemp -d /tmp/reliquary-harbor.XXXXXX) || exit 4
export LC_ALL=C
walk > "$work/all" 2>/dev/null
[ -s "$work/all" ] || exit 5
walk -cnewer {SHARED_MARK} > "$work/changed" 2>/dev/null
tar --null --no-recursion -C / -czf "$work/state" -T "$work/changed" 2> "$work/tar.err"
[ $? -le 1 ] || {{ tail -c 300 "$work/tar.err" >&2; exit 6; }}
[ "$(wc -c < "$work/state")" -le "$max" ] || exit 7
gzip -c < "$work/all" > "$work/paths" || exit 8
mv -f -- "$work/state" {SHARED_STATE} && mv -f -- "$work/paths" {SHARED_PATHS} || exit 90
cd / && rm -rf -- "$work"
"""
"""Exit 90: a path the agent planted could not be cleared; 3-8: no state. Either grades 0 `extract_failed`."""
SHARED_PRISTINE_SCRIPT = "set -u\nwork=\"\"\n" + _WALK + f"""rm -rf -- {SHARED_GRADE_DIR} && mkdir -p -- {SHARED_GRADE_DIR} || exit 4
export LC_ALL=C
walk 2>/dev/null | sort -z > {SHARED_GRADE_DIR}/pristine
[ -s {SHARED_GRADE_DIR}/pristine ] || exit 5
"""
SHARED_APPLY_SCRIPT = f"""set -u
export LC_ALL=C
cd /
[ -f {SHARED_STATE} ] && [ ! -L {SHARED_STATE} ] && [ -f {SHARED_PATHS} ] && [ ! -L {SHARED_PATHS} ] || exit 10
gzip -dc {SHARED_PATHS} | sort -z > {SHARED_GRADE_DIR}/agent || exit 11
comm -z -23 {SHARED_GRADE_DIR}/pristine {SHARED_GRADE_DIR}/agent > {SHARED_GRADE_DIR}/deleted || exit 12
xargs -0 -r rm -rf -- < {SHARED_GRADE_DIR}/deleted
tar -xzpf {SHARED_STATE} -C / --same-owner 2> {SHARED_GRADE_DIR}/untar.err
[ $? -le 1 ] || {{ tail -c 300 {SHARED_GRADE_DIR}/untar.err >&2; exit 13; }}
rm -rf -- {SHARED_STATE} {SHARED_PATHS} {SHARED_GRADE_DIR}
"""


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


def _healthcheck(value: Any) -> dict | None:
    """The declaration's health check (Catalyst `harbor.read_task`), its numbers checked; None without one."""
    if value is None:
        return None
    keys = {"command", "interval_sec", "timeout_sec", "start_period_sec", "start_interval_sec", "retries"}
    if not isinstance(value, dict) or set(value) != keys or not isinstance(value["command"], str) \
            or not value["command"].strip():
        raise TaskDeclarationError(f"healthcheck is {sorted(keys)}")
    numbers = {k: value[k] for k in keys - {"command"}}
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 3600 for v in numbers.values()) \
            or not 0 <= value["retries"] <= 1000 or value["timeout_sec"] < 1:
        raise TaskDeclarationError("healthcheck numbers are out of range")
    return dict(value)


async def _run_healthcheck(runtime: Any, check: dict, clock=None, sleep=None) -> None:
    """Harbor's `run_healthcheck`: the command until it exits 0; `retries` consecutive failures after the start
    period raise (the open fails, as Harbor's trial does)."""
    import asyncio
    import time

    clock, sleep = clock or time.monotonic, sleep or asyncio.sleep
    start_period_end = clock() + float(check["start_period_sec"])
    failures = 0
    command = ["timeout", str(max(1, int(check["timeout_sec"]))), "sh", "-c", check["command"]]
    while True:
        in_start_period = clock() < start_period_end
        done = await runtime.run(command, {})
        if done.exit_code == 0:
            return
        if in_start_period:
            await sleep(float(check["start_interval_sec"]))
            continue
        failures += 1
        if failures >= int(check["retries"]):
            raise EnvInfraError(f"health check failed {failures} times in a row (exit {done.exit_code})")
        await sleep(float(check["interval_sec"]))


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


JUDGE_KEY_PLACEHOLDER = "via-reliquary-judge"
"""What a judged task's key variable holds in its grading box: the egress proxy adds our key itself."""


def judge_name(host: str) -> str:
    """The internal name a grading box calls an LLM API host by, through the egress proxy's judge."""
    return "judge-" + re.sub(r"[^a-z0-9]+", "-", host.lower()).strip("-") + ".internal"


def judged_env(env: dict[str, str], judge: Any) -> dict[str, str]:
    """A judged task's grading environment: its judge URL variable pointing at the proxy's judge (same path, plain
    HTTP through HTTP_PROXY), its key variable a placeholder. TaskDeclarationError on a malformed ``judge``."""
    if not isinstance(judge, dict) or set(judge) != {"url_env", "key_env"}:
        raise TaskDeclarationError("judge is {url_env, key_env}")
    url_env, key_env = judge["url_env"], judge["key_env"]
    url = env.get(url_env)
    if not isinstance(key_env, str) or not key_env or not isinstance(url, str) or not url.startswith("https://"):
        raise TaskDeclarationError("judge.url_env names an https URL of the task's verifier_env")
    rest = url[len("https://"):]
    host, _, path = rest.partition("/")
    return {**env, url_env: f"http://{judge_name(host)}/{path}", key_env: JUDGE_KEY_PLACEHOLDER}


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
    if declared.get("judge") is not None:  # graded by an LLM judge: called through the egress proxy, our key
        verifier_env = judged_env(verifier_env, declared["judge"])
    collect = declared.get("collect") or []
    network = _network(declared.get("network"))
    healthcheck = _healthcheck(declared.get("healthcheck"))
    shared = declared.get("verifier_mode", "separate")
    if shared not in ("separate", "shared"):
        raise TaskDeclarationError("verifier_mode is separate or shared")
    shared = shared == "shared"
    verifier_image = None
    if declared.get("verifier_image") is not None:
        if shared:
            raise TaskDeclarationError("a shared task grades in the agent's own image")
        try:
            verifier_image = CustomerVersions.task_image(declared, "verifier_image")
        except CustomerVersionError as exc:
            raise TaskDeclarationError(str(exc)) from None
    verifier_workdir = declared.get("verifier_workdir")
    if verifier_workdir is not None and (verifier_image is None or not isinstance(verifier_workdir, str)
                                         or not verifier_workdir.startswith("/")):
        raise TaskDeclarationError("verifier_workdir is an absolute path of a verifier image")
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
    if shared:
        roots = (ArtifactRoot(ARTIFACTS_DIR, True),)
    if any(_overlaps(root.path, reserved) for root in roots for reserved in _RESERVED):
        raise TaskDeclarationError("an artifact root covers /tests or /logs/verifier, which grading reads")
    limits = task_limits(data, defaults)
    scoring_s = grading_timeout_s(data, defaults)
    setup_s = prepare_timeout_s(data, defaults)
    # A shared task's whole filesystem, or a separate task's collected artifacts (a built firmware, a model):
    # the same cap for both.
    max_artifact_bytes = SHARED_MAX_STATE_BYTES + 32 * 1024**2
    max_state_bytes = max_artifact_bytes + 64 * 1024 + 64

    async def prepare(runtime: Any) -> str:
        await runtime.prepare_setup()
        await runtime.prepare_execution([])
        if shared:
            marked = await runtime.run(["sh", "-c", SHARED_MARK_SCRIPT], {})
            if marked.exit_code:
                raise EnvInfraError(f"marking the agent's start failed (exit {marked.exit_code})")
        if healthcheck is not None:
            await _run_healthcheck(runtime, healthcheck)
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
        if failed is None and shared:
            captured = await runtime.run(["sh", "-c", SHARED_CAPTURE_SCRIPT, "harbor-capture",
                                          str(SHARED_MAX_STATE_BYTES)], {})
            if captured.exit_code:
                failed = f"capturing the agent's files failed (exit {captured.exit_code})"
        if failed is not None:
            raise _CollectFailed(failed)
        present, missing = [], []
        for root in roots:
            if await runtime.exists(root.path):
                present.append(root.path)
            elif root.required:
                missing.append(root.path)
        archive = await runtime.archive(present, max_artifact_bytes) if present else b""
        return encode_state(present, missing, archive)

    async def grade(runtime: Any, state: bytes) -> GradeResult:
        present, missing, archive = decode_state(state, roots)
        if missing:
            return GradeResult(0.0, {"missing_artifacts": missing})
        if shared:
            listed = await runtime.run(["sh", "-c", SHARED_PRISTINE_SCRIPT], {})
            if listed.exit_code:
                raise EnvInfraError(f"listing the grading box failed (exit {listed.exit_code})")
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
        if shared:
            applied = await runtime.run(["sh", "-c", SHARED_APPLY_SCRIPT], {})
            if applied.exit_code:
                return GradeResult(0.0, {"state_unappliable": applied.exit_code})
            await runtime.write("/tmp/reliquary-tests.tgz", tests)
            again = await runtime.run(["sh", "-c", RESTAGE_TESTS], {})  # nothing the state carried is a verdict
            if again.exit_code:
                return GradeResult(0.0, {"tests_unstageable": again.exit_code})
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
                       grading_timeout_s=scoring_s, limits=limits, content_sha256=content, network=network,
                       grading_image=verifier_image, grading_workdir=verifier_workdir)
