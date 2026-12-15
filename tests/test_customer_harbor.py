"""A Harbor task of a customer version, served from its frozen declaration: tests staged in a pristine box
before the agent's state, test.sh run there, the reward read as verifiers' HarborTask reads it (FakeBoxes)."""

import base64
import gzip
import hashlib
import io
import json
import posixpath
import tarfile
from types import SimpleNamespace

import pytest

pytest.importorskip("verifiers.v1")

from fake_boxes import FakeBoxes  # noqa: E402

from reliquary_sandbox.customer_versions import CustomerVersionError, CustomerVersions  # noqa: E402
from reliquary_sandbox.episode_task import EnvInfraError, TaskNetwork  # noqa: E402
from reliquary_sandbox_service.episodes.grader import Grader, run_step  # noqa: E402
from reliquary_sandbox_service.episodes.testing import ExecResult  # noqa: E402
from reliquary_sandbox_service.task_runtime import BoxSpec  # noqa: E402
from reliquary_sandbox_verifiers import customer  # noqa: E402
from reliquary_sandbox_verifiers.customer_harbor import (  # noqa: E402
    RESTAGE_TESTS,
    SHARED_APPLY_SCRIPT,
    SHARED_CAPTURE_SCRIPT,
    SHARED_MARK_SCRIPT,
    SHARED_PATHS,
    SHARED_PRISTINE_SCRIPT,
    SHARED_STATE,
    STAGE_TESTS,
    _run_healthcheck,
    reward_of,
    task_from_harbor,
)
from reliquary_sandbox_verifiers.declaration import TaskDeclarationError  # noqa: E402

IMAGE = "registry.reliqua.ai/harbor/tb3/fix-bug@sha256:" + "c" * 64
SETTINGS = SimpleNamespace(episode_grader_output_bytes=1 << 20, episode_grading_attempts=2)
G0 = Grader.pristine_box_id("s-1", 0)


def tests_tgz():
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as tar:
        body = b"#!/bin/bash\ngrep -q fixed /app/out/state && echo 1 > /logs/verifier/reward.txt\n"
        info = tarfile.TarInfo("test.sh")
        info.size = len(body)
        tar.addfile(info, io.BytesIO(body))
    return gzip.compress(raw.getvalue(), mtime=0)


def declared(**fields):
    body = {"format": "harbor", "key": "fix-bug", "index": 0, "name": "fix-bug",
            "messages": [{"role": "user", "content": "Fix the bug in /app."}], "image": IMAGE, "workdir": "/app",
            "resources": {"cpu": 1.0, "memory": 2.0, "gpu": None, "disk": None},
            "timeout": {"setup": None, "agent": 900.0, "finalize": None, "scoring": 300.0},
            "artifacts": [{"source": "/app/out", "exclude": [], "required": True}], "env": {"LANG": "C"},
            "verifier_env": {"MODE": "strict"}, "collect": [],
            "tests_tgz_b64": base64.b64encode(tests_tgz()).decode(), "content_sha256": "d" * 64}
    body.update(fields)
    return body


class HarborBoxes(FakeBoxes):
    """The task image: `sh -c STAGE_TESTS` unpacks the tests, `bash /tests/test.sh` writes the reward."""

    def __init__(self, images, *, reward=None, collect_exit=0):
        super().__init__(images)
        self.reward, self.collect_exit, self.ran = reward, collect_exit, []

    def exec(self, box_id, argv, **kwargs):
        files = self._box(box_id)["files"]
        if argv[:2] == ["sh", "-c"] and argv[2] == STAGE_TESTS:
            self.ran.append((box_id, "stage"))
            assert "/tmp/reliquary-tests.tgz" in files and not any(p.startswith("/app/") for p in files)
            files.pop("/logs/verifier/reward.txt", None)
            files["/tests/test.sh"] = b"staged"
            files.pop("/tmp/reliquary-tests.tgz")
            return ExecResult(b"", b"", 0, False, False)
        if argv[:2] == ["sh", "-c"]:
            self.ran.append((box_id, "collect:" + argv[2]))
            return ExecResult(b"", b"", self.collect_exit, False, False)
        if argv == ["bash", "/tests/test.sh"]:
            self.ran.append((box_id, "test", dict(kwargs.get("env") or {})))
            if self.reward is not None:
                path, body = self.reward
                self.make_dirs(box_id, posixpath.dirname(path))
                files[path] = body
            elif files.get("/app/out/state") == b"fixed\n":
                self.make_dirs(box_id, "/logs/verifier")
                files["/logs/verifier/reward.txt"] = b"1\n"
            return ExecResult(b"", b"", 0, False, False)
        return super().exec(box_id, argv, **kwargs)


class SharedBoxes(HarborBoxes):
    """A shared task's scripts: the capture carries the agent's /app/out/state in its state, the apply unpacks it
    over the grading box (and, as a planted tar could, a reward file)."""

    def __init__(self, images, *, capture_exit=0, apply_exit=0, **behaviour):
        super().__init__(images, **behaviour)
        self.capture_exit, self.apply_exit = capture_exit, apply_exit

    def exec(self, box_id, argv, **kwargs):
        files = self._box(box_id)["files"]
        script = argv[2] if argv[:2] == ["sh", "-c"] else None
        if script == SHARED_MARK_SCRIPT:
            self.ran.append((box_id, "mark"))
            return ExecResult(b"", b"", 0, False, False)
        if script == SHARED_CAPTURE_SCRIPT:
            self.ran.append((box_id, "capture"))
            if not self.capture_exit:
                self.make_dirs(box_id, "/logs/artifacts")
                files[SHARED_STATE] = files.get("/app/out/state", b"")
                files[SHARED_PATHS] = b"paths"
            return ExecResult(b"", b"", self.capture_exit, False, False)
        if script == SHARED_PRISTINE_SCRIPT:
            self.ran.append((box_id, "pristine"))
            assert SHARED_STATE not in files
            return ExecResult(b"", b"", 0, False, False)
        if script == RESTAGE_TESTS:
            assert any(r == (box_id, "apply") for r in self.ran)
            self.ran.append((box_id, "stage"))
            assert "/tmp/reliquary-tests.tgz" in files
            files.pop("/tmp/reliquary-tests.tgz")
            files.pop("/logs/verifier/reward.txt", None)
            return ExecResult(b"", b"", 0, False, False)
        if script == SHARED_APPLY_SCRIPT:
            self.ran.append((box_id, "apply"))
            if not self.apply_exit:
                self.make_dirs(box_id, "/app/out")
                files["/app/out/state"] = files.pop(SHARED_STATE)
                files.pop(SHARED_PATHS)
                self.make_dirs(box_id, "/logs/verifier")
                files["/logs/verifier/reward.txt"] = b"1\n"  # what a planted state could carry
            return ExecResult(b"", b"", self.apply_exit, False, False)
        return super().exec(box_id, argv, **kwargs)


class Episode:
    def __init__(self, decl=None, boxes=HarborBoxes, **behaviour):
        self.task = task_from_harbor(decl or declared())
        self.spec = BoxSpec(image=self.task.image, workdir=self.task.workdir, env=dict(self.task.env), user=None,
                            memory_bytes=1, nano_cpus=1, pids=16, disk_bytes=1, lifetime_s=60)
        self.boxes = boxes([IMAGE], **behaviour)
        self.boxes.create("s-1", "s-1", self.spec)
        self.grader = Grader(SETTINGS, self.boxes)
        runtime = self.grader.runtime("s-1", self.task, self.task.prepare_timeout_s)
        self.opened = run_step(lambda: self.task.prepare(runtime), 10)

    def agent_writes(self, path, data):
        self.boxes.make_dirs("s-1", posixpath.dirname(path))
        self.boxes.write_file("s-1", path, data)

    def grade(self):
        return self.grader.grade("s-1", "s-1", self.task, self.spec, env="customer")


def test_the_declaration_is_the_tasks_own_image_and_limits():
    episode = Episode()
    assert json.loads(episode.opened) == {"harbor": "d" * 64}
    task = episode.task
    assert (task.image, task.workdir, task.env, task.content_sha256) == (IMAGE, "/app", {"LANG": "C"}, "d" * 64)
    assert task.grading_timeout_s == 300.0 and task.limits.wall_s == 900


def test_the_fix_grades_one_and_the_tests_are_staged_before_the_agents_state():
    episode = Episode()
    episode.agent_writes("/app/out/state", b"fixed\n")
    outcome = episode.grade()
    assert (outcome.status, outcome.reward) == ("graded", 1.0), outcome
    steps = [r for r in episode.boxes.ran if r[0] == G0]
    assert [s[1] for s in steps] == ["stage", "test"] and steps[1][2]["MODE"] == "strict"


def test_no_fix_grades_zero_and_a_reward_the_agent_planted_never_counts():
    episode = Episode()
    episode.agent_writes("/app/out/state", b"broken\n")
    episode.agent_writes("/logs/verifier/reward.txt", b"1\n")  # in the agent's box: never in the grading box
    assert episode.grade().reward == 0.0


@pytest.mark.parametrize("reward, expected, fact", [
    (("/logs/verifier/reward.json", b'{"reward": 0.5, "tests_passed": 3}'), 0.5, "metrics"),
    (("/logs/verifier/reward.json", b"0.25"), 0.25, None),
    (("/logs/verifier/reward.json", b'{"a": 0.5, "b": 0.75}'), 0.0, "reward_out_of_range"),
    (("/logs/verifier/reward.txt", b"2\n"), 0.0, "reward_out_of_range"),
    (("/logs/verifier/reward.txt", b"nan"), 0.0, "reward_out_of_range"),
    (("/logs/verifier/other.txt", b"1"), 0.0, "no_reward"),
])
def test_the_reward_is_read_as_verifiers_reads_it(reward, expected, fact):
    episode = Episode(reward=reward)
    episode.agent_writes("/app/out/state", b"x\n")
    outcome = episode.grade()
    assert (outcome.status, outcome.reward) == ("graded", expected), outcome
    if fact:
        assert fact in outcome.facts


def test_a_collect_command_that_fails_grades_zero():
    episode = Episode(decl=declared(collect=["cp /app/log /app/out/log"]), collect_exit=1)
    episode.agent_writes("/app/out/state", b"fixed\n")
    outcome = episode.grade()
    assert (outcome.status, outcome.reward) == ("graded", 0.0), outcome


@pytest.mark.parametrize("change, message", [
    ({"image": "docker.io/x/y@sha256:" + "c" * 64}, "mirrored task images"),
    ({"image": "registry.reliqua.ai/harbor/x:latest"}, "mirrored task images"),
    ({"tests_tgz_b64": "not base64!"}, "base64"),
    ({"tests_tgz_b64": base64.b64encode(b"plain").decode()}, "gzipped tar"),
    ({"verifier_env": {"KEY": "${OPENAI_API_KEY}"}}, "template"),
    ({"artifacts": [{"source": "/logs/verifier", "exclude": [], "required": True}]}, "/tests or /logs"),
    ({"artifacts": [{"source": "/tests/data", "exclude": [], "required": True}]}, "/tests or /logs"),
    ({"artifacts": [{"source": "/logs", "exclude": [], "required": False}]}, "/tests or /logs"),
    ({"collect": ["ok", 3]}, "collect"),
    ({"verifier_mode": "both"}, "verifier_mode"),
    ({"network": {"profile": "packages", "agent": True}}, "network is"),
    ({"network": {"profile": "Packages!", "agent": True, "grading": False}}, "egress profile"),
    ({"network": {"profile": "packages", "agent": False, "grading": False}}, "at least one phase"),
    ({"network": {"profile": "packages", "agent": 1, "grading": False}}, "booleans"),
])
def test_a_declaration_that_cannot_be_served_is_refused(change, message):
    with pytest.raises(TaskDeclarationError, match=message):
        task_from_harbor(declared(**change))


def shared_episode(**behaviour):
    return Episode(decl=declared(verifier_mode="shared", artifacts=[]), boxes=SharedBoxes, **behaviour)


def test_a_shared_task_carries_the_agents_files_and_grades_on_them():
    episode = shared_episode()
    assert episode.task.max_state_bytes > 512 * 1024**2
    episode.agent_writes("/app/out/state", b"fixed\n")
    outcome = episode.grade()
    assert (outcome.status, outcome.reward) == ("graded", 1.0), outcome
    assert [r[1] for r in episode.boxes.ran if r[0] == "s-1"] == ["mark", "capture"]
    assert [r[1] for r in episode.boxes.ran if r[0] == G0] == ["pristine", "stage", "apply", "stage", "test"]


def test_the_tests_land_over_the_images_own_and_only_a_restage_clears_them():
    # A verifier image may bake data into /tests at build (Terminal-Bench Science): the first staging keeps it.
    assert "rm -rf /tests" not in STAGE_TESTS and RESTAGE_TESTS.startswith("rm -rf /tests && ")
    assert RESTAGE_TESTS.endswith(STAGE_TESTS)


def test_a_separate_tasks_artifacts_may_be_as_large_as_a_shared_tasks_state():
    assert task_from_harbor(declared()).max_state_bytes == shared_episode().task.max_state_bytes > 512 * 1024**2


def test_a_shared_task_never_reads_a_reward_its_state_carried():
    episode = shared_episode()
    episode.agent_writes("/app/out/state", b"broken\n")
    assert episode.grade().reward == 0.0  # the apply planted reward.txt; staging again removed it


@pytest.mark.parametrize("behaviour, fact", [({"capture_exit": 7}, None), ({"apply_exit": 13}, "state_unappliable")])
def test_a_shared_state_that_cannot_travel_grades_zero(behaviour, fact):
    episode = shared_episode(**behaviour)
    episode.agent_writes("/app/out/state", b"fixed\n")
    outcome = episode.grade()
    assert (outcome.status, outcome.reward) == ("graded", 0.0), outcome
    if fact:
        assert fact in outcome.facts


VERIFIER = "registry.reliqua.ai/harbor/tb3/fix-bug-verifier@sha256:" + "e" * 64


def test_a_verifier_image_of_its_own_grades_the_pristine_box_and_never_the_agents_image():
    decl = declared(verifier_image=VERIFIER, verifier_workdir="/grade")
    episode = Episode(decl=decl)
    episode.boxes.images.append(VERIFIER)
    assert episode.task.images == (IMAGE, VERIFIER)
    episode.agent_writes("/app/out/state", b"fixed\n")
    outcome = episode.grade()
    assert (outcome.status, outcome.reward) == ("graded", 1.0), outcome
    assert (episode.boxes.specs[G0].image, episode.boxes.specs[G0].workdir) == (VERIFIER, "/grade")
    assert CustomerVersions.task_images(decl) == [IMAGE, VERIFIER]


@pytest.mark.parametrize("change, message", [
    ({"verifier_image": VERIFIER, "verifier_mode": "shared"}, "agent's own image"),
    ({"verifier_image": "docker.io/x/v@sha256:" + "e" * 64}, "verifier_image is not one of our"),
    ({"verifier_workdir": "/grade"}, "verifier_workdir"),
    ({"verifier_image": VERIFIER, "verifier_workdir": "grade"}, "verifier_workdir"),
])
def test_a_verifier_image_declaration_that_cannot_be_served_is_refused(change, message):
    with pytest.raises(TaskDeclarationError, match=message):
        task_from_harbor(declared(**change))


def test_a_task_is_offline_unless_its_declaration_carries_a_network_plan():
    assert task_from_harbor(declared()).network is None
    task = task_from_harbor(declared(network={"profile": "packages", "agent": True, "grading": False}))
    assert task.network == TaskNetwork(profile="packages", agent=True, grading=False)
    assert task.network.online("agent") and not task.network.online("grading")


def test_reward_files_are_parsed_strictly():
    assert reward_of(b"1", None).reward == 1.0
    assert reward_of(b"{not json", b"0.5").reward == 0.5
    assert reward_of(None, b"").reward == 0.0
    assert "reward_unreadable" in reward_of(None, b"\xff").facts


def write_version(root, tasks, sha="a" * 64, **record):
    folder = root / "acct" / "tb3" / sha
    folder.mkdir(parents=True)
    body = b"".join(json.dumps(t, sort_keys=True).encode() + b"\n" for t in tasks)
    (folder / "tasks.jsonl").write_bytes(body)
    base = {"account": "acct", "name": "tb3", "sha256": sha, "status": "qualified", "kind": "agentic",
            "format": "harbor", "prompt_set": {"count": len(tasks), "sha256": hashlib.sha256(body).hexdigest()}}
    (folder / "record.json").write_text(json.dumps({**base, **record}))


def test_a_harbor_version_serves_each_task_in_its_own_image(tmp_path, monkeypatch):
    other = IMAGE.replace("c" * 64, "e" * 64)
    write_version(tmp_path, [declared(), declared(key="b", index=1, image=other)])
    monkeypatch.setenv("RELIQUARY_SANDBOX_EPISODE_CUSTOMER_DIR", str(tmp_path))
    split = "acct/tb3@" + "a" * 64
    assert customer.sandbox_task(split, 0).image == IMAGE
    assert customer.sandbox_task(split, 1).image == other
    assert CustomerVersions(tmp_path).images() == sorted([IMAGE, other])


def test_a_harbor_version_with_a_task_outside_our_registry_is_refused(tmp_path):
    write_version(tmp_path, [declared(image="docker.io/x/y@sha256:" + "c" * 64)])
    versions = CustomerVersions(tmp_path)
    with pytest.raises(CustomerVersionError, match="mirrored task images"):
        versions.load("acct/tb3@" + "a" * 64)
    assert versions.images() == []


def test_an_openenv_version_approves_each_task_image(tmp_path):
    # Its record names no image (format "openenv"): each declaration names its env server image.
    env_image = "registry.reliqua.ai/envs/designworld@sha256:" + "d" * 64
    write_version(tmp_path, [{"format": "openenv", "key": "a", "index": 0, "image": env_image}], format="openenv")
    versions = CustomerVersions(tmp_path)
    image, tasks = versions.load("acct/tb3@" + "a" * 64)
    assert image is None and len(tasks) == 1
    assert versions.images() == [env_image]


def test_an_openenv_version_with_a_task_outside_our_env_images_is_refused(tmp_path):
    write_version(tmp_path, [{"format": "openenv", "key": "a", "index": 0, "image": IMAGE}], format="openenv")
    versions = CustomerVersions(tmp_path)
    with pytest.raises(CustomerVersionError, match="env server images"):
        versions.load("acct/tb3@" + "a" * 64)
    assert versions.images() == []


HEALTH = {"command": "test -f /ready", "interval_sec": 2.0, "timeout_sec": 30.0, "start_period_sec": 10.0,
          "start_interval_sec": 1.0, "retries": 3}


class CheckRuntime:
    """Exit codes of successive health check runs, on a fake clock the sleeps advance."""

    def __init__(self, codes):
        self.codes, self.now, self.runs = list(codes), 0.0, []

    async def run(self, argv, env):
        self.runs.append(argv)
        return SimpleNamespace(exit_code=self.codes.pop(0))

    def clock(self):
        return self.now

    async def sleep(self, seconds):
        self.now += seconds


def check(codes, health=HEALTH):
    import asyncio

    runtime = CheckRuntime(codes)
    asyncio.run(_run_healthcheck(runtime, health, clock=runtime.clock, sleep=runtime.sleep))
    return runtime


def test_a_health_check_runs_until_it_passes_and_its_start_period_does_not_count():
    runtime = check([1] * 10 + [1, 1, 0])  # 10 failures within the 10 s start period, then 2 that count
    assert runtime.runs[0] == ["timeout", "30", "sh", "-c", "test -f /ready"] and len(runtime.runs) == 13


def test_zero_retries_is_one_attempt_as_in_harbor():
    assert len(check([0], {**HEALTH, "retries": 0, "start_period_sec": 0.0}).runs) == 1
    with pytest.raises(EnvInfraError, match="1 times in a row"):
        check([1, 0], {**HEALTH, "retries": 0, "start_period_sec": 0.0})


def test_a_health_check_that_keeps_failing_fails_the_open():
    with pytest.raises(EnvInfraError, match="3 times in a row"):
        check([1] * 30, {**HEALTH, "start_period_sec": 0.0})


@pytest.mark.parametrize("value, message", [
    ({"command": "x"}, "healthcheck is"),
    ({**HEALTH, "command": " "}, "healthcheck is"),
    ({**HEALTH, "retries": -1}, "out of range"),
    ({**HEALTH, "timeout_sec": 99999}, "out of range"),
])
def test_a_health_check_declaration_that_cannot_be_served_is_refused(value, message):
    with pytest.raises(TaskDeclarationError, match=message):
        task_from_harbor(declared(healthcheck=value))


def test_a_shared_task_marks_its_start_before_its_health_check_so_its_setup_travels():
    import asyncio

    task = task_from_harbor(declared(verifier_mode="shared", artifacts=[],
                                     healthcheck={**HEALTH, "start_period_sec": 0.0}))
    ran = []

    class Runtime:
        async def prepare_setup(self):
            pass

        async def prepare_execution(self, routes):
            pass

        async def run(self, argv, env):
            ran.append("mark" if argv[:2] == ["sh", "-c"] and argv[2] == SHARED_MARK_SCRIPT else argv[0])
            return SimpleNamespace(exit_code=0)

    asyncio.run(task.prepare(Runtime()))
    assert ran == ["mark", "timeout"]


def test_a_judged_task_calls_its_judge_through_the_proxy_never_with_a_key_of_its_own():
    from reliquary_sandbox_verifiers.customer_harbor import (
        JUDGE_KEY_PLACEHOLDER,
        judge_name,
        judged_env,
    )
    from reliquary_sandbox_verifiers.declaration import TaskDeclarationError

    env = {"GA_JUDGE_URL": "https://router.huggingface.co/v1", "GA_JUDGE_MODEL": "m", "VERIFY_AGENT_JUDGE": "1"}
    out = judged_env(env, {"url_env": "GA_JUDGE_URL", "key_env": "GA_JUDGE_KEY"})
    assert judge_name("router.huggingface.co") == "judge-router-huggingface-co.internal"
    assert out["GA_JUDGE_URL"] == "http://judge-router-huggingface-co.internal/v1"
    assert out["GA_JUDGE_KEY"] == JUDGE_KEY_PLACEHOLDER and out["GA_JUDGE_MODEL"] == "m"
    for bad in ({"url_env": "GA_JUDGE_MODEL", "key_env": "K"}, {"url_env": "GA_JUDGE_URL"}, "x"):
        with pytest.raises(TaskDeclarationError):
            judged_env(env, bad)
