"""A customer's agentic version served from its frozen declarations: the hooks only run the image's own runner in
the box, the real Grader classifies its answers (FakeBoxes, no Docker)."""

import hashlib
import json
import posixpath
from types import SimpleNamespace

import pytest

pytest.importorskip("verifiers.v1")

from fake_boxes import FakeBoxes  # noqa: E402

from reliquary_sandbox.customer_versions import CustomerVersionError, CustomerVersions  # noqa: E402
from reliquary_sandbox_service.episodes.grader import Grader, run_step  # noqa: E402
from reliquary_sandbox_service.episodes.testing import ExecResult  # noqa: E402
from reliquary_sandbox_service.task_runtime import BoxSpec  # noqa: E402
from reliquary_sandbox_verifiers import customer  # noqa: E402
from reliquary_sandbox_verifiers.declaration import TaskDeclarationError  # noqa: E402

IMAGE = "registry.reliqua.ai/customer-envs/acct/fix@sha256:" + "c" * 64
SHA = "a" * 64
VERSION = f"acct/fix@{SHA}"
SETTINGS = SimpleNamespace(episode_grader_output_bytes=1 << 20, episode_grading_attempts=2)
G0 = Grader.pristine_box_id("s-1", 0)


def declared(**fields):
    body = {"key": "k1", "index": 0, "name": "fix", "messages": [{"role": "user", "content": "Write 42."}],
            "prompt_sha256": "b" * 64, "workdir": "/work",
            "resources": {"cpu": 1.0, "memory": 1.0, "gpu": None, "disk": None},
            "timeout": {"setup": None, "agent": 600.0, "finalize": None, "scoring": 120.0},
            "artifacts": [{"source": "out", "exclude": [], "required": True}], "runtime_env": {"LANG": "C"},
            "task_hash": "h1", "content_sha256": "d" * 64}
    body.update(fields)
    return body


class RunnerBoxes(FakeBoxes):
    """FakeBoxes whose image holds the customer runner: setup marks the box, score reads the agent's answer."""

    def __init__(self, images, **behaviour):
        super().__init__(images)
        self.behaviour = behaviour
        self.runner_calls = []

    def exec(self, box_id, argv, **kwargs):
        if tuple(argv[:4]) != customer.RUNNER:
            return super().exec(box_id, argv, **kwargs)
        hook, key = argv[4], argv[5]
        self.exec_log.append((box_id, list(argv), kwargs.get("workdir"), kwargs.get("user")))
        self.runner_calls.append((box_id, hook, key, dict(kwargs.get("env") or {})))
        files = self._box(box_id)["files"]
        line = self.behaviour.get(hook)
        if line is None:
            if hook == "setup":
                files["/work/prepared"] = b"1"
            if hook == "score":
                solved = files.get("/work/out/answer.txt") == b"42\n"
                line = {"ok": True, "result": "scored", "rewards": {"answer": 1.0 if solved else 0.0},
                        "metrics": {"tries": 1.0}, "reward": 1.0 if solved else 0.0, "reward_repr": "x"}
            else:
                line = {"ok": True, "result": "done"}
        out = b"" if line == "silent" else json.dumps(line).encode() + b"\n"
        return ExecResult(out, b"the customer's prints\n", 0, False, False)


class Episode:
    def __init__(self, decl=None, **behaviour):
        self.task = customer.task_from_declaration(decl or declared(), image=IMAGE)
        self.spec = BoxSpec(image=self.task.image, workdir=self.task.workdir, env=dict(self.task.env), user=None,
                            memory_bytes=1, nano_cpus=1, pids=16, disk_bytes=1, lifetime_s=60)
        self.boxes = RunnerBoxes([IMAGE], **behaviour)
        self.boxes.create("s-1", "s-1", self.spec)
        self.grader = Grader(SETTINGS, self.boxes)

    def open(self):
        runtime = self.grader.runtime("s-1", self.task, self.task.prepare_timeout_s)
        return run_step(lambda: self.task.prepare(runtime), 10)

    def agent_writes(self, path, data):
        self.boxes.make_dirs("s-1", posixpath.dirname(path))
        self.boxes.write_file("s-1", path, data)

    def grade(self):
        return self.grader.grade("s-1", "s-1", self.task, self.spec, env="customer")


def test_the_declaration_becomes_the_sandbox_task():
    task = Episode().task
    assert (task.image, task.workdir, task.env, task.tools) == (IMAGE, "/work", {"LANG": "C"}, ("bash", "edit"))
    assert task.grading_timeout_s == 120.0 and task.limits.wall_s == 600
    assert task.content_sha256 == hashlib.sha256(f"{IMAGE}|{'d' * 64}".encode()).hexdigest()


@pytest.mark.parametrize("change, message", [
    ({"content_sha256": "x"}, "content_sha256"),
    ({"runtime_env": {"A": 1}}, "runtime env"),
    ({"resources": {"cpu": 1.0, "gpu": "A100"}}, "GPU"),
    ({"timeout": {"bogus": 1}}, "task data"),
    ({"workdir": "work"}, "absolute"),
])
def test_a_declaration_the_sandbox_cannot_serve_is_refused(change, message):
    with pytest.raises(TaskDeclarationError, match=message):
        customer.task_from_declaration(declared(**change), image=IMAGE)


def test_the_hooks_run_the_runner_in_the_box_and_the_answer_grades_one():
    episode = Episode()
    assert json.loads(episode.open()) == {"customer": "d" * 64}
    assert episode.boxes.boxes["s-1"]["files"]["/work/prepared"] == b"1"
    episode.agent_writes("/work/out/answer.txt", b"42\n")
    outcome = episode.grade()
    assert outcome.status == "graded" and outcome.reward == 1.0, outcome
    assert outcome.facts["rewards"] == {"answer": 1.0}
    hooks = [(box, hook) for box, hook, _, _ in episode.boxes.runner_calls]
    assert hooks == [("s-1", "setup"), ("s-1", "finalize"), (G0, "grading_setup"), (G0, "score")]
    assert all(key == "k1" and env == {"LANG": "C"} for _, _, key, env in episode.boxes.runner_calls)


def test_a_wrong_answer_grades_zero_and_a_missing_artifact_never_scores():
    episode = Episode()
    episode.open()
    episode.agent_writes("/work/out/answer.txt", b"41\n")
    assert episode.grade().reward == 0.0
    missing = Episode()
    missing.open()
    outcome = missing.grade()
    assert outcome.reward == 0.0 and outcome.facts.get("missing_artifacts") == ["/work/out"], outcome
    assert [h for _, h, _, _ in missing.boxes.runner_calls] == ["setup", "finalize"]


@pytest.mark.parametrize("score, fact", [
    ({"ok": False, "kind": "raised", "detail": "ZeroDivisionError"}, "grading_failed"),
    ("silent", "grading_failed"),
    ({"ok": True, "result": "scored", "rewards": {"a": 1.0}, "metrics": {}, "reward": 1.5, "reward_repr": "1.5"},
     "reward_out_of_range"),
    ({"ok": True, "result": "scored", "rewards": {"a": None}, "metrics": {}, "reward": None, "reward_repr": "x"},
     "grading_failed"),
])
def test_a_score_that_failed_or_is_out_of_range_grades_zero(score, fact):
    episode = Episode(score=score)
    episode.open()
    episode.agent_writes("/work/out/answer.txt", b"42\n")
    outcome = episode.grade()
    assert (outcome.status, outcome.reward) == ("graded", 0.0) and fact in str(outcome.facts), outcome


def test_a_finalize_the_agent_broke_grades_zero_never_a_void():
    for finalize in ({"ok": False, "kind": "raised", "detail": "x"}, "silent",
                     {"ok": False, "kind": "load_failed", "detail": "site-packages gone"}):
        episode = Episode(finalize=finalize)
        episode.open()
        episode.agent_writes("/work/out/answer.txt", b"42\n")
        outcome = episode.grade()
        assert (outcome.status, outcome.reward) == ("graded", 0.0), (finalize, outcome)


def test_a_grading_setup_that_fails_is_ours():
    episode = Episode(grading_setup={"ok": False, "kind": "raised", "detail": "x"})
    episode.open()
    episode.agent_writes("/work/out/answer.txt", b"42\n")
    assert episode.grade().status == "aborted"


def test_a_setup_that_fails_fails_the_open():
    with pytest.raises(Exception):
        Episode(setup={"ok": False, "kind": "raised", "detail": "x"}).open()


def write_version(root, tasks, **record):
    folder = root / "acct" / "fix" / SHA
    folder.mkdir(parents=True)
    body = b"".join(json.dumps(t, sort_keys=True).encode() + b"\n" for t in tasks)
    (folder / "tasks.jsonl").write_bytes(body)
    base = {"env_id": f"customer:{VERSION}", "account": "acct", "name": "fix", "sha256": SHA, "status": "qualified",
            "kind": "agentic", "image_digest": IMAGE,
            "prompt_set": {"count": len(tasks), "sha256": hashlib.sha256(body).hexdigest()}}
    (folder / "record.json").write_text(json.dumps({**base, **record}))
    return folder


def test_the_factory_serves_a_frozen_version_by_task_index(tmp_path, monkeypatch):
    write_version(tmp_path, [declared(index=0), declared(key="k3", index=3)])
    monkeypatch.setenv("RELIQUARY_SANDBOX_EPISODE_CUSTOMER_DIR", str(tmp_path))
    assert customer.sandbox_task(VERSION, 1).image == IMAGE  # positions, whatever the declared index
    with pytest.raises(TaskDeclarationError, match="no task 2"):
        customer.sandbox_task(VERSION, 2)
    with pytest.raises(TaskDeclarationError, match="<account>/<name>@<sha256>"):
        customer.sandbox_task("acct/fix", 0)
    assert customer.approved_images() == [IMAGE]


@pytest.mark.parametrize("record, message", [
    ({"image_digest": "docker.io/evil@sha256:" + "c" * 64}, "customer images"),
    ({"status": "refused"}, "not a qualified agentic"),
    ({"kind": "single_turn"}, "not a qualified agentic"),
    ({"prompt_set": {"sha256": "0" * 64}}, "not the qualified one"),
    ({"name": "other"}, "another version"),
])
def test_a_version_that_is_not_ours_or_not_qualified_is_refused(tmp_path, record, message):
    write_version(tmp_path, [declared()], **record)
    versions = CustomerVersions(tmp_path)
    with pytest.raises(CustomerVersionError, match=message):
        versions.load(VERSION)
    assert versions.images() == ([] if "image_digest" in record or "status" in record or "kind" in record
                                 else [IMAGE])
